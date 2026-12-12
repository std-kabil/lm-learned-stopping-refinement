"""Feature extraction hooks and scalar/hidden-state feature computation during generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

SCALAR_FEATURE_NAMES: list[str] = [
    "logprob_mean",
    "logprob_min",
    "logprob_std",
    "logprob_ans_mean",
    "entropy_mean",
    "entropy_max",
    "entropy_std",
    "entropy_ans_mean",
    "margin_mean",
    "margin_ans_mean",
    "step_idx",
    "prompt_tokens",
    "completion_tokens",
    "cumulative_tokens",
    "answer_changed",
    "parse_valid",
    "dataset_is_gsm8k",
    "entropy_delta",
    "logprob_delta",
]

# Indices of pure uncertainty scalars (no step/token metadata) vs all scalars
UNCERTAINTY_FEATURE_NAMES: list[str] = [
    "logprob_mean",
    "logprob_min",
    "logprob_std",
    "logprob_ans_mean",
    "entropy_mean",
    "entropy_max",
    "entropy_std",
    "entropy_ans_mean",
    "margin_mean",
    "margin_ans_mean",
]


@dataclass
class StepRawStats:
    """Per-token raw stats captured for one generated sequence."""

    hidden_states: torch.Tensor  # (T_gen, D) float16 on CPU
    log_probs: np.ndarray  # (T_gen,) float32
    entropies: np.ndarray  # (T_gen,) float32
    margins: np.ndarray  # (T_gen,) float32
    token_ids: list[int]


class GenerationFeatureTracker:
    """Memory-efficient hooks on final norm and lm_head during model.generate().

    Captures exact final-layer hidden states and exact float32 token-level
    log-probs, vocabulary entropies, and top-1/top-2 probability margins without
    materializing all intermediate layers or full-vocab score history on GPU.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self._handles: list[Any] = []
        self._hidden_steps: list[torch.Tensor] = []  # each (B, D) float16 CPU
        self._entropy_steps: list[torch.Tensor] = []  # each (B,) float32 CPU
        self._margin_steps: list[torch.Tensor] = []  # each (B,) float32 CPU
        # For chosen-token log-prob, we keep only the current step's log_softmax
        # on GPU and gather on the next forward or in finalize().
        self._logprob_steps: list[torch.Tensor] = []  # each (B,) float32 CPU
        self._pending_log_probs: torch.Tensor | None = None  # (B, V) float32 on device
        self._step_count = 0

    def reset(self) -> None:
        self._hidden_steps.clear()
        self._entropy_steps.clear()
        self._margin_steps.clear()
        self._logprob_steps.clear()
        self._pending_log_probs = None
        self._step_count = 0

    def _norm_hook(self, _module: torch.nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        # output shape: (B, seq_len, D)
        last_h = output[:, -1, :].detach().to(dtype=torch.float16).cpu()
        self._hidden_steps.append(last_h)

    def _embed_input_hook(
        self, _module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], _output: Any
    ) -> None:
        # On decode step t >= 1, input_ids[:, -1] is the exact token chosen at step t-1.
        if self._pending_log_probs is not None:
            input_ids = inputs[0]  # (B, seq_len)
            chosen_ids = input_ids[:, -1].unsqueeze(-1)  # (B, 1)
            chosen_lp = (
                self._pending_log_probs.gather(-1, chosen_ids).squeeze(-1).detach().cpu()
            )
            self._logprob_steps.append(chosen_lp)
            self._pending_log_probs = None

    def _lm_head_hook(self, _module: torch.nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        # output shape: (B, seq_len, V)
        logits = output[:, -1, :].detach().float()
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        # Exact vocabulary entropy: H = -sum(p * log(p))
        # Use torch.where to guard against 0 * -inf, and negate BEFORE clamping.
        ent_terms = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
        entropy = (-ent_terms.sum(dim=-1)).clamp(min=0.0)
        top2 = torch.topk(probs, k=2, dim=-1).values
        margin = (top2[:, 0] - top2[:, 1]).clamp(min=0.0, max=1.0)

        self._entropy_steps.append(entropy.cpu())
        self._margin_steps.append(margin.cpu())
        self._pending_log_probs = log_probs
        self._step_count += 1

    def __enter__(self) -> "GenerationFeatureTracker":
        self.reset()
        base = self.model.model if hasattr(self.model, "model") else self.model
        self._handles = [
            base.embed_tokens.register_forward_hook(self._embed_input_hook),
            base.norm.register_forward_hook(self._norm_hook),
            self.model.lm_head.register_forward_hook(self._lm_head_hook),
        ]
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._pending_log_probs = None

    def finalize_batch(
        self,
        generated_ids: torch.Tensor,
        eos_token_ids: set[int],
        pad_token_id: int | None,
    ) -> list[StepRawStats]:
        """Gather final token's log-prob and slice each batch item up to its first EOS."""
        # generated_ids: (B, T_gen) on CPU or GPU
        gen_cpu = generated_ids.detach().cpu()
        batch_size, seq_len = gen_cpu.shape

        if self._pending_log_probs is not None and seq_len > 0:
            last_tokens = gen_cpu[:, -1].to(self._pending_log_probs.device).unsqueeze(-1)
            chosen_lp = (
                self._pending_log_probs.gather(-1, last_tokens).squeeze(-1).detach().cpu()
            )
            self._logprob_steps.append(chosen_lp)
            self._pending_log_probs = None

        n_steps = min(
            seq_len,
            len(self._hidden_steps),
            len(self._entropy_steps),
            len(self._margin_steps),
            len(self._logprob_steps),
        )

        # Stack to (B, n_steps, ...)
        hidden_all = torch.stack(self._hidden_steps[:n_steps], dim=1)  # (B, T, D) fp16
        ent_all = torch.stack(self._entropy_steps[:n_steps], dim=1).numpy()  # (B, T) fp32
        margin_all = torch.stack(self._margin_steps[:n_steps], dim=1).numpy()  # (B, T) fp32
        lp_all = torch.stack(self._logprob_steps[:n_steps], dim=1).numpy()  # (B, T) fp32

        results: list[StepRawStats] = []
        stop_ids = set(eos_token_ids)
        if pad_token_id is not None:
            stop_ids.add(pad_token_id)

        for b in range(batch_size):
            toks = gen_cpu[b, :n_steps].tolist()
            # Find length excluding trailing pad/eos tokens (keep at least 1 token)
            valid_len = len(toks)
            for idx, tid in enumerate(toks):
                if tid in stop_ids:
                    valid_len = max(1, idx)
                    break

            results.append(
                StepRawStats(
                    hidden_states=hidden_all[b, :valid_len].clone(),
                    log_probs=lp_all[b, :valid_len].astype(np.float32, copy=True),
                    entropies=ent_all[b, :valid_len].astype(np.float32, copy=True),
                    margins=margin_all[b, :valid_len].astype(np.float32, copy=True),
                    token_ids=toks[:valid_len],
                )
            )
        return results


def find_answer_token_slice(
    token_ids: list[int],
    tokenizer: Any,
    fallback_tail: int = 16,
) -> slice:
    """Locate token span corresponding to the last \\boxed{...} answer, or fallback tail."""
    n = len(token_ids)
    if n == 0:
        return slice(0, 0)

    # Decode suffixes or scan token pieces for 'boxed'
    decoded_pieces = [tokenizer.decode([tid], skip_special_tokens=True) for tid in token_ids]
    boxed_start = -1
    for i in range(n - 1, -1, -1):
        if "boxed" in decoded_pieces[i]:
            boxed_start = i
            break
        # Check two-token join (e.g., "box" + "ed")
        if i + 1 < n and "boxed" in (decoded_pieces[i] + decoded_pieces[i + 1]):
            boxed_start = i
            break

    if boxed_start != -1:
        # Take tokens from right after 'boxed{' up to end (usually 2-12 tokens)
        ans_start = min(boxed_start + 1, n - 1)
        return slice(ans_start, n)

    return slice(max(0, n - fallback_tail), n)


def extract_step_features(
    raw: StepRawStats,
    tokenizer: Any,
    *,
    step_idx: int,
    prompt_tokens: int,
    completion_tokens: int,
    cumulative_tokens: int,
    answer_changed: bool,
    parse_valid: bool,
    dataset: str,
    prev_entropy_mean: float | None = None,
    prev_logprob_mean: float | None = None,
) -> dict[str, torch.Tensor | dict[str, float]]:
    """Aggregate raw token stats into compact fixed-size hidden & scalar feature tensors."""
    # Hidden states: last token, mean over all generated tokens, mean over answer tokens
    ans_slice = find_answer_token_slice(raw.token_ids, tokenizer)

    h_seq = raw.hidden_states.float()  # (T, D)
    h_last = h_seq[-1].to(torch.float16)
    h_mean = h_seq.mean(dim=0).to(torch.float16)
    h_ans_sub = h_seq[ans_slice]
    h_ans = (h_ans_sub.mean(dim=0) if h_ans_sub.shape[0] > 0 else h_seq[-1]).to(torch.float16)

    lp = np.nan_to_num(raw.log_probs, nan=-20.0, posinf=0.0, neginf=-20.0)
    ent = np.nan_to_num(raw.entropies, nan=0.0, posinf=15.0, neginf=0.0)
    mar = np.nan_to_num(raw.margins, nan=0.0, posinf=1.0, neginf=0.0)

    lp_ans = lp[ans_slice] if lp[ans_slice].size > 0 else lp[-1:]
    ent_ans = ent[ans_slice] if ent[ans_slice].size > 0 else ent[-1:]
    mar_ans = mar[ans_slice] if mar[ans_slice].size > 0 else mar[-1:]

    lp_mean = float(np.mean(lp))
    ent_mean = float(np.mean(ent))

    scalar_dict: dict[str, float] = {
        "logprob_mean": lp_mean,
        "logprob_min": float(np.min(lp)),
        "logprob_std": float(np.std(lp)),
        "logprob_ans_mean": float(np.mean(lp_ans)),
        "entropy_mean": ent_mean,
        "entropy_max": float(np.max(ent)),
        "entropy_std": float(np.std(ent)),
        "entropy_ans_mean": float(np.mean(ent_ans)),
        "margin_mean": float(np.mean(mar)),
        "margin_ans_mean": float(np.mean(mar_ans)),
        "step_idx": float(step_idx),
        "prompt_tokens": float(prompt_tokens),
        "completion_tokens": float(completion_tokens),
        "cumulative_tokens": float(cumulative_tokens),
        "answer_changed": 1.0 if answer_changed else 0.0,
        "parse_valid": 1.0 if parse_valid else 0.0,
        "dataset_is_gsm8k": 1.0 if dataset == "gsm8k" else 0.0,
        "entropy_delta": 0.0 if prev_entropy_mean is None else float(ent_mean - prev_entropy_mean),
        "logprob_delta": 0.0 if prev_logprob_mean is None else float(lp_mean - prev_logprob_mean),
    }

    s_vec = torch.tensor(
        [scalar_dict[name] for name in SCALAR_FEATURE_NAMES],
        dtype=torch.float32,
    )

    return {
        "h_last": h_last,
        "h_mean": h_mean,
        "h_ans": h_ans,
        "s_t": s_vec,
        "scalars": scalar_dict,
    }
