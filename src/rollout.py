"""Offline batched rollout generation and caching for frozen LLMs."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import Problem, grade_answer, parse_answer
from src.features import (
    SCALAR_FEATURE_NAMES,
    GenerationFeatureTracker,
    extract_step_features,
)
from src.prompts import build_initial_messages, build_refinement_messages


def load_model_and_tokenizer(
    model_name: str,
    dtype_str: str = "bfloat16",
    device: str = "cuda",
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load frozen HuggingFace causal LM and tokenizer configured for batched generation."""
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[dtype_str]

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device if device != "cpu" else None,
        low_cpu_mem_usage=True,
    )
    if device == "cpu":
        model = model.to("cpu")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return model, tokenizer


def _get_eos_token_ids(model: AutoModelForCausalLM, tokenizer: AutoTokenizer) -> set[int]:
    ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(gen_eos, int):
        ids.add(gen_eos)
    elif isinstance(gen_eos, (list, tuple)):
        ids.update(int(x) for x in gen_eos)
    return ids


def _render_prompts(
    tokenizer: AutoTokenizer,
    messages_batch: list[list[dict[str, str]]],
) -> list[str]:
    return [
        tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
        for msgs in messages_batch
    ]


@torch.inference_mode()
def generate_batch_with_features(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    messages_batch: list[list[dict[str, str]]],
    *,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    device: str,
) -> tuple[list[str], list[int], list[Any]]:
    """Run one batched generation step while capturing exact hidden states & logit stats."""
    prompts = _render_prompts(tokenizer, messages_batch)
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=False,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    prompt_len_padded = input_ids.shape[1]
    true_prompt_lens = attention_mask.sum(dim=1).tolist()

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    else:
        # Clear sampling params to suppress transformers warnings in greedy mode
        gen_kwargs["temperature"] = None
        gen_kwargs["top_p"] = None
        gen_kwargs["top_k"] = None

    eos_ids = _get_eos_token_ids(model, tokenizer)

    with GenerationFeatureTracker(model) as tracker:
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **gen_kwargs,
        )
        generated_ids = output_ids[:, prompt_len_padded:]
        raw_stats = tracker.finalize_batch(
            generated_ids=generated_ids,
            eos_token_ids=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )

    texts = [
        tokenizer.decode(raw.token_ids, skip_special_tokens=True).strip()
        for raw in raw_stats
    ]

    del input_ids, attention_mask, output_ids, generated_ids
    return texts, [int(x) for x in true_prompt_lens], raw_stats


def generate_batch_safe(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    messages_batch: list[list[dict[str, str]]],
    **kwargs: Any,
) -> tuple[list[str], list[int], list[Any]]:
    """Run batched generation with automatic sub-batch fallback on CUDA OOM."""
    try:
        return generate_batch_with_features(model, tokenizer, messages_batch, **kwargs)
    except torch.OutOfMemoryError:
        if len(messages_batch) <= 1:
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mid = len(messages_batch) // 2
        t1, p1, r1 = generate_batch_safe(model, tokenizer, messages_batch[:mid], **kwargs)
        t2, p2, r2 = generate_batch_safe(model, tokenizer, messages_batch[mid:], **kwargs)
        return t1 + t2, p1 + p2, r1 + r2


def _load_existing_cache(
    rollout_path: Path, features_path: Path
) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, int], dict[str, torch.Tensor]]]:
    records: dict[str, dict[str, Any]] = {}
    features: dict[tuple[str, int], dict[str, torch.Tensor]] = {}

    if rollout_path.exists() and features_path.exists():
        with rollout_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                records[rec["problem_id"]] = rec
        loaded_pt = torch.load(features_path, map_location="cpu", weights_only=True)
        if isinstance(loaded_pt, dict) and "features" in loaded_pt:
            features = loaded_pt["features"]
        elif isinstance(loaded_pt, dict):
            features = loaded_pt

        # Keep only records that have all feature keys intact
        valid_records: dict[str, dict[str, Any]] = {}
        for pid, rec in records.items():
            n_steps = len(rec.get("steps", []))
            if n_steps > 0 and all((pid, t) in features for t in range(n_steps)):
                valid_records[pid] = rec
        records = valid_records
        features = {k: v for k, v in features.items() if k[0] in records}

    return records, features


def _save_cache(
    rollout_path: Path,
    features_path: Path,
    ordered_pids: list[str],
    records: dict[str, dict[str, Any]],
    features: dict[tuple[str, int], dict[str, torch.Tensor]],
    meta: dict[str, Any],
) -> None:
    rollout_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = rollout_path.with_suffix(".jsonl.tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as f:
        for pid in ordered_pids:
            if pid in records:
                f.write(json.dumps(records[pid], ensure_ascii=False) + "\n")
    tmp_jsonl.replace(rollout_path)

    tmp_pt = features_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "meta": meta,
            "scalar_feature_names": SCALAR_FEATURE_NAMES,
            "features": features,
        },
        tmp_pt,
    )
    tmp_pt.replace(features_path)


def run_split_rollouts(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    problems: list[Problem],
    split_name: str,
    cfg: dict[str, Any],
    *,
    resume: bool = True,
    save_every_batches: int = 5,
) -> tuple[Path, Path]:
    """Run T_max iterative refinement passes for all problems in a split and cache to disk."""
    cache_dir = Path(cfg["paths"]["cache_dir"])
    rollout_path = cache_dir / f"{split_name}_rollouts.jsonl"
    features_path = cache_dir / f"{split_name}_features.pt"

    t_max: int = int(cfg["refinement"]["t_max"])
    batch_size: int = int(cfg["model"]["batch_size"])
    max_new_tokens: int = int(cfg["model"]["max_new_tokens"])
    device: str = str(cfg["model"]["device"])

    init_dec = cfg["decoding"]["initial"]
    ref_dec = cfg["decoding"]["refinement"]

    records: dict[str, dict[str, Any]] = {}
    features: dict[tuple[str, int], dict[str, torch.Tensor]] = {}
    if resume:
        records, features = _load_existing_cache(rollout_path, features_path)

    pending = [p for p in problems if p.problem_id not in records]
    # Group pending problems by dataset & question length to minimize left-padding waste
    pending.sort(key=lambda p: (p.dataset, len(p.question)))
    ordered_pids = [p.problem_id for p in problems]

    meta = {
        "split": split_name,
        "model_name": cfg["model"]["name"],
        "t_max": t_max,
        "decoding": cfg["decoding"],
        "seed": cfg["seed"],
    }

    if not pending:
        print(f"[{split_name}] All {len(problems)} problems already cached. Skipping.")
        return rollout_path, features_path

    print(
        f"[{split_name}] Running rollouts for {len(pending)}/{len(problems)} pending problems "
        f"(batch_size={batch_size}, T_max={t_max})..."
    )

    n_batches = (len(pending) + batch_size - 1) // batch_size
    pbar = tqdm(range(0, len(pending), batch_size), total=n_batches, desc=f"Rollout {split_name}")

    for batch_idx, start in enumerate(pbar, start=1):
        batch = pending[start : start + batch_size]

        # Per-problem trajectory state across steps 0..t_max-1
        prev_texts: list[str] = [""] * len(batch)
        prev_parsed: list[str | None] = [None] * len(batch)
        prev_ent: list[float | None] = [None] * len(batch)
        prev_lp: list[float | None] = [None] * len(batch)
        cum_tokens: list[int] = [0] * len(batch)
        step_records: list[list[dict[str, Any]]] = [[] for _ in batch]

        for t in range(t_max):
            if t == 0:
                messages_batch = [build_initial_messages(p) for p in batch]
                dec = init_dec
            else:
                messages_batch = [
                    build_refinement_messages(p, prev_texts[i], step=t)
                    for i, p in enumerate(batch)
                ]
                dec = ref_dec

            texts, prompt_lens, raw_stats_list = generate_batch_safe(
                model=model,
                tokenizer=tokenizer,
                messages_batch=messages_batch,
                max_new_tokens=max_new_tokens,
                do_sample=bool(dec["do_sample"]),
                temperature=float(dec["temperature"]),
                top_p=float(dec["top_p"]),
                device=device,
            )

            for i, prob in enumerate(batch):
                text = texts[i]
                raw = raw_stats_list[i]
                p_toks = prompt_lens[i]
                c_toks = len(raw.token_ids)
                cum_tokens[i] += p_toks + c_toks

                parsed = parse_answer(text, prob.dataset)
                is_correct = grade_answer(parsed, prob.ground_truth, prob.dataset)
                answer_changed = (t > 0) and (parsed != prev_parsed[i])

                feats = extract_step_features(
                    raw,
                    tokenizer,
                    step_idx=t,
                    prompt_tokens=p_toks,
                    completion_tokens=c_toks,
                    cumulative_tokens=cum_tokens[i],
                    answer_changed=answer_changed,
                    parse_valid=(parsed is not None),
                    dataset=prob.dataset,
                    prev_entropy_mean=prev_ent[i],
                    prev_logprob_mean=prev_lp[i],
                )

                scalars = feats["scalars"]
                features[(prob.problem_id, t)] = {
                    "h_last": feats["h_last"],
                    "h_mean": feats["h_mean"],
                    "h_ans": feats["h_ans"],
                    "s_t": feats["s_t"],
                }

                step_records[i].append(
                    {
                        "step": t,
                        "text": text,
                        "parsed_answer": parsed,
                        "correct": int(is_correct),
                        "answer_changed": bool(answer_changed),
                        "prompt_tokens": p_toks,
                        "completion_tokens": c_toks,
                        "cumulative_tokens": cum_tokens[i],
                        "entropy_mean": scalars["entropy_mean"],
                        "entropy_max": scalars["entropy_max"],
                        "logprob_mean": scalars["logprob_mean"],
                        "margin_ans_mean": scalars["margin_ans_mean"],
                    }
                )

                prev_texts[i] = text
                prev_parsed[i] = parsed
                prev_ent[i] = scalars["entropy_mean"]
                prev_lp[i] = scalars["logprob_mean"]

        for i, prob in enumerate(batch):
            records[prob.problem_id] = {
                "problem_id": prob.problem_id,
                "dataset": prob.dataset,
                "split": split_name,
                "question": prob.question,
                "choices": prob.choices,
                "ground_truth": prob.ground_truth,
                "steps": step_records[i],
            }

        if batch_idx % save_every_batches == 0 or batch_idx == n_batches:
            _save_cache(rollout_path, features_path, ordered_pids, records, features, meta)
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

        # Update progress bar with running step-0 vs final-step accuracy
        done_recs = list(records.values())
        acc0 = np.mean([r["steps"][0]["correct"] for r in done_recs])
        acc_last = np.mean([r["steps"][-1]["correct"] for r in done_recs])
        pbar.set_postfix(acc0=f"{acc0:.3f}", accT=f"{acc_last:.3f}", done=len(done_recs))

    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return rollout_path, features_path


def verify_cache_integrity(rollout_path: Path, features_path: Path) -> dict[str, Any]:
    """Verify exact alignment, zero NaNs/Infs, and print step-wise accuracy & flip stats."""
    records: list[dict[str, Any]] = []
    with rollout_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    payload = torch.load(features_path, map_location="cpu", weights_only=True)
    features = payload["features"]

    n_problems = len(records)
    t_max = len(records[0]["steps"]) if records else 0
    expected_keys = {(r["problem_id"], s["step"]) for r in records for s in r["steps"]}
    actual_keys = set(features.keys())

    missing = expected_keys - actual_keys
    extra = actual_keys - expected_keys
    if missing or extra:
        raise ValueError(
            f"Cache alignment mismatch: {len(missing)} missing keys, {len(extra)} extra keys"
        )

    nan_count = 0
    for key, tensors in features.items():
        for name, tensor in tensors.items():
            if not torch.isfinite(tensor).all():
                nan_count += 1
                raise ValueError(f"Non-finite values in feature {name} for {key}")

    step_accs = [
        float(np.mean([r["steps"][t]["correct"] for r in records])) for t in range(t_max)
    ]
    parse_rates = [
        float(np.mean([r["steps"][t]["parsed_answer"] is not None for r in records]))
        for t in range(t_max)
    ]
    by_ds: dict[str, list[float]] = {}
    for ds in sorted({r["dataset"] for r in records}):
        sub = [r for r in records if r["dataset"] == ds]
        by_ds[ds] = [
            float(np.mean([r["steps"][t]["correct"] for r in sub])) for t in range(t_max)
        ]

    # Transitions from step 0 -> final step
    w2r = sum(1 for r in records if r["steps"][0]["correct"] == 0 and r["steps"][-1]["correct"] == 1)
    r2w = sum(1 for r in records if r["steps"][0]["correct"] == 1 and r["steps"][-1]["correct"] == 0)
    # Any-future-step fix rate (positive labels for binary MLP across t=0..T-2)
    pos_labels = 0
    total_labels = 0
    for r in records:
        cs = [s["correct"] for s in r["steps"]]
        for t in range(t_max - 1):
            total_labels += 1
            if cs[t] == 0 and max(cs[t + 1 :]) == 1:
                pos_labels += 1

    summary = {
        "n_problems": n_problems,
        "t_max": t_max,
        "feature_entries": len(features),
        "nan_tensors": nan_count,
        "step_accuracies": step_accs,
        "dataset_step_accuracies": by_ds,
        "parse_rates": parse_rates,
        "w2r_0_to_last": w2r,
        "r2w_0_to_last": r2w,
        "mlp_positive_labels": pos_labels,
        "mlp_total_labels": total_labels,
        "mlp_positive_rate": pos_labels / max(1, total_labels),
    }
    return summary
