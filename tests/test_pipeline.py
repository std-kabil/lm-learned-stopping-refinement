"""End-to-end synthetic tests for MLP stopping head training, evaluation, and plotting."""

import json
from pathlib import Path

import numpy as np
import torch

from src.evaluate import (
    compute_pareto_auc,
    compute_step_classification_metrics,
    compute_step_transition_matrix,
    select_best_operating_point,
    simulate_fixed_step,
    simulate_threshold_sweep,
)
from src.features import SCALAR_FEATURE_NAMES
from src.stopping_mlp import (
    FEATURE_MODES,
    predict_continue_scores,
    train_stopping_mlp,
)


def _make_synthetic_split(n: int, seed: int, hidden_dim: int = 32):
    rng = np.random.default_rng(seed)
    records = []
    features = {}
    for i in range(n):
        ds = "gsm8k" if i % 2 == 0 else "arc_challenge"
        pid = f"{ds}_syn_{i}"
        # Create structured signal: high entropy/signal correlates with needing refinement
        needs_fix = rng.random() < 0.25
        already_right = (not needs_fix) and (rng.random() < 0.7)
        if needs_fix:
            cor = [0, 0, 1, 1] if rng.random() < 0.5 else [0, 1, 1, 1]
        elif already_right:
            cor = [1, 1, 1, 0] if rng.random() < 0.15 else [1, 1, 1, 1]
        else:
            cor = [0, 0, 0, 0]

        steps = []
        cum = 0
        for t in range(4):
            p_tok = int(rng.integers(100, 200))
            c_tok = int(rng.integers(150, 300))
            cum += p_tok + c_tok
            # Signal embedded in hidden state and entropy
            should_cont = 1.0 if (t < 3 and cor[t] == 0 and max(cor[t + 1 :]) == 1) else 0.0
            ent = float(np.clip(0.3 + 0.6 * should_cont + rng.normal(0, 0.15), 0.05, 2.0))
            h_base = rng.normal(0, 1, size=(hidden_dim,)).astype(np.float32)
            h_base[0] += 2.0 * should_cont

            s_vec = torch.zeros(len(SCALAR_FEATURE_NAMES), dtype=torch.float32)
            s_vec[SCALAR_FEATURE_NAMES.index("entropy_mean")] = ent
            s_vec[SCALAR_FEATURE_NAMES.index("step_idx")] = float(t)
            s_vec[SCALAR_FEATURE_NAMES.index("cumulative_tokens")] = float(cum)

            features[(pid, t)] = {
                "h_last": torch.tensor(h_base, dtype=torch.float16),
                "h_mean": torch.tensor(h_base * 0.5, dtype=torch.float16),
                "h_ans": torch.tensor(h_base * 0.8, dtype=torch.float16),
                "s_t": s_vec,
            }
            steps.append(
                {
                    "step": t,
                    "text": f"step {t}",
                    "parsed_answer": "42" if cor[t] else "0",
                    "correct": cor[t],
                    "answer_changed": t > 0 and cor[t] != cor[t - 1],
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "cumulative_tokens": cum,
                    "entropy_mean": ent,
                    "entropy_max": ent + 0.5,
                    "logprob_mean": -ent * 0.5,
                    "margin_ans_mean": float(np.clip(1.0 - 0.3 * ent, 0.0, 1.0)),
                }
            )
        records.append(
            {
                "problem_id": pid,
                "dataset": ds,
                "split": "syn",
                "question": "q",
                "choices": None,
                "ground_truth": "42",
                "steps": steps,
            }
        )
    return records, features


def test_mlp_training_and_evaluation_pipeline():
    tr_recs, tr_feats = _make_synthetic_split(80, seed=1)
    va_recs, va_feats = _make_synthetic_split(30, seed=2)
    te_recs, te_feats = _make_synthetic_split(40, seed=3)

    fixed = [simulate_fixed_step(te_recs, t) for t in range(4)]
    assert fixed[0]["setup"] == "single_pass"
    assert fixed[3]["setup"] == "fixed_T4"
    assert fixed[0]["avg_tokens"] < fixed[3]["avg_tokens"]

    transitions = compute_step_transition_matrix(te_recs)
    assert len(transitions) == 3

    for mode in FEATURE_MODES:
        ckpt = train_stopping_mlp(
            tr_recs,
            tr_feats,
            va_recs,
            va_feats,
            feature_mode=mode,
            hidden_rep="last_and_mean",
            target_mode="binary",
            hidden_dims=[32, 16],
            max_epochs=15,
            patience=5,
            device="cpu",
        )
        va_scores = predict_continue_scores(ckpt, va_recs, va_feats, device="cpu")
        te_scores = predict_continue_scores(ckpt, te_recs, te_feats, device="cpu")
        cls = compute_step_classification_metrics(te_recs, te_scores)
        assert 0.5 < cls["roc_auc"] <= 1.0

        va_curve = simulate_threshold_sweep(va_recs, va_scores, setup_name=mode, num_thresholds=20)
        te_curve = simulate_threshold_sweep(te_recs, te_scores, setup_name=mode, num_thresholds=20)
        p_auc = compute_pareto_auc(te_curve, fixed[0]["avg_tokens"], fixed[3]["avg_tokens"])
        assert 0.0 <= p_auc <= 1.0
        op = select_best_operating_point(va_curve, te_curve, strategy="best_em")
        assert "test_metrics" in op

    # Also test 3-class variant
    ckpt3 = train_stopping_mlp(
        tr_recs,
        tr_feats,
        va_recs,
        va_feats,
        feature_mode="combined",
        target_mode="3class",
        hidden_dims=[32, 16],
        max_epochs=10,
        patience=5,
        device="cpu",
    )
    te_scores3 = predict_continue_scores(ckpt3, te_recs, te_feats, device="cpu")
    assert all(0.0 <= v <= 1.0 for v in te_scores3.values())
