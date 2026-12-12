"""Evaluation suite: simulate all 4 setups, compute EM, flip rates, and Pareto frontiers."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.stopping_mlp import compute_binary_metrics


def evaluate_stopping_decisions(
    records: list[dict[str, Any]],
    stop_steps: dict[str, int],
) -> dict[str, Any]:
    """Compute EM accuracy (overall & per dataset), token cost, and flip rates."""
    n = len(records)
    correct_all: list[int] = []
    tokens_all: list[int] = []
    steps_taken: list[int] = []
    by_ds_correct: dict[str, list[int]] = {"gsm8k": [], "arc_challenge": []}
    by_ds_tokens: dict[str, list[int]] = {"gsm8k": [], "arc_challenge": []}

    w2r = r2w = r2r = w2w = 0

    for rec in records:
        pid = rec["problem_id"]
        t_star = stop_steps[pid]
        c0 = int(rec["steps"][0]["correct"])
        ct = int(rec["steps"][t_star]["correct"])
        tok = int(rec["steps"][t_star]["cumulative_tokens"])

        correct_all.append(ct)
        tokens_all.append(tok)
        steps_taken.append(t_star + 1)  # 1-indexed number of passes

        ds = rec["dataset"]
        if ds in by_ds_correct:
            by_ds_correct[ds].append(ct)
            by_ds_tokens[ds].append(tok)

        if c0 == 0 and ct == 1:
            w2r += 1
        elif c0 == 1 and ct == 0:
            r2w += 1
        elif c0 == 1 and ct == 1:
            r2r += 1
        else:
            w2w += 1

    return {
        "n_problems": n,
        "em_overall": float(np.mean(correct_all)),
        "em_gsm8k": float(np.mean(by_ds_correct["gsm8k"])) if by_ds_correct["gsm8k"] else 0.0,
        "em_arc_challenge": (
            float(np.mean(by_ds_correct["arc_challenge"])) if by_ds_correct["arc_challenge"] else 0.0
        ),
        "avg_tokens": float(np.mean(tokens_all)),
        "avg_tokens_gsm8k": float(np.mean(by_ds_tokens["gsm8k"])) if by_ds_tokens["gsm8k"] else 0.0,
        "avg_tokens_arc_challenge": (
            float(np.mean(by_ds_tokens["arc_challenge"])) if by_ds_tokens["arc_challenge"] else 0.0
        ),
        "avg_passes": float(np.mean(steps_taken)),
        "flips": {
            "w2r_count": w2r,
            "r2w_count": r2w,
            "r2r_count": r2r,
            "w2w_count": w2w,
            "w2r_rate": w2r / max(1, n),
            "r2w_rate": r2w / max(1, n),
            "r2r_rate": r2r / max(1, n),
            "w2w_rate": w2w / max(1, n),
            "net_gain_count": w2r - r2w,
            "net_gain_rate": (w2r - r2w) / max(1, n),
        },
    }


def simulate_fixed_step(records: list[dict[str, Any]], stop_t: int) -> dict[str, Any]:
    """Always stop at step index `stop_t` (0 = single-pass, 1..3 = fixed 2..4 passes)."""
    stop_steps = {r["problem_id"]: stop_t for r in records}
    res = evaluate_stopping_decisions(records, stop_steps)
    res["setup"] = "single_pass" if stop_t == 0 else f"fixed_T{stop_t + 1}"
    res["stop_t"] = stop_t
    return res


def simulate_threshold_sweep(
    records: list[dict[str, Any]],
    step_scores: dict[tuple[str, int], float],
    *,
    setup_name: str,
    num_thresholds: int = 50,
    thresholds: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Sweep thresholds tau: stop at first step t where score(t) < tau (else T_max-1).

    Higher score => stronger signal to CONTINUE refining (e.g., higher entropy or higher P_MLP).
    """
    t_max = len(records[0]["steps"])
    if thresholds is None:
        all_scores = np.array(
            [step_scores[(r["problem_id"], t)] for r in records for t in range(t_max - 1)],
            dtype=np.float64,
        )
        # Include extremes (-inf -> always continue / T=4, +inf -> always stop / T=1)
        # plus dense quantiles across the score distribution
        quantiles = np.linspace(0.0, 100.0, num_thresholds)
        q_vals = np.percentile(all_scores, quantiles)
        eps = max(1e-6, 1e-4 * float(np.ptp(all_scores)))
        grid = np.unique(np.concatenate([[all_scores.min() - eps], q_vals, [all_scores.max() + eps]]))
        thresholds = [float(x) for x in grid]

    curve: list[dict[str, Any]] = []
    for tau in thresholds:
        stop_steps: dict[str, int] = {}
        for rec in records:
            pid = rec["problem_id"]
            chosen_t = t_max - 1
            for t in range(t_max - 1):
                if step_scores[(pid, t)] < tau:
                    chosen_t = t
                    break
            stop_steps[pid] = chosen_t
        metrics = evaluate_stopping_decisions(records, stop_steps)
        metrics["setup"] = setup_name
        metrics["threshold"] = float(tau)
        curve.append(metrics)

    # Sort by avg_tokens ascending
    curve.sort(key=lambda d: (d["avg_tokens"], -d["em_overall"]))
    return curve


def compute_pareto_auc(
    curve: list[dict[str, Any]],
    x_min: float,
    x_max: float,
    metric_key: str = "em_overall",
) -> float:
    """Compute normalized Area Under the Accuracy-vs-Tokens curve over [x_min, x_max].

    Equivalent to the average EM accuracy achieved uniformly across the token budget range.
    """
    if not curve or x_max <= x_min:
        return 0.0

    # For duplicate token costs, keep highest accuracy
    pts = sorted([(p["avg_tokens"], p[metric_key]) for p in curve], key=lambda pair: pair[0])
    xs: list[float] = []
    ys: list[float] = []
    for x, y in pts:
        if xs and abs(x - xs[-1]) < 1e-6:
            ys[-1] = max(ys[-1], y)
        else:
            xs.append(x)
            ys.append(y)

    xs_arr = np.array(xs, dtype=np.float64)
    ys_arr = np.array(ys, dtype=np.float64)

    # Clamp/interpolate onto [x_min, x_max]
    grid = np.linspace(x_min, x_max, 500)
    interp_y = np.interp(grid, xs_arr, ys_arr)
    area = float(np.trapezoid(interp_y, grid))
    return area / (x_max - x_min)


def select_best_operating_point(
    val_curve: list[dict[str, Any]],
    test_curve: list[dict[str, Any]],
    *,
    strategy: str = "best_em",
) -> dict[str, Any]:
    """Select an operating threshold on validation (or test if val absent) and report test metrics."""
    if not val_curve:
        # Fallback: pick highest EM (breaking ties by lowest avg_tokens)
        return max(test_curve, key=lambda d: (d["em_overall"], -d["avg_tokens"]))

    if strategy == "best_em":
        best_val = max(val_curve, key=lambda d: (d["em_overall"], -d["avg_tokens"]))
    elif strategy == "best_efficiency":
        # Maximize EM minus small token penalty (accuracy gain per token)
        base_tok = min(d["avg_tokens"] for d in val_curve)
        max_tok = max(d["avg_tokens"] for d in val_curve)
        span = max(1.0, max_tok - base_tok)
        best_val = max(
            val_curve,
            key=lambda d: d["em_overall"] - 0.015 * ((d["avg_tokens"] - base_tok) / span),
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    tau = best_val["threshold"]
    # Find closest threshold on test_curve
    closest = min(test_curve, key=lambda d: abs(d["threshold"] - tau))
    return {
        "selected_threshold": tau,
        "val_em": best_val["em_overall"],
        "val_avg_tokens": best_val["avg_tokens"],
        "test_metrics": closest,
    }


def compute_step_classification_metrics(
    records: list[dict[str, Any]],
    step_scores: dict[tuple[str, int], float],
) -> dict[str, float]:
    """Evaluate step-level ROC-AUC and PR-AUC against the binary 'should continue' target."""
    t_max = len(records[0]["steps"])
    y_true: list[int] = []
    scores: list[float] = []
    for rec in records:
        pid = rec["problem_id"]
        cs = [int(s["correct"]) for s in rec["steps"]]
        for t in range(t_max - 1):
            y_true.append(1 if (cs[t] == 0 and max(cs[t + 1 :]) == 1) else 0)
            scores.append(step_scores[(pid, t)])
    return compute_binary_metrics(np.array(y_true), np.array(scores))


def compute_step_transition_matrix(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute step-to-step (t -> t+1) flip counts across the rollout trajectory."""
    t_max = len(records[0]["steps"])
    n = len(records)
    transitions: list[dict[str, Any]] = []
    for t in range(t_max - 1):
        w2r = r2w = r2r = w2w = changed = 0
        for rec in records:
            c_prev = int(rec["steps"][t]["correct"])
            c_next = int(rec["steps"][t + 1]["correct"])
            if rec["steps"][t + 1]["answer_changed"]:
                changed += 1
            if c_prev == 0 and c_next == 1:
                w2r += 1
            elif c_prev == 1 and c_next == 0:
                r2w += 1
            elif c_prev == 1 and c_next == 1:
                r2r += 1
            else:
                w2w += 1
        transitions.append(
            {
                "from_step": t,
                "to_step": t + 1,
                "w2r": w2r,
                "r2w": r2w,
                "r2r": r2r,
                "w2w": w2w,
                "answer_changed": changed,
                "answer_changed_rate": changed / max(1, n),
            }
        )
    return transitions
