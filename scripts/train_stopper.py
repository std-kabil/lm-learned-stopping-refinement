#!/usr/bin/env python3
"""CLI entry point to train MLP stopping head variants (ablations) and run full evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluate import (
    compute_pareto_auc,
    compute_step_classification_metrics,
    compute_step_transition_matrix,
    select_best_operating_point,
    simulate_fixed_step,
    simulate_threshold_sweep,
)
from src.stopping_mlp import (
    FEATURE_MODES,
    load_rollout_and_features,
    predict_continue_scores,
    train_stopping_mlp,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train stopping MLPs and evaluate all setups.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment.yaml",
        help="Path to experiment YAML config.",
    )
    parser.add_argument(
        "--include-3class",
        action="store_true",
        help="Also train the optional 3-class {Hurt, Neutral, Help} MLP variant.",
    )
    return parser.parse_args()


def _entropy_scores(records: list[dict[str, Any]]) -> dict[tuple[str, int], float]:
    t_max = len(records[0]["steps"])
    return {
        (r["problem_id"], t): float(r["steps"][t]["entropy_mean"])
        for r in records
        for t in range(t_max - 1)
    }


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cache_dir = Path(cfg["paths"]["cache_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("Loading cached train, val, and test splits...")
    train_recs, train_feats, _ = load_rollout_and_features(cache_dir, "mlp_train")
    val_recs, val_feats, _ = load_rollout_and_features(cache_dir, "mlp_val")
    test_recs, test_feats, _ = load_rollout_and_features(cache_dir, "test")
    t_max = len(test_recs[0]["steps"])
    num_thresholds = int(cfg["evaluation"]["num_thresholds"])
    mlp_cfg = cfg["mlp"]

    # 1. Fixed baselines (T=1 single-pass, T=2, 3, 4 fixed refinement)
    fixed_test = [simulate_fixed_step(test_recs, t) for t in range(t_max)]
    x_min = fixed_test[0]["avg_tokens"]
    x_max = fixed_test[-1]["avg_tokens"]

    print("\n=== Fixed-Step Baselines (Test Set) ===")
    for res in fixed_test:
        fl = res["flips"]
        print(
            f"  {res['setup']:12s} | EM={res['em_overall']*100:5.2f}% "
            f"(GSM8K={res['em_gsm8k']*100:5.2f}%, ARC={res['em_arc_challenge']*100:5.2f}%) | "
            f"Tok={res['avg_tokens']:7.1f} | W->R={fl['w2r_count']:3d} ({fl['w2r_rate']*100:4.1f}%) | "
            f"R->W={fl['r2w_count']:3d} ({fl['r2w_rate']*100:4.1f}%)"
        )

    # 2. Entropy-based early stopping baseline
    val_ent_scores = _entropy_scores(val_recs)
    test_ent_scores = _entropy_scores(test_recs)
    ent_val_cls = compute_step_classification_metrics(val_recs, val_ent_scores)
    ent_test_cls = compute_step_classification_metrics(test_recs, test_ent_scores)

    ent_val_curve = simulate_threshold_sweep(
        val_recs, val_ent_scores, setup_name="entropy", num_thresholds=num_thresholds
    )
    ent_test_curve = simulate_threshold_sweep(
        test_recs, test_ent_scores, setup_name="entropy", num_thresholds=num_thresholds
    )
    ent_pareto_auc = compute_pareto_auc(ent_test_curve, x_min, x_max)
    ent_op_em = select_best_operating_point(ent_val_curve, ent_test_curve, strategy="best_em")
    ent_op_eff = select_best_operating_point(ent_val_curve, ent_test_curve, strategy="best_efficiency")

    print(
        f"\n[Entropy Baseline] Val ROC-AUC={ent_val_cls['roc_auc']:.4f}, PR-AUC={ent_val_cls['pr_auc']:.4f} | "
        f"Test ROC-AUC={ent_test_cls['roc_auc']:.4f}, PR-AUC={ent_test_cls['pr_auc']:.4f} | "
        f"Pareto-AUC={ent_pareto_auc*100:.2f}%"
    )

    # 3. Train & evaluate MLP ablations: hidden_only, logprobs_only, combined (+ optional 3class)
    variants: list[tuple[str, str, str]] = [
        (mode, mode, "binary") for mode in FEATURE_MODES
    ]
    if args.include_3class:
        variants.append(("combined_3class", "combined", "3class"))

    mlp_results: dict[str, Any] = {}
    for variant_name, feature_mode, target_mode in variants:
        print(f"\nTraining MLP variant: {variant_name} (features={feature_mode}, target={target_mode})...")
        ckpt = train_stopping_mlp(
            train_recs,
            train_feats,
            val_recs,
            val_feats,
            feature_mode=feature_mode,
            hidden_rep=str(mlp_cfg.get("hidden_rep", "last_and_mean")),
            target_mode=target_mode,
            hidden_dims=list(mlp_cfg["hidden_dims"]),
            dropout=float(mlp_cfg["dropout"]),
            lr=float(mlp_cfg["lr"]),
            weight_decay=float(mlp_cfg["weight_decay"]),
            batch_size=int(mlp_cfg["batch_size"]),
            max_epochs=int(mlp_cfg["max_epochs"]),
            patience=int(mlp_cfg["patience"]),
            seed=int(cfg["seed"]),
            device=str(cfg["model"]["device"]),
        )
        ckpt_path = ckpt_dir / f"stopping_mlp_{variant_name}.pt"
        torch.save(ckpt, ckpt_path)

        val_scores = predict_continue_scores(ckpt, val_recs, val_feats, device="cpu")
        test_scores = predict_continue_scores(ckpt, test_recs, test_feats, device="cpu")

        val_cls = compute_step_classification_metrics(val_recs, val_scores)
        test_cls = compute_step_classification_metrics(test_recs, test_scores)

        val_curve = simulate_threshold_sweep(
            val_recs, val_scores, setup_name=f"mlp_{variant_name}", num_thresholds=num_thresholds
        )
        test_curve = simulate_threshold_sweep(
            test_recs, test_scores, setup_name=f"mlp_{variant_name}", num_thresholds=num_thresholds
        )
        pareto_auc = compute_pareto_auc(test_curve, x_min, x_max)
        op_em = select_best_operating_point(val_curve, test_curve, strategy="best_em")
        op_eff = select_best_operating_point(val_curve, test_curve, strategy="best_efficiency")

        print(
            f"  [{variant_name:15s}] Val ROC-AUC={val_cls['roc_auc']:.4f}, PR-AUC={val_cls['pr_auc']:.4f} | "
            f"Test ROC-AUC={test_cls['roc_auc']:.4f}, PR-AUC={test_cls['pr_auc']:.4f} | "
            f"Pareto-AUC={pareto_auc*100:.2f}% | "
            f"Best-EM Op: EM={op_em['test_metrics']['em_overall']*100:.2f}% @ {op_em['test_metrics']['avg_tokens']:.1f} tok"
        )

        mlp_results[variant_name] = {
            "feature_mode": feature_mode,
            "target_mode": target_mode,
            "checkpoint": str(ckpt_path),
            "in_dim": ckpt["in_dim"],
            "best_epoch": ckpt["best_epoch"],
            "temperature": ckpt["temperature"],
            "train_pos_rate": ckpt["train_pos_rate"],
            "val_pos_rate": ckpt["val_pos_rate"],
            "val_classification": val_cls,
            "test_classification": test_cls,
            "pareto_auc_overall": pareto_auc,
            "pareto_auc_gsm8k": compute_pareto_auc(
                test_curve,
                fixed_test[0]["avg_tokens"],
                fixed_test[-1]["avg_tokens"],
                metric_key="em_gsm8k",
            ),
            "pareto_auc_arc": compute_pareto_auc(
                test_curve,
                fixed_test[0]["avg_tokens"],
                fixed_test[-1]["avg_tokens"],
                metric_key="em_arc_challenge",
            ),
            "operating_point_best_em": op_em,
            "operating_point_best_efficiency": op_eff,
            "test_curve": test_curve,
        }

    # 4. Save comprehensive JSON & CSV tables
    step_transitions = compute_step_transition_matrix(test_recs)

    ablation_rows = [
        {
            "method": "Entropy Heuristic",
            "val_roc_auc": ent_val_cls["roc_auc"],
            "val_pr_auc": ent_val_cls["pr_auc"],
            "test_roc_auc": ent_test_cls["roc_auc"],
            "test_pr_auc": ent_test_cls["pr_auc"],
            "pareto_auc_em": ent_pareto_auc,
            "op_best_em": ent_op_em["test_metrics"]["em_overall"],
            "op_best_em_tokens": ent_op_em["test_metrics"]["avg_tokens"],
            "op_best_em_w2r": ent_op_em["test_metrics"]["flips"]["w2r_count"],
            "op_best_em_r2w": ent_op_em["test_metrics"]["flips"]["r2w_count"],
        }
    ]
    pretty_names = {
        "logprobs_only": "MLP (Log-Probs & Entropy)",
        "hidden_only": "MLP (Hidden States Only)",
        "combined": "MLP (Combined [Hidden; Scalars])",
        "combined_3class": "MLP (Combined, 3-Class)",
    }
    for vname, res in mlp_results.items():
        tm = res["operating_point_best_em"]["test_metrics"]
        ablation_rows.append(
            {
                "method": pretty_names.get(vname, vname),
                "val_roc_auc": res["val_classification"]["roc_auc"],
                "val_pr_auc": res["val_classification"]["pr_auc"],
                "test_roc_auc": res["test_classification"]["roc_auc"],
                "test_pr_auc": res["test_classification"]["pr_auc"],
                "pareto_auc_em": res["pareto_auc_overall"],
                "op_best_em": tm["em_overall"],
                "op_best_em_tokens": tm["avg_tokens"],
                "op_best_em_w2r": tm["flips"]["w2r_count"],
                "op_best_em_r2w": tm["flips"]["r2w_count"],
            }
        )

    ablation_csv = results_dir / "ablation_table.csv"
    with ablation_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(ablation_rows)

    summary_payload = {
        "config": cfg,
        "token_budget_range": {"min": x_min, "max": x_max},
        "fixed_baselines": fixed_test,
        "step_transitions_test": step_transitions,
        "entropy_baseline": {
            "val_classification": ent_val_cls,
            "test_classification": ent_test_cls,
            "pareto_auc_overall": ent_pareto_auc,
            "operating_point_best_em": ent_op_em,
            "operating_point_best_efficiency": ent_op_eff,
            "test_curve": ent_test_curve,
        },
        "mlp_variants": mlp_results,
        "ablation_table": ablation_rows,
    }

    eval_json = results_dir / "evaluation_results.json"
    with eval_json.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"\nSaved evaluation results to {eval_json} and {ablation_csv}.")


if __name__ == "__main__":
    main()
