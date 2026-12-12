#!/usr/bin/env python3
"""Generate publication-style figures from results/evaluation_results.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Pareto curves, flip rates, and ablation charts.")
    parser.add_argument(
        "--results-json",
        type=str,
        default="results/evaluation_results.json",
        help="Path to evaluation_results.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results",
        help="Output directory for PNG figures.",
    )
    return parser.parse_args()


def _set_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update(
        {
            "figure.dpi": 180,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
        }
    )


def plot_pareto_curve(data: dict[str, Any], out_dir: Path) -> None:
    """Figure 1: Accuracy-vs.-Token-Cost Pareto Curve (Overall + per-dataset panels)."""
    fixed = data["fixed_baselines"]
    ent_curve = data["entropy_baseline"]["test_curve"]
    mlp_comb_curve = data["mlp_variants"]["combined"]["test_curve"]
    mlp_hid_curve = data["mlp_variants"]["hidden_only"]["test_curve"]
    mlp_lp_curve = data["mlp_variants"]["logprobs_only"]["test_curve"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), sharey=False)
    panels = [
        ("Overall (500 Problems)", "em_overall", "avg_tokens"),
        ("GSM8K (250 Problems)", "em_gsm8k", "avg_tokens_gsm8k"),
        ("ARC-Challenge (250 Problems)", "em_arc_challenge", "avg_tokens_arc_challenge"),
    ]

    for ax, (title, y_key, x_key) in zip(axes, panels):
        # Continuous curves
        ax.plot(
            [p[x_key] for p in ent_curve],
            [p[y_key] * 100 for p in ent_curve],
            color="#d97706",
            linestyle="--",
            linewidth=2.2,
            label="Entropy Early Stopping",
            alpha=0.95,
        )
        ax.plot(
            [p[x_key] for p in mlp_lp_curve],
            [p[y_key] * 100 for p in mlp_lp_curve],
            color="#64748b",
            linestyle=":",
            linewidth=1.8,
            label="MLP (Log-Probs Only)",
            alpha=0.9,
        )
        ax.plot(
            [p[x_key] for p in mlp_hid_curve],
            [p[y_key] * 100 for p in mlp_hid_curve],
            color="#0ea5e9",
            linestyle="-.",
            linewidth=1.9,
            label="MLP (Hidden States Only)",
            alpha=0.9,
        )
        ax.plot(
            [p[x_key] for p in mlp_comb_curve],
            [p[y_key] * 100 for p in mlp_comb_curve],
            color="#059669",
            linestyle="-",
            linewidth=2.8,
            label="MLP (Combined) [Ours]",
            zorder=4,
        )

        # Fixed-step markers (T=1..4)
        fx = [f[x_key] for f in fixed]
        fy = [f[y_key] * 100 for f in fixed]
        ax.plot(fx, fy, color="#dc2626", linestyle="-", linewidth=1.2, alpha=0.45, zorder=2)
        for idx, f in enumerate(fixed):
            marker = "s" if idx == 0 else "D"
            color = "#1e293b" if idx == 0 else "#dc2626"
            lbl = "Single-Pass (T=1)" if idx == 0 else ("Fixed Refinement (T=2..4)" if idx == 1 else None)
            ax.scatter(
                f[x_key],
                f[y_key] * 100,
                s=75,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=0.8,
                zorder=5,
                label=lbl,
            )
            ax.annotate(
                f"T={idx+1}",
                (f[x_key], f[y_key] * 100),
                textcoords="offset points",
                xytext=(0, -14 if idx % 2 == 0 else 8),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color=color,
            )

        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xlabel("Avg. Total Tokens per Problem (Prompt + Completion)")
        ax.set_ylabel("Exact-Match Accuracy (%)")
        ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=3,
        fontsize=9.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_path = out_dir / "fig1_pareto_curve.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_flip_rates(data: dict[str, Any], out_dir: Path) -> None:
    """Figure 2: Side-by-side W->R (good flips) vs R->W (harmful flips) across setups."""
    fixed = data["fixed_baselines"]
    ent_op = data["entropy_baseline"]["operating_point_best_em"]["test_metrics"]
    mlp_op = data["mlp_variants"]["combined"]["operating_point_best_em"]["test_metrics"]

    entries = [
        ("Fixed T=2", fixed[1]),
        ("Fixed T=3", fixed[2]),
        ("Fixed T=4", fixed[3]),
        ("Entropy Stop\n(Val-Sel.)", ent_op),
        ("MLP Combined\n(Binary)", mlp_op),
    ]
    if "combined_3class" in data["mlp_variants"]:
        mlp_3c = data["mlp_variants"]["combined_3class"]["operating_point_best_em"]["test_metrics"]
        entries.append(("MLP Combined\n(3-Class)", mlp_3c))
    else:
        mlp_hid = data["mlp_variants"]["hidden_only"]["operating_point_best_em"]["test_metrics"]
        entries.append(("MLP Hidden\nOnly", mlp_hid))

    labels = [e[0] for e in entries]
    w2r_pct = [e[1]["flips"]["w2r_rate"] * 100 for e in entries]
    r2w_pct = [e[1]["flips"]["r2w_rate"] * 100 for e in entries]
    net_pct = [e[1]["flips"]["net_gain_rate"] * 100 for e in entries]

    x = np.arange(len(labels))
    width = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.0), gridspec_kw={"width_ratios": [1.4, 1.1]})

    bars1 = ax1.bar(x - width / 2, w2r_pct, width, label="W → R (Helpful Flips)", color="#10b981")
    bars2 = ax1.bar(x + width / 2, r2w_pct, width, label="R → W (Harmful Flips)", color="#ef4444")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax1.set_ylim(0, max(max(w2r_pct), max(r2w_pct)) * 1.18)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Percentage of Test Problems (%)")
    ax1.set_title("Answer Flip Rates from Initial Pass (y₀ → yₜ*)", fontweight="bold", pad=10)
    ax1.legend()
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    colors = ["#059669" if v >= 0 else "#dc2626" for v in net_pct]
    bars_net = ax2.bar(x, net_pct, width=0.52, color=colors)
    ax2.axhline(0.0, color="#334155", linewidth=1.0)
    y_min = min(net_pct) - 0.75
    y_max = max(net_pct) + 0.55
    ax2.set_ylim(y_min, y_max)
    for bar, e in zip(bars_net, entries):
        h = bar.get_height()
        tok = e[1]["avg_tokens"]
        offset = 5 if h >= 0 else -5
        ax2.annotate(
            f"{h:+.1f}%\n({tok:.0f}t)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8.2,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Net Accuracy Gain vs. T=1 (pp)")
    ax2.set_title("Net Flip Gain (W→R − R→W) & Avg. Tokens", fontweight="bold", pad=10)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path = out_dir / "fig2_flip_rates.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_ablation_comparison(data: dict[str, Any], out_dir: Path) -> None:
    """Figure 3: Feature Ablation Comparison (ROC-AUC, PR-AUC, and Pareto-AUC)."""
    rows = data["ablation_table"]
    methods = [r["method"] for r in rows]
    val_roc = [r["val_roc_auc"] for r in rows]
    test_roc = [r["test_roc_auc"] for r in rows]
    pareto_auc = [r["pareto_auc_em"] * 100 for r in rows]

    y = np.arange(len(methods))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))

    h = 0.34
    b1 = ax1.barh(y - h / 2, val_roc, h, label="Validation ROC-AUC", color="#94a3b8")
    b2 = ax1.barh(y + h / 2, test_roc, h, label="Test ROC-AUC", color="#2563eb")
    ax1.axvline(0.5, color="#dc2626", linestyle=":", linewidth=1.1, label="Random (0.50)")
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            ax1.annotate(
                f"{w:.3f}",
                xy=(w, bar.get_y() + bar.get_height() / 2),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
            )
    ax1.set_yticks(y)
    ax1.set_yticklabels(methods, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0.4, min(1.06, max(max(val_roc), max(test_roc)) + 0.12))
    ax1.set_xlabel("ROC-AUC (Predicting Whether Continuing Helps)")
    ax1.set_title("Step-Level Stopping Discrimination", fontweight="bold", pad=12)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        fontsize=8.5,
    )
    ax1.grid(True, axis="x", linestyle="--", alpha=0.35)

    bar_colors = ["#d97706", "#64748b", "#0ea5e9", "#059669", "#7c3aed"][: len(methods)]
    b3 = ax2.barh(y, pareto_auc, height=0.5, color=bar_colors)
    lo = min(pareto_auc) - 1.2
    hi = max(pareto_auc) + 1.2
    ax2.set_xlim(max(0, lo), min(100, hi))
    for bar in b3:
        w = bar.get_width()
        ax2.annotate(
            f"{w:.2f}%",
            xy=(w, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(methods))
    ax2.invert_yaxis()
    ax2.set_xlabel("Normalized Pareto-AUC (Avg. EM % Across Token Budget)")
    ax2.set_title("Cost-Accounted Pareto Efficiency", fontweight="bold", pad=12)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path = out_dir / "fig3_ablation_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    args = parse_args()
    with open(args.results_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _set_style()

    plot_pareto_curve(data, out_dir)
    plot_flip_rates(data, out_dir)
    plot_ablation_comparison(data, out_dir)


if __name__ == "__main__":
    main()
