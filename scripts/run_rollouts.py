#!/usr/bin/env python3
"""CLI entry point to run offline T-step rollouts and cache text + features to disk."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

# Allow running from repo root without installing package
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import load_splits
from src.rollout import (
    load_model_and_tokenizer,
    run_split_rollouts,
    verify_cache_integrity,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate and cache frozen-LLM refinement rollouts.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment.yaml",
        help="Path to experiment YAML config.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["mlp_train", "mlp_val", "test"],
        choices=["mlp_train", "mlp_val", "test"],
        help="Splits to generate.",
    )
    parser.add_argument(
        "--dry-run",
        type=int,
        default=0,
        help="If > 0, run only this many problems (balanced across GSM8K & ARC) into cache/dry_run_*.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Overwrite any existing cached rollouts instead of resuming.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override model.batch_size from config.",
    )
    parser.add_argument(
        "--refine-sample",
        action="store_true",
        help="Enable low-temperature sampling on refinement steps (t >= 1).",
    )
    parser.add_argument(
        "--refine-temp",
        type=float,
        default=None,
        help="Override refinement temperature.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.batch_size is not None:
        cfg["model"]["batch_size"] = args.batch_size
    if args.refine_sample:
        cfg["decoding"]["refinement"]["do_sample"] = True
    if args.refine_temp is not None:
        cfg["decoding"]["refinement"]["temperature"] = args.refine_temp

    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print("Loading datasets and creating leak-free splits...")
    splits = load_splits(
        test_per_dataset=int(cfg["datasets"]["test_per_dataset"]),
        train_val_per_dataset=int(cfg["datasets"]["train_val_per_dataset"]),
        val_fraction=float(cfg["datasets"]["val_fraction"]),
        seed=int(cfg["seed"]),
    )
    for k, v in splits.items():
        n_gsm = sum(1 for p in v if p.dataset == "gsm8k")
        n_arc = sum(1 for p in v if p.dataset == "arc_challenge")
        print(f"  {k}: {len(v)} problems (GSM8K={n_gsm}, ARC-Challenge={n_arc})")

    print(f"Loading model {cfg['model']['name']} ({cfg['model']['dtype']})...")
    model, tokenizer = load_model_and_tokenizer(
        model_name=cfg["model"]["name"],
        dtype_str=cfg["model"]["dtype"],
        device=cfg["model"]["device"],
    )

    if args.dry_run > 0:
        half = max(1, args.dry_run // 2)
        test_all = splits["test"]
        gsm_sub = [p for p in test_all if p.dataset == "gsm8k"][:half]
        arc_sub = [p for p in test_all if p.dataset == "arc_challenge"][: args.dry_run - len(gsm_sub)]
        dry_probs = gsm_sub + arc_sub
        rollout_path, features_path = run_split_rollouts(
            model=model,
            tokenizer=tokenizer,
            problems=dry_probs,
            split_name="dry_run",
            cfg=cfg,
            resume=not args.no_resume,
            save_every_batches=1,
        )
        summary = verify_cache_integrity(rollout_path, features_path)
        print("\n=== Dry Run Summary ===")
        print(json.dumps(summary, indent=2))
        return

    for split_name in args.splits:
        rollout_path, features_path = run_split_rollouts(
            model=model,
            tokenizer=tokenizer,
            problems=splits[split_name],
            split_name=split_name,
            cfg=cfg,
            resume=not args.no_resume,
        )
        summary = verify_cache_integrity(rollout_path, features_path)
        print(f"\n=== Cache Integrity Summary ({split_name}) ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
