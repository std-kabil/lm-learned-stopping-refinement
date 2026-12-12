"""MLP stopping head architecture, dataset construction, training, calibration, and ablations."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.features import SCALAR_FEATURE_NAMES

FEATURE_MODES = ("hidden_only", "logprobs_only", "combined")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class StoppingMLP(nn.Module):
    """Lightweight MLP head predicting whether another refinement pass will help."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int] | tuple[int, ...] = (256, 64),
        dropout: float = 0.2,
        out_dim: int = 1,
        scalar_dim: int = 0,
    ) -> None:
        super().__init__()
        h1, h2 = int(hidden_dims[0]), int(hidden_dims[1])
        self.scalar_dim = int(scalar_dim)
        self.dual_branch = self.scalar_dim > 0 and in_dim > self.scalar_dim

        if self.dual_branch:
            # Project high-dim hidden states and compact uncertainty scalars in balanced streams
            # so 2048+ hidden dimensions do not drown out the ~19 scalar features.
            hidden_in = in_dim - self.scalar_dim
            s_branch = min(64, max(8, h1 // 4))
            h_branch = max(8, h1 - s_branch)
            fused_dim = h_branch + s_branch
            self.h_proj = nn.Sequential(
                nn.Linear(hidden_in, h_branch),
                nn.LayerNorm(h_branch),
                nn.GELU(),
                nn.Dropout(min(0.5, dropout + 0.1)),
            )
            self.s_proj = nn.Sequential(
                nn.Linear(self.scalar_dim, s_branch),
                nn.LayerNorm(s_branch),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
            )
            self.head = nn.Sequential(
                nn.Linear(fused_dim, h2),
                nn.LayerNorm(h2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(h2, out_dim),
            )
            self.net = None
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, h1),
                nn.LayerNorm(h1),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(h1, h2),
                nn.GELU(),
                nn.Linear(h2, out_dim),
            )
            self.h_proj = None
            self.s_proj = None
            self.head = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dual_branch:
            h_part = x[:, : -self.scalar_dim]
            s_part = x[:, -self.scalar_dim :]
            fused = torch.cat([self.h_proj(h_part), self.s_proj(s_part)], dim=-1)
            out = self.head(fused)
        else:
            out = self.net(x)
        return out.squeeze(-1) if out.shape[-1] == 1 else out


@dataclass
class Standardizer:
    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def fit(cls, x: torch.Tensor, eps: float = 1e-6) -> "Standardizer":
        mean = x.mean(dim=0)
        std = x.std(dim=0, unbiased=False).clamp(min=eps)
        return cls(mean=mean, std=std)

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_state_dict(cls, d: dict[str, torch.Tensor]) -> "Standardizer":
        return cls(mean=d["mean"].float(), std=d["std"].float())


def load_rollout_and_features(
    cache_dir: str | Path, split_name: str
) -> tuple[list[dict[str, Any]], dict[tuple[str, int], dict[str, torch.Tensor]], list[str]]:
    cache_path = Path(cache_dir)
    rollout_path = cache_path / f"{split_name}_rollouts.jsonl"
    features_path = cache_path / f"{split_name}_features.pt"

    records: list[dict[str, Any]] = []
    with rollout_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    payload = torch.load(features_path, map_location="cpu", weights_only=True)
    features = payload["features"]
    scalar_names = payload.get("scalar_feature_names", SCALAR_FEATURE_NAMES)
    return records, features, scalar_names


def _extract_feature_vector(
    feat_entry: dict[str, torch.Tensor],
    feature_mode: str,
    hidden_rep: str = "last_and_mean",
) -> torch.Tensor:
    if hidden_rep == "last":
        h = feat_entry["h_last"].float()
    elif hidden_rep == "mean":
        h = feat_entry["h_mean"].float()
    elif hidden_rep == "last_and_mean":
        h = torch.cat([feat_entry["h_last"].float(), feat_entry["h_mean"].float()], dim=-1)
    elif hidden_rep == "all":
        h = torch.cat(
            [
                feat_entry["h_last"].float(),
                feat_entry["h_mean"].float(),
                feat_entry["h_ans"].float(),
            ],
            dim=-1,
        )
    else:
        raise ValueError(f"Unknown hidden_rep: {hidden_rep}")

    s = feat_entry["s_t"].float()

    if feature_mode == "hidden_only":
        return h
    if feature_mode == "logprobs_only":
        return s
    if feature_mode == "combined":
        return torch.cat([h, s], dim=-1)
    raise ValueError(f"Unknown feature_mode: {feature_mode}")


def build_step_dataset(
    records: list[dict[str, Any]],
    features: dict[tuple[str, int], dict[str, torch.Tensor]],
    feature_mode: str,
    hidden_rep: str = "last_and_mean",
    target_mode: str = "binary",
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[str, int]]]:
    """Construct (X, y, keys) for decision steps t in {0, 1, ..., T_max - 2}."""
    xs: list[torch.Tensor] = []
    ys: list[int] = []
    keys: list[tuple[str, int]] = []

    for rec in records:
        pid = rec["problem_id"]
        steps = rec["steps"]
        t_max = len(steps)
        cs = [int(s["correct"]) for s in steps]

        for t in range(t_max - 1):
            x_vec = _extract_feature_vector(
                features[(pid, t)],
                feature_mode=feature_mode,
                hidden_rep=hidden_rep,
            )
            if target_mode == "binary":
                # 1 = continue (wrong now, fixed by some future step)
                # 0 = stop (already right, or never fixed in remaining steps)
                label = 1 if (cs[t] == 0 and max(cs[t + 1 :]) == 1) else 0
            elif target_mode == "3class":
                # 0 = Hurt (R->W next), 1 = Neutral (same), 2 = Help (W->R next)
                if cs[t] == 1 and cs[t + 1] == 0:
                    label = 0
                elif cs[t] == 0 and cs[t + 1] == 1:
                    label = 2
                else:
                    label = 1
            else:
                raise ValueError(f"Unknown target_mode: {target_mode}")

            xs.append(x_vec)
            ys.append(label)
            keys.append((pid, t))

    x_tensor = torch.stack(xs, dim=0)
    y_dtype = torch.float32 if target_mode == "binary" else torch.long
    y_tensor = torch.tensor(ys, dtype=y_dtype)
    return x_tensor, y_tensor, keys


def fit_temperature_scaling(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Fit post-hoc temperature scalar on validation logits for calibrated probabilities."""
    log_temp = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)
    criterion = nn.BCEWithLogitsLoss()

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        loss = criterion(logits / temp, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    temp_val = float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())
    return temp_val


def compute_binary_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Compute ROC-AUC and PR-AUC safely even if a single class occurs."""
    if len(np.unique(y_true)) < 2:
        return {"roc_auc": 0.5, "pr_auc": float(np.mean(y_true))}
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
    }


def train_stopping_mlp(
    train_records: list[dict[str, Any]],
    train_features: dict[tuple[str, int], dict[str, torch.Tensor]],
    val_records: list[dict[str, Any]],
    val_features: dict[tuple[str, int], dict[str, torch.Tensor]],
    *,
    feature_mode: str = "combined",
    hidden_rep: str = "last_and_mean",
    target_mode: str = "binary",
    hidden_dims: list[int] = [256, 64],
    dropout: float = 0.2,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 128,
    max_epochs: int = 100,
    patience: int = 15,
    seed: int = 42,
    device: str = "cuda",
) -> dict[str, Any]:
    """Train and calibrate a stopping MLP and return checkpoint dictionary."""
    set_seed(seed)
    run_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    x_train_raw, y_train, _ = build_step_dataset(
        train_records, train_features, feature_mode, hidden_rep, target_mode
    )
    x_val_raw, y_val, _ = build_step_dataset(
        val_records, val_features, feature_mode, hidden_rep, target_mode
    )

    scaler = Standardizer.fit(x_train_raw)
    x_train = scaler.transform(x_train_raw)
    x_val = scaler.transform(x_val_raw)

    in_dim = x_train.shape[1]
    out_dim = 1 if target_mode == "binary" else 3
    scalar_dim = (
        int(next(iter(train_features.values()))["s_t"].numel())
        if feature_mode == "combined"
        else 0
    )
    model = StoppingMLP(
        in_dim=in_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
        out_dim=out_dim,
        scalar_dim=scalar_dim,
    ).to(run_device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if target_mode == "binary":
        num_pos = float((y_train == 1).sum().item())
        num_neg = float((y_train == 0).sum().item())
        pos_weight_val = num_neg / max(1.0, num_pos)
        pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=run_device)
        criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        counts = torch.bincount(y_train, minlength=3).float().clamp(min=1.0)
        weights = (counts.sum() / (3.0 * counts)).to(run_device)
        criterion = nn.CrossEntropyLoss(weight=weights)

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )

    best_score = -math.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, float] = {}
    best_epoch = 0
    epochs_no_improve = 0

    x_val_dev = x_val.to(run_device)
    y_val_np = y_val.numpy()

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx = bx.to(run_device)
            by = by.to(run_device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * bx.size(0)

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val_dev).detach().cpu()

        if target_mode == "binary":
            val_probs = torch.sigmoid(val_logits).numpy()
            metrics = compute_binary_metrics(y_val_np, val_probs)
            selection_metric = metrics["roc_auc"] + 0.25 * metrics["pr_auc"]
        else:
            probs3 = torch.softmax(val_logits, dim=-1).numpy()
            # Evaluate Help vs Rest ROC-AUC as selection metric
            help_true = (y_val_np == 2).astype(np.int32)
            help_score = probs3[:, 2] - probs3[:, 0]
            metrics = compute_binary_metrics(help_true, help_score)
            selection_metric = metrics["roc_auc"] + 0.25 * metrics["pr_auc"]

        if selection_metric > best_score + 1e-5:
            best_score = selection_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = {
                **metrics,
                "train_loss": total_loss / len(x_train),
                "epoch": epoch,
            }
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    temperature = 1.0
    if target_mode == "binary":
        with torch.no_grad():
            val_logits = model(x_val_dev).detach().cpu()
        temperature = fit_temperature_scaling(val_logits, y_val)

    return {
        "feature_mode": feature_mode,
        "hidden_rep": hidden_rep,
        "target_mode": target_mode,
        "in_dim": in_dim,
        "out_dim": out_dim,
        "scalar_dim": scalar_dim,
        "hidden_dims": list(hidden_dims),
        "dropout": dropout,
        "model_state_dict": best_state,
        "scaler": scaler.state_dict(),
        "temperature": temperature,
        "best_epoch": best_epoch,
        "val_metrics": best_val_metrics,
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "train_pos_rate": float((y_train == (1 if target_mode == "binary" else 2)).float().mean().item()),
        "val_pos_rate": float((y_val == (1 if target_mode == "binary" else 2)).float().mean().item()),
    }


@torch.no_grad()
def predict_continue_scores(
    checkpoint: dict[str, Any],
    records: list[dict[str, Any]],
    features: dict[tuple[str, int], dict[str, torch.Tensor]],
    device: str = "cpu",
) -> dict[tuple[str, int], float]:
    """Score every decision step (problem_id, t) with P_MLP(continue)."""
    x_raw, _, keys = build_step_dataset(
        records,
        features,
        feature_mode=checkpoint["feature_mode"],
        hidden_rep=checkpoint["hidden_rep"],
        target_mode=checkpoint["target_mode"],
    )
    scaler = Standardizer.from_state_dict(checkpoint["scaler"])
    x_norm = scaler.transform(x_raw).to(device)

    model = StoppingMLP(
        in_dim=checkpoint["in_dim"],
        hidden_dims=checkpoint["hidden_dims"],
        dropout=checkpoint["dropout"],
        out_dim=checkpoint["out_dim"],
        scalar_dim=int(checkpoint.get("scalar_dim", 0)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    logits = model(x_norm).detach().cpu()
    if checkpoint["target_mode"] == "binary":
        temp = float(checkpoint.get("temperature", 1.0))
        probs = torch.sigmoid(logits / temp).numpy()
    else:
        probs3 = torch.softmax(logits, dim=-1).numpy()
        # Map net benefit P(Help) - P(Hurt) into [0, 1]
        probs = 0.5 * (probs3[:, 2] - probs3[:, 0] + 1.0)

    return {key: float(p) for key, p in zip(keys, probs)}
