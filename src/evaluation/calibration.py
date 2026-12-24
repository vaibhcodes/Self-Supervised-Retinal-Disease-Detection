"""Calibration metrics (ECE, Brier score), validation-only temperature scaling, and reliability diagrams."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.utils.metrics import compute_ece


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int = 4) -> float:
    """Compute multi-class Brier score: mean squared error between probs and one-hot labels."""
    y_true_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true_arr]
    return float(np.mean(np.sum((y_prob_arr - one_hot) ** 2, axis=1)))


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 strictly on validation logits by minimizing NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        loss = criterion(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply fitted temperature T to logits and return calibrated probabilities."""
    scaled = logits.astype(np.float64) / max(1e-6, float(temperature))
    scaled -= np.max(scaled, axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / np.sum(exp_s, axis=1, keepdims=True)


def evaluate_calibration(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float | None = None,
    num_classes: int = 4,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute ECE and Brier score before and (optionally) after temperature scaling."""
    probs_raw = apply_temperature_scaling(logits, 1.0)
    out: dict[str, Any] = {
        "uncalibrated_ece": compute_ece(labels, probs_raw, n_bins=n_bins),
        "uncalibrated_brier": compute_brier_score(labels, probs_raw, num_classes=num_classes),
    }
    if temperature is not None:
        probs_cal = apply_temperature_scaling(logits, temperature)
        out["temperature"] = float(temperature)
        out["calibrated_ece"] = compute_ece(labels, probs_cal, n_bins=n_bins)
        out["calibrated_brier"] = compute_brier_score(labels, probs_cal, num_classes=num_classes)
    return out


def plot_reliability_diagram(
    model_probs: dict[str, np.ndarray],
    labels: np.ndarray,
    out_path: Path,
    n_bins: int = 10,
    title: str = "Reliability Diagram",
    dpi: int = 300,
) -> Path:
    """Plot reliability diagram comparing predicted confidence vs empirical accuracy."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", lw=1.5)

    palette = {"scratch": "#64748B", "imagenet": "#B8860B", "simclr": "#1B365D"}
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    for name, probs in model_probs.items():
        confs = np.max(probs, axis=1)
        preds = np.argmax(probs, axis=1)
        accs = (preds == labels).astype(np.float64)
        bin_x, bin_y = [], []
        for i in range(n_bins):
            mask = (confs >= bins[i]) & (confs <= bins[i + 1]) if i == 0 else (confs > bins[i]) & (confs <= bins[i + 1])
            if np.any(mask):
                bin_x.append(float(np.mean(confs[mask])))
                bin_y.append(float(np.mean(accs[mask])))
        c = palette.get(name.split("_")[0].lower(), "#1B365D")
        ece = compute_ece(labels, probs, n_bins=15)
        ax.plot(bin_x, bin_y, marker="o", lw=2, color=c, label=f"{name} (ECE={ece:.3f})")

    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path
