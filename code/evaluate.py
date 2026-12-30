#!/usr/bin/env python
"""Metric and bootstrap utilities shared by all baseline and LLM predictions."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

CLASSES = [0, 1, 2]
LABELS = ["negative", "neutral", "positive"]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray | None = None) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    out: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0)),
        "recall_negative": float(recall_score(y_true, y_pred, labels=[0], average="macro", zero_division=0)),
        "recall_neutral": float(recall_score(y_true, y_pred, labels=[1], average="macro", zero_division=0)),
        "recall_positive": float(recall_score(y_true, y_pred, labels=[2], average="macro", zero_division=0)),
        "precision_positive": float(precision_score(y_true, y_pred, labels=[2], average="macro", zero_division=0)),
    }
    y_pos = y_true == 2
    p_pos = y_pred == 2
    tn = int(((~y_pos) & (~p_pos)).sum())
    fp = int(((~y_pos) & p_pos).sum())
    out["sensitivity_positive"] = float(out["recall_positive"])
    out["specificity_positive"] = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    out["n_positive_true"] = int(y_pos.sum())
    out["n_positive_pred"] = int(p_pos.sum())
    if scores is not None and np.all(np.isfinite(scores)):
        score_pos = np.asarray(scores, dtype=float)[:, 2]
        if np.unique(score_pos).size > 1:
            out["auroc_positive"] = float(roc_auc_score(y_pos, score_pos))
            out["auprc_positive"] = float(average_precision_score(y_pos, score_pos))
        else:
            out["auroc_positive"] = float("nan")
            out["auprc_positive"] = float("nan")
    return out


def bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None = None,
    *,
    n_boot: int = 2000,
    seed: int = 20261224,
) -> dict[str, tuple[float, float]]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    scores = None if scores is None else np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values: dict[str, list[float]] = {}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        m = compute_metrics(y_true[idx], y_pred[idx], None if scores is None else scores[idx])
        for k, v in m.items():
            if k.startswith("n_"):
                continue
            if np.isfinite(v):
                values.setdefault(k, []).append(float(v))
    return {
        k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
        for k, v in values.items()
    }
