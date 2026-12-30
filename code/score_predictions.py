#!/usr/bin/env python
"""Score a unified prediction CSV on the frozen v0.2 manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from evaluate import bootstrap_metrics, compute_metrics

PROJECT = Path(__file__).resolve().parent


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray | None = None) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "prevalence": float(y_true.mean()),
    }
    if score is not None and np.isfinite(score).all() and np.unique(score).size > 1:
        out["auroc"] = float(roc_auc_score(y_true, score))
        out["auprc"] = float(average_precision_score(y_true, score))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    return out


def bootstrap_binary(y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray | None, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals: dict[str, list[float]] = {}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        m = binary_metrics(y_true[i], y_pred[i], None if score is None else score[i])
        for k, v in m.items():
            if np.isfinite(v):
                vals.setdefault(k, []).append(float(v))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in vals.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--task", choices=["three_class", "screening"], required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()

    manifest = pd.read_csv(PROJECT / "outputs" / "manifest_v2.csv", dtype={"sample_id": str})
    p = pd.read_csv(args.predictions, dtype={"sample_id": str})
    p["sample_id"] = p.sample_id.str.zfill(5)
    if p.sample_id.duplicated().any():
        raise RuntimeError("duplicate sample_id in predictions")
    # Keep label_pred/y_pred (the model's prediction), but drop any true-label
    # columns from the prediction file and re-join them from the frozen manifest.
    p = p.drop(columns=[c for c in ["label_true", "y_true", "screening_label"] if c in p.columns], errors="ignore")
    if "task" in p.columns:
        if set(p.task.unique()) != {args.task}:
            raise RuntimeError(f"prediction task {p.task.unique()} != --task {args.task}")

    if args.task == "three_class":
        truth = manifest[["sample_id", "label_id", "label"]]
        d = p.merge(truth, on="sample_id", how="inner", validate="one_to_one").rename(columns={"label_id": "y_true", "label": "label_true"})
        # normalized prediction fields: label_pred can be from run_llm; y_pred may be -1 for parse error
        valid = d["label_pred"].isin(["negative", "neutral", "positive"]) if "label_pred" in d.columns else (d["y_pred"] >= 0)
        dd = d[valid].copy()
        if dd.empty:
            raise RuntimeError("no valid predictions")
        if "y_pred" not in dd.columns:
            dd["y_pred"] = dd["label_pred"].map({"negative": 0, "neutral": 1, "positive": 2})
        y_true = dd.y_true.astype(int).to_numpy()
        y_pred = dd.y_pred.astype(int).to_numpy()
        score_cols = ["score_negative", "score_neutral", "score_positive"]
        scores = dd[score_cols].to_numpy(dtype=float) if all(c in dd.columns for c in score_cols) else None
        m = compute_metrics(y_true, y_pred, scores)
        ci = bootstrap_metrics(y_true, y_pred, scores, n_boot=args.bootstrap, seed=20261224) if args.bootstrap else {}
        ci_keys = ["macro_f1", "balanced_accuracy", "recall_positive", "specificity_positive", "auroc_positive", "auprc_positive"]
    else:
        truth = manifest[["sample_id", "screening_label_id", "screening_label"]]
        d = p.merge(truth, on="sample_id", how="inner", validate="one_to_one").rename(columns={"screening_label_id": "y_true", "screening_label": "label_true"})
        valid = d["label_pred"].isin(["low_risk", "suspicious"]) if "label_pred" in d.columns else (d["y_pred"] >= 0)
        dd = d[valid].copy()
        if dd.empty:
            raise RuntimeError("no valid predictions")
        if "y_pred" not in dd.columns:
            dd["y_pred"] = dd["label_pred"].map({"low_risk": 0, "suspicious": 1})
        y_true = dd.y_true.astype(int).to_numpy()
        y_pred = dd.y_pred.astype(int).to_numpy()
        score = None
        if "score_suspicious" in dd.columns:
            score = dd["score_suspicious"].to_numpy(dtype=float)
        elif {"score_low_risk", "score_suspicious"} <= set(dd.columns):
            score = dd["score_suspicious"].to_numpy(dtype=float)
        m = binary_metrics(y_true, y_pred, score)
        ci = bootstrap_binary(y_true, y_pred, score, args.bootstrap, 20261224) if args.bootstrap else {}
        ci_keys = ["macro_f1", "balanced_accuracy", "sensitivity", "specificity", "auroc", "auprc"]

    valid_n = len(dd)
    total_n = len(p)
    row = {
        "task": args.task,
        "n_predictions": int(total_n),
        "n_scored": int(valid_n),
        "n_parse_error": int(total_n - valid_n),
        **{k: float(v) for k, v in m.items() if np.isscalar(v)},
    }
    for k in ci_keys:
        lo, hi = ci.get(k, (float("nan"), float("nan")))
        row[f"{k}_ci_low"], row[f"{k}_ci_high"] = lo, hi
    out = Path(args.output) if args.output else Path(args.predictions).with_suffix(".score.csv")
    pd.DataFrame([row]).to_csv(out, index=False, encoding="utf-8-sig")
    print(json.dumps(row, ensure_ascii=False, indent=2, default=str))
    print("wrote", out)


if __name__ == "__main__":
    main()
