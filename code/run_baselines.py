#!/usr/bin/env python
"""Run the fixed traditional baselines on the sequence-level benchmark."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from evaluate import CLASSES, LABELS, bootstrap_metrics, compute_metrics

PROJECT = Path(__file__).resolve().parent


@dataclass
class ModelResult:
    name: str
    y_pred: np.ndarray
    scores: np.ndarray | None


def main() -> None:
    cfg = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
    out = PROJECT / cfg["out_dir"]
    pred_dir = out / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(out / "manifest.csv", dtype={"sample_id": str, "subject_id": str})
    data = np.load(out / "features_102.npz", allow_pickle=True)
    X = data["X"]
    sample_id = data["sample_id"].astype(str)
    label_id = data["label_id"].astype(int)
    split = data["split"].astype(str)

    if not np.array_equal(manifest.sample_id.to_numpy(), sample_id):
        raise RuntimeError("manifest and feature sample order differ")
    if not np.array_equal(manifest.label_id.to_numpy(), label_id):
        raise RuntimeError("manifest and feature labels differ")
    if not np.array_equal(manifest.split.to_numpy(), split):
        raise RuntimeError("manifest and feature splits differ")
    if X.shape[1] != 102:
        raise RuntimeError(X.shape)

    train = split == "train"
    test = split == "test"
    X_train, y_train = X[train], label_id[train]
    X_test, y_test = X[test], label_id[test]
    test_ids = sample_id[test]
    print("train", X_train.shape, "test", X_test.shape)
    print("train labels", np.bincount(y_train, minlength=3).tolist())
    print("test labels", np.bincount(y_test, minlength=3).tolist())

    scaler = StandardScaler()
    logistic = Pipeline(
        [
            ("scale", scaler),
            ("model", LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced", random_state=20261224)),
        ]
    )
    svm = Pipeline(
        [
            ("scale", scaler),
            ("model", SVC(kernel="rbf", C=100, gamma=0.001, class_weight="balanced")),
        ]
    )

    results: list[ModelResult] = []
    # Majority is the training-set majority class (negative).
    majority = int(np.bincount(y_train, minlength=3).argmax())
    y_major = np.full(len(y_test), majority, dtype=int)
    scores_major = np.eye(3, dtype=float)[y_major]
    results.append(ModelResult("majority_negative", y_major, scores_major))

    # Clinically trivial screening baseline: refer every sequence.
    y_all_pos = np.full(len(y_test), 2, dtype=int)
    scores_all_pos = np.eye(3, dtype=float)[y_all_pos]
    results.append(ModelResult("always_positive", y_all_pos, scores_all_pos))

    print("fitting logistic ...", flush=True)
    logistic.fit(X_train, y_train)
    proba = logistic.predict_proba(X_test)
    results.append(ModelResult("logistic", logistic.predict(X_test).astype(int), proba))

    print("fitting RBF-SVM ...", flush=True)
    svm.fit(X_train, y_train)
    dec = svm.decision_function(X_test)
    results.append(ModelResult("rbf_svm", svm.predict(X_test).astype(int), dec))

    metric_rows: list[dict] = []
    summary_rows: list[dict] = []
    confusion: dict[str, list[list[int]]] = {}
    for r in results:
        pred = pd.DataFrame(
            {
                "sample_id": test_ids,
                "split": "test",
                "label_true": [LABELS[i] for i in y_test],
                "label_pred": [LABELS[i] for i in r.y_pred],
                "y_true": y_test,
                "y_pred": r.y_pred,
                "score_negative": r.scores[:, 0] if r.scores is not None else np.nan,
                "score_neutral": r.scores[:, 1] if r.scores is not None else np.nan,
                "score_positive": r.scores[:, 2] if r.scores is not None else np.nan,
            }
        )
        pred.to_csv(pred_dir / f"{r.name}.csv", index=False, encoding="utf-8-sig")

        m = compute_metrics(y_test, r.y_pred, r.scores)
        ci = bootstrap_metrics(y_test, r.y_pred, r.scores, n_boot=2000, seed=20261224)
        summary_rows.append({"model": r.name, "n_test": int(len(y_test)), **m})
        for k, v in m.items():
            metric_rows.append(
                {
                    "model": r.name,
                    "metric": k,
                    "value": v,
                    "ci_low": ci.get(k, (np.nan, np.nan))[0],
                    "ci_high": ci.get(k, (np.nan, np.nan))[1],
                }
            )
        confusion[r.name] = pd.crosstab(
            pd.Series(y_test, name="true"), pd.Series(r.y_pred, name="pred")
        ).reindex(index=CLASSES, columns=CLASSES, fill_value=0).astype(int).values.tolist()

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "baseline_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metric_rows).to_csv(out / "baseline_metrics_long.csv", index=False, encoding="utf-8-sig")
    (out / "confusion_matrices.json").write_text(json.dumps(confusion, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "run_metadata.json").write_text(
        json.dumps(
            {
                "python": "3.14",
                "sklearn": sklearn.__version__,
                "n_train": int(train.sum()),
                "n_test": int(test.sum()),
                "n_features": int(X.shape[1]),
                "class_order": {"0": "negative", "1": "neutral", "2": "positive"},
                "seed": 20261224,
                "n_boot": 2000,
                "split": "official Scoliosis1K sequence-level split",
                "subject_id_available": False,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    cols = [
        "model",
        "macro_f1",
        "balanced_accuracy",
        "recall_negative",
        "recall_neutral",
        "recall_positive",
        "specificity_positive",
        "auroc_positive",
        "auprc_positive",
    ]
    print("\n=== test baseline summary ===")
    print(summary[cols].round(4).to_string(index=False))
    print(f"\nWrote {out / 'baseline_summary.csv'}")


if __name__ == "__main__":
    main()
