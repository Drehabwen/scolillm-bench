"""Full-rate temporal baseline for ScoliLLM-Bench.

This is a secondary, exploratory analysis.  It reads the authorised Scoliosis1K
pose pickles plus the v11 manifest, uses the frozen 744/749 split, and writes
only aggregate results.  The pulse/signal definitions are image-plane proxies,
not calibrated joint angles or detected gait events.

Usage (authorised local data only):
  python analysis/full_rate_temporal.py \
    --pose-root /path/to/Scoliosis1K-pose-pkl \
    --manifest outputs/manifest_v2.csv \
    --out results
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend, periodogram
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 20261230
BOOT = 2000
PERM = 9999
LAGS = [1, 3, 5, 10, 15]


def load_poses(manifest_path: Path, pose_root: Path):
    frame = pd.read_csv(manifest_path, dtype={"sample_id": str})
    pose = np.empty((len(frame), 300, 17, 3), dtype=np.float32)
    for i, row in enumerate(frame.itertuples()):
        with open(pose_root / str(row.pose_relpath), "rb") as handle:
            pose[i] = pickle.load(handle)
    if not np.isfinite(pose).all():
        raise ValueError("Non-finite pose values")
    if pose.shape != (1493, 300, 17, 3):
        raise ValueError(f"Unexpected pose shape: {pose.shape}")
    if not set(frame["split"]) == {"train", "test"}:
        raise ValueError("Unexpected split labels")
    if np.bincount(frame.loc[frame.split.eq("train"), "label_id"]).tolist() != [596, 74, 74]:
        raise ValueError("Training split counts differ from v11")
    if np.bincount(frame.loc[frame.split.eq("test"), "label_id"]).tolist() != [204, 126, 419]:
        raise ValueError("Test split counts differ from v11")
    return frame, pose


def normalise(pose: np.ndarray):
    xy = pose[:, :, :, :2].copy()
    hip = xy[:, :, [11, 12]].mean(2)
    shoulder = xy[:, :, [5, 6]].mean(2)
    length = np.linalg.norm(shoulder - hip, axis=2)
    if (length < 0.001).mean() > 0.01:
        raise ValueError("More than 1% degenerate torso frames")
    xy = (xy - hip[:, :, None, :]) / np.maximum(0.001, length[:, :, None, None])
    full = np.concatenate([xy, pose[:, :, :, 2:]], axis=3)
    return xy, full


def signals_from_xy(xy: np.ndarray) -> np.ndarray:
    """Seven interpretable image-plane movement channels."""
    return np.stack(
        [
            xy[:, :, 5, 1] - xy[:, :, 6, 1],                 # shoulder tilt
            xy[:, :, 11, 1] - xy[:, :, 12, 1],                # pelvic tilt
            xy[:, :, [5, 6], 0].mean(2),                      # lateral trunk sway
            xy[:, :, 0, 0] - xy[:, :, [5, 6], 0].mean(2),     # head-shoulder offset
            xy[:, :, 13, 1] - xy[:, :, 14, 1],                # knee height difference
            xy[:, :, 15, 1] - xy[:, :, 16, 1],                # ankle height difference
            xy[:, :, 15, 0] - xy[:, :, 16, 0],                # ankle separation
        ],
        axis=2,
    ).astype(np.float32)


def lag_features(signals: np.ndarray) -> np.ndarray:
    """Mean absolute lag difference and autocorrelation for each signal and lag."""
    centred = signals - signals.mean(1, keepdims=True)
    out = []
    for lag in LAGS:
        left, right = centred[:, :-lag], centred[:, lag:]
        out.append(np.abs(left - right).mean(1))
        out.append(
            (left * right).sum(1)
            / np.sqrt((left * left).sum(1) * (right * right).sum(1) + 1e-12)
        )
    return np.hstack(out).astype(np.float32)


def cycle_frequency(signals: np.ndarray) -> np.ndarray:
    """Dominant 0.4-1.6 Hz frequency from a consensus of four periodic signals.

    This is a pose-derived cycle-frequency proxy, not an event-labelled cadence.
    """
    frequencies = np.empty(len(signals))
    for i in range(len(signals)):
        spectra = []
        for channel in [0, 1, 4, 5]:
            value = detrend(signals[i, :, channel], type="linear")
            freq, power = periodogram(value, fs=15, nfft=4096)
            band = (freq >= 0.4) & (freq <= 1.6)
            values = power[band].copy()
            values /= values.sum() + 1e-30
            spectra.append(values)
        spectrum = np.mean(spectra, axis=0)
        frequencies[i] = freq[band][np.argmax(spectrum)]
    return frequencies


def trunk_pelvis_features(signals: np.ndarray) -> np.ndarray:
    """Peak absolute shoulder-pelvic tilt cross-correlation and its absolute lag."""
    out = np.empty((len(signals), 2))
    for i in range(len(signals)):
        left = signals[i, :, 0] - signals[i, :, 0].mean()
        right = signals[i, :, 1] - signals[i, :, 1].mean()
        denominator = np.sqrt((left * left).sum() * (right * right).sum()) + 1e-12
        best = (0.0, 0)
        for lag in range(-15, 16):
            if lag > 0:
                coefficient = (left[:-lag] * right[lag:]).sum() / denominator
            elif lag < 0:
                coefficient = (left[-lag:] * right[: len(right) + lag]).sum() / denominator
            else:
                coefficient = (left * right).sum() / denominator
            if abs(coefficient) > abs(best[0]):
                best = (float(coefficient), lag)
        out[i] = [abs(best[0]), abs(best[1])]
    return out


def lr_fit_predict(features, labels, train, test):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=5000,
            C=1,
            class_weight="balanced",
            random_state=20261224,
        ),
    )
    model.fit(features[train], labels[train])
    return model.predict_proba(features[test])


def cv_macro_f1(features, labels, train) -> float:
    indices = np.where(train)[0]
    values = []
    for train_idx, valid_idx in StratifiedKFold(
        5, shuffle=True, random_state=SEED
    ).split(features[train], labels[train]):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=5000, C=1, class_weight="balanced", random_state=20261224
            ),
        )
        model.fit(features[indices[train_idx]], labels[indices[train_idx]])
        prediction = model.predict(features[indices[valid_idx]])
        values.append(
            f1_score(
                labels[indices[valid_idx]],
                prediction,
                average="macro",
                labels=[0, 1, 2],
            )
        )
    return float(np.mean(values))


def make_cnn(channels: int):
    import torch.nn as nn

    return nn.Sequential(
            nn.Conv1d(channels, 64, 7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(128, 3),
        )


def train_cnn(sequences, labels, train, test, seed: int, epochs: int = 30):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    indices = np.where(train)[0]
    folds = list(
        StratifiedKFold(5, shuffle=True, random_state=SEED).split(
            sequences[train], labels[train]
        )
    )
    test_probability = np.zeros((int(test.sum()), 3))
    fold_values = []
    for fold, (train_idx, valid_idx) in enumerate(folds):
        torch.manual_seed(seed + fold)
        np.random.seed(seed + fold)
        train_rows = indices[train_idx]
        valid_rows = indices[valid_idx]
        train_x, valid_x, test_x = (
            sequences[train_rows],
            sequences[valid_rows],
            sequences[test],
        )
        mean = train_x.mean(axis=(0, 1), keepdims=True)
        std = train_x.std(axis=(0, 1), keepdims=True) + 1e-6
        train_x = (train_x - mean) / std
        valid_x = (valid_x - mean) / std
        test_x = (test_x - mean) / std

        loader = DataLoader(
            TensorDataset(
                torch.tensor(train_x.transpose(0, 2, 1)),
                torch.tensor(labels[train_rows], dtype=torch.long),
            ),
            batch_size=32,
            shuffle=True,
        )
        model = make_cnn(train_x.shape[2])
        optimiser = torch.optim.AdamW(
            model.parameters(), lr=1e-3, weight_decay=1e-4
        )
        class_weight = torch.tensor(
            len(train_rows) / (3 * np.bincount(labels[train_rows], minlength=3)),
            dtype=torch.float32,
        )
        loss_function = nn.CrossEntropyLoss(weight=class_weight)
        best_value, best_state, bad = -1.0, None, 0
        for _ in range(epochs):
            model.train()
            for batch_x, batch_y in loader:
                optimiser.zero_grad()
                loss = loss_function(model(batch_x), batch_y)
                loss.backward()
                optimiser.step()
            model.eval()
            with torch.no_grad():
                valid_prediction = (
                    model(torch.tensor(valid_x.transpose(0, 2, 1)))
                    .argmax(1)
                    .numpy()
                )
            value = f1_score(
                labels[valid_rows],
                valid_prediction,
                average="macro",
                labels=[0, 1, 2],
            )
            if value > best_value + 1e-4:
                best_value = value
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
                bad = 0
            else:
                bad += 1
            if bad >= 8:
                break
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            probability = torch.softmax(
                model(torch.tensor(test_x.transpose(0, 2, 1))), 1
            ).numpy()
        test_probability += probability / len(folds)
        fold_values.append(float(best_value))
    return test_probability, fold_values


def cadence_segments(sequences, frequencies, cycles=8, length=128):
    out = np.empty((len(sequences), length, sequences.shape[2]), dtype=np.float32)
    for i, sequence in enumerate(sequences):
        segment_length = int(round(cycles / frequencies[i] * 15))
        segment_length = max(2, min(len(sequence), segment_length))
        start = max(0, (len(sequence) - segment_length) // 2)
        segment = sequence[start : start + segment_length]
        source = np.linspace(0, 1, len(segment))
        target = np.linspace(0, 1, length)
        for channel in range(segment.shape[1]):
            out[i, :, channel] = np.interp(target, source, segment[:, channel])
    return out


def summarise(y, probability):
    prediction = probability.argmax(1)
    score = probability[:, 1] + probability[:, 2]
    return {
        "macro_f1": float(
            f1_score(y, prediction, average="macro", labels=[0, 1, 2])
        ),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "roc_auc_bplus": float(roc_auc_score((y > 0).astype(int), score)),
        "average_precision_bplus": float(
            average_precision_score((y > 0).astype(int), score)
        ),
    }


def macro_f1(y, prediction):
    confusion = np.bincount(3 * y + prediction, minlength=9).reshape(3, 3)
    true_positive = np.diag(confusion).astype(float)
    false_positive = confusion.sum(0) - true_positive
    false_negative = confusion.sum(1) - true_positive
    return float(
        np.mean(2 * true_positive / (2 * true_positive + false_positive + false_negative))
    )


def bootstrap_ci(y, prediction, reps=BOOT, seed=20261231):
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(reps):
        index = rng.integers(0, len(y), len(y))
        values.append(macro_f1(y[index], prediction[index]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def paired_difference(y, first, second, reps=BOOT, permutations=PERM):
    rng = np.random.default_rng(20261231)
    first_prediction, second_prediction = first.argmax(1), second.argmax(1)
    observed = macro_f1(y, second_prediction) - macro_f1(y, first_prediction)
    boot = []
    for _ in range(reps):
        index = rng.integers(0, len(y), len(y))
        boot.append(
            macro_f1(y[index], second_prediction[index])
            - macro_f1(y[index], first_prediction[index])
        )
    extreme = 0
    for _ in range(permutations):
        mask = rng.random(len(y)) < 0.5
        swapped_first = np.where(mask, first_prediction, second_prediction)
        swapped_second = np.where(mask, second_prediction, first_prediction)
        difference = macro_f1(y, swapped_first) - macro_f1(y, swapped_second)
        if abs(difference) >= abs(observed) - 1e-12:
            extreme += 1
    return {
        "delta_macro_f1": float(observed),
        "ci_lo": float(np.percentile(boot, 2.5)),
        "ci_hi": float(np.percentile(boot, 97.5)),
        "perm_p": float((extreme + 1) / (permutations + 1)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pose-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--no-cnn", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    threadpool_limits(1)

    frame, pose = load_poses(args.manifest, args.pose_root)
    labels = frame["label_id"].to_numpy()
    train = frame["split"].ne("test").to_numpy()
    test = ~train
    xy, full = normalise(pose)
    base102 = np.c_[
        full.mean(1).reshape(len(full), 51),
        full.std(1).reshape(len(full), 51),
    ].astype(np.float32)
    sequences34 = xy.reshape(len(xy), 300, 34)
    pose68 = np.c_[sequences34.mean(1), sequences34.std(1)].astype(np.float32)
    signals = signals_from_xy(xy)
    lag = lag_features(signals)
    frequency = cycle_frequency(signals)
    crossing = trunk_pelvis_features(signals)
    rng = np.random.default_rng(SEED)
    shuffled_signals = signals[
        np.arange(len(signals))[:, None], rng.random(signals.shape[:2]).argsort(1)
    ]

    feature_sets = {
        "pooled102": base102,
        "pose68": pose68,
        "lag70": lag,
        "pooled102_lag70": np.c_[base102, lag],
        "pooled102_lag_cross": np.c_[base102, lag, crossing],
        "pooled102_lag_cross_cad": np.c_[base102, lag, crossing, frequency],
        "pooled102_shuffled_temporal": np.c_[
            base102, lag_features(shuffled_signals), trunk_pelvis_features(shuffled_signals), frequency
        ],
    }
    rows, probabilities = [], {}
    test_labels = labels[test]
    for name, features in feature_sets.items():
        probability = lr_fit_predict(features, labels, train, test)
        probabilities[name] = probability
        result = summarise(test_labels, probability)
        low, high = bootstrap_ci(test_labels, probability.argmax(1))
        result.update(
            name=name,
            features=int(features.shape[1]),
            macro_f1_ci_lo=low,
            macro_f1_ci_hi=high,
            cv_macro_f1_mean=cv_macro_f1(features, labels, train),
        )
        rows.append(result)

    if not args.no_cnn:
        import torch

        torch.set_num_threads(4)
        cnn_probability, cnn_folds = train_cnn(
            sequences34, labels, train, test, seed=100
        )
        cadence_sequences = cadence_segments(sequences34, frequency)
        cadence_probability, cadence_folds = train_cnn(
            cadence_sequences, labels, train, test, seed=100
        )
        probabilities["cnn34_full300"] = cnn_probability
        probabilities["cnn34_cadence8cycles"] = cadence_probability
        for name, probability, folds in [
            ("cnn34_full300", cnn_probability, cnn_folds),
            ("cnn34_cadence8cycles", cadence_probability, cadence_folds),
        ]:
            result = summarise(test_labels, probability)
            low, high = bootstrap_ci(test_labels, probability.argmax(1))
            result.update(
                name=name,
                features=int(sequences34.shape[2]),
                macro_f1_ci_lo=low,
                macro_f1_ci_hi=high,
                fold_val_macro_f1=folds,
                fold_val_mean=float(np.mean(folds)),
            )
            rows.append(result)
        metrics = pd.DataFrame(rows)
        metrics.to_csv(args.out / "full_rate_temporal_metrics.csv", index=False)

        pairs = [
            ("pooled102", "pooled102_lag70"),
            ("pooled102", "pooled102_lag_cross_cad"),
            ("pose68", "cnn34_full300"),
            ("pooled102", "cnn34_full300"),
            ("cnn34_full300", "cnn34_cadence8cycles"),
            ("pooled102_lag70", "pooled102_lag_cross_cad"),
        ]
        comparisons = []
        for first, second in pairs:
            if first not in probabilities or second not in probabilities:
                continue
            result = paired_difference(
                test_labels, probabilities[first], probabilities[second]
            )
            result["comparison"] = f"{second} - {first}"
            comparisons.append(result)
        pd.DataFrame(comparisons).to_csv(
            args.out / "full_rate_temporal_pairwise.csv", index=False
        )

    asymmetry_rows = []
    for class_id, class_name in [(0, "Negative"), (1, "Borderline"), (2, "Positive")]:
        mask = test & (labels == class_id)
        row = {"class": class_name, "n": int(mask.sum())}
        descriptors = {
            "shoulder_tilt_abs_mean": np.abs(signals[:, :, 0]).mean(1),
            "hip_tilt_abs_mean": np.abs(signals[:, :, 1]).mean(1),
            "knee_height_asym_abs_mean": np.abs(signals[:, :, 4]).mean(1),
            "ankle_height_asym_abs_mean": np.abs(signals[:, :, 5]).mean(1),
            "ankle_separation_abs_mean": np.abs(signals[:, :, 6]).mean(1),
            "dominant_cycle_frequency_Hz": frequency,
            "trunk_pelvis_peak_abs_corr": crossing[:, 0],
            "trunk_pelvis_peak_abs_lag_frames": crossing[:, 1],
        }
        for name, values in descriptors.items():
            selected = values[mask]
            row[f"{name}_median"] = float(np.median(selected))
            row[f"{name}_q1"] = float(np.percentile(selected, 25))
            row[f"{name}_q3"] = float(np.percentile(selected, 75))
        asymmetry_rows.append(row)
    pd.DataFrame(asymmetry_rows).to_csv(
        args.out / "temporal_asymmetry_test.csv", index=False
    )
    pd.DataFrame(rows).to_csv(args.out / "full_rate_temporal_metrics.csv", index=False)
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
