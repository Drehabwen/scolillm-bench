#!/usr/bin/env python
"""Build the fixed 102-dimensional feature table for the benchmark.

Feature definition (same as the parent paper):
  17 COCO joints x (x, y, confidence) = 51 coordinates.
  For each coordinate: temporal mean over 300 frames, then temporal SD.
  Input x/y are centred at the hip midpoint and divided by per-frame torso length.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent
SHOULDERS = [5, 6]
HIPS = [11, 12]
COORDS = ("x", "y", "conf")


def load_pose(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        a = np.asarray(pickle.load(f), dtype=np.float32)
    # The parent pipeline accepts files stored as (17, 300, 3) or (300, 17, 3).
    if a.shape[0] == 300:
        a = np.transpose(a, (1, 0, 2))
    if a.shape != (17, 300, 3):
        raise ValueError(f"unexpected pose shape {a.shape} for {path}")
    return a


def torso_length(p: np.ndarray) -> np.ndarray:
    sh = p[SHOULDERS][:, :, :2].mean(axis=0)
    hp = p[HIPS][:, :, :2].mean(axis=0)
    return np.linalg.norm(sh - hp, axis=1)


def normalise(p: np.ndarray) -> np.ndarray:
    q = p.copy()
    q[:, :, :2] -= q[HIPS][:, :, :2].mean(axis=0)[None]
    q[:, :, :2] /= np.maximum(torso_length(q)[None, :, None], 1e-3)
    return q


def features_from_pose(p: np.ndarray) -> np.ndarray:
    q = normalise(p)
    mean = q.mean(axis=1).reshape(-1)
    sd = q.std(axis=1).reshape(-1)
    return np.concatenate([mean, sd]).astype(np.float32)


def feature_names() -> list[str]:
    names: list[str] = []
    for stat in ("mean", "sd"):
        for joint in range(17):
            for coord in COORDS:
                names.append(f"{stat}_j{joint:02d}_{coord}")
    return names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="recompute even if the cache exists")
    args = ap.parse_args()

    cfg = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
    out = PROJECT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    feature_path = out / "features_102.npz"
    if feature_path.exists() and not args.force:
        print(f"exists: {feature_path} (use --force to rebuild)")
        return

    manifest = pd.read_csv(out / "manifest.csv", dtype={"sample_id": str, "subject_id": str})
    pose_root = Path(cfg["pose_root"])
    X = []
    for i, row in enumerate(manifest.itertuples(index=False), 1):
        p = load_pose(pose_root / row.pose_relpath)
        X.append(features_from_pose(p))
        if i % 250 == 0 or i == len(manifest):
            print(f"loaded {i}/{len(manifest)}", flush=True)
    X = np.vstack(X).astype(np.float32)
    if X.shape != (len(manifest), 102):
        raise RuntimeError(X.shape)

    np.savez_compressed(
        feature_path,
        X=X,
        sample_id=manifest.sample_id.to_numpy(dtype=str),
        label_id=manifest.label_id.to_numpy(dtype=np.int8),
        split=manifest.split.to_numpy(dtype=str),
    )
    (out / "feature_names.json").write_text(json.dumps(feature_names(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {feature_path}: X={X.shape}, dtype={X.dtype}")


if __name__ == "__main__":
    main()
