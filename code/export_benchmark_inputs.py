#!/usr/bin/env python
"""Export the two frozen input tracks for ScoliLLM-Bench.

A. feature_text: canonical 102 pose-statistic features as JSONL (no labels).
B. vision: 16 evenly spaced silhouette frames per sequence, row-major 4x4
   contact sheet (128 px tiles, 4 px gaps, 524x524 px).
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT = Path(__file__).resolve().parent
JOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
COORDS = ["x", "y", "confidence"]
FRAME_INDICES = np.linspace(0, 299, 16).round().astype(int).tolist()
TILE = 128
GAP = 4


def feature_schema() -> dict:
    names = []
    for stat in ("mean", "sd"):
        for joint in JOINT_NAMES:
            for coord in COORDS:
                names.append(f"{stat}_{joint}_{coord}")
    return {
        "version": "pose_temporal_stats_102_v1",
        "n_features": 102,
        "ordering": "first 51 temporal means, then 51 temporal standard deviations",
        "joint_order": JOINT_NAMES,
        "channels": COORDS,
        "x_y_definition": "hip-centred and divided by the per-frame shoulder-to-hip torso length",
        "confidence_definition": "pose-estimator confidence on its original scale, in [0,1]",
        "window": "original 300-frame sequence unless the CSV manifest says otherwise",
        "feature_names": names,
    }


def export_feature_text() -> None:
    cfg = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
    out = PROJECT / cfg["out_dir"]
    dest = PROJECT / cfg["benchmark_dir"] / "inputs" / "features"
    dest.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(out / "manifest_v2.csv", dtype={"sample_id": str})
    z = np.load(out / "features_102.npz", allow_pickle=True)
    ids = z["sample_id"].astype(str)
    X = z["X"].astype(float)
    if not np.array_equal(ids, manifest.sample_id.to_numpy()):
        raise RuntimeError("manifest_v2 and features_102 order mismatch")
    schema = feature_schema()
    (dest / "feature_schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
    (dest / "feature_names.json").write_text(json.dumps(schema["feature_names"], ensure_ascii=False, indent=2), encoding="utf-8")

    def write_jsonl(frame: pd.DataFrame, path: Path) -> None:
        idx = manifest.index[manifest.sample_id.isin(frame.sample_id)].tolist()
        with path.open("w", encoding="utf-8") as f:
            for i in idx:
                rec = {
                    "sample_id": str(manifest.at[i, "sample_id"]),
                    "schema_version": schema["version"],
                    "features": {name: round(float(X[i, j]), 6) for j, name in enumerate(schema["feature_names"])},
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    test = manifest[manifest.split == "test"].copy()
    pilot = manifest[manifest.pilot == True].copy()  # noqa: E712
    write_jsonl(test, dest / "test_features.jsonl")
    write_jsonl(pilot, dest / "pilot_features.jsonl")
    print(f"wrote {len(pilot)} pilot and {len(test)} test feature records -> {dest}")


def make_contact_sheet(a: np.ndarray) -> Image.Image:
    if a.ndim != 3 or a.shape[0] < 300:
        raise ValueError(f"unexpected silhouette shape {a.shape}")
    canvas = Image.new("L", (4 * TILE + 3 * GAP, 4 * TILE + 3 * GAP), color=0)
    for k, j in enumerate(FRAME_INDICES):
        im = Image.fromarray(a[j]).convert("L").resize((TILE, TILE), Image.Resampling.LANCZOS)
        canvas.paste(im, ((k % 4) * (TILE + GAP), (k // 4) * (TILE + GAP)))
    return canvas


def export_vision(scope: str, force: bool) -> None:
    cfg = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
    out = PROJECT / cfg["out_dir"]
    bench = PROJECT / cfg["benchmark_dir"]
    dest = bench / "inputs" / "vision"
    dest.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(out / "manifest_v2.csv", dtype={"sample_id": str})
    if scope == "pilot":
        frame = manifest[manifest.pilot == True].copy()  # noqa: E712
    elif scope == "test":
        frame = manifest[manifest.split == "test"].copy()
    elif scope == "train":
        frame = manifest[manifest.split == "train"].copy()
    elif scope == "all":
        frame = manifest.copy()
    else:
        raise SystemExit("scope must be pilot/test/train/all")
    subdir = dest / scope
    subdir.mkdir(parents=True, exist_ok=True)
    sil_root = Path(cfg["silhouette_root"])
    rows = []
    for n, r in enumerate(frame.itertuples(index=False), 1):
        path = sil_root / r.sil_relpath
        image_path = subdir / f"{r.sample_id}.png"
        if force or not image_path.exists():
            with open(path, "rb") as f:
                a = np.asarray(pickle.load(f))
            make_contact_sheet(a).save(image_path, optimize=True)
        rows.append({
            "sample_id": r.sample_id,
            "image_path": image_path.relative_to(PROJECT).as_posix(),
            "label": r.label,
            "screening_label": r.screening_label,
            "split": r.split,
            "pilot": bool(r.pilot),
        })
        if n % 100 == 0 or n == len(frame):
            print(f"rendered {scope} {n}/{len(frame)}", flush=True)
    pd.DataFrame(rows).to_csv(dest / f"{scope}_vision_manifest.csv", index=False, encoding="utf-8-sig")
    layout = {
        "version": "silhouette_16frame_grid_v1",
        "frames_per_image": 16,
        "frame_indices_0_based_from_300": FRAME_INDICES,
        "layout": "4 rows x 4 columns, row-major; top-left is frame 0, bottom-right is frame 15",
        "tile_px": TILE,
        "gap_px": GAP,
        "image_size_px": [4 * TILE + 3 * GAP, 4 * TILE + 3 * GAP],
        "source": "Scoliosis1K raw 64x64 silhouettes, 300 frames",
    }
    (dest / "vision_schema.json").write_text(json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(frame)} vision images -> {subdir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision-scope", choices=["pilot", "test", "train", "all", "none"], default="pilot")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    export_feature_text()
    if args.vision_scope != "none":
        export_vision(args.vision_scope, args.force)


if __name__ == "__main__":
    main()
