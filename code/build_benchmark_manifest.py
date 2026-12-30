#!/usr/bin/env python
"""Build v0.2 manifest with screening label, audit fields and a frozen pilot set."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parent
SEED = 20261225
PILOT_N = 100
SCREENING_MAP = {"low_risk": 0, "suspicious": 1}


def largest_remainder(counts: pd.Series, total: int) -> dict[str, int]:
    raw = counts / counts.sum() * total
    floors = np.floor(raw).astype(int)
    remainder = total - int(floors.sum())
    order = (raw - floors).sort_values(ascending=False).index
    out = floors.to_dict()
    for label in order[:remainder]:
        out[label] += 1
    if sum(out.values()) != total:
        raise RuntimeError(out)
    return out


def main() -> None:
    cfg = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
    out = PROJECT / cfg["out_dir"]
    bench = PROJECT / cfg["benchmark_dir"]
    bench.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(out / "manifest.csv", dtype={"sample_id": str, "subject_id": str})
    manifest["sample_id"] = manifest.sample_id.str.zfill(5)
    full = pd.read_csv(cfg["full_release_manifest"], dtype={"sample_id": str})
    full["sample_id"] = full.sample_id.str.zfill(5)
    audit = pd.read_csv(cfg["audit_samples"], dtype={"sample_id": str})
    audit["sample_id"] = audit.sample_id.str.zfill(5)

    if len(full) != 1493 or len(audit) != 1493:
        raise RuntimeError((len(full), len(audit)))
    fs = full[["sample_id", "label", "screening_label"]].rename(columns={"label": "full_label"})
    if (fs.set_index("sample_id").full_label.reindex(manifest.sample_id).to_numpy() != manifest.label.to_numpy()).any():
        raise RuntimeError("full release label differs from v0.1 manifest")

    audit_cols = [
        "blank_frame_ratio", "foreground_area_mean", "foreground_area_std",
        "centroid_x_std", "centroid_y_std", "frame_iou_mean",
        "pose_confidence_mean", "pose_low_confidence_ratio", "pose_nan_count", "load_status",
    ]
    v2 = manifest.merge(fs.drop(columns=["full_label"]), on="sample_id", how="left", validate="one_to_one")
    v2 = v2.merge(audit[["sample_id"] + audit_cols], on="sample_id", how="left", validate="one_to_one")
    if v2.screening_label.isna().any() or v2.load_status.isna().any():
        raise RuntimeError("missing screening/audit fields")
    v2["screening_label_id"] = v2.screening_label.map(SCREENING_MAP).astype(int)
    v2["quality_flag"] = np.where((v2.load_status == "ok") & (v2.pose_nan_count == 0), "ok", "check")
    v2["sil_relpath"] = v2.apply(lambda r: f"{r.sample_id}_{r.label}.pkl", axis=1)
    sil_root = Path(cfg["silhouette_root"])
    missing = [p for p in v2.sil_relpath if not (sil_root / p).exists()]
    if missing:
        raise RuntimeError(f"missing silhouettes: {missing[:5]} ({len(missing)})")

    # freeze pilot: 100 test sequences, stratified by the 3-class label
    test = v2[v2.split == "test"].copy()
    alloc = largest_remainder(test.label.value_counts(), PILOT_N)
    rng = np.random.default_rng(SEED)
    pilot_ids: list[str] = []
    for label in ["negative", "neutral", "positive"]:
        pool = test.loc[test.label == label, "sample_id"].to_numpy()
        chosen = rng.choice(pool, size=alloc[label], replace=False)
        pilot_ids.extend(chosen.tolist())
    v2["pilot"] = v2.sample_id.isin(set(pilot_ids))
    pilot = v2[v2.pilot].copy()
    if len(pilot) != PILOT_N or pilot.split.ne("test").any():
        raise RuntimeError((len(pilot), pilot.split.value_counts().to_dict()))

    v2.to_csv(out / "manifest_v2.csv", index=False, encoding="utf-8-sig")
    pilot.to_csv(out / "pilot_manifest.csv", index=False, encoding="utf-8-sig")
    pilot.to_csv(bench / "pilot_manifest.csv", index=False, encoding="utf-8-sig")
    counts = v2.groupby(["split", "label", "screening_label"]).size().rename("n").reset_index()
    counts.to_csv(out / "manifest_v2_class_counts.csv", index=False, encoding="utf-8-sig")
    pilot.groupby(["label"]).size().rename("n").to_csv(out / "pilot_class_counts.csv", encoding="utf-8-sig")

    summary = {
        "total": int(len(v2)),
        "train": int((v2.split == "train").sum()),
        "test": int((v2.split == "test").sum()),
        "pilot": int(len(pilot)),
        "pilot_seed": SEED,
        "pilot_counts": pilot.label.value_counts().to_dict(),
        "official_participant_mapping_available": False,
        "screening_label_definition": "low_risk = negative; suspicious = neutral OR positive (from full-release screening_label)",
        "quality_ok": int((v2.quality_flag == "ok").sum()),
        "silhouette_paired": int(v2.sil_relpath.notna().sum()),
    }
    (out / "manifest_v2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
