#!/usr/bin/env python
"""Validate the frozen v0.2 benchmark artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT = Path(__file__).resolve().parent
BENCH = PROJECT / "benchmark"


def main() -> None:
    checks = {}
    m = pd.read_csv(PROJECT / "outputs" / "manifest_v2.csv", dtype={"sample_id": str})
    checks["manifest_rows"] = len(m)
    checks["manifest_split"] = m.split.value_counts().to_dict()
    checks["manifest_class_counts"] = m.label.value_counts().to_dict()
    checks["screening_label_mapping"] = m.groupby("screening_label").label.unique().apply(lambda x: sorted(x.tolist())).to_dict()
    checks["pilot_rows"] = int(m.pilot.sum())
    checks["pilot_counts"] = m[m.pilot].label.value_counts().to_dict()
    checks["pilot_only_test"] = bool((m[m.pilot].split == "test").all())
    checks["quality_ok"] = int((m.quality_flag == "ok").sum())
    cfg = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
    checks["silhouette_files_exist"] = bool(m.sil_relpath.map(lambda p: (Path(cfg["silhouette_root"]) / p).exists()).all())

    z = np.load(PROJECT / "outputs" / "features_102.npz", allow_pickle=True)
    checks["feature_shape"] = list(z["X"].shape)
    schema = json.loads((BENCH / "inputs/features/feature_schema.json").read_text(encoding="utf-8"))
    checks["feature_names_match"] = len(schema["feature_names"]) == 102 and len(set(schema["feature_names"])) == 102

    for scope, expected in [("pilot", 100), ("test", 749)]:
        recs = [json.loads(x) for x in (BENCH / f"inputs/features/{scope}_features.jsonl").read_text(encoding="utf-8").splitlines() if x]
        checks[f"{scope}_feature_records"] = len(recs)
        checks[f"{scope}_features_102"] = all(len(r["features"]) == 102 for r in recs)
        req_files = sorted((BENCH / "requests" / scope).glob("*.jsonl"))
        checks[f"{scope}_request_files"] = len(req_files)
        counts = {}
        bad = 0
        for f in req_files:
            rs = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x]
            counts[f.name] = len(rs)
            for r in rs:
                if "{{INPUT_JSON}}" in r["messages"][1]["content"]:
                    bad += 1
                if any(k in r for k in ("label", "y_true", "screening_label")):
                    bad += 1
                if r.get("track") == "vision" and not (PROJECT / r["image_path"]).exists():
                    bad += 1
        checks[f"{scope}_request_counts"] = counts
        checks[f"{scope}_request_problems"] = bad
        checks[f"{scope}_request_expected_count_each"] = all(v == expected for v in counts.values()) and len(counts) == 8
        if scope == "pilot":
            vm = pd.read_csv(BENCH / "inputs/vision/pilot_vision_manifest.csv", dtype={"sample_id": str})
            checks["pilot_vision_images"] = len(vm)
            bad_img = [r.image_path for r in vm.itertuples(index=False) if not (PROJECT / r.image_path).exists() or Image.open(PROJECT / r.image_path).size != (524, 524)]
            checks["pilot_vision_bad"] = bad_img[:3]
        else:
            vm = pd.read_csv(BENCH / "inputs/vision/test_vision_manifest.csv", dtype={"sample_id": str})
            checks["test_vision_images"] = len(vm)
            bad_img = [r.image_path for r in vm.itertuples(index=False) if not (PROJECT / r.image_path).exists() or Image.open(PROJECT / r.image_path).size != (524, 524)]
            checks["test_vision_bad_count"] = len(bad_img)

    # evaluator round-trip on saved logistic predictions
    sc = pd.read_csv(PROJECT / "outputs/predictions/logistic.score.csv")
    checks["logistic_scored_macro_f1"] = round(float(sc.loc[0, "macro_f1"]), 4)
    checks["logistic_score_matches_v0_1"] = abs(float(sc.loc[0, "macro_f1"]) - 0.7148156487475372) < 1e-6
    checks["all_checks_pass"] = (
        checks["manifest_rows"] == 1493
        and checks["pilot_rows"] == 100
        and checks["quality_ok"] == 1493
        and checks["pilot_only_test"]
        and checks["silhouette_files_exist"]
        and checks["feature_shape"] == [1493, 102]
        and checks["pilot_request_problems"] == 0
        and checks["test_request_problems"] == 0
        and checks["pilot_request_expected_count_each"]
        and checks["test_request_expected_count_each"]
        and checks["logistic_score_matches_v0_1"]
    )
    (BENCH / "validation_report.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    if not checks["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
