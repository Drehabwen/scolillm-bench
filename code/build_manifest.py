#!/usr/bin/env python
"""Freeze the Scoliosis1K sequence-level benchmark manifest.

The public pose release used here has one walking sequence per five-digit ID
and does not expose a participant identifier.  The manifest therefore records
sequence IDs only; it must not be advertised as a participant-level split.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd


PROJECT = Path(__file__).resolve().parent
CLASS_TO_ID = {"negative": 0, "neutral": 1, "positive": 2}


def main() -> None:
    cfg = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
    pose_root = Path(cfg["pose_root"])
    split = json.loads(Path(cfg["split_file"]).read_text(encoding="utf-8"))
    out = PROJECT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for split_name, key in (("train", "TRAIN_SET"), ("test", "TEST_SET")):
        for sid in split[key]:
            sid = str(sid).zfill(5)
            seq_dir = pose_root / sid
            if not seq_dir.is_dir():
                raise FileNotFoundError(seq_dir)
            class_dirs = [p for p in seq_dir.iterdir() if p.is_dir()]
            if len(class_dirs) != 1 or class_dirs[0].name not in CLASS_TO_ID:
                raise RuntimeError(f"unexpected class layout for {sid}: {[p.name for p in class_dirs]}")
            label = class_dirs[0].name
            files = list(class_dirs[0].rglob("*.pkl"))
            if len(files) != 1:
                raise RuntimeError(f"expected one .pkl for {sid}, found {len(files)}")
            rows.append(
                {
                    "sample_id": sid,
                    "subject_id": "",
                    "subject_id_available": False,
                    "label": label,
                    "label_id": CLASS_TO_ID[label],
                    "split": split_name,
                    "pose_relpath": files[0].relative_to(pose_root).as_posix(),
                    "quality_flag": "unknown",
                    "source": "Scoliosis1K-pose-pkl",
                }
            )

    manifest = pd.DataFrame(rows)
    if len(manifest) != 1493 or manifest.sample_id.duplicated().any():
        raise RuntimeError("unexpected manifest size or duplicate sample ids")
    manifest.to_csv(out / "manifest.csv", index=False, encoding="utf-8-sig")

    summary = (
        manifest.groupby(["split", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["negative", "neutral", "positive"], fill_value=0)
    )
    summary.to_csv(out / "manifest_class_counts.csv", encoding="utf-8-sig")
    print(manifest.groupby("split").size().to_string())
    print(summary.to_string())
    print(f"Wrote {out / 'manifest.csv'} ({len(manifest)} rows)")


if __name__ == "__main__":
    main()
