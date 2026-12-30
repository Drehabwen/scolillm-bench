#!/usr/bin/env python
"""Create de-identified full-749 agentic test task."""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent
SEED = 20261228
N_TEST = 749


def main() -> None:
    task = PROJECT / "agentic_test_anon"
    private = PROJECT / "agentic_test_anon_private"
    task.mkdir(exist_ok=True)
    private.mkdir(exist_ok=True)
    (task / "outputs").mkdir(exist_ok=True)
    # training data from the anonymized pilot; its tokens are independent of the test tokens
    shutil.copyfile(PROJECT / "agentic_pilot_anon/train_features.csv", task / "train_features.csv")
    shutil.copyfile(PROJECT / "benchmark/inputs/features/feature_schema.json", task / "feature_schema.json")
    train_tokens = set(pd.read_csv(task / "train_features.csv", usecols=["token"]).token)

    src = [json.loads(x) for x in (PROJECT / "benchmark/inputs/features/test_features.jsonl").read_text(encoding="utf-8").splitlines() if x]
    assert len(src) == N_TEST
    manifest = pd.read_csv(PROJECT / "outputs/manifest_v2.csv", dtype={"sample_id": str}).set_index("sample_id")
    rng = random.Random(SEED)
    tokens: list[str] = []
    seen = set(train_tokens)
    while len(tokens) < N_TEST:
        tok = "seq_" + "".join(rng.choice("0123456789abcdef") for _ in range(8))
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    rows = []
    for rec, tok in zip(src, tokens):
        sid = rec["sample_id"]
        r = manifest.loc[sid]
        rows.append({"token": tok, "sample_id": sid, "label": r["label"], "screening_label": r["screening_label"]})
        rows[-1]["features"] = rec["features"]
    rng.shuffle(rows)
    with (task / "test_features.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"token": r["token"], "schema_version": "pose_temporal_stats_102_v1", "features": r["features"]}, ensure_ascii=False) + "\n")
    pd.DataFrame([{k: r[k] for k in ["token", "sample_id", "label", "screening_label"]} for r in rows]).to_csv(
        private / "token_mapping.csv", index=False, encoding="utf-8-sig"
    )
    print("full test task written", task)
    print("rows", len(rows), "labels", pd.Series([r["label"] for r in rows]).value_counts().to_dict())
    print("row runs in file order", 1 + sum(rows[i]["label"] != rows[i - 1]["label"] for i in range(1, len(rows))))
    print("token overlap with train", len(set(tokens) & train_tokens))


if __name__ == "__main__":
    main()
