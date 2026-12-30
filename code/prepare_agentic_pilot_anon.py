#!/usr/bin/env python
"""Create a de-identified agentic pilot task (random tokens + shuffled rows)."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent
SEED = 20261227
N_TRAIN = 744
N_PILOT = 100


def main() -> None:
    cfg = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
    out = PROJECT / "outputs"
    task = PROJECT / "agentic_pilot_anon"
    private = PROJECT / "agentic_pilot_anon_private"
    task.mkdir(exist_ok=True)
    private.mkdir(exist_ok=True)

    manifest = pd.read_csv(out / "manifest_v2.csv", dtype={"sample_id": str})
    z = np.load(out / "features_102.npz", allow_pickle=True)
    assert np.array_equal(z["sample_id"].astype(str), manifest.sample_id.to_numpy())
    names = json.loads((PROJECT / "benchmark/inputs/features/feature_names.json").read_text(encoding="utf-8"))
    X = z["X"].astype(float)

    train_idx = manifest.index[manifest.split == "train"].to_numpy()
    pilot_idx = manifest.index[manifest.pilot == True].to_numpy()  # noqa: E712
    assert len(train_idx) == N_TRAIN and len(pilot_idx) == N_PILOT

    rng = random.Random(SEED)
    all_tokens = []
    seen = set()
    for _ in range(N_TRAIN + N_PILOT):
        while True:
            tok = "seq_" + "".join(rng.choice("0123456789abcdef") for _ in range(8))
            if tok not in seen:
                seen.add(tok)
                all_tokens.append(tok)
                break
    # random independent tokens; shuffle both ID assignment and row order
    train_tokens = all_tokens[:N_TRAIN]
    pilot_tokens = all_tokens[N_TRAIN:]
    rng.shuffle(train_tokens)
    rng.shuffle(pilot_tokens)

    tr = manifest.loc[train_idx, ["sample_id", "label", "screening_label"]].reset_index(drop=True).copy()
    tr["token"] = train_tokens
    train_mapping = tr[["token", "sample_id", "label", "screening_label"]].copy().assign(scope="train")
    f = pd.DataFrame(X[train_idx], columns=names)
    tr = pd.concat([tr[["token", "label", "screening_label"]], f], axis=1)
    tr = tr.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    tr.to_csv(task / "train_features.csv", index=False, encoding="utf-8-sig")

    pilot = manifest.loc[pilot_idx, ["sample_id", "label", "screening_label"]].reset_index(drop=True).copy()
    pilot["token"] = pilot_tokens
    pilot = pilot.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    with (task / "pilot_features.jsonl").open("w", encoding="utf-8") as fh:
        for r in pilot.itertuples(index=False):
            rec = {"token": r.token, "schema_version": "pose_temporal_stats_102_v1",
                   "features": {name: round(float(X[manifest.index[manifest.sample_id == r.sample_id][0], j]), 6)
                                for j, name in enumerate(names)}}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    # mapping kept outside task dir (never shown to agent)
    mapping = pd.concat([
        train_mapping,
        pilot[["token", "sample_id", "label", "screening_label"]].assign(scope="pilot"),
    ])
    mapping.to_csv(private / "token_mapping.csv", index=False, encoding="utf-8-sig")

    # small schema copy (no labels)
    import shutil
    shutil.copyfile(PROJECT / "benchmark/inputs/features/feature_schema.json", task / "feature_schema.json")
    print("task written", task)
    print("train", len(tr), "pilot", len(pilot))
    print("pilot label counts", pilot.label.value_counts().to_dict())
    print("token prefix examples", pilot.token.head(3).tolist())
    # sanity: label order in file should be shuffled; check first 20 labels
    print("pilot label sequence first 30:", pilot.label.head(30).tolist())


if __name__ == "__main__":
    main()
