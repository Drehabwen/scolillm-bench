#!/usr/bin/env python
"""Audit whether the original ScoliLLM-Bench sample_id encodes the class label."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent


def main() -> None:
    m = pd.read_csv(PROJECT / "outputs" / "manifest_v2.csv", dtype={"sample_id": str})
    m["num"] = m.sample_id.astype(int)
    full = m.sort_values("num")
    runs = []
    start = 0
    for i in range(1, len(full) + 1):
        if i == len(full) or full.label.iloc[i] != full.label.iloc[start]:
            runs.append({
                "id_min": int(full.num.iloc[start]),
                "id_max": int(full.num.iloc[i - 1]),
                "n": int(i - start),
                "label": full.label.iloc[start],
            })
            start = i
    print("contiguous label runs by numeric sample_id:")
    print(json.dumps(runs, ensure_ascii=False, indent=2))
    print("number of runs:", len(runs))

    # ID-only nearest-neighbour rule on train, leave-one-out
    tr = m[m.split == "train"].sort_values("num").reset_index(drop=True)
    correct = 0
    for i in range(len(tr)):
        if i == 0:
            pred = tr.label.iloc[1]
        elif i == len(tr) - 1:
            pred = tr.label.iloc[-2]
        else:
            pred = tr.label.iloc[i - 1] if tr.num.iloc[i] - tr.num.iloc[i - 1] <= tr.num.iloc[i + 1] - tr.num.iloc[i] else tr.label.iloc[i + 1]
        correct += int(pred == tr.label.iloc[i])
    print(f"leave-one-out nearest-ID rule on training: {correct}/{len(tr)} = {correct/len(tr):.6f}")

    # Check prompts: no serialized sample id; numeric feature values may contain digit substrings but not standalone id.
    import re
    hits = 0
    scanned = 0
    for scope in ["pilot", "test"]:
        for f in sorted((PROJECT / "benchmark" / "requests" / scope).glob("*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                text = r["messages"][1]["content"]
                scanned += 1
                if re.search(r"(?<![\d.])" + re.escape(r["sample_id"]) + r"(?![\d.])", text):
                    hits += 1
    print(f"request messages containing the sample_id as a standalone token: {hits}/{scanned}")


if __name__ == "__main__":
    main()
