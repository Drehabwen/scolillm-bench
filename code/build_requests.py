#!/usr/bin/env python
"""Assemble label-free request JSONL files for the pilot (or test) benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent
TASKS = ["three_class", "screening"]
PROMPTS = ["minimal", "structured"]
TRACKS = ["feature_text", "vision"]
SYSTEM = "You are a careful screening evaluation assistant. Follow the requested output format exactly."
SCOPES = {"pilot": "pilot", "test": "test"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["pilot", "test"], default="pilot")
    args = ap.parse_args()
    cfg = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
    out = PROJECT / cfg["out_dir"]
    bench = PROJECT / cfg["benchmark_dir"]
    reqdir = bench / "requests" / args.scope
    reqdir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(out / "manifest_v2.csv", dtype={"sample_id": str})
    if args.scope == "pilot":
        frame = manifest[manifest.pilot == True].copy()  # noqa: E712
    else:
        frame = manifest[manifest.split == "test"].copy()
    feature_records = {}
    with (bench / "inputs" / "features" / f"{args.scope}_features.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            feature_records[r["sample_id"]] = r
    vision_manifest = bench / "inputs" / "vision" / f"{args.scope}_vision_manifest.csv"
    vision_records = {}
    if vision_manifest.exists():
        vm = pd.read_csv(vision_manifest, dtype={"sample_id": str})
        vision_records = {r.sample_id: r.image_path for r in vm.itertuples(index=False)}
        missing_images = [p for p in vision_records.values() if not (PROJECT / p).exists()]
        if missing_images:
            raise RuntimeError(f"missing image files: {missing_images[:3]}")

    written = {}
    for task in TASKS:
        for prompt in PROMPTS:
            for track in TRACKS:
                if track == "feature_text" and task not in ("three_class", "screening"):
                    raise RuntimeError(task)
                if track == "vision" and not vision_records:
                    continue
                suffix = "_vision" if track == "vision" else ""
                pfile = PROJECT / "prompts" / f"{task}_{prompt}{suffix}.txt"
                if not pfile.exists():
                    raise FileNotFoundError(pfile)
                template = pfile.read_text(encoding="utf-8")
                name = f"{args.scope}_{task}_{track}_{prompt}.jsonl"
                path = reqdir / name
                with path.open("w", encoding="utf-8") as f:
                    for r in frame.itertuples(index=False):
                        sid = str(r.sample_id)
                        if track == "feature_text":
                            rec = feature_records[sid]
                            text = template.replace("{{INPUT_JSON}}", json.dumps(rec["features"], ensure_ascii=False, separators=(",", ":")))
                            image_path = None
                        else:
                            text = template
                            image_path = vision_records[sid]
                        req = {
                            "request_id": f"{args.scope}__{task}__{track}__{prompt}__{sid}",
                            "scope": args.scope,
                            "sample_id": sid,
                            "task": task,
                            "track": track,
                            "prompt": prompt,
                            "messages": [
                                {"role": "system", "content": SYSTEM},
                                {"role": "user", "content": text},
                            ],
                            "image_path": image_path,
                        }
                        f.write(json.dumps(req, ensure_ascii=False) + "\n")
                written[name] = len(frame)
    (reqdir / "request_index.json").write_text(json.dumps(written, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(written, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
