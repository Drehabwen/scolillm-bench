#!/usr/bin/env python
"""OpenAI-compatible LLM/VLM runner for ScoliLLM-Bench.

Examples (set the API key env var first):
  python run_llm.py --requests benchmark/requests/pilot/pilot_three_class_feature_text_minimal.jsonl \
      --output outputs/llm/example_three_class_feature_minimal.csv \
      --model gpt-4o-mini --base-url https://api.openai.com/v1

  python run_llm.py --requests benchmark/requests/pilot/pilot_three_class_vision_minimal.jsonl \
      --output outputs/llm/example_three_class_vision_minimal.csv \
      --model gpt-4.1-mini --base-url https://api.openai.com/v1

Responses are cached by model + messages + image bytes, so rerunning after a
crash does not pay twice. This runner never reads the true label for a prompt.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import time
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent


def image_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def content_text(response) -> str:
    c = response.choices[0].message.content
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in c)
    return str(c)


def parse_json_object(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        i, j = text.find("{"), text.rfind("}")
        if i >= 0 and j > i:
            return json.loads(text[i:j + 1])
        raise


def build_messages(req: dict, image_detail: str = "low") -> list[dict]:
    messages = [{"role": m["role"], "content": m["content"]} for m in req["messages"]]
    if req.get("image_path"):
        image_path = PROJECT / req["image_path"]
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        # image is appended as a second user content item; feature track is text only
        messages[-1] = {
            "role": "user",
            "content": [
                {"type": "text", "text": messages[-1]["content"]},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": image_detail}},
            ],
        }
    return messages


def call_openai(args, messages, cache_key: str) -> dict:
    cache_dir = PROJECT / "outputs" / "cache" / args.cache_tag
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{cache_key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    from openai import OpenAI

    key = os.environ.get(args.api_key_env)
    if not key and args.api_key_file:
        try:
            key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
        except OSError:
            key = None
    if not key:
        raise SystemExit(f"missing API key: set {args.api_key_env} or pass --api-key-file")
    client_kwargs = {"api_key": key, "base_url": args.base_url or None}
    if args.request_timeout is not None:
        # Bound each HTTP attempt and use the runner's own retry loop. This
        # prevents a single stalled OpenRouter socket from hanging a worker
        # indefinitely. It does not alter prompts, model, decoding or labels.
        client_kwargs["timeout"] = args.request_timeout
        client_kwargs["max_retries"] = 0
    client = OpenAI(**client_kwargs)
    last_err = None
    for attempt in range(args.retries + 1):
        try:
            kwargs = {
                "model": args.model,
                "messages": messages,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
            }
            if args.response_format != "text":
                kwargs["response_format"] = {"type": args.response_format}
            extra_body = {}
            if args.thinking in {"enabled", "disabled"}:
                extra_body["thinking"] = {"type": args.thinking}
            if args.thinking != "disabled" and args.reasoning_effort:
                kwargs["reasoning_effort"] = args.reasoning_effort
            if extra_body:
                kwargs["extra_body"] = extra_body
            resp = client.chat.completions.create(**kwargs)
            text = content_text(resp)
            u = getattr(resp, "usage", None)
            usage = u.model_dump() if hasattr(u, "model_dump") else (u if isinstance(u, dict) else {})
            record = {
                "request": messages,
                "content": text,
                "finish_reason": getattr(resp.choices[0], "finish_reason", None),
                "usage": usage,
                "reasoning_content": getattr(resp.choices[0].message, "reasoning_content", None),
            }
            cache_file.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            client.close()
            return record
        except Exception as e:  # provider errors are logged and optionally retried
            last_err = e
            if attempt < args.retries:
                time.sleep(args.sleep * (attempt + 1))
    client.close()
    raise RuntimeError(f"LLM call failed after retries: {last_err}") from last_err


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--api-key-file", default=None, help="optional path to a file containing only the API key")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--thinking", choices=["auto", "enabled", "disabled"], default="auto",
                    help="DeepSeek: disabled = non-thinking mode; auto = omit; enabled = thinking")
    ap.add_argument("--reasoning-effort", choices=["low", "high", "max"], default=None)
    ap.add_argument("--response-format", choices=["text", "json_object"], default="text")
    ap.add_argument("--image-detail", choices=["low", "high", "original", "auto"], default="low")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--sleep", type=float, default=2.0)
    ap.add_argument("--request-timeout", type=float, default=None,
                    help="optional per-HTTP-attempt timeout in seconds (uses runner retries, disables SDK retries)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cache-tag", default=None)
    args = ap.parse_args()
    args.cache_tag = args.cache_tag or re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(PROJECT / "outputs" / "manifest_v2.csv", dtype={"sample_id": str})
    truth = manifest.set_index("sample_id")
    rows = []
    with open(args.requests, encoding="utf-8") as f:
        reqs = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        reqs = reqs[:args.limit]
    for n, req in enumerate(reqs, 1):
        messages = build_messages(req, args.image_detail)
        h = hashlib.sha256()
        h.update(args.model.encode())
        h.update(json.dumps({
            "messages": messages, "temperature": args.temperature, "max_tokens": args.max_tokens,
            "thinking": args.thinking, "reasoning_effort": args.reasoning_effort,
            "response_format": args.response_format, "image_detail": args.image_detail,
        }, ensure_ascii=False, sort_keys=True).encode())
        record = call_openai(args, messages, h.hexdigest())
        text = record.get("content") or ""
        parse_status = "ok"
        label = ""
        confidence = ""
        try:
            obj = parse_json_object(text)
            label = str(obj.get("label", "")).strip().lower()
            confidence = float(obj.get("confidence", ""))
            if req["task"] == "three_class" and label not in {"negative", "neutral", "positive"}:
                raise ValueError(f"invalid label {label!r}")
            if req["task"] == "screening" and label not in {"low_risk", "suspicious"}:
                raise ValueError(f"invalid label {label!r}")
        except Exception:
            parse_status = "parse_error"
            label = ""
            confidence = ""
        tr = truth.loc[req["sample_id"]]
        usage = record.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        if req["task"] == "three_class":
            true_label, label_map = tr.label, {"negative": 0, "neutral": 1, "positive": 2}
        else:
            true_label, label_map = tr.screening_label, {"low_risk": 0, "suspicious": 1}
        rows.append({
            "sample_id": req["sample_id"],
            "task": req["task"],
            "track": req["track"],
            "prompt": req["prompt"],
            "model": args.model,
            "run": 1,
            "label_true": true_label,
            "label_pred": label,
            "y_true": int(label_map[true_label]),
            "y_pred": label_map.get(label, -1),
            "confidence": confidence,
            "parse_status": parse_status,
            "finish_reason": record.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens", ""),
            "completion_tokens": usage.get("completion_tokens", ""),
            "total_tokens": usage.get("total_tokens", ""),
            "reasoning_tokens": details.get("reasoning_tokens", usage.get("reasoning_tokens", "")),
            "raw_response": text.replace("\n", " "),
        })
        print(f"{n}/{len(reqs)} {req['sample_id']} -> {label or 'PARSE_ERROR'}", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
