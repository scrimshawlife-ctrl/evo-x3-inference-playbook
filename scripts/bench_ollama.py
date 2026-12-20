#!/usr/bin/env python3
"""Benchmark Ollama /api/chat on this box: decode tok/s, prompt tok/s, TTFT.

Runs one prompt once per value of `draft_num_predict` (the MTP draft depth,
the knob that matters most for Qwen4 on Ollama), `--runs` times each, and
appends one row per run to results.tsv using the repo's column layout.

Standard library only — no pip install.

Examples
--------
  python3 scripts/bench_ollama.py --model selfforge-35b --drafts 0,1,2 --runs 3
  python3 scripts/bench_ollama.py --model selfforge-35b --num-ctx 4096 --num-predict 256
  python3 scripts/bench_ollama.py --model selfforge-35b --prompt-file prompt.txt
  python3 scripts/bench_ollama.py --help

Notes
-----
* Cold model loads skew the first run. Do one throwaway request first
  (`ollama run <model> hi` or `--warmup`) if the model is not already loaded.
* Default temperature 0, think=false, num_predict 256 — same shape as the
  numbers quoted in MODEL-selfforge-35b.md.
* Reads: eval_count / eval_duration from the final NDJSON line;
  TTFT = first streamed content chunk minus request start.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEFAULT_PROMPT = (
    "Write a Python function that merges two sorted lists in O(n) time. "
    "Include a short docstring and one test case. Return only the code."
)
TSV_HEADER = (
    "run\tdate\tengine\tgit\tenv\tflags\tmodel\tquant\tkv\tctx\t"
    "prompt_toks\tprompt_tps\toutput_tps\tnote"
)


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001
        return ""


def _env_summary() -> str:
    keys = ["OLLAMA_VULKAN", "OLLAMA_IGPU_ENABLE", "HIP_VISIBLE_DEVICES",
            "AMD_VULKAN_ICD", "OLLAMA_FLASH_ATTENTION", "OLLAMA_KV_CACHE_TYPE"]
    return ",".join(f"{k}={os.environ[k]}" for k in keys if k in os.environ)


def http_json(url: str, timeout: float = 10.0):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def stream_chat(host: str, payload: dict, timeout: float = 1800.0) -> dict:
    """POST /api/chat with stream=true. Returns ttft, wall and the final line."""
    req = urllib.request.Request(
        f"http://{host}/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    last = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            msg = obj.get("message") or {}
            if (msg.get("content") or "") and ttft is None:
                ttft = time.perf_counter() - t0
            last = obj
            if obj.get("done"):
                break
    wall = time.perf_counter() - t0
    if last is None:
        raise RuntimeError("empty response stream")
    return {"ttft": ttft, "wall": wall, "done": last}


def metrics(done: dict) -> dict:
    ec = done.get("eval_count") or 0
    ed = done.get("eval_duration") or 0          # nanoseconds
    pc = done.get("prompt_eval_count") or 0
    pd = done.get("prompt_eval_duration") or 0   # nanoseconds
    return {
        "eval_count": ec,
        "prompt_eval_count": pc,
        "output_tps": (ec / (ed / 1e9)) if ed else None,
        "prompt_tps": (pc / (pd / 1e9)) if pd else None,
    }


def fmt(v, nd=1):
    return "" if v is None else f"{v:.{nd}f}"


def append_tsv(path: str, row: dict) -> None:
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write(TSV_HEADER + "\n")
        cols = [row.get(k, "") for k in TSV_HEADER.split("\t")]
        cols = [str(c).replace("\t", " ").replace("\n", " ") for c in cols]
        f.write("\t".join(cols) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Ollama chat generation (Qwen4 / SelfForge-35B).")
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "127.0.0.1:11434"))
    ap.add_argument("--model", default="selfforge-35b")
    ap.add_argument("--drafts", default="0,1,2", help="comma list of draft_num_predict values (default 0,1,2)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--num-predict", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--prompt", default=None, help="prompt text (default: a small Python code task)")
    ap.add_argument("--prompt-file", default=None, help="read the prompt from a text file")
    ap.add_argument("--tsv", default="results.tsv", help="ledger to append to ('' = do not write)")
    ap.add_argument("--tag", default="bench", help="label prefixed to the run id")
    ap.add_argument("--warmup", action="store_true", help="send one throwaway request before measuring")
    ap.add_argument("--timeout", type=float, default=1800.0, help="per-request timeout in seconds")
    ap.add_argument("--dry-run", action="store_true", help="print payloads only")
    args = ap.parse_args()

    prompt = args.prompt
    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as f:
            prompt = f.read()
    prompt = prompt or DEFAULT_PROMPT

    if args.dry_run:
        print(json.dumps({"host": args.host, "model": args.model, "drafts": args.drafts,
                          "runs": args.runs, "num_ctx": args.num_ctx,
                          "num_predict": args.num_predict}, indent=2))
        print("prompt:", prompt[:120])
        return 0

    # --- preflight ---
    try:
        ver = http_json(f"http://{args.host}/api/version")
    except (urllib.error.URLError, OSError) as e:
        print(f"ERROR: cannot reach Ollama at http://{args.host} ({e}).\n"
              "Start it (systemctl start ollama) or pass --host.", file=sys.stderr)
        return 2
    print(f"Ollama {ver.get('version', '?')} at {args.host}")
    try:
        tags = http_json(f"http://{args.host}/api/tags")
        names = [m.get("name", "") for m in tags.get("models", [])]
        if not any(n == args.model or n.split(":")[0] == args.model for n in names):
            print(f"WARNING: model '{args.model}' not in /api/tags — available: "
                  + (", ".join(names[:8]) if names else "(none)"))
    except Exception:  # noqa: BLE001
        pass

    try:
        drafts = [int(x) for x in str(args.drafts).split(",") if x.strip() != ""]
    except ValueError:
        print("ERROR: --drafts must be comma-separated integers, e.g. 0,1,2", file=sys.stderr)
        return 2

    def payload_for(d: int):
        return {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "think": False,
            "options": {
                "num_ctx": args.num_ctx,
                "num_predict": args.num_predict,
                "temperature": args.temperature,
                "draft_num_predict": d,
            },
        }

    if args.warmup:
        print("warm-up ...")
        try:
            stream_chat(args.host, {**payload_for(drafts[0]), "options": {**payload_for(drafts[0])["options"], "num_predict": 8}}, timeout=args.timeout)
        except Exception as e:  # noqa: BLE001
            print(f"warm-up failed (continuing): {e}")

    results = {d: [] for d in drafts}
    for d in drafts:
        for r in range(1, args.runs + 1):
            payload = payload_for(d)
            try:
                res = stream_chat(args.host, payload, timeout=args.timeout)
            except Exception as e:  # noqa: BLE001
                print(f"draft={d} run={r}: FAILED: {e}", file=sys.stderr)
                if args.tsv:
                    append_tsv(args.tsv, {
                        "run": f"{args.tag}-d{d}-r{r}", "date": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "engine": "ollama", "git": _git_short_sha(), "env": _env_summary(),
                        "flags": f"num_ctx={args.num_ctx};num_predict={args.num_predict};draft_num_predict={d}",
                        "model": args.model, "quant": "", "kv": os.environ.get("OLLAMA_KV_CACHE_TYPE", "f16(default)"),
                        "ctx": args.num_ctx, "prompt_toks": "", "prompt_tps": "", "output_tps": "",
                        "note": f"FAILED: {str(e)[:120]}",
                    })
                continue
            m = metrics(res["done"])
            out_tps = m["output_tps"] or 0.0
            results[d].append(out_tps)
            ttft = res["ttft"]
            print(f"draft={d} run={r}: output={fmt(out_tps)} tok/s  prompt={fmt(m['prompt_tps'])} tok/s  "
                  f"ttft={fmt(ttft, 2) if ttft is not None else 'n/a'}s  tokens={m['eval_count']}  wall={res['wall']:.1f}s")
            if args.tsv:
                append_tsv(args.tsv, {
                    "run": f"{args.tag}-d{d}-r{r}",
                    "date": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "engine": "ollama", "git": _git_short_sha(), "env": _env_summary(),
                    "flags": f"num_ctx={args.num_ctx};num_predict={args.num_predict};draft_num_predict={d}",
                    "model": args.model, "quant": "", "kv": os.environ.get("OLLAMA_KV_CACHE_TYPE", "f16(default)"),
                    "ctx": args.num_ctx, "prompt_toks": m["prompt_eval_count"],
                    "prompt_tps": fmt(m["prompt_tps"]), "output_tps": fmt(out_tps),
                    "note": f"ttft={fmt(ttft, 2) if ttft is not None else 'n/a'}s;wall={res['wall']:.1f}s;tokens={m['eval_count']};{args.tag}",
                })

    # --- summary ---
    print("\nSummary (decode tok/s, median of runs):")
    print(f"{'draft':>6}  {'runs':>4}  {'median':>8}  {'min':>8}  {'max':>8}")
    for d in drafts:
        xs = results[d]
        if not xs:
            print(f"{d:>6}  {'0':>4}  {'-':>8}")
            continue
        print(f"{d:>6}  {len(xs):>4}  {statistics.median(xs):>8.1f}  {min(xs):>8.1f}  {max(xs):>8.1f}")
    if args.tsv:
        print(f"\nappended to {args.tsv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
