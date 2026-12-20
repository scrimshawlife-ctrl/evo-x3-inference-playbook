#!/usr/bin/env python3
"""Search the Inference Techniques library for hardware-relevant techniques.

Two modes:
  api   (default)  query https://inference-optimization.lxe.co/api/techniques
  local            scan a clone of github.com/lxe/inference-optimization (techniques/**.md)

Examples:
  query_lib.py --hardware "Strix Halo" --limit 20
  query_lib.py --hardware "Radeon 8060S"
  query_lib.py -q "hipBLASLt tuning" --limit 5
  query_lib.py --local /path/to/inference-optimization --hardware "AMD GPU"
  query_lib.py -q "gfx1151" --local /path/to/inference-optimization

No third-party dependencies (urllib + stdlib only). Read-only.
"""
import argparse
import json
import os
import re
import sys
import urllib.parse
import urllib.request

API = "https://inference-optimization.lxe.co"


def parse_frontmatter(text):
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.S)
    if not m:
        return {}
    fm = m.group(1)

    def scalar(key):
        mm = re.search(rf"^{key}:\s*(.*)$", fm, re.M)
        return mm.group(1).strip().strip('"').strip("'") if mm else ""

    def lst(key):
        mm = re.search(rf"^{key}:\s*\n((?:\s+- .*\n)+)", fm, re.M)
        if mm:
            return [x.strip()[2:].strip().strip('"').strip("'") for x in mm.group(1).splitlines()]
        v = scalar(key)
        if v.startswith("["):
            return [x.strip().strip('"').strip("'") for x in v.strip("[]").split(",") if x.strip()]
        return [v] if v else []

    return {
        "id": scalar("id") or os.path.basename(getattr(fm, "name", "")),
        "name": scalar("name"),
        "category": scalar("category"),
        "summary": scalar("summary"),
        "hardware": lst("hardware"),
        "models": lst("models"),
        "bottleneck": scalar("bottleneck"),
    }


def print_items(items, total=None):
    head = f"# {total} total, showing {len(items)}" if total is not None else f"# showing {len(items)}"
    print(head)
    for it in items:
        hw = it.get("hardware") or []
        hw = "; ".join(hw) if isinstance(hw, list) else str(hw)
        print(f"- {it.get('id')}  [{it.get('category')}]  {(it.get('name') or '').strip()[:100]}")
        summ = (it.get("summary") or "").strip().replace("\n", " ")
        if summ:
            print(f"    {summ[:220]}")
        if hw:
            print(f"    hw: {hw[:160]}")


def search_api(args):
    params = {"limit": args.limit}
    for key in ("q", "hardware", "category", "model", "source", "sort", "match"):
        v = getattr(args, key, None)
        if v:
            params[key] = v
    url = f"{API}/api/techniques?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "hermes-agent"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.load(r)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"API request failed: {e}\nURL: {url}")
    if args.json:
        print(json.dumps(data, indent=2))
        return
    print_items(data.get("items", []), data.get("total"))


def search_local(args):
    root = os.path.join(args.local, "techniques")
    if not os.path.isdir(root):
        sys.exit(f"not a clone of the library (no techniques/ under {args.local})")
    items = []
    q = (args.q or "").lower()
    cat_filter = args.category
    for dirpath, _, files in os.walk(root):
        for f in files:
            if not f.endswith(".md"):
                continue
            path = os.path.join(dirpath, f)
            try:
                text = open(path, encoding="utf-8").read()
            except OSError:
                continue
            fm = parse_frontmatter(text)
            if not fm.get("name"):
                fm["id"] = fm.get("id") or f[:-3]
                fm["category"] = fm.get("category") or os.path.basename(dirpath)
            if cat_filter and fm.get("category") != cat_filter and os.path.basename(dirpath) != cat_filter:
                continue
            blob = " ".join([fm.get("id", ""), fm.get("name", ""), fm.get("summary", ""), " ".join(fm.get("hardware", []))]).lower()
            if q and not all(tok in blob for tok in q.split()):
                continue
            if args.hardware and args.hardware.lower() not in " ".join(fm.get("hardware", [])).lower():
                continue
            fm["path"] = os.path.relpath(path, args.local)
            items.append(fm)
    items.sort(key=lambda x: (x.get("category", ""), x.get("id", "")))
    if args.json:
        print(json.dumps(items[: args.limit], indent=2, ensure_ascii=False))
        return
    print_items(items[: args.limit], total=len(items))


def main():
    ap = argparse.ArgumentParser(description="Search the Inference Techniques library")
    ap.add_argument("--q", help="full-text query terms")
    ap.add_argument("--hardware", help='hardware tag, e.g. "Strix Halo" or "Radeon 8060S"')
    ap.add_argument("--category", help="category id, e.g. quant-weights, kv-cache")
    ap.add_argument("--model", help="model tag")
    ap.add_argument("--source", help="source id")
    ap.add_argument("--sort", help="relevance | name | category | source | newest | oldest")
    ap.add_argument("--match", help="auto | all | any | literal")
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--json", action="store_true", help="print raw JSON")
    ap.add_argument("--local", help="path to a local clone of lxe/inference-optimization (offline mode)")
    args = ap.parse_args()
    if args.local:
        search_local(args)
    else:
        search_api(args)


if __name__ == "__main__":
    main()
