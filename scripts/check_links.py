#!/usr/bin/env python3
"""Check relative links and #anchors in the repo's markdown files.

Exits 1 if a relative file link points at a missing file, or an in-repo
`#anchor` does not match a GitHub-style heading slug in the target file.
External http(s)/mailto links are not checked.

Usage: python3 scripts/check_links.py
"""
from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_FENCE = re.compile(r"```.*?```", re.S)
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


def slugify(text: str) -> str:
    """Approximate GitHub heading slug: lower, strip punctuation, spaces -> hyphens."""
    text = text.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text, flags=re.UNICODE)
    return text.replace(" ", "-")


def heading_anchors(path: str) -> set[str]:
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    try:
        lines = open(path, encoding="utf-8").read().splitlines()
    except OSError:
        return anchors
    in_fence = False
    for line in lines:
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if not m:
            continue
        base = slugify(m.group(1))
        if base in counts:
            counts[base] += 1
            anchors.add(f"{base}-{counts[base]}")
        else:
            counts[base] = 0
            anchors.add(base)
    return anchors


def main() -> int:
    md_files = sorted(f for f in os.listdir(ROOT) if f.endswith(".md"))
    anchor_cache: dict[str, set[str]] = {}
    problems: list[str] = []
    link_count = 0
    for name in md_files:
        path = os.path.join(ROOT, name)
        text = CODE_FENCE.sub("", open(path, encoding="utf-8").read())
        for m in LINK.finditer(text):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:", "tel:")):
                continue
            link_count += 1
            file_part, _, fragment = target.partition("#")
            file_part = file_part or name
            # targets are relative to repo root in this repo's flat layout
            target_path = os.path.join(ROOT, file_part)
            if not os.path.exists(target_path):
                problems.append(f"{name}: missing file -> {target}")
                continue
            if fragment and file_part.endswith(".md"):
                if target_path not in anchor_cache:
                    anchor_cache[target_path] = heading_anchors(target_path)
                if fragment not in anchor_cache[target_path]:
                    problems.append(f"{name}: anchor not found -> {target}")
    print(f"checked {len(md_files)} markdown files, {link_count} relative links")
    if problems:
        for p in problems:
            print("BROKEN:", p)
        return 1
    print("all relative links and anchors OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
