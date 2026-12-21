#!/usr/bin/env python3
"""ComfyUI model inventory + best-for-16GB recommendations for the RTX 5060 Ti eGPU.

Scans every ComfyUI install it can find (plus any --scan roots / extra_model_paths.yaml),
lists the models by category, flags duplicates / partial downloads, checks what fits the
16 GB card, and ranks the catalogue in comfyui-models.json against what you actually have.

Usage:
  python3 scripts/comfyui-models.py                      # auto-discover + report
  python3 scripts/comfyui-models.py --comfyui ~/ComfyUI --scan /mnt/models
  python3 scripts/comfyui-models.py --comfyui-dirs       # only list the dirs it would scan
  python3 scripts/comfyui-models.py --json report.json   # machine-readable dump
  python3 scripts/comfyui-models.py --vram 16 --top 25
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATALOG_PATH = HERE.parent / "comfyui-models.json"

MODEL_EXTS = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft"}
PARTIAL_EXTS = (".part", ".crdownload", ".download", ".aria2", ".tmp", ".partial")

CATEGORY_MAP = {
    "checkpoints": "checkpoints",
    "diffusion_models": "diffusion_models",
    "unet": "diffusion_models",
    "text_encoders": "text_encoders",
    "clip": "text_encoders",
    "t5": "text_encoders",
    "vae": "vae",
    "loras": "loras",
    "lora": "loras",
    "controlnet": "controlnet",
    "controlnet_aux": "controlnet",
    "upscale_models": "upscale_models",
    "embeddings": "embeddings",
    "clip_vision": "clip_vision",
    "style_models": "style_models",
    "model_patches": "model_patches",
    "gligen": "gligen",
    "photomaker": "photomaker",
    "hypernetworks": "hypernetworks",
    "audio_encoders": "audio_encoders",
    "vae_approx": "vae_approx",
    "diffusers": "diffusers",
}

# Most specific first. The result is the family id used in the catalogue.
FAMILY_PATTERNS = [
    ("qwen-image-edit", r"qwen.?image.?edit|qwen_image_edit"),
    ("qwen-image-2.1", r"qwen.?image.?2[._-]?1|qwen.?image.?21|qwen_image_2[._]1|qwen3vl"),
    ("flux-2-dev", r"flux[._-]?2.*dev"),
    ("flux-3", r"flux[._-]?3"),
    ("flux-2", r"flux[._-]?2|klein"),
    ("flux-1", r"flux[._-]?1|flux.?dev|flux.?schnell|flux1"),
    ("z-image", r"z[._-]?image"),
    ("ming-image", r"ming[._-]?image|ming"),
    ("h3-image", r"h3[._-]?image|minimax.?h3|h3_image"),
    ("hunyuanvideo-1.5", r"hunyuan.?video|hunyuanvideo"),
    ("moss-image", r"moss[._-]?image|\bmoss\b"),
    ("fibo", r"fibo"),
    ("anima", r"\banima\b|anima[_-]"),
    ("video", r"wan[._-]?2|ltx[._-]?2|wan2"),
    ("sdxl", r"illustrious|pony|noobai|juggernaut|sdxl|sd[_-]?xl|sd_xl|stable.?diffusion.?xl"),
    ("sd3", r"sd[._-]?3|stable.?diffusion.?3"),
    ("sd15", r"sd[._-]?1[._-]?5|sd15|v1-5|realistic[._-]?vision|dreamshaper|sd-v1"),
]
FAMILY_ALIASES = {"hunyuanvideo-1.5": "video", "qwen-image": "qwen-image-2.1"}


# ----------------------------------------------------------------------------- helpers
def human(n: float) -> str:
    """Bytes -> human readable (binary units)."""
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit not in ("B", "KB") else f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def family_of(name: str) -> str:
    low = name.lower()
    for fam, pat in FAMILY_PATTERNS:
        if re.search(pat, low):
            return fam
    return "other"


def fit_label(size_gb: float, vram_gb: float = 16.0) -> str:
    """Rule of thumb for one weights file on a 16 GB card (text encoders load separately)."""
    ratio = size_gb / vram_gb
    if ratio <= 0.75:
        return "fits"
    if ratio <= 0.94:
        return "tight"
    if ratio <= 1.12:
        return "offload"
    return "too big"


def load_catalog() -> dict:
    try:
        return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    except OSError:
        return {"models": []}


CAT_FOR_KEY = {"diffusion": "diffusion_models", "unet": "diffusion_models",
               "text_encoder": "text_encoders", "vae": "vae"}


def repo_id(url: str | None) -> str | None:
    """Extract owner/repo from a huggingface.co URL."""
    if not url:
        return None
    m = re.search(r"huggingface\.co/([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+)", url)
    return m.group(1) if m else None


def hf_download(repo: str, dest: Path) -> bool:
    hf = shutil.which("hf")
    if not hf:
        print("  the 'hf' CLI is not installed: pip install -U 'huggingface_hub[cli]'")
        return False
    p = subprocess.run([hf, "download", repo, "--local-dir", str(dest)],
                       capture_output=True, text=True)
    if p.stderr:
        print("  " + (p.stderr or "")[-1200:])
    tail = (p.stdout or "")[-1200:]
    if tail:
        print(tail)
    return p.returncode == 0


def place_files(repo_dir: Path, files_spec: dict | None, models_root: Path, entry: dict) -> list[Path]:
    """Move a downloaded repo's files into the right ComfyUI model folders."""
    placed: list[Path] = []
    if files_spec:
        for key, val in files_spec.items():
            m = re.match(r"\s*([^\s]+\.(?:safetensors|ckpt|bin|pt|gguf))", val or "")
            fname = m.group(1) if m else None
            if not fname:
                print(f"  skip (no filename in spec): {str(val)[:70]}")
                continue
            src = repo_dir / fname
            if not src.exists():
                hits = list(Path(repo_dir).rglob(fname))
                if not hits:
                    print(f"  missing {fname} in the downloaded repo")
                    continue
                src = hits[0]
            dst_dir = models_root / CAT_FOR_KEY.get(key, "diffusion_models")
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / fname
            if dst.exists():
                print(f"  already present: {dst}")
                continue
            shutil.move(str(src), str(dst))
            placed.append(dst)
        return placed
    # no per-file list: drop the weights into diffusion_models and say so
    dstdir = models_root / "diffusion_models"
    dstdir.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(repo_dir).rglob("*")):
        if p.is_file() and p.suffix.lower() in MODEL_EXTS and p.stat().st_size > 1_000_000:
            dst = dstdir / p.name
            if dst.exists():
                print(f"  skip (exists): {dst}")
                continue
            shutil.move(str(p), str(dst))
            placed.append(dst)
    print(f"  note: no per-file list for {entry['name']} — weights went to diffusion_models/"
          f"; move any text encoder/VAE files to text_encoders/ and vae/ if present.")
    return placed


# ----------------------------------------------------------------------------- discovery
def parse_extra_model_paths(yaml_path: Path, base_dir: Path) -> dict[str, list[Path]]:
    """Read a ComfyUI extra_model_paths.yaml (the simple dialect ComfyUI ships)."""
    out: dict[str, list[Path]] = {}
    base: Path | None = None
    try:
        lines = yaml_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return out
    for raw in lines:
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip() or ":" not in line:
            continue
        key, _, val = line.strip().partition(":")
        key, val = key.strip(), val.strip().strip("'\"")
        if not val:  # section header, e.g. "comfyui:"
            base = None
            continue
        if key == "base_path":
            p = Path(os.path.expandvars(os.path.expanduser(val)))
            base = p if p.is_absolute() else (base_dir / p)
            continue
        if key in ("is_default", "download_model_base", "cache_dir", "output_dir", "input_dir"):
            continue
        p = Path(os.path.expandvars(os.path.expanduser(val)))
        if not p.is_absolute():
            p = (base or base_dir) / p
        cat = CATEGORY_MAP.get(key.lower(), key.lower())
        out.setdefault(cat, []).append(p)
    return out


def discover_comfyui() -> list[Path]:
    """Likely ComfyUI install dirs on this machine (Linux/macOS/Windows)."""
    home = Path.home()
    cands: list[Path] = []
    env = os.environ.get("COMFYUI_DIR")
    if env:
        cands.append(Path(os.path.expanduser(env)))
    for n in ("ComfyUI", "comfyui", "ComfyUI_windows_portable/ComfyUI", "ComfyUI_windows_portable",
              "ComfyUI_portable/ComfyUI", "ComfyUI_linux_portable/ComfyUI", "Documents/ComfyUI",
              "Apps/ComfyUI", "Applications/ComfyUI", "ai/ComfyUI", "Projects/ComfyUI",
              "projects/ComfyUI", "src/ComfyUI", "dev/ComfyUI", "AppData/Roaming/ComfyUI",
              ".config/ComfyUI"):
        cands.append(home / n)
    for pat in ("ComfyUI-*", "ComfyUI_*", "comfyui-*"):
        cands.extend(sorted(home.glob(pat)))
    for base in ("/opt", "/app", "/srv", "/mnt", "/media", "/run/media", "/data"):
        p = Path(base)
        if p.is_dir():
            for d in sorted(p.glob("*"))[:100]:
                cands.extend([d / "ComfyUI", d / "comfyui", d / "ComfyUI" / "ComfyUI"])
    if os.name == "nt":
        cands += [Path("C:/ComfyUI"), Path("D:/ComfyUI"),
                  Path("C:/ComfyUI_windows_portable/ComfyUI"), Path("D:/ComfyUI_windows_portable/ComfyUI")]
    out: list[Path] = []
    seen: set[str] = set()
    for c in cands:
        try:
            if c.is_dir() and (c / "models").is_dir() and str(c.resolve()) not in seen:
                seen.add(str(c.resolve()))
                out.append(c)
        except OSError:
            continue
    return out


def model_roots(install: Path) -> list[Path]:
    """models/ dirs implied by an install path (also accepts a portable wrapper dir)."""
    roots: list[Path] = []
    for c in (install / "models", install / "ComfyUI" / "models", install):
        if c.is_dir() and c.name == "models":
            roots.append(c)
    return roots


def build_sources(args):
    """Return (install dirs, {category: [dirs]}, extra yaml files used)."""
    installs: list[Path] = []
    cats: dict[str, list[Path]] = {}
    yamls: list[Path] = []
    raw = [Path(os.path.expanduser(p)) for p in (args.comfyui or [])]
    if not raw and not args.scan:
        raw = discover_comfyui()
    for r in raw:
        if not r.is_dir():
            continue
        installs.append(r)
        for mroot in model_roots(r):
            adds = [d for d in sorted(mroot.iterdir()) if d.is_dir()]
            for d in adds:
                cats.setdefault(CATEGORY_MAP.get(d.name.lower(), d.name.lower()), []).append(d)
        for y in (r / "extra_model_paths.yaml", r / "ComfyUI" / "extra_model_paths.yaml"):
            if y.is_file():
                yamls.append(y)
                for cat, paths in parse_extra_model_paths(y, r).items():
                    cats.setdefault(cat, []).extend(paths)
    for s in (args.scan or []):
        s = Path(os.path.expanduser(s))
        if not s.is_dir():
            continue
        if (s / "models").is_dir():
            installs.append(s)
            for d in sorted((s / "models").iterdir()):
                if d.is_dir():
                    cats.setdefault(CATEGORY_MAP.get(d.name.lower(), d.name.lower()), []).append(d)
        elif s.name == "models":
            for d in sorted(s.iterdir()):
                if d.is_dir():
                    cats.setdefault(CATEGORY_MAP.get(d.name.lower(), d.name.lower()), []).append(d)
        else:
            cats.setdefault("unclassified", []).append(s)
    return installs, cats, yamls


def scan_models(cats: dict[str, list[Path]], vram_gb: float):
    files: list[dict] = []
    partials: list[Path] = []
    seen: set[str] = set()
    for cat, dirs in cats.items():
        for d in dirs:
            if not d.is_dir():
                continue
            for root, _dirs, fnames in os.walk(d):
                for fn in sorted(fnames):
                    p = Path(root) / fn
                    low = fn.lower()
                    if low.endswith(PARTIAL_EXTS):
                        partials.append(p)
                        continue
                    if p.suffix.lower() not in MODEL_EXTS:
                        continue
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    if st.st_size < 1_000_000:
                        continue
                    rp = str(p.resolve())
                    if rp in seen:
                        continue
                    seen.add(rp)
                    size_gb = st.st_size / 1024 ** 3
                    fam = family_of(fn)
                    files.append({
                        "path": str(p), "name": fn, "category": cat, "size": st.st_size,
                        "size_gb": round(size_gb, 2), "family": fam,
                        "fit": fit_label(size_gb, vram_gb), "mtime": st.st_mtime,
                    })
    files.sort(key=lambda f: -f["size"])
    return files, partials


def find_duplicates(files: list[dict], chunk: int = 1 << 20) -> list[list[dict]]:
    """Group files by (size, md5 of first+last 1 MiB)."""
    groups: dict[tuple, list[dict]] = {}
    for f in files:
        try:
            h = hashlib.md5()
            with open(f["path"], "rb") as fh:
                h.update(fh.read(chunk))
                try:
                    fh.seek(-chunk, os.SEEK_END)
                    h.update(fh.read(chunk))
                except OSError:
                    pass
            key = (f["size"], h.hexdigest())
        except OSError:
            continue
        groups.setdefault(key, []).append(f)
    return [g for g in groups.values() if len(g) > 1]


# ----------------------------------------------------------------------------- report
def section(title: str) -> None:
    print(f"\n\033[1m{title}\033[0m" if sys.stdout.isatty() else f"\n{title}")
    print("-" * max(8, len(title)))


def catalog_for(catalog: dict) -> dict[str, dict]:
    m: dict[str, dict] = {}
    for e in catalog.get("models", []):
        for fam in e.get("family", []):
            m[fam] = e
    return m


def cmd_dirs(args) -> int:
    installs, cats, yamls = build_sources(args)
    print("ComfyUI installs found:" if installs else "No ComfyUI install found (pass --comfyui DIR or --scan DIR).")
    for i in installs:
        print(f"  {i}")
        for r in model_roots(i):
            print(f"    models: {r}")
    for y in yamls:
        print(f"  extra_model_paths: {y}")
    if cats:
        print("\nCategory dirs:")
        for cat, dirs in sorted(cats.items()):
            for d in dirs:
                print(f"  {cat:18s} {d}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ComfyUI model inventory + best-for-16GB recommendations")
    ap.add_argument("--comfyui", action="append", help="ComfyUI install dir (repeatable; default: auto-discover)")
    ap.add_argument("--scan", action="append", help="extra root to scan for model files (repeatable)")
    ap.add_argument("--vram", type=float, default=16.0, help="GPU VRAM in GB (default 16 = RTX 5060 Ti 16 GB)")
    ap.add_argument("--top", type=int, default=25, help="rows in the biggest-files table (default 25)")
    ap.add_argument("--json", metavar="OUT", help="also write a JSON report to OUT")
    ap.add_argument("--download", metavar="NAME|best",
                    help="download a missing catalogue model via the 'hf' CLI (default placement: models/<category>)")
    ap.add_argument("--into", metavar="DIR",
                    help="ComfyUI models root for --download (default: first install found)")
    ap.add_argument("--comfyui-dirs", action="store_true", help="only list discovered dirs")
    ap.add_argument("--catalog", default=str(CATALOG_PATH), help="catalogue JSON (default comfyui-models.json)")
    args = ap.parse_args(argv)

    if args.comfyui_dirs:
        return cmd_dirs(args)

    catalog = load_catalog() if Path(args.catalog) == CATALOG_PATH else json.loads(Path(args.catalog).read_text())
    catmap = catalog_for(catalog)
    installs, cats, yamls = build_sources(args)
    files, partials = scan_models(cats, args.vram)

    print(f"ComfyUI model scan — target GPU {args.vram:.0f} GB")
    print("=" * 64)
    if installs:
        print("ComfyUI installs:")
        for i in installs:
            n = sum(1 for f in files if f["path"].startswith(str(i)))
            sz = sum(f["size"] for f in files if f["path"].startswith(str(i)))
            print(f"  {i}  ({n} models, {human(sz)})")
    else:
        print("No ComfyUI install auto-discovered. Pass --comfyui PATH and/or --scan PATH.")
    for y in yamls:
        print(f"  extra_model_paths: {y}")
    print(f"\n{len(files)} model files, {human(sum(f['size'] for f in files))} total")

    if not files and not partials:
        print("\nNothing to report. Try:  python3 scripts/comfyui-models.py --scan /path/to/models")
        if not args.download:
            return 0

    # -- by category
    section("By category")
    bycat: dict[str, list[dict]] = {}
    for f in files:
        bycat.setdefault(f["category"], []).append(f)
    for cat in sorted(bycat, key=lambda c: -sum(x["size"] for x in bycat[c])):
        fs = bycat[cat]
        print(f"  {cat:18s} {len(fs):3d} files  {human(sum(x['size'] for x in fs)):>10s}")

    # -- biggest files
    section(f"Biggest files (top {args.top})")
    print(f"  {'size':>10s}  {'category':16s} {'fit':8s} {'family':16s} name")
    for f in files[:args.top]:
        print(f"  {human(f['size']):>10s}  {f['category']:16s} {f['fit']:8s} {f['family']:16s} {f['name']}")

    # -- fit summary
    section(f"Fit on {args.vram:.0f} GB (per weights file; text encoders load separately)")
    counts: dict[str, int] = {}
    for f in files:
        counts[f["fit"]] = counts.get(f["fit"], 0) + 1
    print("  " + "   ".join(f"{k}: {counts.get(k, 0)}" for k in ("fits", "tight", "offload", "too big")))
    heavy = [f for f in files if f["fit"] in ("offload", "too big")]
    if heavy:
        print("  Needs a smaller quant / offload to run on this card:")
        for f in heavy[:12]:
            print(f"    {human(f['size']):>10s}  {f['family']:16s} {f['name']}")

    # -- families
    section("Model families installed")
    fams: dict[str, list[dict]] = {}
    for f in files:
        fams.setdefault(f["family"], []).append(f)
    for fam in sorted(fams, key=lambda k: -sum(x["size"] for x in fams[k])):
        fs = fams[fam]
        c = catmap.get(fam) or catmap.get(FAMILY_ALIASES.get(fam, ""), None)
        note = ""
        if c:
            note = f"  catalog: {c['name']} (peak {c.get('peak_vram_gb') if c.get('peak_vram_gb') is not None else '—'} GB, {c['fit_16gb']})"
        print(f"  {fam:18s} {len(fs):3d} files  {human(sum(x['size'] for x in fs)):>10s}{note}")

    # -- recommendations
    section(f"Best models for the {args.vram:.0f} GB card (catalogue, ranked)")
    installed_fams = set(fams)
    print(f"  {'#':>2s}  {'model':28s} {'licence':28s} {'peak':>5s} {'download':>9s}  installed")
    for e in sorted(catalog.get("models", []), key=lambda x: x.get("rank_16gb", 99)):
        fam = e["family"][0]
        have = fam in installed_fams or any(a in installed_fams for a in FAMILY_ALIASES if FAMILY_ALIASES.get(a) == fam)
        peak = e.get("peak_vram_gb")
        peak_s = f"{peak:.1f}" if isinstance(peak, (int, float)) else "—"
        lic = (e.get("license") or "")[:28]
        print(f"  {e.get('rank_16gb', 0):2d}  {e['name'][:28]:28s} {lic:28s} {peak_s:>5s} {str(e.get('download_gb', '—')) + ' GB':>9s}  {'YES' if have else 'no'}")
    best_installed = next(
        (e for e in sorted(catalog.get("models", []), key=lambda x: x.get("rank_16gb", 99))
         if e.get("fit_16gb") != "no" and e["family"][0] in installed_fams), None)
    if best_installed:
        print(f"\n  -> Best installed pick on this {args.vram:.0f} GB card: #{best_installed.get('rank_16gb')} {best_installed['name']} "
              f"({best_installed.get('fit_16gb')} fit; {best_installed.get('why', '')[:110]})")
    else:
        print("\n  -> None of the ranked models is installed yet (see the missing list below).")

    # -- duplicates / clutter
    section("Duplicates / clutter")
    dups = find_duplicates(files)
    if dups:
        waste = sum(g[0]["size"] * (len(g) - 1) for g in dups)
        print(f"  {len(dups)} duplicate groups, ~{human(waste)} wasted")
        for g in dups[:10]:
            print(f"    {human(g[0]['size'])}  x{len(g)}: " + "  ==  ".join(x["path"] for x in g))
    else:
        print("  no duplicate files")
    # same name in different folders (not necessarily the same content)
    byname: dict[str, list[dict]] = {}
    for f in files:
        byname.setdefault(f["name"].lower(), []).append(f)
    samename = [v for v in byname.values() if len(v) > 1]
    if samename:
        print(f"  {len(samename)} file names appear in more than one place:")
        for g in samename[:10]:
            print(f"    {g[0]['name']}  ->  " + "  |  ".join(x["path"] for x in g))
    if partials:
        print(f"  {len(partials)} partial / unfinished download(s):")
        for p in partials[:10]:
            try:
                print(f"    {human(p.stat().st_size):>10s}  {p}")
            except OSError:
                print(f"    {p}")

    # -- missing recommendations
    missing = []
    for e in sorted(catalog.get("models", []), key=lambda x: x.get("rank_16gb", 99)):
        if e.get("fit_16gb") == "no":
            continue
        fam = e["family"][0]
        if fam not in installed_fams:
            missing.append(e)
    if missing:
        section("Not installed yet (fits 16 GB)")
        for e in missing:
            url = e.get("url", "")
            print(f"  {e['name']:28s} {str(e.get('download_gb', '—')):>6s} GB  {url}")
        print("\n  Put diffusion models in models/diffusion_models (or unet), text encoders in")
        print("  models/text_encoders, VAEs in models/vae, LoRAs in models/loras.")

    # --download: fetch a missing catalogue model into a ComfyUI models root
    if args.download:
        models_root = Path(os.path.expanduser(args.into)) if args.into else None
        if models_root is None:
            for i in installs:
                for r in model_roots(i):
                    models_root = r
                    break
                if models_root:
                    break
        target = args.download.strip()
        if target.lower() == "best":
            cands = [e for e in sorted(catalog.get("models", []), key=lambda x: x.get("rank_16gb", 99))
                     if e.get("fit_16gb") != "no" and e["family"][0] not in installed_fams]
            if not cands:
                print("\nNo missing model with a catalogue repo id found (try --download <name>).")
                return 0
            entry = cands[0]
        else:
            entry = next((e for e in catalog.get("models", [])
                          if target.lower() in (e["name"].lower(), e["id"].lower())), None)
            if not entry:
                print(f"\nNo catalogue entry matches '{target}'.")
                return 2
        repo = entry.get("repo") or repo_id(entry.get("url"))
        if not repo:
            print(f"\n{entry['name']} has no Hugging Face repo id in the catalogue — use its page: "
                  f"{entry.get('url', '')}")
            return 2
        print(f"\nDownloading {entry['name']} ({entry.get('download_gb', '—')} GB) from {repo} ...")
        tmp = Path(tempfile.mkdtemp(prefix="hf-dl-"))
        if not hf_download(repo, tmp):
            print(f"\nDownload failed; nothing placed (tmp kept at {tmp})")
            return 2
        if models_root is None:
            print(f"\nDownloaded into {tmp} — no ComfyUI models root found; pass --into /path/to/ComfyUI/models")
            return 0
        print(f"\nPlacing into {models_root} ...")
        for p in place_files(tmp, entry.get("files"), models_root, entry):
            print("  placed:", p)
        print(f"\nDone: {entry['name']}. Restart ComfyUI and reload the workflow.")
        return 0

    if args.json:
        out = {
            "target": {"vram_gb": args.vram},
            "installs": [str(i) for i in installs],
            "extra_model_paths": [str(y) for y in yamls],
            "files": files,
            "duplicates": dups,
            "partials": [str(p) for p in partials],
            "families": {k: len(v) for k, v in fams.items()},
            "missing_recommended": [e["id"] for e in missing],
        }
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nJSON report -> {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
