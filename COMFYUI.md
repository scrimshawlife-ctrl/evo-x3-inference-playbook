# ComfyUI on the RTX 5060 Ti 16 GB — the eGPU's day job

> Policy for this box: **the RTX 5060 Ti 16 GB is ComfyUI's card; the Radeon 8060S (128 GB) is the LLM's card.** See `EGPU-5060TI.md` §3.5 for the Ollama pinning and the `--mode rpc` guard that enforces it.

Numbers below are **community-reported** (sources at the bottom), checked December 2026 — *not measured on your box*.

---

## 1. Launching ComfyUI on the eGPU

```bash
# 1) one-time: PyTorch built for CUDA 13 (cu130) — the int8 ops Qwen-Image-2.1 needs are
#    dramatically faster with it (a 16 GB 5060 Ti report went from 234–330 s to 75 s/img)
python3 -m venv ~/ComfyUI/.venv && source ~/ComfyUI/.venv/bin/activate
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r ~/ComfyUI/requirements.txt

# 2) run it — pin the process to the NVIDIA card, never the AMD iGPU
cd ~/ComfyUI
CUDA_VISIBLE_DEVICES=0 python main.py --listen 127.0.0.1 --port 8188
```

- `CUDA_VISIBLE_DEVICES=0` (or the GPU UUID from `nvidia-smi -L`) — ComfyUI only ever sees the 5060 Ti; the AMD iGPU is invisible to CUDA.
- **Verified on EVO-X3 WSL2 (2026-12-20):** `PyTorch 2.15.0+cu132` + `triton 3.9.0` + `sageattention 1.0.6` (`sageattn` FP16 kernel verified on `sm_120`); launch with `--use-sage-attention` and `TRITON_DEFAULT_FP_FUSION=1`. Installed 16 GB set: `#3 Qwen-Image-2.1 Turbo` (`qwen_image_2.1_turbo_int8_convrot` + `qwen3vl_8b_w4a8` + `qwen_image_2.1_vae_bf16`), `#4 FLUX.2 [klein] 4B`, `#9 SDXL`, with 0 duplicates and 0 oversized files.
- The LLM stack (Ollama on the 8060S, or `scripts/egpu-rpc-up.sh --mode igpu`) can run **at the same time** — separate memory pools, only the OCuLink link and CPU are shared. Don't start `--mode rpc` while ComfyUI holds the GPU (the script checks and refuses).
- If a big model overflows: try `--lowvram` (more offload, slower) and keep 32 GB+ of system RAM free for the overflow. `--high-ram` keeps the text encoder pinned in RAM instead of re-reading it from disk every run.
- If ComfyUI says the GPU is busy or OOM: `nvidia-smi` shows what holds the 16 GB.

---

## 2. Which models to run (16 GB VRAM, December 2026)

The scanner (`scripts/comfyui-models.py`, §3) reads this ranked list from `comfyui-models.json`.

| # | Model | Licence | Template peak | Download | On 16 GB | Why |
|---|---|---|---|---|---|---|
| 1 | **Ming-Image-0.2-Design** | MIT | — (sequential) | 19.0 GB | int8 6.2 GB + w4a8 text encoder 12.8 GB → loads one at a time | **Best quality**: Elo 1094, #1 open-weights; the only top-5 model that's commercial-friendly |
| 2 | **FLUX 3 Image Klein** (5.6B) | FLUX Kommunity (thresholds) | 6.7 GB | 17.8 GB | peaks 11.2–15.3 GiB measured on a 5060 Ti 16 GB | The 16 GB daily driver: **6.0 s** per 1024² image (16 steps, INT8, upsampler off), T2I + editing |
| 3 | **Qwen-Image-2.1** (7B + 8B encoder) | Qwen Research (non-commercial) | 9.5 GB | 26.8 GB | measured: 1760×2368, 20 steps → **75 s** on a 5060 Ti 16 GB / 32 GB RAM (cu130) | Best text rendering + instruction editing; native 2K; Turbo 8 steps (same memory, less time) |
| 4 | **FLUX.2 klein 4B** | Apache-2.0 | 8.0 GB | 12.5 GB | comfortable | 4-step, fast, commercial use allowed (klein 9B is ~22 GB peak — not 16 GB) |
| 5 | **Z-Image-Turbo** (6B) | Apache-2.0 | 12.7 GB | 20.7 GB | tight (~3 GB left) | Photoreal fine-tune family; 8–9 steps |
| 6 | **MOSS-Image** (SFT) | Apache-2.0 | 7.3 GB | 13.0 GB | comfortable | Apache-2.0 mid-size |
| 7 | **Fibo 2.0 (Dev)** | non-commercial | 9.4 GB | 27.0 GB | fits | Shares ranks 3–5 on AA Elo with Qwen-Image-2.1 / FLUX 3 Klein |
| 8 | **Anima** | non-commercial | 4.4 GB | 5.6 GB | lots of headroom | Anime / illustration |
| 9 | **SDXL** (Illustrious, Juggernaut XL Ragnarok) | checkpoint-specific | 8.0 GB | ~6.5 GB | comfortable | Keep one for the LoRA / ControlNet / upscaler ecosystem and anime |
| 10 | SD 1.5 (Realistic Vision V6.0) | OpenRAIL-M | 2.5 GB | 2.0 GB | trivial | Fallback only |
| 11 | Qwen-Image-Edit-2511 | Apache-2.0 | **20.8 GB** | 30.2 GB | ✗ needs 24 GB | Use Qwen-Image-2.1's editing or FLUX 3 Klein instead |
| 12 | HunyuanVideo 1.5 | territory limits | **19.2 GB** | 29.0 GB | ✗ needs 24 GB | Video on 16 GB is a different (smaller) model |
| 13 | H3-Image (33.1B) | MiniMax community | — | 135 GB | ✗ | 68.65 + 66.7 GB — not even on a 128 GB Spark |
| 14 | FLUX.2 [dev] (32B) | non-commercial | ~20 GB (4-bit NF4) | 21 GB | ✗ | BF16 needs >80 GB; the 4-bit build is ~20 GB |

**Suggested set for the 16 GB card:** FLUX 3 Image Klein (speed, everyday), Qwen-Image-2.1 (text + editing, int8 files), Ming-Image-0.2-Design (top quality, MIT) and one SDXL/Illustrious (LoRA ecosystem). Add Z-Image-Turbo if photoreal stills are the goal and you can live with a tight fit.

### The files that matter for Qwen-Image-2.1 (int8 route)

| File | Size | Where it goes |
|---|---|---|
| `qwen_image_2.1_int8_convrot.safetensors` | 7.26 GB | `models/diffusion_models/` |
| `qwen3vl_8b_int8_convrot.safetensors` (or `qwen3vl_8b_w4a8.safetensors`, 6.31 GB for less RAM) | 9.35 GB | `models/text_encoders/` |
| `qwen_image_2.1_vae_bf16.safetensors` | 0.68 GB | `models/vae/` |

Skip the **prompt enhancer** (a separate 9B model: int8 9.47 GB / w4a8 6.72 GB) — templates start with `refine_prompt` off. Stay at 1024×1024 (not 2048²) and use the **Turbo** template (8 steps) for speed.

---

## 3. Taming the mess: `scripts/comfyui-models.py`

Your models live in several places (ComfyUI install, a shared disk, a second machine, half-finished downloads). This scanner finds them all, tells you what you have, what fits 16 GB, what's duplicated, and what the best missing pick is.

```bash
python3 scripts/comfyui-models.py                                  # auto-discover ComfyUI dirs + report
python3 scripts/comfyui-models.py --comfyui ~/ComfyUI --scan /mnt/models   # explicit locations
python3 scripts/comfyui-models.py --comfyui-dirs                   # just show the dirs it would scan
python3 scripts/comfyui-models.py --json ~/comfyui-report.json     # machine-readable
```

It reads:
- `COMFYUI_DIR` env var, or common installs: `~/ComfyUI`, `~/comfyui`, `~/ComfyUI-*`, `~/ComfyUI_windows_portable/ComfyUI`, `~/Documents/ComfyUI`, `~/Apps/ComfyUI`, `/opt/ComfyUI`, `/mnt/*`, `/media/*`, `/data/*` … (plus `C:/ComfyUI`, `D:/ComfyUI` on Windows).
- every `extra_model_paths.yaml` in an install (so a shared model store on another disk is picked up).
- `--scan DIR` for anything else: a models folder, a ComfyUI dir, or a plain directory of downloads.

What the report gives you:
1. **Installs + category totals** — where the GB are (`checkpoints`, `diffusion_models`, `text_encoders`, `vae`, `loras`, `controlnet`, …).
2. **Biggest files with a fit label** for the 16 GB card: `fits` (≤75 % of VRAM), `tight` (75–94 %), `offload` (94–112 %), `too big` — per weights file (text encoders load separately, so per-file is the right unit).
3. **Families installed** (FLUX 3, Qwen-Image-2.1, SDXL, …) mapped to the catalogue.
4. **Best models, ranked** with `installed YES/no` — so you see immediately that you own #2 and #5 but not #1.
5. **Duplicates / clutter** — same file (size + md5 of first/last 1 MiB) in two places (~GB wasted), same file name in several folders, `.part` / `.crdownload` leftovers.
6. **Not installed yet** — the best missing picks for 16 GB with their Hugging Face pages.

The catalogue (`comfyui-models.json`) is plain JSON: add your own entries or update the numbers when new models land (fields: `family`, `peak_vram_gb`, `download_gb`, `fit_16gb`, `license`, `url`, `rank_16gb`). `scripts/comfyui-models.py` matches families from file names (`FAMILY_PATTERNS`) — edit those regexes if a new naming scheme appears.

### 3.1 Downloading a missing pick (optional)

`--download` pulls a catalogue model with the `hf` CLI and files it into the right ComfyUI folders:

```bash
python3 scripts/comfyui-models.py --download Qwen-Image-2.1 --comfyui ~/ComfyUI --into ~/ComfyUI/models
python3 scripts/comfyui-models.py --download best --comfyui ~/ComfyUI --into ~/ComfyUI/models   # top missing 16 GB pick (Ming on this card)
```

The three Qwen files land in `models/{diffusion_models,text_encoders,vae}` from the catalogue's file list; models without a per-file list land in `models/diffusion_models/` with a note to move any text encoder/VAE. Nothing is deleted. Needs `pip install -U 'huggingface_hub[cli]'` and HF auth for gated repos.

**One shared store, no mess:** put the weights in one folder (e.g. `/mnt/models/{diffusion_models,text_encoders,vae,loras}`) and point every ComfyUI at it in `extra_model_paths.yaml`:

```yaml
shared:
    base_path: /mnt/models
    diffusion_models: diffusion_models
    text_encoders: text_encoders
    vae: vae
    loras: loras
    checkpoints: checkpoints
```

then move/delete the duplicates the scanner reports (it prints the paths). The scanner doesn't delete anything by itself — by design.

---

## Sources

- gpuwerk — *Best local image generation models in December 2026: VRAM, speed and licenses* (AA Elo, file-size table, 5060 Ti timings): <https://gpuwerk.com/blog/local-image-generation-models/>
- nodegrove — *ComfyUI VRAM requirements for every current image and video model* (template peak, download, smallest card): <https://nodegrove.io/create>
- comfyuimodels.com — *Run Qwen Image 2.1 on low VRAM* (RTX 5060 Ti 16 GB report, file table, settings): <https://comfyuimodels.com/qwen-image-2-1/low-vram>
- insiderllm — *SDXL vs SD 1.5 vs Flux vs Z-Image* (Dec 2026): <https://insiderllm.com/guides/>
- FLUX 3 Image Klein on a 16 GB RTX 5060 Ti (ComputingForGeeks, 2026-10-24): <https://computingforgeeks.com/flux-3-klein-comfyui/>
- Ming-Image-0.2-Design: <https://huggingface.co/inclusionAI/Ming-Image-0.2-Design> · ComfyUI wiki: <https://comfyui-wiki.com/en/models/ming-image/ming-image-0.2-design>
- Qwen-Image-2.1: <https://huggingface.co/Qwen/Qwen-Image-2.1>
