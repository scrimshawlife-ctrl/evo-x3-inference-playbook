# Changelog

All notable changes to this playbook. Dates are UTC. Format loosely follows [Keep a Changelog](https://keepachangelog.com/).

## [1.9.0] — 2026-12-20

### Verified on EVO-X3
- **MTP sweep on `qwen4:35b-a3b` (Ollama `0.40.25`, Windows 11 Vulkan `GPU1` Radeon 8060S):** logged in `results.tsv` — `draft=0` 59.5 tok/s median → **`draft=1` 68.7 tok/s median (71.1 tok/s peak, +15.5%)** → `draft=2` 57.9 tok/s median (70.1 peak). Added `qwen4-35b-fast` (`num_ctx 32768`, `draft_num_predict 1`).
- **`selfforge-35b` tuned (`RENDERER/PARSER qwen4`, `num_ctx 32768`, `OLLAMA_KEEP_ALIVE=60m`):** verified `59.7 tok/s` median decode, `1,036.3 tok/s` prompt, `TTFT 0.06–0.08 s`, `59m` keep-alive resident in `100% GPU`.
- **`llama-server` `b13559` (Windows Vulkan + `--spec-type ngram-mod`):** verified `57.6 tok/s` warm on `SelfForge-35B-Gen6` at `32K` ctx (`4` slots) on Radeon 8060S.
- **ComfyUI (WSL2 RTX 5060 Ti `sm_120`):** verified `sageattention 1.0.6` on `PyTorch 2.15.0+cu132` + `triton 3.9.0` (`--use-sage-attention`), installed `#3 Qwen-Image-2.1 Turbo` (int8 + w4a8 + bf16 VAE).

## [1.8.0] — 2026-12-20

### Verified on EVO-X3 (Windows 11 + WSL2)
- Logged the first hardware-verified baseline rows in `results.tsv` (`Ollama 0.40.25` on Windows 11 Vulkan `GPU1` AMD Radeon 8060S, `111.6 GiB` visible, `SelfForge-35B-Gen6-Q4_K_M`, `draft_num_predict=0`, `num_ctx=4096`): **60.1 tok/s median decode** (`59.2–61.3`), **837.8 tok/s median prompt** (`794.2–922.2`), `0.07–0.09 s` TTFT, `100% GPU` while the RTX 5060 Ti stayed untouched (`2,505 MiB / 16,311 MiB`).
- Documented the **Windows 11 + WSL2 split architecture** in `EGPU-5060TI.md`: Windows Ollama pinned to `GPU1` (8060S Vulkan) + dynamic WSL2 `localhost:11434` bridge, while WSL2 ComfyUI (`PyTorch 2.15.0+cu132`) owns `CUDA_VISIBLE_DEVICES=0` (RTX 5060 Ti).
- Documented the **Gen-6 MTP finding** in `MODEL-selfforge-35b.md` and `TROUBLESHOOTING.md`: `SelfForge-35B-Gen6-Q4_K_M.gguf` omits the Qwen4 `nextn` MTP tensors (`draft_num_predict > 0` triggers `GGML_ASSERT ... MTP block missing`), and raw GGUF import requires `RENDERER qwen4`, `PARSER qwen4`, and `PARAMETER draft_num_predict 0`.

### Added
- `scripts/comfyui-models.py --download NAME|best [--into DIR]` — downloads a missing catalogue model with the `hf` CLI (repo id stored in `comfyui-models.json`) and places it correctly: Qwen-Image-2.1's diffusion/text-encoder/VAE files into `models/{diffusion_models,text_encoders,vae}` per its file list; other models land in `models/diffusion_models/` with a note. `--download best` picks the top 16 GB model you don't have (Ming on this card). Tested with a stubbed `hf` CLI (both paths + exit 2 for unknown names).
- `repo` fields for Ming-Image-0.2-Design, FLUX 3 Image Klein and Qwen-Image-2.1 in `comfyui-models.json`.
- `COMFYUI.md` §3.1 usage; README one-liner for downloading the top missing pick.

## [1.7.0] — 2026-12-20

### Added
- `COMFYUI.md` — ComfyUI on the RTX 5060 Ti 16 GB: cu130 launch with `CUDA_VISIBLE_DEVICES=0`, `--lowvram`/`--high-ram` notes, the **best models for 16 GB (Dec 2026)** table (Ming-Image-0.2-Design, FLUX 3 Image Klein, Qwen-Image-2.1, FLUX.2 klein 4B, Z-Image-Turbo, MOSS-Image, Fibo 2.0, Anima, SDXL/SD 1.5; what does *not* fit), Qwen-Image-2.1 int8 file list, and a shared-store `extra_model_paths.yaml` recipe.
- `scripts/comfyui-models.py` — stdlib-only ComfyUI scanner: auto-discovers installs (`COMFYUI_DIR`, common paths, `extra_model_paths.yaml`, `--scan` roots), inventories by category, labels every file for the 16 GB card (`fits`/`tight`/`offload`/`too big`), groups model families, ranks the catalogue with `installed YES/no`, finds duplicate files (size + first/last-1 MiB md5), duplicate names and `.part` leftovers, and lists the best missing picks. `--json` report, `--comfyui-dirs`, `--vram`, `--top`.
- `comfyui-models.json` — curated catalogue (14 models: licence, peak VRAM, download, 16 GB fit, rank, links).
- `MODEL`/`README`/`EGPU` links; `make check` validates the catalogue and compiles the new script.

## [1.6.0] — 2026-12-20

### Added
- `scripts/egpu-rpc-up.sh` — starts the llama.cpp stack with `--mode igpu` (default: 8060S only, eGPU untouched) or `--mode rpc` (8060S + RTX 5060 Ti over llama.cpp RPC, `-ts`/`--ctx`/`--kv`/`--spec` options, `--dry-run`). In `rpc` mode it **refuses to start while the 5060 Ti is in use** (`nvidia-smi` > 512 MiB, i.e. ComfyUI) unless `--force`.
- `scripts/egpu-rpc-down.sh` — stops the llama-server / rpc-server recorded in `.run/`.
- `scripts/ollama-pin-igpu.sh` — reads `vulkaninfo --summary` and prints the Ollama systemd drop-in that pins Ollama to the Radeon 8060S (`CUDA_VISIBLE_DEVICES=-1`, `GGML_VK_VISIBLE_DEVICES=<iGPU>`), keeping the eGPU for ComfyUI.
- `EGPU-5060TI.md` §3.5 — the "reserve the eGPU for ComfyUI" policy; `MODEL-selfforge-35b.md` §3.2 env block now includes `CUDA_VISIBLE_DEVICES=-1` and `GGML_VK_VISIBLE_DEVICES`; `verify_ollama.sh` checks `CUDA_VISIBLE_DEVICES=-1`.

## [1.5.0] — 2026-12-20

### Added
- `EGPU-5060TI.md` — the **RTX 5060 Ti 16 GB on OCuLink** playbook: card specs (GB206, sm_120, 448 GB/s, 16 GB), the measured **llama.cpp RPC** dual-GPU results from HawgAuto/strix-halo-egpu-rpc-guide (Qwen3.6-27B Q4_K_M 262k: 502 vs 278 prompt tok/s, 24.2 vs 19.5 decode tok/s; forward `-ts 1,1`, q8 KV, MTP, batch, `-ts` table, ROCmFP4 caveat), what it means for SelfForge-35B (unmeasured at 35.5 GB; try `-ts 1,3`/`1,2`), Ollama limits (one device at a time), and the library's sm_120 / RTX 5070-class technique notes.
- README: eGPU row in the hardware table, dual-pool ceiling note, quick-start pointer, TOC link; `AGENTS.md` / `MODEL` / `ROADMAP` updated.

## [1.4.1] — 2026-12-20

### Fixed
- `scripts/bench_ollama.py` was stored 644 in git; the new CI "executable bits" step caught it. Now 100755.
- CI is green on GitHub-hosted runners after the repo was made public (private-repo Actions minutes were blocked by the account billing state); run [50631965020](https://github.com/scrimshawlife-ctrl/evo-x3-inference-playbook/actions/runs/50631965020).
- Repository is now **public**.

## [1.4.0] — 2026-12-20

### Added
- `.github/workflows/check.yml` — CI on push / PR / manual: runs `make check` and verifies the scripts keep their executable bits.
- `scripts/check_links.py` — checks every relative markdown link and GitHub-style `#anchor` in the repo (no broken TOC anchors).
- `make check` now also validates `techniques.json` and runs the link checker.

## [1.3.0] — 2026-12-20

### Added
- `TROUBLESHOOTING.md` — symptom → cause → fix for Ollama + Vulkan + Qwen4/SelfForge (CPU fallback, `qwen4_moe` unsupported, `Failed to allocate pinned memory`, draft-depth, KV cache, GTT, tool calls, etc.).
- `scripts/bench_ollama.py` — stdlib benchmark harness for Ollama `/api/chat`: `draft_num_predict` sweep, decode/prompt tok/s, TTFT, appends rows to `results.tsv`. Tested against a local mock of the Ollama API.
- `scripts/verify_ollama.sh` — read-only check that Ollama is on Vulkan/RADV and the model is 100 % GPU.
- `Makefile` — `make check`, `make bench`, `make verify`.
- `ROADMAP.md` — gap review + upgrade backlog for this playbook.
- `CHANGELOG.md` — this file.
- README: table of contents, status legend, "Refresh this playbook" section (§7).

### Fixed
- README and `MODEL-selfforge-35b.md` no longer use absolute `/workspace/...` paths (repo-relative commands only).
- "Assumed newest Ollama" wording now names 0.40.25, whose llama.cpp bump is b13494 (the Qwen4-MoE-capable tag).

## [1.2.0] — 2026-12-20

### Added
- `UPGRADES.md` — hardware (OCuLink eGPU, second M.2, RAM limits, Gorgon/Medusa Halo) and software upgrade research as of 2026-12-20.
- `NOTICE.md` and MIT `LICENSE`.

## [1.1.0] — 2026-12-20

### Added
- `MODEL-selfforge-35b.md` — Qwen4-35B-A3B architecture, SelfForge-35B file sizes, **Ollama + Vulkan** setup (Modelfile, `draft_num_predict`, f16 KV), llama.cpp alternative, Qwen4-specific technique table.
- `techniques.json` extended with Qwen4-specific techniques (34 total).

### Changed
- Ollama ≥ 0.40.21 requirement; Vulkan env (`OLLAMA_VULKAN=1`, `OLLAMA_IGPU_ENABLE=1`, `HIP_VISIBLE_DEVICES=-1`, `AMD_VULKAN_ICD=RADV`).

## [1.0.0] — 2026-12-20

### Added
- Initial playbook: EVO-X3 hardware profile, Inference Techniques subset for `gfx1151`, engine shortlist, Strata setup, benchmark protocol, `scripts/preflight.sh`, `scripts/query_lib.py`, `results.tsv`, `AGENTS.md`.
