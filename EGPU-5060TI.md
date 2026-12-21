# The RTX 5060 Ti 16 GB eGPU + Strix Halo — dual-GPU playbook

You have an **NVIDIA GeForce RTX 5060 Ti 16 GB** on the EVO-X3's rear **OCuLink** port. This page covers what the card is good for, how to combine it with the 128 GB Radeon 8060S, and the one measured guide that matches this hardware exactly.

> Same rule as everywhere in this repo: numbers are **community-reported** (cited) unless they say *verified*. Nothing here was measured on your box yet.

---

## 1. What the card is

| | RTX 5060 Ti 16 GB | Radeon 8060S (iGPU, for comparison) |
|---|---|---|
| Arch / target | Blackwell 2.0, GB206, **sm_120** | RDNA 3.5, `gfx1151` |
| Compute | 4,608 CUDA cores, 144 5th-gen tensor cores (FP4/FP8/INT8) | 40 CU WMMA |
| Memory | **16 GB GDDR7**, 128-bit, **448 GB/s** | 128 GB LPDDR5X-8000 unified, 256 GB/s |
| Power | 180 W TDP | shares the 140 W SoC |
| Link | **OCuLink, PCIe 4.0 x4 ≈ 7.9 GB/s** (native card is PCIe 5.0 x8) | internal |

**What that means:** the card has **1.75× the iGPU's bandwidth** (448 vs 256 GB/s) but only 16 GB of it. The iGPU has 128 GB at 256 GB/s. Neither replaces the other — the interesting question is how to split a model between them.

- **Models that fit in ≤ 16 GB** (a 9B dense at Q4/Q5, a 14B at Q4, a 27B or 35B-A3B at a 12–15 GB quant, or the Qwen3.6-27B Q4_K_M 16 GB from the guide) run **fully on the 5060 Ti** and get the card's 448 GB/s.
- **Models bigger than 16 GB** (SelfForge-35B Q4_K_M is 35.5 GB; Q8_0 is 59 GB) have to be split. On the iGPU alone that is 45–92 tok/s (see `MODEL-selfforge-35b.md`). Splitting across both is where the RPC setup below comes in.

OCuLink notes: **not hot-pluggable** (power the box off before plugging/unplugging); PCIe 4.0 x4 to the enclosure; BIOS needs *Above 4G Decoding* + *Resizable BAR* on, *CSM* off, slot at Gen4 (`UPGRADES.md`). On Linux you need the NVIDIA driver (≥ 570 for CUDA 13.x / sm_120) and CUDA toolkit 12.8+ / 13.x for the CUDA build; the iGPU keeps its ROCm stack.

---

## 2. The measured path: llama.cpp RPC across both GPUs

The one public build/test that matches your hardware — **Strix Halo (ROCm) + RTX 5060 Ti 16 GB (CUDA) over USB4/OCuLink, llama.cpp RPC** — is [HawgAuto/strix-halo-egpu-rpc-guide](https://github.com/HawgAuto/strix-halo-egpu-rpc-guide) (MIT). Reference numbers below are from its `docs/FINDINGS.md` (Ubuntu 24.04, kernel 6.17, ROCm 7.2.1, CUDA 13.3, driver 570.211.01; model **Qwen3.6-27B MTP, unsloth Q4_K_M, 16 GB**, 262k context):

| Config | Prompt tok/s (8K prompt) | Decode tok/s | Quality |
|---|---|---|---|
| ROCm-only baseline (8060S) | 278 | 19.5 | 6/6 |
| **Forward RPC, `-ts 1,1`, `-b 8192 -ub 1024`** | **502 (1.80×)** | **24.2** | 6/6 |
| Forward RPC, `-ts 1,1`, `-b 32768 -ub 1536` | 454 | 24.0 | 6/6 |
| Reverse RPC, `-b 2048 -ub 512` | 442 | **26.4** | 6/6 |

- **Forward RPC** = ROCm `llama-server` is the main server; the CUDA `rpc-server` is a worker. 50/50 split with `-ts 1,1`: 14.3 GB in CUDA VRAM + 16.8 GB in GTT. Best prompt speed; more resilient to contention (53 % TG retention vs 44 % for reverse under a concurrent ROCm model).
- **Reverse RPC** = CUDA main + ROCm `rpc-server`. Faster decode for short prompts (26.4), but auto-split floods 16 GB VRAM (95 % used), needs small batches, and is more fragile.
- **64K-in / 2K-out**: forward 243 PP / 14.9 TG vs reverse 220 / 13.2 — forward wins by 41 s wall clock.
- **Larger model** (UD-Q6_K_XL, 25 GB): ROCm-only 17.1 → forward RPC `-ts 1,3` 18.8 tok/s (**+10 %**).
- **MTP speculative decoding** (`--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.25`): **1.24× TG**.
- **KV quant is mandatory at long context on 16 GB**: `--cache-type-k q8_0 --cache-type-v q8_0` (f16 OOMs at 262k). This is the opposite of the iGPU-only Qwen4 finding — on the 16 GB card you need the quant.
- **`-ts` must be given** explicitly for forward RPC: the rpc-server reports the host's 124 GB RAM rather than 16 GB VRAM, so without `-ts` the client assigns too many layers to CUDA. Split by model size:

| Model size | `-ts` | CUDA share |
|---|---|---|
| ~14 GB | reverse RPC only | ~100 % |
| ~16 GB | `1,1` | 50 % |
| ~25 GB | `1,3` | 25 % |
| ~35 GB+ | `1,99` | ~1 % |

- **ROCmFP4 cannot cross to CUDA**: the CUDA ROCmFP4 kernels produce wrong results in forward RPC (quality 0.08, 1/6); only reverse RPC works because the ROCm side does all FP4 math. Use standard quants (Q4_K_M, Q6_K, …) for a split model.
- **Batch**: `-b 8192 -ub 1024` was the best prompt config (502 vs 454 at 32k/1536); decode is batch-insensitive.

### What this means for SelfForge-35B (Q4_K_M, 35.5 GB)

The 16 GB card cannot hold the 50 % share (`-ts 1,1` = 17.8 GB > 16 GB). Realistic splits for your model are **`-ts 1,3` (≈9 GB on the 5060 Ti) or `-ts 1,2` (≈12 GB)**, with q8 KV if you go to 128K context. The guide only measured a 25 GB model at `-ts 1,3` (+10 % TG) and a 35 GB+ model at `-ts 1,99` (~no gain) — **treat the 35.5 GB gain as unmeasured** and run the same prompt with `--rpc` on and off. Expect prompt speed to benefit most; decode less.

### Build / run (two llama.cpp trees)

```bash
# 1) ROCm + RPC (the main server), for gfx1151
cmake -S llama.cpp -B build-rocm-rpc -G Ninja -DGGML_HIP=ON -DGGML_RPC=ON \
      -DCMAKE_BUILD_TYPE=Release -DAMDGPU_TARGETS=gfx1151 \
      -DGGML_HIP_NO_VMM=ON -DLLAMA_HIP_UMA=ON
cmake --build build-rocm-rpc --target llama-server rpc-server llama-bench

# 2) CUDA + RPC (the worker)
cmake -S llama.cpp -B build-cuda-rpc -G Ninja -DGGML_CUDA=ON -DGGML_RPC=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda-rpc --target rpc-server
```

The guide cherry-picks llama.cpp **PR #24325** (`supports_op` RPC query) — needed for MoE models over RPC. Then:

```bash
# worker (CUDA) — wait for LISTEN on 50052
LD_LIBRARY_PATH="$PWD/build-cuda-rpc/bin:/usr/local/cuda-13.3/compat:/usr/local/cuda-13.3/targets/x86_64-linux/lib" \
  build-cuda-rpc/bin/rpc-server --host 127.0.0.1 --port 50052

# main (ROCm) — forward RPC, 50/50 for a ~16 GB model
HSA_OVERRIDE_GFX_VERSION=11.5.1 HSA_ENABLE_SDMA=0 \
LD_LIBRARY_PATH="$PWD/build-rocm-rpc/bin:/opt/rocm/lib:/opt/rocm/llvm/lib" \
  build-rocm-rpc/bin/llama-server -m model.gguf -c 262144 \
  --cache-type-k q8_0 --cache-type-v q8_0 -ngl 999 -fa on -b 8192 -ub 1024 \
  -t 32 --threads-batch 16 --jinja \
  --rpc 127.0.0.1:50052 -ts 1,1 --spec-type draft-mtp --spec-draft-n-max 3 \
  --host 127.0.0.1 --port 8080
```

(Exact flags/env for your CUDA/ROCm paths may differ — the guide's `docs/SETUP.md` and `docs/BUILD.md` are the source of truth. Its `recipes/` directory has `forward-rpc-ts11.sh`, `reverse-rpc.sh` and `rocm-only.sh`.)

---

## 3. What about Ollama?

**Ollama does not have an equivalent AMD + NVIDIA mixed RPC path.** It binds a model to one backend/device set per run. With a 5060 Ti present, decide which device you want and check `ollama ps`:

- **Keep the current Vulkan/iGPU path** for SelfForge-35B (35.5 GB): the env from `MODEL-selfforge-35b.md` §3.2 already pins the 8060S (`OLLAMA_VULKAN=1`, `OLLAMA_IGPU_ENABLE=1`, `HIP_VISIBLE_DEVICES=-1`, `AMD_VULKAN_ICD=RADV`). Watch out: after installing the NVIDIA driver, Ollama may also see the 5060 Ti via CUDA/Vulkan — check which device a run actually uses in `journalctl -u ollama` (`Vulkan0`/`CUDA0`) and in `ollama ps`. If the 16 GB card gets picked for a 35 GB model, it will partial-offload and be slow.
- **Use the 5060 Ti via CUDA** for models that fit in ~14–15 GB. With CUDA, Ollama needs the CUDA driver (570+) and a CUDA build; then `ollama ps` should show the NVIDIA device with 100 % GPU. On a 5060 Ti class card, community numbers: 7–8B Q4 ≈ 41–51 tok/s, 14B Q4 ≈ 31–35 tok/s, a 26B-A4B MoE ≈ 40–50 tok/s (`llamaperf`, `runaihome`).
- **If you want both GPUs on one model, use llama.cpp RPC (§2), not Ollama.**

---

## 3.5 Reserving the eGPU for ComfyUI (recommended policy for this box)

Treat the **5060 Ti as ComfyUI's card** and the **8060S as the LLM's card**. Concretely:

1. **Pin Ollama to the iGPU and hide the 5060 Ti from it.** `bash scripts/ollama-pin-igpu.sh` prints the systemd drop-in — it reads `vulkaninfo --summary`, finds the 8060S Vulkan index and fills in `GGML_VK_VISIBLE_DEVICES`. The two extra lines on top of the plain-stack env (`MODEL-selfforge-35b.md` §3.2) are:
   - `CUDA_VISIBLE_DEVICES=-1` — the NVIDIA card is invisible to Ollama's CUDA path;
   - `GGML_VK_VISIBLE_DEVICES=<iGPU index>` — only the 8060S is visible to Vulkan (without it Ollama enumerates both GPUs and may pick the 5060 Ti).
   Verify with `journalctl -u ollama | grep -i 'inference compute'` (should list only the 8060S once pinned) and `ollama ps` (100% GPU after a request).
2. **llama.cpp: `egpu-rpc-up.sh` in `--mode igpu` is the default** — llama-server on the 8060S only, the 5060 Ti is never touched. **`--mode rpc` is the explicit "borrow the eGPU" switch**: it reads `nvidia-smi --query-gpu=memory.used` and **refuses to start if more than 512 MiB is allocated on the 5060 Ti** (i.e. ComfyUI holds it), unless `--force`. `scripts/egpu-rpc-down.sh` stops it. `--dry-run` prints the exact commands first.
   ```bash
   scripts/egpu-rpc-up.sh --mode igpu --model ~/models/SelfForge-35B-Gen6-Q4_K_M.gguf   # ComfyUI-safe
   scripts/egpu-rpc-up.sh --mode rpc  --model ~/models/SelfForge-35B-Gen6-Q4_K_M.gguf --ts 1,3   # only when the card is free
   scripts/egpu-rpc-down.sh
   ```
3. **ComfyUI side**: pin its device with `CUDA_VISIBLE_DEVICES=0` (or the GPU UUID from `nvidia-smi -L`). It never sees the AMD iGPU, so it will use the 5060 Ti; `nvidia-smi` shows the VRAM.
4. **They can run together** — LLM on the 8060S (128 GB unified, 256 GB/s) and ComfyUI on the 5060 Ti (16 GB, 448 GB/s) use separate memory pools; the shared bits are the OCuLink link and the CPU. Just don't use `--mode rpc` while ComfyUI is generating (the script blocks it for you).
5. **Verified Windows 11 + WSL2 host layout (2026-12-20):** Because WSL2 exposes only the NVIDIA RTX 5060 Ti via `/dev/dxg` (no `/dev/kfd`; WSL2 Vulkan falls back to `llvmpipe`), run **Ollama natively on Windows 11** (`v0.40.25`, `OLLAMA_VULKAN=1`, `OLLAMA_IGPU_ENABLE=1`, `HIP_VISIBLE_DEVICES=-1`, `CUDA_VISIBLE_DEVICES=-1`, `GGML_VK_VISIBLE_DEVICES=1`, `OLLAMA_HOST=0.0.0.0:11434` — on Windows `vulkaninfo --summary`, `GPU0` is the RTX 5060 Ti and `GPU1` is the Radeon 8060S), bridge Windows `:11434` to WSL2 `127.0.0.1:11434` via a lightweight user systemd TCP forwarder, and run **ComfyUI inside WSL2** pinned to `CUDA_VISIBLE_DEVICES=0` (verified PyTorch `2.15.0+cu132`). Disable any WSL2 `ollama.service` so it does not claim port `11434` or the 5060 Ti.

Models and launch settings for ComfyUI itself — and the scanner that cleans up the model sprawl across disks: **[COMFYUI.md](./COMFYUI.md)**.

## 4. The library's sm_120 / RTX 5070-class notes

The Inference Techniques library has no "RTX 5060 Ti" tag; the nearest hardware tags are `RTX 5070` (12 GB, same sm_120 family) and `RTX 5070 Ti` / `RTX 5090`. The relevant entries:

| Technique | What it says for this card class |
|---|---|
| [`nvfp4-routed-experts-hybrid-engine`](https://inference-optimization.lxe.co/#technique/nvfp4-routed-experts-hybrid-engine) | NVFP4 routed experts beside GGUF layers (Strata); decode experts at **89 % of DRAM bandwidth on an RTX 5070**; quality vs Q8_0: top-1 92.09 %, KL 0.070 |
| [`adaptive-gpu-expert-cache`](https://inference-optimization.lxe.co/#technique/adaptive-gpu-expert-cache) | Treat 16 GB VRAM as a cache for routed experts over a RAM copy; **RTX 5090 + 128 GB: adaptive 7.6 vs static 12.0 tok/s prose** — adaptive loses when the cache thrashes; test before enabling |
| [`overlapped-expert-cache-swap-timing`](https://inference-optimization.lxe.co/#technique/overlapped-expert-cache-swap-timing) | Cache-swap overlap: A4000 +5.5–8.3 %, P100 +4.4 %, **RTX 5070 Windows −2.6 %**, RTX 5090 Laptop −21 % — not a default win |
| [`predictive-expert-prefetch`](https://inference-optimization.lxe.co/#technique/predictive-expert-prefetch) | Prefetching experts costs more than it saves on decode (29.3 → 25.1 tok/s with 3/layer) |
| [`prefill-expert-streaming-staging-buffers`](https://inference-optimization.lxe.co/#technique/prefill-expert-streaming-staging-buffers) | Prompt streaming through VRAM staging buffers; Strata doc claims **2,171 tok/s prompt at 32K on RTX 5070 12 GB + 64 GB DDR5** (Qwen3.8-Flash-Next Q2_0) |
| [`elastic-kv-shared-with-expert-cache`](https://inference-optimization.lxe.co/#technique/elastic-kv-shared-with-expert-cache) | `--kv-grow`: map KV on demand instead of reserving it; R9700 98.5 vs 96.3 tok/s at 196K; built for ≤ 24 GB cards like yours |
| [`low-ram-expert-modes-resident-complement`](https://inference-optimization.lxe.co/#technique/low-ram-expert-modes-resident-complement) | RAM budget modes; RTX 3060 + 32 GB: 43.26 → 50.40 tok/s with RAM-adaptive placement |
| [`interleaved-small-batch-mmvq-per-arch-tables`](https://inference-optimization.lxe.co/#technique/interleaved-small-batch-mmvq-per-arch-tables) | sm_120-tuned small-batch MMVQ tables (RTX PRO 5000: 899 → 491 µs) |
| [`sm120-sass-control-code-hazard-model`](https://inference-optimization.lxe.co/#technique/sm120-sass-control-code-hazard-model) | sm_120 SASS control-code hazards — only matters if you write / tune kernels |
| [`triton-attention-on-sm120`](https://inference-optimization.lxe.co/#technique/triton-attention-on-sm120) | On sm_120 vLLM needs the Triton attention backend (not relevant to llama.cpp/Ollama, but the fix if you try vLLM) |
| [`int8-mma-small-batch-verify-gemm`](https://inference-optimization.lxe.co/#technique/int8-mma-small-batch-verify-gemm) | INT8 tensor-core verify GEMMs on sm_120 (RTX 5090 Q2_0 136 → 49 µs at T=1) |
| [`pipeline-parallel-layer-split`](https://inference-optimization.lxe.co/#technique/pipeline-parallel-layer-split) / [`cross-gpu-pingpong-topology-probe`](https://inference-optimization.lxe.co/#technique/cross-gpu-pingpong-topology-probe) | If you go beyond RPC: measure the real GPU↔GPU round trip and count BOTH devices' MTLP (the slowest link) before choosing layer vs expert split |

The RPC guide's own top-line lessons for this exact box: **forward RPC 50/50 (`-ts 1,1`) for large context; q8 KV at long context; MTP drafting (`--spec-type draft-mtp`, 3); batch `-b 8192 -ub 1024`; plan for GTT contention (a second model halves TG); ROCmFP4 quants are AMD-only.**

---

## 5. Quick decision table

| Scenario | Use |
|---|---|
| SelfForge-35B at 35.5 GB (128 K), max ease | **Ollama + Vulkan on the 8060S** (current setup, `MODEL-selfforge-35b.md`) |
| SelfForge-35B + 5060 Ti split, best prompt speed | **llama.cpp forward RPC**, `-ts 1,2` or `1,3`, q8 KV, measure vs baseline |
| A model that fits ≤ 16 GB (9–14B dense, 26B-A4B MoE) | **the 5060 Ti via CUDA** (Ollama or llama.cpp) — 448 GB/s |
| Qwen3.6-27B Q4_K_M (16 GB) at 262k context | **llama.cpp RPC** per the guide: 502 PP / 24.2 TG (+80 % PP vs 8060S alone) |
| Long-context attention + throughput with an extra card | RPC (forward), per §2 |
| ROCmFP4 quant models | iGPU only (or reverse RPC) — CUDA produces wrong results |

## Sources

- HawgAuto/strix-halo-egpu-rpc-guide — Strix Halo + RTX 5060 Ti 16 GB over OCuLink (llama.cpp RPC, benchmarks, build/setup): <https://github.com/HawgAuto/strix-halo-egpu-rpc-guide> (README, `docs/FINDINGS.md`, `docs/SETUP.md`, `docs/BUILD.md`; MIT)
- RTX 5060 Ti 16 GB specs: <https://www.nvidia.com/en-gb/geforce/graphics-cards/50-series/rtx-5060-family/> · <https://www.hashrate.no/db/gpus/nvidia_rtx_5060_ti_16gb> (GB206, sm_120, 448 GB/s, 16 GB GDDR7, 180 W, PCIe 5.0 x8)
- Inference Techniques library (RTX 5070 / RTX 5070 Ti / sm_120 entries): <https://inference-optimization.lxe.co/>
- Ollama single-backend behaviour / device selection: Ollama docs + release notes 0.40.21–0.40.25; the mixed-AMD+NVIDIA path in this repo follows the RPC guide, not Ollama.
- llama.cpp RPC support for MoE: PR #24325 (`supports_op`).
