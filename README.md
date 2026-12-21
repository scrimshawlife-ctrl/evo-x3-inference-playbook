# EVO-X3 × Inference Techniques — optimisation playbook

**Prepared 2026-12-20 · v1.9.0** ([CHANGELOG](./CHANGELOG.md)) · [![check](https://github.com/scrimshawlife-ctrl/evo-x3-inference-playbook/actions/workflows/check.yml/badge.svg)](https://github.com/scrimshawlife-ctrl/evo-x3-inference-playbook/actions/workflows/check.yml) Scope: take the [Inference Techniques](https://inference-optimization.lxe.co/) library (lxe, 899 techniques) and apply it to a **GMKtec EVO-X3** (AMD Strix Halo, `gfx1151`).

> **Hardware-verified on EVO-X3 (2026-12-20, Windows 11 + WSL2).** Ollama `0.40.25` pinned to `Vulkan0` (`AMD Radeon 8060S`, `111.6 GiB` visible, `RTX 5060 Ti` untouched for WSL2 ComfyUI `cu132` + `sageattention 1.0.6`) measured:
> - **`qwen4:35b-a3b` (MTP `draft=1`):** **68.7 tok/s median / 71.1 tok/s peak decode** (+15.5% over `draft=0` `59.5 tok/s`), `100% GPU`
> - **`SelfForge-35B-Gen6-Q4_K_M` (`draft=0`, `RENDERER/PARSER qwen4`):** **59.7–60.1 tok/s median decode / 1,036 tok/s prompt** (`TTFT 0.06–0.08 s`), `100% GPU` (Gen-6 GGUF omits MTP tensors)
> - **`llama-server` `b13559` Vulkan (`ngram-mod`, 32K ctx, 4 slots):** `57.6 tok/s` warm on `SelfForge-35B-Gen6`
>
> Full runs are logged in `results.tsv`. All other numbers remain *library-* or *community-reported* unless marked **verified**.

## Contents

- [Quick start — SelfForge-35B · Ollama · Vulkan](#quick-start-this-box-selfforge-35b--ollama--vulkan)
- [1. What you have](#1-what-you-have)
- [2. What to run — engine shortlist](#2-what-to-run--engine-shortlist)
- [3. The techniques that actually touch gfx1151](#3-the-techniques-that-actually-touch-gfx1151)
- [4. The EVO-X3 setup, step by step](#4-the-evo-x3-setup-step-by-step)
- [5. If you want to go deeper (build or patch an engine)](#5-if-you-want-to-go-deeper-build-or-patch-an-engine)
- [6. Files in this folder](#6-files-in-this-folder)
- [7. Refresh this playbook](#7-refresh-this-playbook)
- [Troubleshooting](./TROUBLESHOOTING.md) · [Upgrade research](./UPGRADES.md) · [The RTX 5060 Ti eGPU](./EGPU-5060TI.md) · [ComfyUI on the eGPU](./COMFYUI.md) · [Playbook roadmap](./ROADMAP.md) · [Changelog](./CHANGELOG.md)

**Legend:** **verified** = measured on this box and logged in `results.tsv`; **library** = reported by the Inference Techniques library (not re-measured here); **community** = measured by a third party and cited (e.g. the Strix Halo Guide). The first **verified** baseline rows (`Ollama 0.40.25` + `SelfForge-35B-Gen6-Q4_K_M` on Windows 11 Vulkan `GPU1` Radeon 8060S) are now in `results.tsv`.

## Quick start (this box: SelfForge-35B · Ollama · Vulkan)

1. **Put Ollama on Vulkan/RADV** — `OLLAMA_VULKAN=1`, `OLLAMA_IGPU_ENABLE=1`, `HIP_VISIBLE_DEVICES=-1`, `AMD_VULKAN_ICD=RADV` in the systemd override → [MODEL-selfforge-35b.md §3.2](./MODEL-selfforge-35b.md#32-put-the-service-on-vulkanradv).
2. **Import SelfForge** — Modelfile with `FROM …/SelfForge-35B-Gen6-Q4_K_M.gguf`, `PARAMETER num_ctx 4096`, `PARAMETER draft_num_predict 2` → `ollama create selfforge-35b -f Modelfile.selfforge` → [§3.3](./MODEL-selfforge-35b.md#33-load-selfforge-into-ollama-it-is-not-in-the-library).
3. **Verify it is really on the GPU** — `ollama ps` says **100% GPU**; `journalctl -u ollama` shows `Vulkan0` on Radeon 8060S (RADV) → [§3.2](./MODEL-selfforge-35b.md#32-put-the-service-on-vulkanradv).
4. **Measure** — `bash scripts/preflight.sh`; record runs in `results.tsv`; expected band and the `draft_num_predict` sweep are in [§3.4](./MODEL-selfforge-35b.md#34-the-one-setting-that-matters-most-on-ollama-draft_num_predict) and [§5](./MODEL-selfforge-35b.md#5-what-to-measure-first-on-the-evo-x3).

**eGPU installed?** You have an **RTX 5060 Ti 16 GB** on the OCuLink port — see **[EGPU-5060TI.md](./EGPU-5060TI.md)** for the dual-GPU path (llama.cpp RPC across 8060S + 5060 Ti) and what Ollama can and cannot do with both.

**The eGPU is reserved for ComfyUI.** Keep Ollama on the 8060S (add `CUDA_VISIBLE_DEVICES=-1` + `GGML_VK_VISIBLE_DEVICES=<iGPU index>`; `bash scripts/ollama-pin-igpu.sh` prints them), and use `scripts/egpu-rpc-up.sh` in `--mode igpu` (default). `--mode rpc` borrows the 5060 Ti only when ComfyUI is not holding it — the script checks `nvidia-smi` and refuses otherwise. Full policy: [EGPU-5060TI.md §3.5](./EGPU-5060TI.md#35-reserving-the-egpu-for-comfyui-recommended-policy-for-this-box). ComfyUI itself (launch, best models for 16 GB, the scanner that tames the model sprawl): **[COMFYUI.md](./COMFYUI.md)**. To fetch a missing pick straight into your ComfyUI models root: `python3 scripts/comfyui-models.py --download best --into ~/ComfyUI/models`.

---

## 1. What you have

| Part | Spec | Why it matters for inference |
|---|---|---|
| SoC | AMD Ryzen AI Max+ 395 (**Strix Halo**), `gfx1151` | the primary GPU target of this playbook |
| CPU | 16× Zen 5 / 32 threads, 64 MB L3, up to 5.1 GHz, 50 TOPS NPU, 140 W max | 16 cores can host CPU-resident MoE experts; AVX-512 available |
| GPU | **Radeon 8060S**, RDNA 3.5, 40 CU, up to 2.9 GHz | WMMA "matrix cores" exist for gfx11; no CUDA |
| eGPU | **RTX 5060 Ti 16 GB** (Blackwell, sm_120) on OCuLink PCIe 4.0 x4 (≈7.9 GB/s) | 448 GB/s GDDR7 — 1.75× the iGPU bandwidth but only 16 GB; dual-GPU plan in [EGPU-5060TI.md](./EGPU-5060TI.md) |
| Memory | **128 GB LPDDR5X-8000, 256-bit, 256 GB/s, unified** (not upgradeable) | *the* number that decides decode speed |
| Split | up to 96 GB can be assigned as VRAM/VGM; Linux default is a ~half-RAM GTT; the library's Strix Halo box boots `ttm.pages_limit=29360128 ttm.page_pool_size=29360128` + `amd_iommu=off` for a 112 GiB GTT | sets how much of the 128 GB the GPU can touch at once |
| I/O | 2× M.2 PCIe 4.0, OCuLink PCIe 4.0 x4, USB4 40 Gbps, 2.5 GbE, Wi-Fi 7 | OCuLink has the RTX 5060 Ti 16 GB on it; the second M.2 is your model store |
| Seen in the wild | Linux: 1 GiB visible VRAM + 120 GiB GTT aperture reported; BIOS `EVO-X3_V1.01` | `--expert-cache auto` / memory plans count unified RAM once |

**The ceiling.** Decode reads every *active* weight byte per token, so
`tokens/s ≲ 256 GB/s ÷ bytes-read-per-token`.
Example: the library's Strata runs on this exact chip report ~52–60 tok/s decode on Qwen3.8-Flash-Next (UD-IQ4_XS / UD-Q4_K_XL / IQ3_S at 8K), which at 256 GB/s implies ≈ 4.3–4.9 GB of weights read per token — near the practical roof. Prefill is compute-bound instead (40 CUs, WMMA), which is why the prompt path has its own tips below.

With the **RTX 5060 Ti** the pools are separate: 128 GB at 256 GB/s (iGPU) + 16 GB at 448 GB/s (eGPU), joined by an OCuLink link of ≈7.9 GB/s. A model that fits in 16 GB runs on the card at 448 GB/s; a bigger one has to be split across the link (llama.cpp RPC — [EGPU-5060TI.md](./EGPU-5060TI.md)).

---

## 2. What to run — engine shortlist

The library's `competitor-engine-mining` survey recorded these **Strix Halo (128 GB unified)** results (all Qwen4-35B-A3B, 3.4K-token prefill, post Dec-7 MTP update, *as reported — not re-measured by the library*):

| Engine | Decode tok/s | Note |
|---|---|---|
| **CIRU** | 162 | fastest recorded on this hardware |
| **halogen** | 140 | |
| **gufo** | 115 | |
| strix-llama.cpp | 73 | |
| osmos | 72 | |
| **Strata** | 45 | the detailed one in the library (MIT, HIP/ROCm) |
| Abyss | 43.9 (177B model @ 250K ctx) | handwritten Rust + 23 HIP files |

**Recommendation:** if you run **Qwen4-35B-A3B / SelfForge-35B** (GGUF, run through Ollama + Vulkan or llama.cpp) see **[`MODEL-selfforge-35b.md`](./MODEL-selfforge-35b.md)** first — the library's own Strix Halo row puts llama.cpp-based runners (73 tok/s) **above** Strata (45) on that model, and the architecture has its own technique set. For the other models in this playbook, start with **Strata** — it is the engine with a Strix Halo setup guide (`docs/STRIX_HALO.md`), a dedicated `linux-x86_64-hip-halo` engine build, and the most measured techniques in the library. If you later want the last 2–3× on Qwen4-35B-A3B, inspect what CIRU/halogen/gufo do differently (the library's methodology entry `competitor-engine-mining` is the how-to).

Other options, for specific jobs:
- **Lucebox** — ROCmFP quant family + codebook decode tuned for Strix Halo (`byte-permute-register-lut-decode`).
- **ds4 / DwarfStar** — for DeepSeek-V4.1 on 128 GB: experts never run on the CPU; streamed from SSD into a VRAM/unified LRU cache with next-layer read-ahead (`ds4-vram-lru-expert-streaming`).
- **strix-llama.cpp / osmos** — drop-in baselines if you just want llama.cpp.

---

## 3. The techniques that actually touch `gfx1151`

Only a handful of the 899 entries name Strix Halo / Radeon 8060S / gfx1151 in their hardware tags. These are the ones to read first, ordered by expected value on an EVO-X3.

| # | Technique (id) | Class | Evidence on this hardware | What it means for the EVO-X3 |
|---|---|---|---|---|
| 1 | [`hipblaslt-tuning-override-table`](https://inference-optimization.lxe.co/#technique/hipblaslt-tuning-override-table) | GEMM/GEMV | **`gfx1151-hipblaslt-100400` table: 3.1–14.1× faster per prompt GEMM, median 6.2×** (whole-model prompt not measured) | The prompt (prefill) path runs hipBLASLt on RDNA; its stock heuristic picks slow solutions for decode/prompt shapes. Strata release engines *ship with* the table; manual builds need `STRATA_HIPBLASLT_TUNING=…/gfx1151-hipblaslt-100401.txt` (ROCm 7.14.1) or `…-100400.txt` (ROCm 7.14.0a/hipBLASLt 1.4.0). Table is version- and arch-locked and wants regenerating per ROCm release. |
| 2 | [`hyper-connection-q8-weight-only`](https://inference-optimization.lxe.co/#technique/hyper-connection-q8-weight-only) | Quant weights | **Strix Halo decode ≈ +9 %** (+7.9–10.7 % across prompt kinds); halves HC read bytes 13.29 → 7.15 MB; KL 0.0251, top-1 95.4 % (measured on RTX A4000) | `STRATA_HC_Q8=1` is already **on by default** on gfx1151. Not bit-identical — one of the two defaults that change answers; gate with KL if you care. |
| 3 | [`side-stream-graph-branches`](https://inference-optimization.lxe.co/#technique/side-stream-graph-branches) | Launch/fusion | Strix Halo is the **only** HIP target where Strata leaves this on: Linux gfx1151 **decode +1.8 % (UD-IQ4_XS), +6.7 % (UD-Q4_K_XL) at 8K**; off by default on Windows gfx1151 (6.9 % slower there) | `STRATA_SH_STREAM=1` (Linux). Don't force it on Windows. |
| 4 | [`gdn-chunked-wy-tensor-core-prefill`](https://inference-optimization.lxe.co/#technique/gdn-chunked-wy-tensor-core-prefill) | Linear attention / SSM | Radeon 8060S: **1.6× on the Gated-DeltaNet recurrence**, prompt +1.4–2.1 % (opt-in `STRATA_GDN_CHUNKED`) | Only matters for hybrid GDN models (Qwen3.8-Flash-Next family). The default gfx1151 table also sets the four `STRATA_GDN_*` fusion switches (bit-exact). |
| 5 | [`exact-speculative-rejection-sampling`](https://inference-optimization.lxe.co/#technique/exact-speculative-rejection-sampling) | Sampling | Radeon 8060S UD-Q4_K_XL, `--spec 4 --mtp`, T=1.0: acceptance **52.8 → 59.9 %**, decode **41.1 → 44.9 tok/s** | Makes MTP drafting lossless at temperature > 0 (greedy T=0 was the only well-tested case before). Kept **opt-in** in Strata. If you run agents/chat at T>0, this is your spec-decode path. |
| 6 | [`rocm-host-memory-reclaim-and-queue-pitfalls`](https://inference-optimization.lxe.co/#technique/rocm-host-memory-reclaim-and-queue-pitfalls) | Hardware/OS | Consumer Radeons on ROCm incl. **Strix Halo (gfx1151)**; "verify: timed out at layer N" / 60 s no-progress, slow fresh starts, VRAM evictions | The checklist to read **before** debugging any hang on the EVO-X3 (see §5). |
| 7 | [`byte-permute-register-lut-decode`](https://inference-optimization.lxe.co/#technique/byte-permute-register-lut-decode) | Quant weights | Strix Halo / RDNA (gfx11, Lucebox); RDNA4 after the `__byte_perm` → `v_perm_b32` fix: R9700 decode **46.0 → 53.0 tok/s (+15 %)** | Lookup-free small-codebook decode for ROCmFP-style quants. Check Lucebox's ROCmFP2S/ROCMFP23S quality (KL 0.265 / 0.194 vs FP8 teacher; PPL 9.77 / 9.41 vs teacher 8.56) before adopting a pack. |
| 8 | [`gyro-hadamard-trellis-gguf-experts`](https://inference-optimization.lxe.co/#technique/gyro-hadamard-trellis-gguf-experts) | Quant weights | Hardware tag includes **Strix Halo (gfx1151)**; Gyro-S needs 27.6 GB, Gyro-M ~35 GB at IQ3_XXS-level quality (~20 % smaller than IQ3_XXS) — *measured on 3060/5090/R9700* | For squeezing a big Qwen3.8-Flash-Next into 128 GB. Trellis + Hadamard-rotated expert quants (TQ2_T / TQK6 / TQK7). Lower memory, slower per byte — measure. |
| 9 | [`ds4-vram-lru-expert-streaming`](https://inference-optimization.lxe.co/#technique/ds4-vram-lru-expert-streaming) | MoE | Strix Halo is a supported ROCm target of antirez's ds4 | Design for models > 128 GB: **no CPU experts** — every expert lives in VRAM/unified RAM or streams from SSD into an LRU cache, with next-layer read-ahead during prefill. Worth copying even in your own engine. |
| 10 | [`hadamard-q4-and-k8v4-kv-formats`](https://inference-optimization.lxe.co/#technique/hadamard-q4-and-k8v4-kv-formats) | KV cache | AMD HIP gfx11/gfx12; q4_0 KV ≈ **+4 % decode at 128K** (PPL +8–12 %); k8v4 85 → 99 tok/s | The KV-format choices Strata exposes (`--kv int8|q4_0|k8v4`). Also read [`kv-quantization-capacity-not-decode-speed`](https://inference-optimization.lxe.co/#technique/kv-quantization-capacity-not-decode-speed): KV quant is a *capacity* tool, not a decode-speed one (their Q8_0 KV case: prefill +5–11 %, decode −21 %). |
| 11 | [`in-graph-verify-truncation-moe-masking`](https://inference-optimization.lxe.co/#technique/in-graph-verify-truncation-moe-masking) | Speculative | gfx1151 appears in the engine lineage (Atlas PR **strict-boot fix** for gfx1151) | Adaptive verify-length inside a fixed-width graph for MoE spec decoding; not measured on 8060S in the library — treat as an idea for a custom engine. |
| 12 | [`hardware-tuned-cpu-expert-host-avx512-ddr5`](https://inference-optimization.lxe.co/#technique/hardware-tuned-cpu-expert-host-avx512-ddr5) | CPU kernels | Ryzen 9 9950X (Zen 5, AVX-512) + DDR5-6400: 37.5 vs 31.5 tok/s on one RTX 3090 | If you ever offload MoE experts to the 16 Zen 5 cores: AVX-512 kernels + hugepages matter. Note the EVO-X3's RAM is soldered LPDDR5X — no speed knobs. |

### Cross-cutting methodology (use these every time)

- [`competitor-engine-mining`](https://inference-optimization.lxe.co/#technique/competitor-engine-mining) — the Strix Halo leaderboard above came from this; repeat the survey before each big round.
- [`roofline-bytes-per-token-decode-model`](https://inference-optimization.lxe.co/#technique/roofline-bytes-per-token-decode-model) — predict decode tok/s from bytes/token before writing a line of code.
- [`aa-calibrated-keep-rule`](https://inference-optimization.lxe.co/#technique/aa-calibrated-keep-rule) — keep a change only if the median-of-3 gain beats an A/A noise floor and a confirmation run agrees.
- [`bitwise-exact-switch-sets`](https://inference-optimization.lxe.co/#technique/bitwise-exact-switch-sets) — classify every speed switch as bit-exact or bit-changing; gate changing ones with KL/token-id checks.
- [`speculation-on-off-governor`](https://inference-optimization.lxe.co/#technique/speculation-on-off-governor) — turn drafting on only where the measured ms/token beats plain decode.
- [`native-mtp-chained-self-speculation`](https://inference-optimization.lxe.co/#technique/native-mtp-chained-self-speculation) — why `--mtp` helps so much on MoE models.

---

## 4. The EVO-X3 setup, step by step

Verified against the library entries and Strata's own `docs/STRIX_HALO.md` (December 2026, Strata 0.2.35). Exact flag names can drift between Strata releases — `--help` wins if they differ.

### 0. Preflight (5 min)

```bash
bash scripts/preflight.sh        # run on the EVO-X3 from the repo root
```

Confirm: `gfx1151` (PCI ID `1002:1586`), user in `render` and `video` groups, `/dev/kfd` exists, GTT size, 128 GB visible, no other process using the iGPU.

Boot args the Strata maintainers use for a 128 GB Strix Halo (from `docs/STRIX_HALO.md`): `ttm.pages_limit=29360128 ttm.page_pool_size=29360128` (a 112 GiB GTT; default ≈ half RAM) and `amd_iommu=off`. Optional, only needed for "the room".

### 1. Install Strata (15 min)

- **Linux (recommended here):** `Strata-0.2.35-linux-x86_64.AppImage` or `strata launch`; it downloads the **`linux-x86_64-hip-halo`** engine on first start. The packaged engine carries the matching gfx1151 hipBLASLt table and selects it automatically. WSL is not supported (the AMD engines hang).
- **Windows:** `Strata-0.2.35-windows-x64-setup.exe` (`windows-x86_64-hip-rdna3`).
- **From source:** build with ROCm 7.14.1 for gfx1151 per `docs/STRIX_HALO.md` §1–2 (~25 min). If you build by hand you must point `STRATA_HIPBLASLT_TUNING` at `tools/hip/gfx1151-hipblaslt-100401.txt` (ROCm 7.14.1) or `…-100400.txt` (7.14.0a wheels), or the prompt GEMMs fall back to plain hipBLAS.

### 2. Pick a model pack that fits

Measured Strix Halo runs used **Qwen3.8-Flash-Next** (hybrid GDN) and **Qwen4-35B-A3B** (MoE). Packs the library names: Unsloth `UD-IQ4_XS`, `UD-Q4_K_XL`, `IQ3_S`; Strata's own Qwen4-35B-A3B packs — Compact 11.49 GB / Balanced 22.64 GB / Ultra 28.08 GB.

On unified memory the **expert cache and the rest of the RAM are one budget**. Strata's setup writes a numeric `--expert-cache` (RAM − 24 GB − pack) for RAM-budget packs instead of `auto`, because `auto` counts all reclaimable memory at start. Pass one when running the engine by hand. `STRATA_UMA_HEADROOM_GIB` changes the 6 GiB system reserve; `--vram-reserve-mib 3072` keeps the desktop alive when the cache fills the chip.

### 3. Turn on the measured fast configuration

**Already on by default on gfx1151 (bit-exact, Strata ≥0.2.x):** `STRATA_GDN_HEAD`, `STRATA_GDN_PP=2`, `STRATA_GDN_CONVL2`, `STRATA_GDN_NOY`, `STRATA_HCD_EXACT`, `STRATA_CVEC_FUSE`, `STRATA_PF_PAD`, `STRATA_TOPK_REG_MIN_BLOCKS=4096`, `STRATA_Q8_PACKED`, `STRATA_Q6_PACKED`, `STRATA_MMVF_ROWS`, `STRATA_ATTN_LANECELL`, `STRATA_EXPERT_V2`, `STRATA_TSUM`, `STRATA_LFUSE`, `STRATA_GDN_SPLIT`, `STRATA_QFUSE`, `STRATA_PLE_BATCH`, plus `STRATA_SH_STREAM=1` on **Linux** only. (`STRATA_GFX1151_DEFAULTS=0` turns the table off; the start-up line prints what it set.)

**Opt-in "fast configuration" — changes bits slightly, pays on long prompts (library: maintainers' Strix Halo run):**

```sh
export STRATA_PF_FUSED=1               # prompt experts on the matrix cores
export STRATA_PF_GEMM=1                # prompt FP16 projections on 128x256 WMMA GEMM
export STRATA_HC_UPMIX=1               # hyper-connection up projection with epilogue
export STRATA_PA_FAST=1                # prompt attention with single FP16 q/p
export STRATA_HIP_WMMA=1               # prompt attention on matrix cores
export STRATA_SELECT_WMMA=1            # block scorer on matrix cores
export STRATA_PF_SWITCH_MIN_T=4096     # keep short prompts on the default numerics
export STRATA_PREFILL_STREAM_MIN=128   # 128-1023 token prompt reads on the fused path too
```

`STRATA_PF_GEMM + STRATA_HC_UPMIX + STRATA_PA_FAST + STRATA_HIP_WMMA + STRATA_SELECT_WMMA` are bundled as `STRATA_IGPU_PROMPT_SET=1` (measured on a Radeon 780M; on Windows gfx1151 they're on by default and gave ×1.59–1.72 prompt speed over 0.2.7). On **Linux** they are still opt-in — set them explicitly.

**Hyper-connection Q8 (default on, +9 % decode, not bit-exact):** `STRATA_HC_Q8=1` (set `=0` to compare against BF16 reads).

**Speculative decoding (the measured Strix Halo args):**

```sh
--spec 4 --mtp --mtp-q4 all --lookup-chain 3 --prefill 16384
```

Companion flags from the Strix Halo guide: `--mtp-window 8192` (draft layer attends to 8K cells), `STRATA_PF_FUSED_KQ=1` (K-quant packs take the fused experts), `STRATA_PF_F16=1` (gfx11: prompt experts on F16 matrix cores), `STRATA_REFILL_PARTS=1` (exact; measured on gfx1151).

### 4. Benchmark like the library does

- Strata's published Strix Halo protocol: **medians of 3 runs, one fresh process per run, two engines interleaved, identical token ids checked on every pair**; prompt tok/s = (prompt tokens − 1) / prompt time; contexts 4K / 8K / 32K / 64K / 128K; `--prefill 16384`.
- Keep a change only if it beats the median-of-3 noise floor (A/A) and agrees on a fresh confirmation set — the [`aa-calibrated-keep-rule`](https://inference-optimization.lxe.co/#technique/aa-calibrated-keep-rule).
- Log everything in `results.tsv` (`run,engine,git,env,flags,model,kv,ctx,prompt_toks,prompt_tps,output_tps,note`).

Measure on the box (run from the repo root):

```bash
bash scripts/verify_ollama.sh                      # Vulkan/RADV + 100 % GPU?
python3 scripts/bench_ollama.py --model selfforge-35b --drafts 0,1,2 --runs 3 --warmup
#   -> prints decode / prompt tok/s + TTFT and appends rows to results.tsv
```

**Expected numbers on Strix Halo from the library** (Qwen3.8-Flash-Next, Strata's own measurements — use as a sanity band, not a promise):

| Pack | Context | Prompt tok/s | Output tok/s |
|---|---|---|---|
| UD-IQ4_XS | 8K | ~1,293 | ~53.8 |
| UD-IQ4_XS | 128K | ~1,320 | ~51.4 |
| UD-Q4_K_XL | 8K | ~1,169 | ~52.6 |
| UD-Q4_K_XL | 128K | ~1,248 | ~43.3 |
| IQ3_S | 8K | ~1,242 | ~59.7 |
| IQ3_S | 128K | ~1,312 | ~42.8 |

(Windows, Strata 0.2.3, IQ3_S: prompt **685 / 783 / 749 tok/s** at 4K / 8K / 64K; output +6–19 % over 0.2.2.)

### 5. If something hangs — the ROCm host-memory checklist

From [`rocm-host-memory-reclaim-and-queue-pitfalls`](https://inference-optimization.lxe.co/#technique/rocm-host-memory-reclaim-and-queue-pitfalls) (reported on R9700/RX 6800, Strix Halo listed):

- `verify: timed out at layer N` or "no progress for 60 s" → the kernel suspended GPU queues while reclaiming host pages pinned via KFD userptr. Try **one** of `HSA_USERPTR_FOR_PAGED_MEM=0` or `GPU_PINNED_MIN_XFER_SIZE=1048576` (the latter with `--mmap-experts`). One at a time, then remove to compare.
- systemd unit memory limit: use `MemoryMax=`, **never `MemoryHigh=`** (it counts the page cache your mmapped experts live in).
- Pinning the full expert arena can fail on ROCm even with free RAM → `--mmap-experts` (page-cache resident instead of pinned).
- Keep VRAM headroom for the desktop: `--vram-reserve-mib 3072`.
- On Linux Strix Halo the engine runs at nice +5 so the desktop keeps CPU (`STRATA_ENGINE_NICE=0` to disable).

---

## 5. If you want to go deeper (build or patch an engine)

The library's whole point is that an agent can mine it and write the optimisation without reimplementing the technique. The order the library itself prescribes (from `methodology/agent-team-organization`, `competitor-engine-mining`, and the methodology entries above):

1. **Profile the machine** — run `scripts/preflight.sh`, record GTT/VRAM split, clocks (`amd-smi`/`pp_dpm_*`), and one `roofline` calculation for your model.
2. **Baseline** — Strata as installed above; save `results.tsv` as the baseline row set.
3. **Mine competitors** — read what CIRU / halogen / gufo / strix-llama.cpp / osmos / Abyss do; the library records their measured numbers and which tricks transferred (and which didn't) on Strix Halo.
4. **Apply the techniques in order**: hipBLASLt table (if on a manual build — biggest single prompt win) → gfx1151 defaults → fast config → HC Q8 → spec-decode tuning → GDN chunked (hybrid GDN models) → KV format → (custom engine only) GDN chunked-WY, verify truncation, byte-permute codebook decode.
5. **Gate each change** on A/A noise floor, token-id identity for bit-exact switches, and KL where bits change.
6. **Write the wins into the config** (env block + flags + `--expert-cache`), not into a wiki.

`scripts/query_lib.py` searches the library (API or a local clone) so you can re-run the retrieval for any other hardware tag you get later — e.g. an OCuLink R9700 or a second machine.

## 6. Files in this folder

```
README.md                # this playbook (you are here)
MODEL-selfforge-35b.md  # SelfForge-35B (Qwen4-35B-A3B): quant choice, Ollama+Vulkan & llama.cpp setup, Qwen4 technique list
EGPU-5060TI.md           # RTX 5060 Ti 16 GB on OCuLink: dual-GPU llama.cpp RPC guide, Ollama limits, sm_120 library notes
COMFYUI.md               # ComfyUI on the 5060 Ti: cu130 launch, best models for 16 GB (Dec 2026), model-store layout
comfyui-models.json      # curated catalogue the scanner ranks (peak VRAM, download size, licence, fit)
TROUBLESHOOTING.md       # symptom -> cause -> fix (CPU fallback, qwen4_moe unsupported, draft depth, KV, GTT, tools...)
UPGRADES.md              # machine upgrade research: OCuLink eGPU, M.2, RAM limits, software versions (2026-12-20)
ROADMAP.md               # gap review + backlog for this playbook
CHANGELOG.md             # version history
techniques.json          # curated list, machine-readable (ids, classes, hardware, evidence, links)
AGENTS.md                # brief for a coding agent working on the EVO-X3 itself
Makefile                 # make check | make verify | make bench
scripts/
  preflight.sh           # read-only machine check (groups, gfx1151, GTT, tools)
  verify_ollama.sh       # is Ollama really on Vulkan/RADV and 100 % GPU?
  bench_ollama.py        # draft_num_predict sweep -> decode/prompt tok/s, TTFT, writes results.tsv
  check_links.py         # markdown relative-link + #anchor check (run by make check / CI)
  egpu-rpc-up.sh         # llama.cpp: --mode igpu (eGPU untouched) | --mode rpc (8060S + 5060 Ti); --dry-run
  egpu-rpc-down.sh       # stop what egpu-rpc-up.sh started
  ollama-pin-igpu.sh     # prints the Ollama systemd env that pins it to the 8060S (eGPU reserved for ComfyUI)
  comfyui-models.py      # scan every ComfyUI install/surface: inventory, 16 GB fit, duplicates, best-model shortlist
  query_lib.py           # search the Inference Techniques library by hardware/keyword
.github/workflows/check.yml  # CI: make check on push/PR
results.tsv              # benchmark ledger (header only until your first run)
NOTICE.md                # sources, attribution, licensing notes
LICENSE                  # MIT (this repo's docs and scripts)
```

**Your model:** SelfForge-35B (fine-tune of `Qwen/Qwen4-35B-A3B`, Gen-6 GGUF) **in newest Ollama on Vulkan/RADV** — details, sizes, Modelfile, env vars and Qwen4-specific techniques in [`MODEL-selfforge-35b.md`](./MODEL-selfforge-35b.md).

## 7. Refresh this playbook

The library, Ollama, llama.cpp and Strata move weekly. Run this (≈2 minutes) and update the dated notes when something moves:

```bash
# Latest versions
curl -fsSL https://api.github.com/repos/ollama/ollama/releases/latest | grep -m1 '"tag_name"'
curl -fsSL https://api.github.com/repos/ggml-org/llama.cpp/releases/latest | grep -m1 '"tag_name"'
curl -fsSL https://api.github.com/repos/Niko1221/Strata/releases/latest | grep -m1 '"tag_name"'
# Inference Techniques: total (was 899) and the newest entries
curl -fsSL 'https://inference-optimization.lxe.co/api/meta?include_sources=false' \
  | python3 -c 'import json,sys;print(json.load(sys.stdin)["total"])'
curl -fsSL 'https://inference-optimization.lxe.co/api/techniques?sort=newest&limit=20' \
  | python3 -c 'import json,sys;[print(i["id"],"-",i["category"]) for i in json.load(sys.stdin)["items"]]'
# Anything new tagged for this chip?
python3 scripts/query_lib.py --hardware "Strix Halo" --limit 10
python3 scripts/query_lib.py --hardware "Radeon 8060S" --limit 10
```

If nothing changed, bump the "Prepared / reviewed" date at the top of this file and `UPGRADES.md`. If something did, update the relevant section and add a line to `CHANGELOG.md`.

## Sources

- Inference Techniques library: <https://inference-optimization.lxe.co/> · repo <https://github.com/lxe/inference-optimization> (CC0 1.0 corpus — clone it locally with `git clone --depth 1 https://github.com/lxe/inference-optimization`; `scripts/query_lib.py --local <clone>` searches it offline)
- Strata Strix Halo guide: <https://github.com/Niko1221/Strata/blob/main/docs/STRIX_HALO.md>
- EVO-X3 specs: MadeByAgents, igor'sLAB, Tom's Hardware, minipcspecs, soothill (see technique entries for the measured hardware numbers; the spec table is from those public reviews)
