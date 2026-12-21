# SelfForge-35B (Qwen4-35B-A3B) on the EVO-X3

> Newest Ollama (0.40.25) on **Vulkan/RADV**. If something fails, start with [TROUBLESHOOTING.md](./TROUBLESHOOTING.md).

**For:** `joshuaswarren/SelfForge-35B` — a fine-tune of `Qwen/Qwen4-35B-A3B`, Gen-6 weights. **Model card:** <https://huggingface.co/joshuaswarren/SelfForge-35B> · **Base config:** <https://huggingface.co/Qwen/Qwen4-35B-A3B>

Same rule as the playbook: library numbers are *reported*, not measured on your EVO-X3. The Qwen4-specific facts come from the base `config.json`, the SelfForge model card and the library's `Qwen4-35B-A3B` model tag (156 techniques).

---

## 1. What you actually have

`Qwen4-35B-A3B` (`architectures: [Qwen4MoeForConditionalGeneration]`, `model_type: qwen4_moe`), 40 layers, **3 Gated-DeltaNet + 1 Qwen Sparse-Attention layer per 4** (`full_attention_interval: 4` → 30 GDN + 10 full-attention layers), **256 routed experts / top-8**, shared expert, hyper-connections (4 streams, low-rank 256), per-layer n-gram embeddings (PLE, vocab 10M×... split in 128 parts), indexer budget 2,048, **vocab 248,320**, **max context 1,048,576**, **1 native MTP layer** (`mtp_num_hidden_layers: 1`). HF reports 56.4B total params (all experts + embeddings); 3B active. SelfForge-35B Gen-6 keeps that architecture; its own card says it was converted with **llama.cpp b13494** (first tag registering `Qwen4MoeForConditionalGeneration`).

Why the architecture matters for the EVO-X3:

- **Only 10 of 40 layers have a growing KV cache** → KV memory is small; at 128K context you do not need KV tricks as much as for a dense model. Do not expect KV quant to buy decode speed (library: `kv-quantization-capacity-not-decode-speed`).
- **3B active parameters per token** → with 256 GB/s you are bandwidth-bound on the active experts only: the ceiling is roughly `256 GB/s ÷ (active bytes per token)`. Q4_K_M (35.5 GB file) reads roughly 2–3 GB/token → ~85–115 tok/s ceiling before speculation; Q8_0 (59 GB) roughly 4–5 GB/token → ~50–60 tok/s ceiling (rough arithmetic from 56.4B total / 3B active — treat as an order of magnitude). **The library's Strix Halo field data for Qwen4-35B-A3B lands right inside that:** Strata 45 tok/s, osmos 72, strix-llama.cpp 73, gufo 115, halogen 140, CIRU 162 tok/s (post Dec-7 MTP update, 3.4K prefill, Q4-class quants).
- **Prefill is where it is slow** (hybrid GDN recurrence + sparse indexer, 40 CUs) — that is what the opt-in fast config and the GDN techniques attack.
- **It ships an MTP head** → speculative self-drafting works if your runtime exposes it. Don't leave it off without measuring.
- **Coding model**: prompt-cache reuse (same system prompt/document) and prompt-lookup / suffix drafting pay a lot on tool-call and JSON traffic (library `suffix-automaton-shadow-view-drafting`, measured on Qwen4-35B-A3B with llama.cpp-style `--spec-type draft-sam,draft-mtp`).

## 2. Which file to download for 128 GB

| File | Size | Fits EVO-X3? | Use when |
|---|---|---|---|
| `SelfForge-35B-Gen6-Q8_0.gguf` | 59.08 GB | **Yes** (needs GTT > 64 GB, see §3) | best quality; ~45–55 tok/s ceiling at Q4→Q8 bandwidth ratio, before MTP |
| `SelfForge-35B-Gen6-Q4_K_M.gguf` | 35.52 GB | **Yes, comfortably** | **recommended default for speed** — ~2× decode vs Q8_0, quality is the Gen-6 reference quant |
| `SelfForge-35B-gen4-IQ2_XS.gguf` | 23.14 GB | Yes | only if you want ~90 GB left for other models/context; measured 15.1 tok/s on an RTX 3090 — lower precision, lower quality |
| `SelfForge-35B-gen4-IQ1_M/S.gguf` | 22.45 / 21.70 GB | Yes | do **not** use on 128 GB — those are for 6–16 GB GPUs with CPU offload |

Download: `hf download joshuaswarren/SelfForge-35B SelfForge-35B-Gen6-Q4_K_M.gguf --local-dir ~/models` (or Q8_0). SelfForge-35B is Apache-2.0; base Qwen4-35B-A3B has its own license — check before redistribution.

## 3. Your stack: Ollama + Vulkan

Ollama is your runtime, Vulkan your backend, and **assume the newest Ollama** (0.40.25 as of 20 Dec 2026). On Strix Halo the community tests (strixhaloguide.com, Dec 2026) measured **Vulkan generating faster than ROCm in every comparison** (decode 50.7 vs 41.8 tok/s on the same Qwen4 Q4_K_M), and the ROCm path had a known wrong-output bug on gfx1151 in Ollama 0.32.x above ~4K context (ollama#17895 / #17604). So keep Ollama on the Vulkan/RADV path deliberately — do not let it slip back to ROCm.

### 3.1 Version: newest is fine — nothing to check

Qwen4 (`qwen4_moe`) has been supported since **0.40.21** (4 Dec 2026), so the newest build loads SelfForge-35B. Three release notes worth knowing for this exact setup:

- **0.40.22**: "Vulkan now uses mmap for integrated GPUs, fixing `Failed to allocate pinned memory` load failures on shared-memory GPUs" — the important one for a 128 GB Strix Halo. Also `ollama run` now takes Qwen4 thinking levels (off / low / high / xhigh).
- **0.40.24**: Qwen models no longer error when a reply contains a malformed tool call and no tools were requested.
- **0.40.25** (19 Dec): `llama.cpp` bumped to **b13494** — the tag the SelfForge card names as first with `Qwen4MoeForConditionalGeneration` — plus the malformed tool-call fix. Worth taking.

If for any reason the machine turns out older than 0.40.21, the model fails with `qwen4_moe is not supported` — that is the only version symptom to recognise.

### 3.2 Put the service on Vulkan/RADV

```bash
sudo systemctl edit ollama      # add the [Service] block below, save
sudo systemctl restart ollama
```

```ini
[Service]
Environment="OLLAMA_VULKAN=1"
Environment="OLLAMA_IGPU_ENABLE=1"
Environment="HIP_VISIBLE_DEVICES=-1"
Environment="CUDA_VISIBLE_DEVICES=-1"
Environment="AMD_VULKAN_ICD=RADV"
Environment="GGML_VK_VISIBLE_DEVICES=<iGPU index>"
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_CONTEXT_LENGTH=8192"
Environment="OLLAMA_NUM_PARALLEL=1"
```

`bash scripts/ollama-pin-igpu.sh` prints this block with the right `GGML_VK_VISIBLE_DEVICES` for your box (Vulkan enumerates the 5060 Ti too — the index is not always 0).

Why each line: `OLLAMA_VULKAN=1` selects the Vulkan engine; `OLLAMA_IGPU_ENABLE=1` lets Ollama keep the Radeon 8060S as an iGPU during discovery (0.31.x dropped it without this); `HIP_VISIBLE_DEVICES=-1` hides the ROCm path so Ollama cannot pick it; `CUDA_VISIBLE_DEVICES=-1` hides the RTX 5060 Ti from the CUDA path and `GGML_VK_VISIBLE_DEVICES=<iGPU index>` pins Vulkan to the 8060S — that is how the eGPU stays reserved for ComfyUI ([EGPU-5060TI.md](./EGPU-5060TI.md) §3.5); `AMD_VULKAN_ICD=RADV` stops AMDVLK winning ICD selection (AMDVLK is slower here); `OLLAMA_FLASH_ATTENTION=1`; `OLLAMA_CONTEXT_LENGTH=8192` is a sane default — raise it per model (see below) and check `ollama ps`; `OLLAMA_NUM_PARALLEL=1` keeps the single-request speed.

Verify before trusting any benchmark:

```bash
ollama ps                                  # must say 100% GPU, not "CPU"
journalctl -u ollama -n 200 | grep -iE "vulkan|rdna|8060|gfx|igpu|backend"
vulkaninfo --summary | grep -iE "deviceName|driverName"   # expect Radeon 8060S + RADV
```

The runner log should name **Vulkan0 on AMD Radeon 8060S Graphics (RADV)** with all layers on the GPU. If `ollama ps` shows CPU or a partial layer count, fix this before going further.

### 3.3 Load SelfForge into Ollama (it is not in the library)

`ollama pull qwen4:35b-a3b` gives you the *base* Qwen4 (36 GB, Q4_K_M) — not your fine-tune. For SelfForge, import the GGUF you downloaded from Hugging Face:

```bash
# Q4_K_M (35.52 GB) — default for speed
cat > Modelfile.selfforge <<'EOF'
FROM /home/YOU/models/SelfForge-35B-Gen6-Q4_K_M.gguf
RENDERER qwen4
PARSER qwen4
PARAMETER num_ctx 4096
PARAMETER draft_num_predict 0
EOF
ollama create selfforge-35b -f Modelfile.selfforge
ollama run selfforge-35b
```

- **Verified on EVO-X3 (2026-12-20):** `SelfForge-35B-Gen6-Q4_K_M.gguf` does **not** bundle the Qwen4 MTP (`nextn`) tensors — setting `draft_num_predict` to `1` or `2` crashes `llama-server` with `GGML_ASSERT(... "MTP block missing, load the model with MTP enabled")`. Keep `PARAMETER draft_num_predict 0` for SelfForge Gen-6 GGUFs, and include `RENDERER qwen4` + `PARSER qwen4` (the raw GGUF imports with a bare `TEMPLATE {{ .Prompt }}` otherwise). Use `draft_num_predict 2` only on GGUFs/tags that ship the MTP head (e.g. `ollama pull qwen4:35b-a3b`).

- `num_ctx 4096` is the tested daily-chat slot; raise it only when your task needs it (e.g. `PARAMETER num_ctx 32768` or `65536`) and watch `ollama ps` memory. Qwen4's `config.json` allows up to 1M, but on the EVO-X3 the RAM/bandwidth is the limit.
- `draft_num_predict 2` overrides the slow default. More on this below.
- Optionally `PARAMETER temperature 0` etc. per your use; keep sampling defaults as the model card suggests.
- If `ollama show --modelfile selfforge-35b` does not show a Qwen4 template/parser and tool-calls look wrong: add `RENDERER qwen4` and `PARSER qwen4` to the Modelfile (Ollama 0.40.21's native Qwen4 support) and recreate.
- `Q8_0` (59.08 GB) can be imported the same way (`ollama create selfforge-35b-q8 -f …`), but see §2 — on 256 GB/s expect ~half the decode speed and check the GTT headroom first.

### 3.4 The one setting that matters most on Ollama: `draft_num_predict`

Ollama's Qwen4 tag ships with MTP drafting set to **4** draft tokens — on Strix Halo that was **slower than drafting off** for prose and short answers. Community 4,096-context measurements (native `/api/chat`, temp 0, 256 tokens):

| `draft_num_predict` | Code tok/s | Short answers | Prose |
|---|---|---|---|
| 0 (off) | 63.6–63.8 | 63.6 | 63.6 |
| 1 | 87.7 | 73.4 | **72.9** |
| **2** | **91.4** | **77.7** | 65.5 |
| 4 (Ollama default) | 70.8 | 56.1 | 50.0 |

With the tuned Modelfile (`num_ctx 4096`, `draft_num_predict 2`) the same setup averaged **92.2 tok/s code / 80.9 short / 64.8 prose**. Use `1` if you mainly write long prose; `2` is the general choice. These are measurements on Qwen4 Q4_K_M in Ollama with Vulkan — expect SelfForge-35B to land in the same band (it is the same architecture and file size).

Also from the same test set:

- **Keep the KV cache at f16 (Ollama default).** Their q8_0 KV run at 64K returned only `////` on 1 of 3 seeds and gave no speed gain at 32K; f16 was clean. Don't set `OLLAMA_KV_CACHE_TYPE=q8_0` for long documents. (Library's general warning is the same: KV quant is a capacity tool, not a decode-speed one.)
- **Batch for long documents** — on llama.cpp, `-b 2048 -ub 2048` cut a fresh 32K document's first-token wait from 46 s to 27.6 s; check your Ollama build's batch parameters before expecting the same.
- **MTP depth >2 / new MTP files**: the Dec 7 Qwen MTP file gave ~5% on llama.cpp and Ollama's tag did not change; on Ollama just sweep `draft_num_predict` 0/1/2 on your own prompts.

### 3.4b eGPU in the box: RTX 5060 Ti 16 GB on OCuLink

Ollama runs one device per model, so the 35.5 GB Q4_K_M stays on the 8060S as above. To use the 5060 Ti as well, the measured path is **llama.cpp RPC** across both GPUs — see [EGPU-5060TI.md](./EGPU-5060TI.md). For this model start at `-ts 1,3` or `1,2` (the 16 GB card cannot hold a 50/50 share of 35.5 GB) and compare against the iGPU-only baseline; a model that fits in 16 GB (e.g. Qwen3.6-27B Q4_K_M) is the card's best case (502 prompt / 24.2 decode tok/s reported).

### 3.5 If you also want the llama.cpp route (`llama-server`)

The model card's own quickstart is llama.cpp; it needs **≥ b13494** for `Qwen4MoeForConditionalGeneration` (b13023 or newer also carries Qwen4 MTP hidden-norm and Vulkan vision fixes if you want the newest). On Vulkan use `llama-server -m SelfForge-35B-Gen6-Q4_K_M.gguf --alias selfforge-35b -ngl 99 -fa on --jinja --ctx-size 131072 --port 8080`. Keep `-ctk`/`-ctv` matched (mixed types silently fall back to CPU attention — library `llamacpp-mixed-kv-types-cpu-fallback`, ~15 tok/s) and keep KV at f16 (same `////` finding as above). MTP needs a build that exposes `--spec-type draft-mtp` (or the Unsloth built-in head); the library's measured llama.cpp-style flags on Qwen4-35B-A3B were `--spec-type draft-sam,draft-mtp --spec-sam-n-max 5 --spec-draft-n-max 2`, +31% on code/JSON edits. Don't mix Strata-only flags (`STRATA_*`) into either runtime.

## 4. Qwen4-35B-A3B techniques in the library (beyond the general EVO-X3 list)

These are tagged with model `Qwen4-35B-A3B`. **Bold** = also measured on Strix Halo / 8060S hardware; the rest are engine-level wins from other cards that a llama.cpp or Strata-based path could adopt.

| Technique (id) | Class | What it does / why it matters for this model | Best reported result |
|---|---|---|---|
| **`gdn-chunked-wy-tensor-core-prefill`** | linear-attn | chunked WY GDN prefill on matrix cores — the 30 GDN layers are the prompt bottleneck | **Radeon 8060S: 1.6× recurrence, prompt +1.4–2.1 %** (Strata `STRATA_GDN_CHUNKED`) |
| **`gdn-causal-conv1d-silu-fused`** | linear-attn | fuse GDN conv1d + SiLU (+ L2-norm) | Qwen4-35B-A3B 2k prefill conv **49 ms → <1.5 ms** (2×3080) |
| `gdn-keyhead-grouped-recurrent-prefill` | linear-attn | key-head grouped token-serial GDN prefill | Qwen4 4K prefill GDN recurrence 349 → 112 ms (superseded by chunked WY) |
| `gdn-decode-decay-hoist-barrier-cut` | linear-attn | hoist per-token decay, cut barriers in GDN decode | GDN step 5.39→4.60 ms at T=8 |
| `gdn-state-half-precision-storage-fp32-math` | linear-attn | keep GDN state FP32 (not FP16) | FP32 kept across 30 GDN layers at 30 MiB/seq; quality |
| `replay-ssm-verify-rollback` | linear-attn | read-only committed GDN state during verify (spec decoding rollback) | −468 MiB, −135 µs/step at M=8 (2×3090) |
| `hybrid-prefix-cache-periodic-state-anchors` | kv-cache | prefix cache for hybrid GDN state (state can't be truncated like KV) | vLLM: follow-up on 24K doc ~23 s → ~1 s |
| `sparse-indexer-topk-selection` | attention | QSA indexer top-k on GPU without sorting | top-512 of 128K = 13 µs (RTX 5090) |
| `hyper-connection-q8-weight-only` | quant | Q8 hyper-connection weights (your llama.cpp GGUF likely has these at Q8/BF16; Strata does it at load) | **Strix Halo +9 % decode** |
| `hyper-connection-fusion` / `low-rank-hyper-connection-tensor-core-kernels` | model-specific | fold HC glue; 4-stream low-rank HC kernels | HC 4.58→2.20 ms per M=8 step |
| `ngram-embedding-table-off-gpu-async-row-gather` | model-specific | PLE (per-layer n-gram embedding) table off-GPU with async row gather | 41 GB BF16 table at 0 VRAM, <0.7 % of step once page-cached |
| **`native-mtp-chained-self-speculation`** | speculative | use the Qwen4 MTP layer recursively for multiple drafts | Qwen4-35B-A3B 2×3090: 152 tok/s at 15 ms/step; RTX 5090 9B: 85→152 |
| **`exact-speculative-rejection-sampling`** | sampling | spec sampling at T>0 | **Radeon 8060S 41.1 → 44.9 tok/s**, acceptance 52.8→59.9 % |
| `truncated-draft-vocabulary-head` | speculative | draft head over ~40–65K of the 248,320-token vocab | MTP head 85 → 41.25 MiB; 9B 85 → 152 tok/s |
| `suffix-automaton-shadow-view-drafting` | speculative | prompt-lookup/suffix drafting over JSON-escaped & diff views (agent edits) | llama.cpp-style `--spec-type draft-sam,draft-mtp` on Qwen4-35B-A3B: code_edit_json 64.3 → 81.3–84.7 tok/s, 99.1 % acceptance |
| `compressed-window-kv-speculative-rewind` | kv-cache | in-place rewind of windowed/compressed attention state after verify | rollback bit-identical 100/100 tokens |
| `llamacpp-mixed-kv-types-cpu-fallback` | kv-cache (pitfall) | **mixing -ctk and -ctv types silently runs attention on CPU** | ~15 tok/s instead of GPU speed — keep types matched |
| `retrained-mtp-head-override` | speculative | load a retrained multi-step MTP head as an override | 275 → 319 tok/s (DFlash2 → MTP-1207 INT4) |

## 5. What to measure first on the EVO-X3

Run from the repo root:

```bash
bash scripts/verify_ollama.sh      # Vulkan/RADV + 100 % GPU? warns with the fix if not
bash scripts/preflight.sh          # gfx1151, GTT/VRAM, RAM, tools
python3 scripts/bench_ollama.py --model selfforge-35b --drafts 0,1,2 --runs 3 --warmup
```

1. `verify_ollama.sh` must pass: `ollama ps` says **100% GPU**; logs show `Vulkan0` on **Radeon 8060S** — not CPU, not ROCm, not the RTX 5060 Ti.
2. **Verified on EVO-X3 (2026-12-20, Windows 11 Vulkan `GPU1`, Ollama `0.40.25`, `OLLAMA_KEEP_ALIVE=60m`):**
   - `SelfForge-35B-Gen6-Q4_K_M` (`draft=0`, `RENDERER/PARSER qwen4`): **59.7–60.1 tok/s median decode**, **837.8–1,036.3 tok/s prompt**, **0.06–0.09 s TTFT**, `100% GPU` (`21 GB` on `Vulkan0` + `13.7 GB` host PLE). `draft=1` and `draft=2` fail because Gen-6 GGUF omits the MTP (`nextn`) tensors.
   - `qwen4:35b-a3b` (official Ollama tag with MTP head): `draft=0` **59.5 tok/s** median (peak 60.0) → **`draft=1` 68.7 tok/s median / 71.1 tok/s peak (+15.5%)** → `draft=2` 57.9 tok/s median (peak 70.1; run 1 of each new draft depth reloads the runner). Created tuned `qwen4-35b-fast` (`num_ctx 32768`, `draft_num_predict 1`).
   - `llama-server` `b13559` Vulkan (`--spec-type ngram-mod --spec-draft-n-max 16 -c 32768 -b 2048 -ub 2048`): `57.6 tok/s` warm on `SelfForge-35B-Gen6`.
   - Across all runs, the RTX 5060 Ti stayed untouched (`2,325–2,505 MiB / 16,311 MiB`).
3. Try Q4_K_M vs Q8_0 (if you raised the GTT) on your own coding tasks: the Gen-6 card says Q8_0 is near-lossless; on 256 GB/s Q4_K_M should be roughly twice as fast — let the benchmark decide.
4. Only after the Ollama baseline works, look at the "going further" list: bigger `num_ctx` with a watch on memory, `-b/-ub` batch for long documents (llama.cpp), MTP depth sweeps, and the Strix Halo engines in the library's leaderboard (CIRU 162 / halogen 140 / gufo 115 / osmos 72 tok/s vs llama.cpp-style 73 / Ollama ~92 (tuned, code)).
5. If something fails: [TROUBLESHOOTING.md](./TROUBLESHOOTING.md).

Record every run in `results.tsv` (the bench script appends the rows for you).

## Sources for this file

- SelfForge-35B model card: <https://huggingface.co/joshuaswarren/SelfForge-35B> (Gen-6 files, sizes, llama.cpp ≥ b13494, memory tiers)
- Qwen4-35B-A3B config: <https://huggingface.co/Qwen/Qwen4-35B-A3B> (architecture fields quoted above)
- Inference Techniques library: <https://inference-optimization.lxe.co/> — entries tagged `Qwen4-35B-A3B`, plus `gdn-*`, `hyper-connection-q8-weight-only`, `exact-speculative-rejection-sampling`, `llamacpp-mixed-kv-types-cpu-fallback`, `competitor-engine-mining`, `speculation-on-off-governor`
- Strix Halo community guide (Ollama/Vulkan recipes, Ollama env flags, `draft_num_predict` sweep, ROCm-vs-Vulkan): <https://strixhaloguide.com/qwen4-strix-halo/> and <https://github.com/hogeheer499-commits/strix-halo-guide/blob/main/QWEN4_STRIX_HALO.md> — community measurements, not the library
- Ollama Qwen4 report / support: Ollama ≥ 0.40.21 (`qwen4_moe`), `OLLAMA_VULKAN=1`, `OLLAMA_IGPU_ENABLE=1` (ollama#17604 / #17895)
