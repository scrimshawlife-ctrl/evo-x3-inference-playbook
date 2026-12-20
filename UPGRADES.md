# Upgrade research — EVO-X3 / SelfForge-35B / Ollama + Vulkan

> **Update (2026-12-20):** the eGPU is now in the box — an **RTX 5060 Ti 16 GB on OCuLink**. The dual-GPU plan is in [EGPU-5060TI.md](./EGPU-5060TI.md); the eGPU rows below are kept as background/comparison (an AMD R9700 is no longer a purchase to consider).

**As of 2026-12-20.** What can be upgraded on this EVO-X3, what it would buy you, and what is out there in software. Numbers are community/AMD/library-reported and cited; nothing here was benchmarked on this unit.

---

## TL;DR

| | Upgrade | Expected gain | Verdict |
|---|---|---|---|
| Hardware | **eGPU via rear OCuLink** (PCIe 4.0 x4, not hot-plug) — e.g. Radeon AI PRO R9700 32 GB | ~**2× decode** on Qwen3.8-Flash-Next with Strata peer (90.7 vs 45 tok/s on 8060S alone; 102 tok/s custom engine at 4–16K ctx) | the only real performance upgrade; ~$1.3k+ |
| Hardware | **Second M.2 2280 PCIe 4.0 x4** (slot is free) | storage only, up to 16 TB total (2×8 TB); already have a 4 TB drive | cheap, easy, no speed effect |
| Hardware | **RAM** 128 GB LPDDR5X-8000 | **soldered — not upgradeable** | — |
| Software | **Ollama 0.40.25** (19 Dec) | llama.cpp bumped to **b13494** (the Qwen4-capable tag), Qwen4 draft-model crash fix, malformed tool-call fix | **free — do now** |
| Software | **llama.cpp b13547** (20 Dec) | if you also run llama.cpp: Qwen4 MTP hidden-norm fix, Vulkan vision fixes (since b13023) | free |
| Software | **Strata 0.2.35** (19 Dec) | latest Strix Halo engine (optional, alternative to Ollama) | free |
| Software | **Unsloth 0.1.938-beta** (19 Dec) | "Qwen4 on Strix Halo runs up to 10 % faster with ROCm and Vulkan" (v0.1.932, 11 Dec) | optional, beta |
| Software | **AMD HIP EP / FastFlow 0.5.4** (9 Dec) | Qwen4 day-0 on Strix Halo: 62.3 tok/s @16K ctx, TTFT 0.90 s @2K / 7.13 s @16K | optional, worth A/B vs Ollama |
| New box | **Gorgon Halo** (Ryzen AI Max 400) 192 GB | same RDNA 3.5, 192 GB (160 GB VRAM), ~$7.4k class machine | not worth it |
| New box | **Medusa Halo** (Ryzen AI Max 500) | Zen 6 + RDNA 5 + LPDDR6, rumoured 2027–28 | wait, if you ever replace the box |
| Library | Inference Techniques | still 899 techniques; 17–20 Dec additions are Apple/Metal & CUDA, **none new for gfx1151** | nothing new to apply |

---

## 1. Hardware — what actually fits an EVO-X3

| Component | What you have | Upgrade path | Evidence / caveats |
|---|---|---|---|
| Memory | 128 GB LPDDR5X-8000, 256-bit, soldered | **none** — not upgradeable | product spec + tear-downs; the 64 GB variant is the only other factory option |
| GPU | Radeon 8060S, 40 CU RDNA 3.5 | **eGPU over rear OCuLink, PCIe 4.0 x4** — not hot-pluggable (power off before plugging) | see below |
| Storage | 1× NVMe (e.g. 4 TB Lexar NQ790) + **one free M.2 2280 PCIe 4.0 x4** | add a second NVMe, up to 16 TB total | fit two 4 TB drives: a heatsink on one drive can foul the other slot; a low-profile aftermarket heatsink works |
| BIOS / EC | `EVO-X3_V1.01` (17 Jun 2026) | no newer BIOS published by GMKtec as of Dec 2026 | owners note GMKtec's update cadence is weak — check support page periodically |
| Wi-Fi / BT | Wi-Fi 7 + BT 5.4 | no user-facing upgrade | — |
| NPU | 50 TOPS XDNA2 (up to 126 TOPS total platform) | not used by Ollama (llama.cpp/Vulkan); dedicated NPU runtimes exist (community: 160 tok/s on a code edit) | separate software track, see strixhaloguide NPU section |

### The OCuLink eGPU option in more detail

- **Link**: PCIe 4.0 x4 (~7.9 GB/s one way); different from USB4 (which tunnels PCIe Gen3 x4 / ~3.9 GB/s). Not hot-pluggable.
- **BIOS before you plug it in**: enable *Above 4G Decoding* and *Resizable BAR*, disable *CSM / Legacy Boot*, and fix the relevant PCIe slot at Gen4 rather than Auto (community eGPU guide; the EVO-X3 exposes these under its AMI BIOS).
- **A tested pairing**: Radeon AI PRO R9700 32 GB over OCuLink next to the 128 GB Strix Halo, as a Strata 0.2.21 "expert peer" (`--peer-device 1`, engine self-built for `gfx1151;gfx1201`, BIOS UMA 2 GB, `ttm.pages_limit=31457280`): Qwen3.8-Flash-Next at 256K context → **90.7 tok/s chat decode** (8060S alone ≈45; R9700 alone ≈75.4), 88.8 tok/s agent decode, 1,664 tok/s 32K prefill, 1.38 s agent first token.
- **Custom engine route**: `strixpro` (MTP depth 3 + prompt lookup) reports **102 tok/s** at 4–16K ctx, 82 at ~100K, 71 at ~980K on the same OCuLink R9700 pair; plain llama.cpp on the iGPU alone was 29–34 tok/s on Qwen3.8-Flash-Next.
- **What this means for SelfForge-35B**: the whole Q4_K_M file is 35.5 GB, so it does not fit in the R9700's 32 GB alone; an eGPU helps via Strata-style expert splitting / peer mode (part of the model on the 8060S's 128 GB pool, part on the R9700) — the measured +2× above is on a 3.8-Flash-Next workload of the same family. Treat the size of the gain for SelfForge as unmeasured until you test it.
- **Alternative eGPUs**: an RTX 5070 Ti 16 GB / RTX 5090 / RTX PRO 6000 are reported to work over OCuLink-style links; AMD is the simpler driver story on Linux (same ROCm/RADV stack), and a second 32 GB card is the only way to add meaningful VRAM to a 128 GB unified box.
- **Cost**: R9700 32 GB ≈ $1.3k+, OCuLink enclosure + PSU ≈ $150–300. Compare that with what you get from the free software updates first.

### Not recommended: buying a newer Strix Halo

- **Gorgon Halo / Ryzen AI Max 400** (e.g. Ryzen AI Max+ PRO 495) has shipped since late Sep 2026 in mini PCs with **192 GB LPDDR5X** (up to 160 GB as graphics), e.g. MINISFORUM MS-S1 MAX-P495 (~$7,399 with 2 TB). It is a mid-cycle refresh: same RDNA 3.5 40 CU iGPU class, memory ~8,533 MT/s. Not a generational jump.
- **Medusa Halo / Ryzen AI Max 500** (Zen 6, 48 CU RDNA 5, LPDDR6, ~80 % more memory bandwidth in leaks) is a 2027–2028 product, reportedly not before CES 2028 per some leaks. That is your next real upgrade — not a 2026 refresh.

---

## 2. Software — what changed and what to do

| Software | Latest (2026-12-20) | What's new that matters here | Action |
|---|---|---|---|
| **Ollama** | **0.40.25** (19 Dec; tagged pre-release, 0.40.24 is stable) | `llama.cpp: version bump b13494` (the tag the SelfForge card names as first with `Qwen4MoeForConditionalGeneration`); Qwen4 draft-model crash fix; Qwen models no longer error on malformed tool call with no tools requested. 0.40.22 added: **Vulkan mmap for integrated GPUs** (the `Failed to allocate pinned memory` fix on shared-memory GPUs) and Qwen4 thinking levels (off/low/high/xhigh) | upgrade (`install.sh · ollama update`); then re-run the `ollama ps` / `journalctl` Vulkan check and the 0 vs 2 `draft_num_predict` A/B |
| **llama.cpp** | **b13547** (20 Dec) | Qwen4 `qwen4exp` MTP hidden-normalisation fix (#33778) and Vulkan vision/FP16 matmul RDNA3/4 speed-up (#33800) landed around b13005–b13023; b13547 is now head | only if you run `llama-server`; rebuild or grab the new Vulkan release |
| **Strata** | **0.2.35** (19 Dec) | Strix Halo setup unchanged (`linux-x86_64-hip-halo`, gfx1151 HIPBLASLt table); latest fixes | `strata` update if you use it; not needed for Ollama |
| **Unsloth** | 0.1.938-beta (19 Dec) | "Qwen4 on Strix Halo runs up to **10 % faster with ROCm and Vulkan**" (0.1.932, 11 Dec); "2× faster Qwen4" in 0.1.938; AMD NPU Q4NX support; new Qwen4 quants down to 9.3 GB combined RAM | optional alternative app if you want to compare against Ollama's 92 tok/s |
| **AMD HIP EP / FastFlow** | 0.5.4 (9 Dec) | Day-0 Qwen4-35B-A3B on Ryzen AI Max: **62.3 tok/s decode at 16K ctx on Strix Halo**, TTFT 0.90 s @2K / 7.13 s @16K (PRO 495: 62.6) | optional; a different runtime, test side-by-side |
| **Qwen4 MTP weights** | Dec 7 update | new MTP file: +4.7 % code / +5.0 % prose on llama.cpp b13023; main weights unchanged; Ollama's `qwen4:35b-a3b` still shipped the old file on Dec 10 | nothing to do in Ollama; watch for a tag refresh |
| **SelfForge-35B** | Gen-6 (repo last modified 20 Dec 02:44) | no Gen-7; a sibling `SelfForge-30B-Dense` appeared 20 Dec (different, dense model) | stay on Gen-6 |
| **Qwen4 base** | unchanged since release | 35B-A3B, 3B active, MTP, 1M ctx | — |
| **Kernel / Mesa** | Mesa RADV 26.x (guide's box: 26.3.1), kernel 6.17–7.0 | Vulkan/RADV is the recommended Strix Halo path | keep distro-updated; `vulkaninfo --summary` should say Radeon 8060S + RADV |
| **Inference Techniques library** | 899 techniques | no new gfx1151 / Strix Halo / 8060S entries since 12-19; the newest 17–20 Dec additions are Apple Metal 4.1 and CUDA topics | the technique set in `techniques.json` is current — nothing new to add |

### Upgrades that need no action

- **Kernel boot args** — if you set the 128 GB GTT boot args already (`amdgpu.gttsize=131072 ttm.pages_limit=31457280 amdgpu.cwsr_enable=0` per the Strix Halo guide, or `ttm.pages_limit=29360128 ttm.page_pool_size=29360128 amd_iommu=off` from the library's box) there is nothing to push in this update round; just re-check `free -h` sees ≥ 52 GiB and 43 GiB available before tests.

---

## 3. Recommended sequence

1. **Free, today:** upgrade to **Ollama 0.40.25** (or 0.40.24 stable), keep the Vulkan env from `MODEL-selfforge-35b.md` §3.2, re-run the `draft_num_predict` sweep (0 / 1 / 2) after the upgrade, log in `results.tsv`.
2. **Free, optional:** if you also use `llama-server`, move to **b13547**; if you want a second opinion, try **Unsloth 0.1.938** or **HIP EP 0.5.4** on your own prompts — only keep what beats 92 tok/s / 65 tok/s prose on your tasks.
3. **Cheap hardware:** add the second M.2 NVMe if you want the storage (nothing to tune; it will not change tok/s for a model that fits in RAM).
4. **Only if you need a real speed jump:** OCuLink eGPU (Radeon AI PRO R9700 32 GB). Budget ~ $1.5k (card + enclosure + PSU), enable Above 4G / ReBAR / CSM-off / Gen4 in BIOS, power off before plugging. Expect ~2× on Qwen3.8-class workloads per the Strata peer test; SelfForge-35B is unmeasured with an eGPU so test before committing.
5. **Do not** buy a Gorgon Halo 192 GB box as an "upgrade"; wait for Medusa Halo (2027–28) if the next platform is what you're after.

---

## Sources

- Ollama releases 0.40.22 → 0.40.25: <https://github.com/ollama/ollama/releases> · latest.md/ollama (0.40.25, 19 Dec 2026)
- llama.cpp releases b13023 / b13547: <https://github.com/ggml-org/llama.cpp/releases>
- Strata releases: <https://github.com/Niko1221/Strata/releases> (v0.2.35, 19 Dec 2026)
- Unsloth changelog: <https://unsloth.ai/docs/new/changelog> (0.1.932 Dec 11: "Qwen4 on Strix Halo runs up to 10% faster with ROCm and Vulkan"; 0.1.938 Dec 19)
- AMD technical article, "Day-0 Qwen4-35B-A3B on AMD Ryzen AI Max: 109 TPS, ready to run today" (9 Dec 2026): <https://www.amd.com/en/developer/resources/technical-articles/2026/day-0-qwen4-35b-a3b-on-amd-ryzen-ai-max.html>
- Strix Halo + R9700 over OCuLink, Strata 0.2.21 peer / MTP notes: <https://vramcalculator.com/strix-halo-1m-context-usb4-egpu/> · <https://getrigbase.com/builds/strix-halo-r9700-oculink-strixpro-qwen38-flash-next/>
- EVO-X3 hardware / OCuLink / M.2: <https://www.pcworld.com/article/3251954/gmktec-evo-x3-review.html> · <https://www.soothill.io/blog/2026/08/03/gmktec-evo-x3-hardware-bios-nvme-baseline/> · <https://www.servethehome.com/gmktec-evo-x3-mini-pc-review/> · <https://www.tweakers.net/nieuws/249752/>
- eGPU BIOS settings: <https://note.com/zephel01/n/n2cb1151ddd8e>
- Gorgon Halo / Medusa Halo: <https://www.ultrabookreview.com/70408-amd-hardware-explained/> · <https://www.tomshardware.com/pc-components/cpus/amds-future-medusa-halo-apus-could-use-lpddr6-ram-new-leak-suggests-ryzen-ai-max-500-series-could-have-80-percent-more-memory-bandwidth> · <https://www.techpowerup.com/news-tags/Medusa%20Halo>
- Inference Techniques library API: <https://inference-optimization.lxe.co/api/techniques?sort=newest&limit=30>
- Strix Halo Guide (Ollama + Vulkan, `draft_num_predict`, NPU): <https://strixhaloguide.com/qwen4-strix-halo/>
