# Sources and attribution

This repository is a compiled playbook for running LLM inference on a GMKtec
EVO-X3 (AMD Ryzen AI Max+ 395 / Radeon 8060S, `gfx1151`, 128 GB unified
LPDDR5X-8000). It summarises and links public sources; it does not redistribute
their code or model weights.

## Primary sources

- **Inference Techniques** — <https://inference-optimization.lxe.co/> ·
  <https://github.com/lxe/inference-optimization> (CC0 1.0 Universal).
  Technique ids, reported results and links are quoted/summarised in
  `README.md`, `MODEL-selfforge-35b.md`, `techniques.json` and `AGENTS.md`.
  The library's benchmark numbers are *reports from other machines*; the CC0
  licence covers the library's own text and code.
- **SelfForge-35B** by joshuaswarren — <https://huggingface.co/joshuaswarren/SelfForge-35B>
  (Apache-2.0 model card; built on `Qwen/Qwen4-35B-A3B`). File names, sizes,
  quant guidance and benchmark claims are from its model card.
- **Qwen/Qwen4-35B-A3B** — <https://huggingface.co/Qwen/Qwen4-35B-A3B>
  (architecture facts taken from its `config.json`: 40 layers = 30 GDN +
  10 full-attention, 256 experts / top-8, vocab 248,320, 1M max context,
  MTP layer, PLE, hyper-connections).
- **Strix Halo Guide** — <https://strixhaloguide.com/qwen4-strix-halo/> ·
  <https://github.com/hogeheer499-commits/strix-halo-guide> (MIT,
  Copyright (c) 2026 Hoge-heer-499). The Ollama + Vulkan settings,
  `draft_num_predict` sweep and related community numbers in
  `MODEL-selfforge-35b.md` §3 are a summary of its reported measurements,
  used with attribution. Treat them as community results, not as the
  Inference Techniques library's.
- **Strata** — <https://github.com/Niko1221/Strata> (MIT) — Strix Halo setup
  guide and the gfx1151 defaults / HIPBLASLt tuning table referenced in the
  playbook.
- **Ollama** release notes (0.40.21–0.40.25) — <https://github.com/ollama/ollama/releases>
  — Qwen4 support, Vulkan mmap fix for integrated GPUs (0.40.22) and the
  malformed tool-call fix (0.40.24).
- **llama.cpp** releases b12992 / b13023+ — <https://github.com/ggml-org/llama.cpp/releases>
  — Qwen4 (`Qwen4MoeForConditionalGeneration`) support, MTP/Vulkan fixes.
- **go-gpu/ROCm, AMD, GMKtec specs** — the EVO-X3 hardware spec table was
  compiled from public reviews and product pages (igor'sLAB, Tom's Hardware,
  minipcspecs, MadeByAgents, soothill); verify against your exact unit.

## Trademarks

AMD, Ryzen, Radeon and Qwen are trademarks of their respective owners. This
repository is unofficial and is not affiliated with or endorsed by GMKtec,
AMD, Alibaba/Qwen, Ollama, or the Inference Techniques maintainers.

## What is *not* in this repo

No model weights, no credentials, no copyrighted music or images. The
`results.tsv` file is an empty ledger for your own benchmark runs; the numbers
in the markdown files are labelled as library-reported or community-reported
unless measured on your own machine.
