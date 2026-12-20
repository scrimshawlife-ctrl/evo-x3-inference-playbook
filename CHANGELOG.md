# Changelog

All notable changes to this playbook. Dates are UTC. Format loosely follows [Keep a Changelog](https://keepachangelog.com/).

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
