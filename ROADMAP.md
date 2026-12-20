# Playbook review & upgrade backlog

**Review date:** 2026-12-20 · **Version reviewed:** 1.2.0 → **current:** 1.5.0

This is the "what does the playbook itself need" list, separate from `UPGRADES.md` (hardware/software upgrades for the machine).

## Gap review of the v1.2 playbook

| # | Gap found | Severity | Status in 1.3.0 |
|---|---|---|---|
| 1 | No table of contents; 200-line README hard to navigate | low | fixed — TOC added |
| 2 | Absolute paths (`/workspace/evo-x3/...`) baked into a public repo | medium | fixed — relative paths only |
| 3 | No troubleshooting page — every failure mode lived inside the long model file | high | fixed — `TROUBLESHOOTING.md` |
| 4 | No way to *measure*: the playbook quotes library/community numbers but nothing writes to `results.tsv` | high | fixed — `scripts/bench_ollama.py` (draft sweep, TTFT, tok/s, ledger) |
| 5 | No check that Ollama is actually on Vulkan/100 % GPU | high | fixed — `scripts/verify_ollama.sh` |
| 6 | No changelog / version history | low | fixed — `CHANGELOG.md` |
| 7 | No repeatable way to refresh the research (versions & library move weekly) | medium | fixed — README §7 "Refresh this playbook" |
| 8 | No syntax/test target for the scripts | low | fixed — `Makefile` `check` / `bench` / `verify` |
| 9 | `MODEL` file's Quick start pointed at `/workspace/...`, and `draft_num_predict` was not wired to a tool | medium | fixed — relative path + bench script |
| 10 | No single place says "what's still unmeasured" | medium | this file + README status legend |
| 11 | Commands expect a bash prompt on the EVO-X3; users on Windows are not addressed | low | open — Ollama on Windows Strix Halo is in the community guide but not tested here (see `MODEL` §3) |
| 12 | Only 2 models are covered (SelfForge-35B/Qwen4, Qwen3.8-Flash-Next/Strata) | medium | open — add a "pick a model" table when other models are tested |

## Backlog — highest value first

1. **Measure your box and fill `results.tsv`.** Everything in the repo is library‑ or community‑reported. The single biggest upgrade is real numbers from this EVO-X3:
   ```bash
   bash scripts/preflight.sh > preflight.txt
   bash scripts/verify_ollama.sh > verify.txt
   python3 scripts/bench_ollama.py --model selfforge-35b --drafts 0,1,2 --runs 3 --warmup
   ```
   Then update `MODEL-selfforge-35b.md` §3.4 and §5 with your own medians (keep the community row alongside).
2. **Sweep depth + context:** `--drafts 0,1,2,3` at `--num-ctx 4096` and `32768`; add the numbers. (~5 min each.)
3. **Q4_K_M vs Q8_0 head-to-head** (Q8_0 needs the GTT raised past ~64 GB): accuracy on one coding task + decode tok/s. `.pdf`-style outcome table in the file.
4. **eGPU (in the box now: RTX 5060 Ti 16 GB on OCuLink)** — follow [EGPU-5060TI.md](./EGPU-5060TI.md): (a) run llama.cpp RPC forward split on SelfForge-35B (`-ts 1,3` / `1,2`, q8 KV) vs the iGPU-only baseline, record in `results.tsv`; (b) run a 16 GB-fit reference model (e.g. Qwen3.6-27B Q4_K_M) to see the card's own 448 GB/s; (c) decide Ollama-on-CUDA vs Ollama-on-Vulkan device pinning.
5. **Runtime A/B:** Unsloth 0.1.938 (Qwen4 +10 % on Strix Halo claim), AMD HIP EP 0.5.4 (62.3 tok/s @16K), llama.cpp b13547 — same prompt, same context; keep only what wins on your tasks.
6. **Add per-model pages** (one markdown per model in `models/`), when more are tested.
7. ~~**Optional CI**~~ — **done in 1.4.0, green in 1.4.1**: `.github/workflows/check.yml` runs `make check` + executable-bit check on push/PR; first hosted run passed after the repo was made public (run [50631965020](https://github.com/scrimshawlife-ctrl/evo-x3-inference-playbook/actions/runs/50631965020), badge in README). Note: the earlier private-repo runs never started — GitHub account billing annotation (Actions minutes); public repos get free standard minutes.
8. **Watch-updates job:** a weekly reminder (cron) to run the §7 refresh commands — only if you want it automated.

## Not worth changing

- Splitting the README into a docs site — it's readable at 200 lines with a TOC.
- Copying benchmark tables from the community guide wholesale — links + a summary is enough; numbers change faster than the playbook.
- Adding zero-value badges/banners.

## How this playbook was built

- Hardware target + technique retrieval: `inference-optimization` skill (Inference Techniques library, 899 entries; query by hardware tag).
- Model facts: `Qwen/Qwen4-35B-A3B` `config.json`, `joshuaswarren/SelfForge-35B` model card.
- Ollama/Vulkan settings and the `draft_num_predict` sweep: Strix Halo Guide (strixhaloguide.com), Dec 2026; cross-checked against Ollama 0.40.21–0.40.25 release notes.
- Every file carries its sources; `NOTICE.md` lists licences.
