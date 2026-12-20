# AGENTS.md — EVO-X3 inference tuning

You are the coding agent working **on** a GMKtec EVO-X3:

- AMD Ryzen AI Max+ 395 (Zen 5, 16C/32T), Radeon 8060S (RDNA 3.5, 40 CU, `gfx1151`), 128 GB LPDDR5X-8000 unified memory, **256 GB/s**
- Linux is assumed unless `/etc/os-release` says otherwise. User must be in `render` + `video` groups; `/dev/kfd` must exist.
- The goal: get the most tokens/s (and the best prompt speed) out of this exact machine, using the Inference Techniques library as the source of ideas.

Read `README.md` (the playbook) and **`EGPU-5060TI.md`** (the box also has an RTX 5060 Ti 16 GB on OCuLink; Ollama uses one device at a time, llama.cpp RPC is the mixed path) first, then **`MODEL-selfforge-35b.md`** — the user's model is **SelfForge-35B** (`joshuaswarren/SelfForge-35B`, a Gen-6 fine-tune of `Qwen/Qwen4-35B-A3B`) run through **Ollama (newest; Qwen4 needs 0.40.21+)** on the **Vulkan/RADV** backend (`OLLAMA_VULKAN=1`, `OLLAMA_IGPU_ENABLE=1`, `HIP_VISIBLE_DEVICES=-1`); llama.cpp ≥ b13494 is the alternative route — and `techniques.json`. The library itself: <https://inference-optimization.lxe.co/> (repo <https://github.com/lxe/inference-optimization>). A local clone is at `/workspace/hermes/cache/scratch/inf-lib` on the Hermes box; on this machine clone it with `git clone --depth 1 https://github.com/lxe/inference-optimization`.

## Ground rules (from the library's methodology)

1. **Re-measure everything.** Library numbers are reports from other machines; only numbers from this machine go in `results.tsv`.
2. **One change at a time.** Runs: 3 per arm, fresh process each, interleave A/B, medians; check token ids on pairs where the change claims to be bit-exact. Keep a change only if it beats the A/A noise floor and agrees on a confirmation set (`aa-calibrated-keep-rule`).
3. **Classify switches** as bit-exact or bit-changing (`bitwise-exact-switch-sets`). Strata's gfx1151 default table is bit-exact; `STRATA_HC_Q8` and the opt-in "fast configuration" are not. Gate bit-changing wins with KL against the default (teacher-forced, > 1k positions) before making them default.
4. **Never ask the user to paste secrets; never change BIOS/firmware; never reboot the box without asking.** Kernel cmdline changes (ttm args) and BIOS memory settings are user decisions — propose, don't apply.
5. **Do not claim a speedup you have not measured** in `results.tsv`. Distinguish "measured here" from "library-reported".

## Order of work

0. **Model + runtime for this box:** SelfForge-35B GGUF in **newest Ollama on Vulkan/RADV** — `Modelfile` from the Q4_K_M (35.52 GB) or Q8_0 (59.08 GB) file, `PARAMETER num_ctx 4096` and `PARAMETER draft_num_predict 2` (Ollama's default 4 is slower than off; 1 for prose). Service env `OLLAMA_VULKAN=1 OLLAMA_IGPU_ENABLE=1 HIP_VISIBLE_DEVICES=-1 AMD_VULKAN_ICD=RADV OLLAMA_FLASH_ATTENTION=1`; verify 100% GPU in `ollama ps` and `Vulkan0`/RADV in `journalctl -u ollama`. Keep the KV cache at f16. llama.cpp ≥ b13494 is the alternative (`-ngl 99 -fa on --jinja`, matched `-ctk`/`-ctv`). Full detail: `MODEL-selfforge-35b.md` §3.
1. `bash scripts/preflight.sh` → save the output next to `results.tsv`. Confirm `gfx1151`, GTT size, memory, driver version.
2. Install **Strata** for gfx1151 (`docs/STRIX_HALO.md` in Niko1221/Strata; Linux AppImage or `strata launch`; or build from source with ROCm 7.14.1). If building by hand, set `STRATA_HIPBLASLT_TUNING` to the `gfx1151-hipblaslt-100401.txt` table (ROCm 7.14.1) or it loses the prompt GEMM win.
3. Baseline: Qwen3.8-Flash-Next IQ3_S (or UD-IQ4_XS) at 8K and 128K context; flags `--spec 4 --mtp --mtp-q4 all --lookup-chain 3 --prefill 16384`; record prompt tok/s and output tok/s. Expected band from the library: prompt ~1.2-1.3K tok/s, decode ~43-60 tok/s.
4. Apply the **fast configuration** env block from `README.md` §4.3, measure, gate quality with KL, then keep or drop.
5. Tune spec decoding: `--spec` depth, `--mtp`, `--mtp-q4 all`, `--lookup-chain`; test greedy (T=0) vs sampled (T>0) — the library's `exact-speculative-rejection-sampling` is the T>0 path and was +3.8 tok/s on 8060S.
6. Try alternative packs only if memory is the limit: Gyro-S/M (trellis, smaller), or ds4 if the model is > 128 GB.
7. If something hangs: work through the ROCm host-memory checklist (`README.md` §4.5) before suspecting kernels.
8. When done: write the winning env block + flags + `--expert-cache` number into the user's config; summarise measured gains in one table; list what did *not* win.

## Useful commands

- Search the library: `python3 scripts/query_lib.py --hardware "Strix Halo"` (API) or `--local <clone> --hardware "gfx1151"`
- Verify Ollama on Vulkan: `bash scripts/verify_ollama.sh`
- Benchmark + write the ledger: `python3 scripts/bench_ollama.py --model selfforge-35b --drafts 0,1,2 --runs 3 --warmup`
- If something fails: `TROUBLESHOOTING.md`
- Read a full technique: `curl -s https://inference-optimization.lxe.co/api/techniques/<id> | python3 -m json.tool | less`
- Competitor engines to study: CIRU, halogen, gufo, strix-llama.cpp, osmos (all recorded faster than Strata on Qwen4-35B-A3B on Strix Halo), plus Abyss (43.9 tok/s on a 177B model at 250K context).
