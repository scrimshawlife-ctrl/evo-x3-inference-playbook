# Troubleshooting

Symptom → cause → fix, for this box (EVO-X3 · Strix Halo `gfx1151` · SelfForge-35B / Qwen4 · Ollama + Vulkan).
If nothing here fits, run `bash scripts/verify_ollama.sh` and attach its output + the last 50 lines of
`journalctl -u ollama -n 50 --no-pager`.

## First: collect the three diagnostics

```bash
ollama --version                                    # need >= 0.40.21 for Qwen4
ollama ps                                           # must say 100% GPU while a model is loaded
journalctl -u ollama -n 200 --no-pager | grep -iE 'vulkan|rdna|8060|gfx|backend'
```

## Ollama / model loading

| Symptom | Cause | Fix |
|---|---|---|
| `qwen4_moe is not supported` / `unknown model architecture` | Ollama older than 0.40.21 (Qwen4 support landed there) | upgrade Ollama (`curl -fsSL https://ollama.com/install.sh | sh`), then re-pull / re-create the model |
| `ollama ps` shows **CPU** or a partial GPU %, output ~2–15 tok/s | the service is not on Vulkan/RADV: `OLLAMA_VULKAN=1` and/or `OLLAMA_IGPU_ENABLE=1` missing, HIP/ROCm picked instead | add `OLLAMA_VULKAN=1`, `OLLAMA_IGPU_ENABLE=1`, `HIP_VISIBLE_DEVICES=-1`, `AMD_VULKAN_ICD=RADV` to the service env (`sudo systemctl edit ollama`), `sudo systemctl restart ollama`, re-check `ollama ps` |
| `Failed to allocate pinned memory` on load | Ollama < 0.40.22 (Vulkan iGPU mmap fix) | upgrade to 0.40.22+ |
| `ollama create selfforge-35b -f Modelfile` works but `ollama run` fails / no template | `FROM` points at a file Ollama cannot parse, or the Qwen4 chat template / parser is missing | run `ollama show --modelfile selfforge-35b`; add `RENDERER qwen4` and `PARSER qwen4` to the Modelfile and recreate; check the `FROM` path is absolute |
| Model only partly on GPU / `size_vram` much smaller than the file | GTT too small (Linux default ≈ half RAM) or another process holds the iGPU | check `free -h` and the GTT boot args in `MODEL-selfforge-35b.md` §3; stop other GPU jobs |
| Q8_0 (59 GB) won't load or swaps | 59 GB + context is tight in a default ~64 GB GTT | use Q4_K_M, or raise the GTT (`ttm.pages_limit=…`, `amdgpu.gttsize=…`, `amd_iommu=off`) — see `UPGRADES.md` |
| Load takes ~20 s every time | model was unloaded; `OLLAMA_KEEP_ALIVE` default is short | keep it warm: set `OLLAMA_KEEP_ALIVE=30m` (or send a message every few minutes); cold load is expected |
| `curl: connection refused` on `127.0.0.1:11434` | service stopped, or listening on another port/interface | `systemctl status ollama`, `systemctl start ollama`; check `OLLAMA_HOST` |

## Speed / quality

| Symptom | Cause | Fix |
|---|---|---|
| Decode is ~50–65 tok/s where you expect ~90+ | Ollama's default `draft_num_predict` is 4 (slower than off on prose) | set `PARAMETER draft_num_predict 2` (code/short) or `1` (long prose) in the Modelfile — the sweep is in `MODEL-selfforge-35b.md` §3.4 |
| `GGML_ASSERT(... "MTP block missing, load the model with MTP enabled")` / HTTP 500 with `draft_num_predict` 1 or 2 | The GGUF (verified on `SelfForge-35B-Gen6-Q4_K_M.gguf`) does not bundle the Qwen4 MTP (`nextn`) draft tensors | Set `PARAMETER draft_num_predict 0` (plus `RENDERER qwen4` and `PARSER qwen4`) in the Modelfile and recreate, or use an MTP-enabled model/tag such as `ollama pull qwen4:35b-a3b` |
| Drafting on/off barely changes speed | model has no MTP head, or the build ignores `draft_num_predict` | check `ollama show --modelfile`; test 0 vs 2; see the MTP note in `MODEL-selfforge-35b.md` |
| At ~64K context, replies become `////` or garbage | KV cache set to `q8_0` | **keep the KV cache at f16** (default); do not set `OLLAMA_KV_CACHE_TYPE=q8_0` for long documents |
| Slow first token on long prompts | long prompt prefill; read buffering | batch settings only on llama.cpp (`-b/-ub`), see `MODEL-selfforge-35b.md` §3.5; on Ollama try a smaller context or a shorter system prompt |
| Tokens/s halves after another app was open | another GPU/RAM consumer (browser video, another LLM) | close it; check `amd-smi` / `journalctl` |
| Tool calls fail when no tools were sent | Ollama < 0.40.24 | upgrade (0.40.24 fixes malformed tool-call error) |
| Temperature 0 keeps answering the same — fine; but strange repetition | repeat/presence penalty, or thinking mode | reset penalties; try `think: false` (Ollama 0.40.22+ thinking levels: off/low/high/xhigh) |

## Vulkan / driver

| Symptom | Cause | Fix |
|---|---|---|
| Vulkan slow or wrong device | AMDVLK won ICD selection | `AMD_VULKAN_ICD=RADV` in the service env; `vulkaninfo --summary` must show Radeon 8060S + **RADV** |
| `vulkaninfo` shows nothing | Mesa/RADV missing | `sudo apt install -y vulkan-tools`; use a current Mesa (26.x) — see `UPGRADES.md` |
| Swap from Vulkan/ROCm to the other | you follow an old guide that sets ROCm for everything | keep `HIP_VISIBLE_DEVICES=-1`; Vulkan was the faster, correct-output path on this chip in the Dec 2026 community tests (`UPGRADES.md`) |
| `gpu reset` / `amdgpu` errors in `dmesg` | driver/firmware issue, sometimes heavy VRAM eviction | reboot; make sure the kernel/firmware are recent; report `dmesg` lines; do not run a desktop and a 90% VRAM model at once |
| WSL | not supported — the AMD engines hang there | run on bare-metal Linux or Windows |

## Writes to `results.tsv`

If a benchmark row looks wrong: `python3 scripts/bench_ollama.py --help`; the TSV header must be present once
(`run	date	engine	git	env	flags	model	quant	kv	ctx	prompt_toks	prompt_tps	output_tps	note`).
Empty cells are fine. Never put tabs inside a field — the script already sanitises that.

## Reproduce / report

```bash
bash scripts/preflight.sh          > preflight.txt
bash scripts/verify_ollama.sh      > verify.txt
ollama --version                   >> verify.txt
journalctl -u ollama -n 200 --no-pager > ollama-journal.txt
python3 scripts/bench_ollama.py --model selfforge-35b --drafts 0,1,2 --runs 3 --warmup
```

Keep `results.tsv` and the three text files together; they are what the playbook's numbers are
supposed to come from.
