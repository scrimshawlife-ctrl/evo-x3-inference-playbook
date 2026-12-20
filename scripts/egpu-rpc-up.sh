#!/usr/bin/env bash
# egpu-rpc-up.sh — start the llama.cpp stack on the EVO-X3 with or without the RTX 5060 Ti.
#
# Modes
#   igpu (default)  llama-server on the Radeon 8060S only. The RTX 5060 Ti is NOT touched
#                   (leave it to ComfyUI). Nothing runs on the eGPU.
#   rpc             llama-server on the 8060S (ROCm) + rpc-server on the RTX 5060 Ti (CUDA),
#                   split across both GPUs (see EGPU-5060TI.md). Refuses to start while the
#                   NVIDIA card is already busy (e.g. ComfyUI) unless --force is passed.
#
# Usage
#   scripts/egpu-rpc-up.sh --mode igpu --model /path/to/model.gguf
#   scripts/egpu-rpc-up.sh --mode rpc  --model /path/to/model.gguf --ts 1,3
#   scripts/egpu-rpc-up.sh --mode rpc  --model /path/to/model.gguf --ts 1,1 --ctx 262144 --kv q8_0
#   scripts/egpu-rpc-up.sh --mode rpc  --dry-run
#   scripts/egpu-rpc-down.sh
#
# Split guide (see EGPU-5060TI.md §2):
#   ~14 GB model -> reverse RPC or igpu;   ~16 GB -> -ts 1,1;   ~25 GB -> -ts 1,3;   ~35 GB+ -> -ts 1,3 / 1,2 (unmeasured)
#
# Prerequisites: two llama.cpp builds with RPC enabled (see EGPU-5060TI.md §2):
#   --rocm-build DIR   -DGGML_HIP=ON  -DGGML_RPC=ON   (main server; default ./build-rocm-rpc)
#   --cuda-build DIR   -DGGML_CUDA=ON -DGGML_RPC=ON   (rpc-server;  default ./build-cuda-rpc)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="${RUN_DIR:-$REPO_ROOT/.run}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
ROCM_BUILD="${ROCM_BUILD:-$REPO_ROOT/build-rocm-rpc}"
CUDA_BUILD="${CUDA_BUILD:-$REPO_ROOT/build-cuda-rpc}"

MODE="igpu"
MODEL="${LLAMA_MODEL:-}"
TS="1,1"
CTX="32768"
KV="f16"
BATCH="8192"
UBATCH="1024"
HOST="127.0.0.1"
PORT="8080"
RPC_PORT="50052"
ALIAS="local"
FORCE=0
DRY_RUN=0
SPEC=0
MAX_GPU_USED_MIB="${MAX_GPU_USED_MIB:-512}"

usage() { sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'; exit 0; }

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="${2:-}"; shift 2 ;;
    --model) MODEL="${2:-}"; shift 2 ;;
    --ts) TS="${2:-}"; shift 2 ;;
    --ctx) CTX="${2:-}"; shift 2 ;;
    --kv) KV="${2:-}"; shift 2 ;;
    --batch) BATCH="${2:-}"; shift 2 ;;
    --ubatch) UBATCH="${2:-}"; shift 2 ;;
    --host) HOST="${2:-}"; shift 2 ;;
    --port) PORT="${2:-}"; shift 2 ;;
    --rpc-port) RPC_PORT="${2:-}"; shift 2 ;;
    --alias) ALIAS="${2:-}"; shift 2 ;;
    --rocm-build) ROCM_BUILD="${2:-}"; shift 2 ;;
    --cuda-build) CUDA_BUILD="${2:-}"; shift 2 ;;
    --spec) SPEC=1; shift ;;
    --force) FORCE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage ;;
    *) echo "unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
done

case "$MODE" in igpu|rpc) ;; *) echo "--mode must be igpu or rpc" >&2; exit 2 ;; esac
case "$KV" in f16|q8_0) ;; *) echo "--kv must be f16 or q8_0" >&2; exit 2 ;; esac
[ -n "$MODEL" ] || { echo "ERROR: --model /path/to/model.gguf is required (or set LLAMA_MODEL)" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "ERROR: model not found: $MODEL" >&2; exit 2; }

mkdir -p "$RUN_DIR"
LLAMA_SERVER="$ROCM_BUILD/bin/llama-server"
RPC_SERVER="$CUDA_BUILD/bin/rpc-server"

# --- already running? ---
if [ -f "$RUN_DIR/llama-server.pid" ] && kill -0 "$(cat "$RUN_DIR/llama-server.pid")" 2>/dev/null; then
  echo "llama-server already running (pid $(cat "$RUN_DIR/llama-server.pid")). Run scripts/egpu-rpc-down.sh first." >&2
  exit 1
fi

# --- mode-specific preflight (skipped for --dry-run) ---
if [ "$DRY_RUN" -eq 0 ] && [ "$MODE" = "rpc" ]; then
  [ -x "$RPC_SERVER" ] || { echo "ERROR: $RPC_SERVER not found. Build the CUDA+RPC tree (--cuda-build)." >&2; exit 1; }
  if command -v nvidia-smi >/dev/null 2>&1; then
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')"
    if [ -n "${used:-}" ] && [ "$used" -gt "$MAX_GPU_USED_MIB" ] 2>/dev/null; then
      if [ "$FORCE" -eq 0 ]; then
        echo "STOP: the RTX 5060 Ti is in use — ${used} MiB allocated on it (limit ${MAX_GPU_USED_MIB} MiB)." >&2
        echo "      ComfyUI (or another CUDA job) holds the eGPU. Free it, or use '--mode igpu', or pass --force." >&2
        exit 1
      else
        echo "WARN: RTX 5060 Ti has ${used} MiB in use; continuing because --force." >&2
      fi
    fi
  else
    echo "WARN: nvidia-smi not found — cannot check whether the eGPU is free." >&2
  fi
  if ss -ltn 2>/dev/null | grep -q ":${RPC_PORT} "; then
    echo "ERROR: port ${RPC_PORT} already in use (rpc-server from another run?)." >&2
    exit 1
  fi
elif [ "$DRY_RUN" -eq 0 ]; then
  if ss -ltn 2>/dev/null | grep -q ":${PORT} "; then
    echo "ERROR: port ${PORT} already in use (another llama-server?)." >&2
    exit 1
  fi
fi
[ "$DRY_RUN" -eq 1 ] || [ -x "$LLAMA_SERVER" ] || { echo "ERROR: $LLAMA_SERVER not found. Build the ROCm+RPC tree (--rocm-build)." >&2; exit 1; }

# --- commands ---
ROCM_ENV=(env "HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION:-11.5.1}" \
  "HSA_ENABLE_SDMA=${HSA_ENABLE_SDMA:-0}" \
  "LD_LIBRARY_PATH=${ROCM_BUILD}/bin:${ROCM_PATH}/lib:${ROCM_PATH}/llvm/lib:${LD_LIBRARY_PATH:-}")
CUDA_ENV=(env "LD_LIBRARY_PATH=${CUDA_BUILD}/bin:${CUDA_HOME}/compat:${CUDA_HOME}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}")

SERVER_ARGS=(-m "$MODEL" --alias "$ALIAS" -c "$CTX" -ngl 999 -fa on -b "$BATCH" -ub "$UBATCH"
  --cache-type-k "$KV" --cache-type-v "$KV" --parallel 1 --jinja --no-mmap
  --host "$HOST" --port "$PORT")
[ "$SPEC" -eq 1 ] && SERVER_ARGS+=(--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.25)

if [ "$MODE" = "rpc" ]; then
  SERVER_ARGS+=(--rpc "127.0.0.1:${RPC_PORT}" -ts "$TS")
fi

if [ "$DRY_RUN" -eq 1 ]; then
  [ "$MODE" = "rpc" ] && printf '%q ' "${CUDA_ENV[@]}" "$RPC_SERVER" --host 127.0.0.1 --port "$RPC_PORT" && echo
  printf '%q ' "${ROCM_ENV[@]}" "$LLAMA_SERVER" "${SERVER_ARGS[@]}"; echo
  exit 0
fi

# --- start rpc-server (CUDA, eGPU) first ---
RPC_PID=""
cleanup() {
  if [ -n "$RPC_PID" ] && kill -0 "$RPC_PID" 2>/dev/null; then kill "$RPC_PID" 2>/dev/null || true; fi
}
trap cleanup ERR
if [ "$MODE" = "rpc" ]; then
  echo "starting rpc-server on the RTX 5060 Ti (port ${RPC_PORT}) ..."
  "${CUDA_ENV[@]}" "$RPC_SERVER" --host 127.0.0.1 --port "$RPC_PORT" >"$RUN_DIR/rpc-server.log" 2>&1 &
  RPC_PID=$!
  echo "$RPC_PID" > "$RUN_DIR/rpc-server.pid"
  for _ in $(seq 1 60); do
    if ! kill -0 "$RPC_PID" 2>/dev/null; then echo "ERROR: rpc-server exited early:" >&2; tail -20 "$RUN_DIR/rpc-server.log" >&2; exit 1; fi
    if ss -ltn 2>/dev/null | grep -q ":${RPC_PORT} "; then break; fi
    sleep 0.5
  done
  ss -ltn 2>/dev/null | grep -q ":${RPC_PORT} " || { echo "ERROR: rpc-server did not listen on ${RPC_PORT}" >&2; tail -20 "$RUN_DIR/rpc-server.log" >&2; exit 1; }
fi

# --- start llama-server (ROCm, iGPU) ---
echo "starting llama-server (mode=${MODE}, port ${PORT}) ..."
"${ROCM_ENV[@]}" "$LLAMA_SERVER" "${SERVER_ARGS[@]}" >"$RUN_DIR/llama-server.log" 2>&1 &
LLAMA_PID=$!
echo "$LLAMA_PID" > "$RUN_DIR/llama-server.pid"

ready=0
for _ in $(seq 1 240); do
  if ! kill -0 "$LLAMA_PID" 2>/dev/null; then echo "ERROR: llama-server exited early:" >&2; tail -30 "$RUN_DIR/llama-server.log" >&2; exit 1; fi
  if curl -fsS --max-time 2 "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then ready=1; break; fi
  sleep 1
done
if [ "$ready" -ne 1 ]; then
  echo "ERROR: llama-server did not become healthy within 240 s — see $RUN_DIR/llama-server.log" >&2
  exit 1
fi

# --- summary ---
if [ "$MODE" = "rpc" ]; then
  echo "READY (rpc): llama-server on the 8060S + rpc-server on the RTX 5060 Ti (ts=${TS}, ctx=${CTX}, kv=${KV})"
  echo "  the eGPU is in use by the LLM — ComfyUI must wait until scripts/egpu-rpc-down.sh"
else
  echo "READY (igpu): llama-server on the Radeon 8060S only (ctx=${CTX}, kv=${KV})"
  echo "  the RTX 5060 Ti is untouched — free for ComfyUI"
fi
echo "  endpoint:  http://${HOST}:${PORT}/v1   (alias: ${ALIAS})"
echo "  logs:      ${RUN_DIR}/llama-server.log$([ "$MODE" = "rpc" ] && echo ", ${RUN_DIR}/rpc-server.log")"
echo "  stop:      scripts/egpu-rpc-down.sh"
