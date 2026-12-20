#!/usr/bin/env bash
# egpu-rpc-down.sh — stop what egpu-rpc-up.sh started (llama-server, rpc-server).
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="${RUN_DIR:-$REPO_ROOT/.run}"

stopped=0
for name in llama-server rpc-server; do
  pidfile="$RUN_DIR/$name.pid"
  if [ ! -f "$pidfile" ]; then
    echo "$name: no pid file ($pidfile)"
    continue
  fi
  pid="$(cat "$pidfile" 2>/dev/null || true)"
  if [ -z "${pid:-}" ]; then rm -f "$pidfile"; continue; fi
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.25; done
    if kill -0 "$pid" 2>/dev/null; then
      kill -9 "$pid" 2>/dev/null || true
      echo "killed $name (pid $pid)"
    else
      echo "stopped $name (pid $pid)"
    fi
    stopped=1
  else
    echo "$name: not running (stale pid $pid)"
  fi
  rm -f "$pidfile"
done

# If the eGPU still shows memory in use after rpc-server is gone, something else (ComfyUI) owns it.
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "eGPU memory used now: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1)"
fi
[ "$stopped" -eq 1 ] || echo "nothing to stop"
