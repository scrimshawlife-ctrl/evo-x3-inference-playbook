#!/usr/bin/env bash
# verify_ollama.sh — read-only check that Ollama is running on the Radeon 8060S
# through Vulkan/RADV (not CPU, not ROCm). Run this on the EVO-X3.
#
#   bash scripts/verify_ollama.sh
#
# Exits 0 when every check passes, 1 when anything warns.
set -u

HOST="${OLLAMA_HOST:-127.0.0.1:11434}"
fail=0
ok()   { printf '  OK    %s\n' "$*"; }
warn() { printf '  WARN  %s\n' "$*"; fail=1; }

echo "== ollama =="
if command -v ollama >/dev/null 2>&1; then
  ollama --version 2>&1 | head -2
else
  warn "ollama not on PATH"
fi

echo "== api ($HOST) =="
if curl -fsS --max-time 5 "http://${HOST}/api/version" 2>/dev/null; then
  echo
  ok "API responds"
else
  warn "no API response at http://${HOST}/api/version — is the service running?"
fi

echo "== ollama service environment =="
if command -v systemctl >/dev/null 2>&1; then
  svc_env="$(systemctl show ollama -p Environment 2>/dev/null | tr ' ' '\n')"
  for kv in OLLAMA_VULKAN=1 OLLAMA_IGPU_ENABLE=1 HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 AMD_VULKAN_ICD=RADV; do
    if printf '%s\n' "$svc_env" | grep -qF "$kv"; then
      ok "$kv"
    else
      warn "$kv missing from the ollama service environment (TROUBLESHOOTING.md §'CPU or partial GPU')"
    fi
  done
else
  warn "systemctl not found — check your service manager's environment for OLLAMA_VULKAN=1 etc."
fi

echo "== vulkan device =="
if command -v vulkaninfo >/dev/null 2>&1; then
  vk="$(vulkaninfo --summary 2>/dev/null | grep -iE 'deviceName|driverName' | head -6)"
  if [ -n "$vk" ]; then
    printf '%s\n' "$vk"
    printf '%s\n' "$vk" | grep -qi "8060" || warn "Radeon 8060S not listed by vulkaninfo"
  else
    warn "vulkaninfo returned no device — is Mesa/RADV installed?"
  fi
else
  warn "vulkaninfo not installed (sudo apt install -y vulkan-tools)"
fi

echo "== loaded model (ollama ps) =="
if command -v ollama >/dev/null 2>&1; then
  ps_out="$(ollama ps 2>/dev/null || true)"
  printf '%s\n' "$ps_out"
  if printf '%s\n' "$ps_out" | grep -q "100% GPU"; then
    ok "a model is loaded at 100% GPU"
  else
    warn "no model at 100% GPU — run a prompt first, then re-check; if it still says CPU/partial see TROUBLESHOOTING.md"
  fi
fi

echo "== runner backend (journal) =="
if command -v journalctl >/dev/null 2>&1; then
  j="$(journalctl -u ollama -n 300 --no-pager 2>/dev/null | grep -iE 'vulkan|rdna|8060|gfx1151|rocm|hip' | tail -8)"
  if [ -n "$j" ]; then
    printf '%s\n' "$j"
    printf '%s\n' "$j" | grep -qi "vulkan" && ok "journal shows Vulkan" || warn "no Vulkan line in the journal slice — see TROUBLESHOOTING.md"
  else
    warn "no Vulkan/ROCm lines in the last 300 journal lines (may need sudo / journal access)"
  fi
fi

echo "== result =="
if [ "$fail" -eq 0 ]; then
  echo "all checks passed — Ollama is on the Radeon 8060S via Vulkan"
else
  echo "some checks warned — see TROUBLESHOOTING.md"
fi
exit "$fail"
