#!/usr/bin/env bash
# ollama-pin-igpu.sh — print the systemd drop-in that keeps Ollama on the Radeon 8060S
# and keeps the RTX 5060 Ti (eGPU) out of Ollama's reach, so it stays free for ComfyUI.
#
# Read-only: prints the block; you apply it with `sudo systemctl edit ollama`.
set -u

echo "== Vulkan devices =="
vk="$(vulkaninfo --summary 2>/dev/null || true)"
if [ -n "$vk" ]; then
  printf '%s\n' "$vk" | awk '
    /^GPU[0-9]+:/ { line=$0; sub(/^GPU/,"",line); sub(/:.*/,"",line); idx=line }
    /deviceName/ { name=$0; sub(/^.*deviceName *= */,"",name); printf "  GPU%s: %s\n", idx, name }
  '
else
  echo "  vulkaninfo not available (sudo apt install -y vulkan-tools) — cannot determine the index."
fi

igpu_idx="$(printf '%s\n' "$vk" | awk '
  /^GPU[0-9]+:/ { line=$0; sub(/^GPU/,"",line); sub(/:.*/,"",line); idx=line }
  /deviceName/ && tolower($0) ~ /(8060s|radv|strix_halo)/ { print idx; exit }
')"

echo
echo "Ollama's own device list (what it actually enumerated):"
echo "  journalctl -u ollama | grep -i 'inference compute' | tail -20"
echo
if [ -n "$igpu_idx" ]; then
  echo "Radeon 8060S = Vulkan device ${igpu_idx} (from vulkaninfo)."
  VK_IDX="$igpu_idx"
else
  echo "Could not find the 8060S in vulkaninfo — set GGML_VK_VISIBLE_DEVICES by hand from the"
  echo "journal 'inference compute' list (pick the line that says Radeon 8060S)."
  VK_IDX="<iGPU-index>"
fi

cat <<EOF

Add this to the ollama service:

  sudo systemctl edit ollama

  [Service]
  Environment="OLLAMA_VULKAN=1"
  Environment="OLLAMA_IGPU_ENABLE=1"
  Environment="HIP_VISIBLE_DEVICES=-1"
  Environment="CUDA_VISIBLE_DEVICES=-1"
  Environment="AMD_VULKAN_ICD=RADV"
  Environment="GGML_VK_VISIBLE_DEVICES=${VK_IDX}"
  Environment="OLLAMA_FLASH_ATTENTION=1"
  Environment="OLLAMA_CONTEXT_LENGTH=8192"
  Environment="OLLAMA_NUM_PARALLEL=1"

Then:  sudo systemctl restart ollama
Check: ollama ps  (after a prompt) -> "100% GPU"; journal should name the Radeon 8060S.
CUDA_VISIBLE_DEVICES=-1 hides the RTX 5060 Ti from Ollama's CUDA path; GGML_VK_VISIBLE_DEVICES pins the Vulkan device.
EOF
