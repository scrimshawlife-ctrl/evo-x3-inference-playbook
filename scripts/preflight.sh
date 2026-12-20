#!/usr/bin/env bash
# EVO-X3 preflight — read-only checks. Run this ON the EVO-X3:
#   bash preflight.sh
# Prints a compact report to paste back. Nothing is modified.
set -u

line() { printf '\n== %s ==\n' "$1"; }

line "system"
if [ -r /etc/os-release ]; then . /etc/os-release; echo "${PRETTY_NAME:-unknown}"; fi
echo "kernel: $(uname -srm)"
echo "uptime: $(uptime -p 2>/dev/null || true)"

line "cpu"
if command -v lscpu >/dev/null 2>&1; then
  lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|L3|Flags' | head -8
else
  grep -m1 'model name' /proc/cpuinfo
fi

line "memory"
free -h 2>/dev/null || true
echo "MemTotal: $(awk '/MemTotal/{printf "%.1f GiB", $2/1048576}' /proc/meminfo)"

line "gpu / amdgpu"
for f in /sys/class/drm/card*/device/uevent; do
  [ -r "$f" ] || continue
  echo "$f"; grep -E 'DRIVER|PCI_ID|PCI_CLASS' "$f" || true
done
echo "devices:"; ls -l /dev/kfd /dev/dri 2>/dev/null || true
if command -v rocminfo >/dev/null 2>&1; then
  echo "rocminfo: $(rocminfo 2>/dev/null | grep -m1 -oE 'gfx[0-9a-z]+' || echo 'no gfx reported')"
else
  echo "rocminfo: not installed"
fi
echo "VRAM info:"
for f in /sys/class/drm/card*/device/mem_info_vram_total /sys/class/drm/card*/device/mem_info_gtt_total; do
  [ -r "$f" ] || continue
  v=$(cat "$f" 2>/dev/null || echo 0)
  printf '  %s = %.1f GiB\n' "$(basename "$(dirname "$(dirname "$f")")")/$(basename "$f")" "$(awk -v b="$v" 'BEGIN{print b/1073741824}')"
done
echo "amdgpu dmesg (tail):"
dmesg 2>/dev/null | grep -iE 'amdgpu|gtt|kfd' | tail -8 || true

line "kernel cmdline"
cat /proc/cmdline

line "user / groups"
id

line "tooling"
for c in strata rocm-smi amd-smi rocminfo hipcc cmake ninja python3 git llama-bench; do
  printf '  %-12s %s\n' "$c" "$(command -v "$c" 2>/dev/null || echo '-')"
done

line "thermal / power (best effort)"
for f in /sys/class/drm/card*/device/hwmon/hwmon*/power1_average /sys/class/drm/card*/device/hwmon/hwmon*/temp1_input; do
  [ -r "$f" ] || continue
  printf '  %s = %s\n' "$(basename "$f")" "$(cat "$f" 2>/dev/null)"
done

line "done"
echo "Paste this whole output back into the chat."
