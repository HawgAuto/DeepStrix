#!/usr/bin/env bash
# DeepStrix AMD Strix Halo (gfx1151) Host Tuning Helper (Wave 58C)
# Safe, reversible host optimization for zero-swap UMA + high-QD O_DIRECT NVMe + DPM boost.
# Usage: sudo bash tools/tune_hawg.sh [--status | --apply | --reset-dpm]
set -euo pipefail

MODE="${1:---apply}"

show_status() {
  echo "=== DeepStrix Strix Halo Host Status ==="
  free -h | grep -E "Mem:|Swap:" || true
  echo "vm.swappiness        = $(cat /proc/sys/vm/swappiness 2>/dev/null || echo n/a)"
  echo "THP enabled          = $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo n/a)"
  for c in /sys/class/drm/card*/device/power_dpm_force_performance_level; do
    [ -e "$c" ] || continue
    echo "DPM ($c) = $(cat "$c" 2>/dev/null || echo n/a) (mode $(stat -c '%a %U:%G' "$c" 2>/dev/null || echo n/a))"
  done
  for n in /sys/block/nvme*/queue/read_ahead_kb; do
    [ -e "$n" ] || continue
    echo "NVMe ($n) = $(cat "$n" 2>/dev/null || echo n/a) KiB"
  done
}

case "$MODE" in
  --status)
    show_status
    ;;
  --reset-dpm)
    for c in /sys/class/drm/card*/device/power_dpm_force_performance_level; do
      [ -w "$c" ] && echo auto > "$c" || true
    done
    show_status
    ;;
  --apply)
    echo "[tune_hawg] Disabling swap and setting vm.swappiness=0 (prevents UMA page-out thrash)..."
    swapoff -a || true
    sysctl -w vm.swappiness=0 >/dev/null || true

    echo "[tune_hawg] Ensuring transparent_hugepage=madvise (optimal for 2 MiB ExpertCache mmap)..."
    if [ -w /sys/kernel/mm/transparent_hugepage/enabled ]; then
      echo madvise > /sys/kernel/mm/transparent_hugepage/enabled || true
    fi

    echo "[tune_hawg] Tuning NVMe read_ahead_kb=256 (O_DIRECT ExpertCache & D4KV v3 bypass Page Cache)..."
    for n in /sys/block/nvme*/queue/read_ahead_kb; do
      [ -w "$n" ] && echo 256 > "$n" || true
    done

    echo "[tune_hawg] Granting group render/video write access to DPM sysfs for request-scoped DpmBoostGuard..."
    for c in /sys/class/drm/card*/device/power_dpm_force_performance_level; do
      [ -e "$c" ] || continue
      if getent group render >/dev/null 2>&1; then
        chgrp render "$c" 2>/dev/null || true
      elif getent group video >/dev/null 2>&1; then
        chgrp video "$c" 2>/dev/null || true
      fi
      chmod 0664 "$c" 2>/dev/null || true
    done

    show_status
    ;;
  *)
    echo "Usage: $0 [--status | --apply | --reset-dpm]"
    exit 2
    ;;
esac
