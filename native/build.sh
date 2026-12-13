#!/usr/bin/env bash
set -euo pipefail

# Cross-compile read-only UE5 RAM reader (tft_state) and external evdev touch controller (touchctl)
# for Android ARM64. Zero hooks / zero Zygisk / zero injection.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${ANDROID_NDK_CLANG:-}" ]]; then
  CC="${ANDROID_NDK_CLANG}"
elif [[ -n "${ANDROID_NDK_HOME:-}" ]]; then
  CC="$(find "${ANDROID_NDK_HOME}/toolchains/llvm/prebuilt" -name "aarch64-linux-android*-clang" | sort -V | tail -n1)"
else
  CC="$(command -v aarch64-linux-android34-clang || command -v aarch64-linux-android33-clang || command -v aarch64-linux-android30-clang || true)"
fi

if [[ -z "${CC}" || ! -x "${CC}" ]]; then
  echo "Error: Android NDK aarch64 clang not found." >&2
  echo "Set ANDROID_NDK_HOME or ANDROID_NDK_CLANG and re-run." >&2
  exit 1
fi

echo "Using compiler: ${CC}"
"${CC}" -O2 -Wall -Wextra -o "${SCRIPT_DIR}/tft_state" "${SCRIPT_DIR}/tft_state.c"
"${CC}" -O2 -Wall -Wextra -o "${SCRIPT_DIR}/touchctl" "${SCRIPT_DIR}/touchctl.c"
echo "Built:"
ls -lh "${SCRIPT_DIR}/tft_state" "${SCRIPT_DIR}/touchctl"
