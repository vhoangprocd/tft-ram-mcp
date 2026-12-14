#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"

if [[ -n "${ANDROID_NDK_BIN:-}" ]]; then
    NDK_BIN="$ANDROID_NDK_BIN"
elif [[ -n "${ANDROID_NDK_HOME:-}" ]]; then
    CLANG_PATH="$(find "${ANDROID_NDK_HOME}/toolchains/llvm/prebuilt" -name "aarch64-linux-android*-clang" | sort -V | tail -n1)"
    NDK_BIN="$(dirname "$CLANG_PATH")"
else
    CLANG_PATH="$(command -v aarch64-linux-android34-clang || command -v aarch64-linux-android33-clang || command -v aarch64-linux-android30-clang || true)"
    NDK_BIN="$(dirname "${CLANG_PATH:-}")"
fi

if [[ -z "${NDK_BIN:-}" || ! -d "$NDK_BIN" ]]; then
    echo "Error: Android NDK toolchain not found. Set ANDROID_NDK_HOME or ANDROID_NDK_BIN." >&2
    exit 1
fi

CLANGXX="$(find "$NDK_BIN" -maxdepth 1 -name 'aarch64-linux-android*-clang++' | sort -V | tail -n1)"
CLANG="$(find "$NDK_BIN" -maxdepth 1 -name 'aarch64-linux-android*-clang' | sort -V | tail -n1)"
STRIP="$NDK_BIN/llvm-strip"
READELF="$NDK_BIN/llvm-readelf"

STAGE="$DIR/dist/stage"
OUT_ZIP="$DIR/dist/TFT-UE5-Bridge-v1.0.zip"
rm -rf "$STAGE"
mkdir -p "$STAGE/zygisk"

"$CLANGXX" -std=c++20 -O2 -shared -fPIC \
    -static-libstdc++ \
    -fvisibility=hidden -ffunction-sections -fdata-sections \
    -fno-exceptions -fno-rtti \
    -Wl,--as-needed -Wl,--gc-sections -Wl,--exclude-libs,ALL \
    -Wl,--version-script="$DIR/exports.map" \
    -Wl,-soname,arm64-v8a.so \
    -I"$DIR" \
    -o "$STAGE/zygisk/arm64-v8a.so" \
    "$DIR/tft_bridge.cpp" -ldl

"$STRIP" --strip-unneeded "$STAGE/zygisk/arm64-v8a.so"

"$CLANG" -O2 -o "$DIR/tft_rpc" "$DIR/tft_rpc.c"

# Verify clean exports, zero libc++_shared dependency, & zero plaintext fingerprint leaks
if "$READELF" -d "$STAGE/zygisk/arm64-v8a.so" | grep -Fq "libc++_shared"; then
    echo "ERROR: dynamic libc++_shared.so dependency leaked!" >&2
    exit 1
fi
dynsyms=$("$READELF" --dyn-syms "$STAGE/zygisk/arm64-v8a.so")
grep -Fq "zygisk_module_entry" <<<"$dynsyms"
if strings "$STAGE/zygisk/arm64-v8a.so" | grep -qiE "libUnreal\.so|teamfighttactics|ProcessEvent|/data/local/tmp|/data/adb|/proc/self"; then
    echo "ERROR: plaintext fingerprint leaked!" >&2
    exit 1
fi

cp "$DIR/module/module.prop" "$STAGE/"
cp "$DIR/module/sepolicy.rule" "$STAGE/"
cp "$DIR/module/customize.sh" "$STAGE/"
cp "$DIR/module/skip_mount" "$STAGE/"
chmod 0755 "$STAGE/customize.sh"
chmod 0644 "$STAGE/module.prop" "$STAGE/sepolicy.rule" "$STAGE/skip_mount" "$STAGE/zygisk/arm64-v8a.so"

rm -f "$OUT_ZIP"
(cd "$STAGE" && zip -qr "$OUT_ZIP" .)
echo "[build] OK: $OUT_ZIP ($(stat -c%s "$OUT_ZIP") bytes)"
echo "[build] OK: $DIR/tft_rpc ($(stat -c%s "$DIR/tft_rpc") bytes)"
