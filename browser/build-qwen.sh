#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
ZIG="${ZIG:-artifacts/goal014/build/toolchain/zig-x86_64-linux-0.16.0/zig}"
export ZIG_GLOBAL_CACHE_DIR="${ZIG_GLOBAL_CACHE_DIR:-$PWD/artifacts/goal015/qwen/zig}"
export ZIG_LOCAL_CACHE_DIR="${ZIG_LOCAL_CACHE_DIR:-$PWD/artifacts/goal015/qwen/zig-local}"
out=artifacts/goal015/dist
mkdir -p "$out" "$ZIG_GLOBAL_CACHE_DIR" "$ZIG_LOCAL_CACHE_DIR"
"$ZIG" cc -target wasm32-wasi -mexec-model=reactor -msimd128 -O3 -ffp-contract=off \
    -Wall -Wextra -Werror -Wl,--strip-all browser/qwen.c -o "$out/qwen.wasm"
PYTHONPATH=src "${PYTHON:-.venv/bin/python}" scripts/export_browser_qwen.py
