#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
ZIG="${ZIG:-artifacts/goal014/build/toolchain/zig-x86_64-linux-0.16.0/zig}"
export ZIG_GLOBAL_CACHE_DIR="${ZIG_GLOBAL_CACHE_DIR:-$PWD/artifacts/goal015/vmbuild/zig}"
export ZIG_LOCAL_CACHE_DIR="${ZIG_LOCAL_CACHE_DIR:-$PWD/artifacts/goal015/vmbuild/zig-local}"
out=artifacts/goal015/dist
mkdir -p "$out" "$ZIG_GLOBAL_CACHE_DIR" "$ZIG_LOCAL_CACHE_DIR"
"$ZIG" c++ -std=c++17 -target wasm32-wasi -mexec-model=reactor -msimd128 -O3 \
    -ffp-contract=off -fno-exceptions -fno-rtti -Wl,-z,stack-size=1048576 -Wl,--strip-all \
    browser/vm.cpp -o "$out/vm.wasm"
PYTHONPATH=src "${PYTHON:-.venv/bin/python}" scripts/export_browser_vm.py
