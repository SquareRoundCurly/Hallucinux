"""Development-only WAT assembly; the neural runtime reads binaries or checkpoints."""

from pathlib import Path

import wasmtime

root = Path(__file__).resolve().parents[1] / "examples" / "wasm"
for source in sorted(root.glob("*.wat")):
    binary = bytes(wasmtime.wat2wasm(source.read_text()))
    wasmtime.Module.validate(wasmtime.Engine(), binary)
    destination = source.with_suffix(".wasm")
    destination.write_bytes(binary)
    print(f"{destination.relative_to(root.parent.parent)}: {len(binary)} bytes")
