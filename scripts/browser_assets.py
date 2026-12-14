"""Pin only public Goal 014 tensors, the clean boot image and two Wasm programs."""

import gzip
import hashlib
import json
from pathlib import Path

from neural_vm.graft_qwen_pins import FILES, MODEL_ID, REVISION, SIZES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web/assets"
DIST = ROOT / "artifacts/goal015/dist"
CHUNK = 16 * 1024**2
READY = ROOT / "artifacts/goal014/driver/ready.pt"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def upstream(name):
    """Hash chunks of a known model, for bounded-memory verification and cache resume."""
    size, digest, chunks = 0, hashlib.sha256(), []
    with (ROOT / "artifacts/goal012/base" / name).open("rb") as source:
        while part := source.read(CHUNK):
            size += len(part)
            digest.update(part)
            chunks.append(sha(part))
    if (size, digest.hexdigest()) != (SIZES[name], FILES[name]):
        raise ValueError(f"unrecognized Qwen file {name}")
    return dict(
        url=f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}",
        size=size,
        sha256=FILES[name],
        chunk=CHUNK,
        hashes=chunks,
    )


def main():
    evidence = json.loads((ROOT / "examples/graft/goal-014.json").read_text())
    with READY.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != evidence["forced"]["ready"]:
            raise ValueError("the VM export requires the original, clean boot snapshot")

    files = {name: upstream(name) for name in ("model.safetensors", "tokenizer.json")}
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("vm.wasm", "qwen.wasm", "vm.bin.gz", "adapter.bin.gz"):
        data = (DIST / name).read_bytes()
        raw = gzip.decompress(data) if name.endswith(".gz") else data
        # The opaque extension prevents transparent decompression by HTTP servers.
        target = name.removesuffix(".gz")
        (OUT / target).write_bytes(data)
        files[name] = dict(
            url=f"assets/{target}?v={sha(data)[:16]}",
            size=len(data),
            expanded=len(raw),
            sha256=sha(raw),
        )
    (OUT / "manifest.json").write_text(json.dumps(files, indent=2) + "\n")


if __name__ == "__main__":
    main()
