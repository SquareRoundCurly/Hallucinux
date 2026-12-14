"""Export the selected Goal 014 gate, LoRA matrices and CPU RoPE tables for Wasm."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from neural_vm import graft_python_pins as micro
from neural_vm import graft_qwen_pins as qwen
from neural_vm.graft import check_identity
from neural_vm.graft_language import CONTEXT, digest
from neural_vm.graft_router import ROUTES

CHECKPOINT = Path("models/goal-014/selected")
OUTPUT = Path("artifacts/goal015/dist/adapter.bin.gz")


def export():
    source = CHECKPOINT / "adapter.pt"
    record = json.loads((CHECKPOINT / "bundle.json").read_bytes())
    if digest(source) != record["adapter_sha256"] or record["vm"] != micro.VM:
        raise ValueError("unexpected Goal 014 checkpoint")
    adapter = torch.load(source, map_location="cpu", weights_only=True)
    check_identity(adapter, vm=micro.VM)
    if (
        adapter["format"] != qwen.ROUTED
        or adapter["routes"] != ROUTES
        or adapter["rank"] != 16
        or adapter["layers"] != 16
        or adapter.get("context") is not None
    ):
        raise ValueError("unexpected Goal 014 decoder architecture")

    # Packed little-endian arrays match the Adapter struct in browser/qwen.c.
    tensors = []
    for layer in range(8, 24):
        for name, width, outputs in (("qkv", 896, 1152), ("out", 896, 896), ("down", 4864, 896)):
            prefix = f"blocks.{layer}.{name}."
            for key, shape in (("a", (16, width)), ("b", (outputs, 16))):
                tensors.append((adapter["weights"].pop(prefix + key), shape))
    for name, shape in (
        ("project", (96, 896)),
        ("conv", (96, 96, 3)),
        ("classifier.0", (128, 290)),
        ("classifier.3", (4, 128)),
    ):
        tensors.append((adapter["router"].pop(name + ".weight"), shape))
        tensors.append((adapter["router"].pop(name + ".bias"), (shape[0],)))
    if adapter["weights"] or adapter["router"]:
        raise ValueError("unconsumed checkpoint tensors")

    # Compute once with the same FP32 operations as Language.__init__.
    frequencies = 1_000_000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    theta = torch.outer(torch.arange(CONTEXT, dtype=torch.float32), frequencies)
    tensors.extend([(theta.cos(), (CONTEXT, 32)), (theta.sin(), (CONTEXT, 32))])
    data = bytearray()
    for tensor, shape in tensors:
        if (
            tensor.shape != shape
            or tensor.dtype != torch.float32
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError("invalid Goal 014 tensor")
        data.extend(tensor.numpy().astype("<f4", copy=False).tobytes())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
    print(f"{OUTPUT}  {len(data):,} bytes uncompressed, {OUTPUT.stat().st_size:,} bytes compressed")


@torch.no_grad()
def reference():
    """Create decoder-only CPU fixtures outside the distribution directory."""
    import base64
    from unittest.mock import patch

    from neural_vm.graft import load_decoder

    language = load_decoder("models/goal-014/selected/adapter.pt", "artifacts/goal012/base", "cpu")
    codec = language.codec
    question = "What is the sum of the squares of all integers from 1 to 1000?"
    commands = [("user", question)]
    cases = []
    for chat in (
        commands,
        commands
        + [
            ("assistant", "linux\npython -c 'print(sum(i*i for i in range(1,1000+1)))'"),
            ("tool", "333833500"),
        ],
        [("user", "What is the capital of Hungary?")],
    ):
        i = max(i for i, (role, _) in enumerate(chat) if role == "user")
        ids, flags = language.router.inputs(codec, chat)
        logits = language.router(language.embedding, *language.router.batch([(ids, flags)], "cpu"))
        route = ROUTES[logits.argmax().item()]
        visible = chat[i:] if route.endswith("_turn") else chat
        prompt = codec.prompt(visible)
        decoder = language.for_chat(chat)
        distribution = decoder(torch.tensor([prompt]))[0]
        # Record generated IDs before decoding. Re-encoding the text can
        # choose a different, equally valid sequence of subword tokens.
        with patch.object(codec, "render", wraps=codec.render) as render:
            content = language.generate(chat)
            tokens = [*render.call_args.args[0], codec.end]
        cases.append(
            dict(
                visible=visible,
                user=ids,
                flags=flags,
                route=route,
                prompt=prompt,
                text=content,
                tokens=tokens,
                logits=base64.b64encode(distribution.numpy().tobytes()).decode(),
            )
        )

    routes = []
    for user in [
        "hello",
        "What's on our shopping list?",
        "Use Python to square 42.",
        "Add butter too!",
        "What is the capital of France?",
    ]:
        for flags in [(False, False), (True, False), (True, True)]:
            ids = codec.tokens(user)
            scores = language.router(
                language.embedding, *language.router.batch([(ids, flags)], "cpu")
            )
            routes.append(dict(user=ids, flags=flags, route=ROUTES[scores.argmax().item()]))
    path = Path("artifacts/goal015/qwen/reference.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(cases=cases, routes=routes)))
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        action="store_true",
        help="write CPU fixtures for browser/test-qwen.mjs instead",
    )
    torch.set_num_threads(1)
    if parser.parse_args().reference:
        reference()
    else:
        export()
