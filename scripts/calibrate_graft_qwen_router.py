"""Fit a single gate intercept on the two development panels. No test cases."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from generate_graft_reasoning import REGRESSION, _normalize

from neural_vm.graft_chat_probes import probes
from neural_vm.graft_language import ChatCodec, digest
from neural_vm.graft_qwen_pins import FILES, REVISION
from neural_vm.graft_reasoning_eval import trials
from neural_vm.graft_router import ROUTES, Router


def development_inputs(computation=False):
    reserved = {_normalize(t["prompt"]) for t in json.loads(REGRESSION.read_bytes())["turns"]}
    for case in probes("dev"):
        if _normalize(case.chat[-1][1]) not in reserved:
            yield list(case.chat), False
    for case in trials("dev"):
        chat = []
        for turn in case.turns:
            if _normalize(turn.prompt) not in reserved:
                yield [*chat, ("user", turn.prompt)], bool(turn.calls)
            chat.extend(turn.messages())
    if computation:
        from neural_vm.graft_computation_eval import trials as computations
        from neural_vm.graft_probes import probes as legacy

        for case in computations("dev"):
            yield [("user", case.turns[0].prompt)], True
        for probe in legacy("dev"):
            if probe.chat[-1][0] == "user" and _normalize(probe.chat[-1][1]) not in reserved:
                yield list(probe.chat), not probe.ordinary


def threshold(margins, labels):
    """Choose the midpoint of the gap between the two classes."""
    if len(margins) != len(labels) or set(labels) != {False, True}:
        raise ValueError("need matching scores and both classes")
    left = max(x for x, y in zip(margins, labels, strict=True) if not y)
    right = min(x for x, y in zip(margins, labels, strict=True) if y)
    if not left < right:
        raise ValueError("no separating threshold on development data")
    return (left + right) / 2


@torch.no_grad()
def main():
    from safetensors import safe_open

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("artifacts/goal012/base"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--computation", action="store_true", help="include arithmetic dev inputs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    meta = json.loads((args.gate / "training.json").read_bytes())
    original = args.gate / "router.pt"
    if meta["revision"] != REVISION or digest(original) != meta["sha256"]:
        raise ValueError("wrong gate or backbone")
    for name in ("model.safetensors", "tokenizer.json"):
        if digest(args.base / name) != FILES[name]:
            raise ValueError(f"Qwen file mismatch: {name}")
    codec = ChatCodec(args.base / "tokenizer.json", use_qwen=True)
    with safe_open(args.base / "model.safetensors", framework="pt", device="cpu") as source:
        embedding = source.get_tensor("model.embed_tokens.weight")
    payload = torch.load(original, map_location="cpu", weights_only=True)
    if payload["routes"] != ROUTES:
        raise ValueError("gate labels differ")
    router = Router(embedding.size(1)).eval()
    router.restore(payload["weights"])
    examples = list(development_inputs(args.computation))
    labels = [is_tool for _, is_tool in examples]
    inputs = router.batch([router.inputs(codec, chat) for chat, _ in examples], "cpu")
    scores = router(embedding, *inputs)
    workspace, base = ROUTES.index("workspace"), ROUTES.index("base")
    offset = threshold((scores[:, workspace] - scores[:, base]).tolist(), labels)
    router.classifier[-1].bias[workspace].sub_(offset)
    expected = [workspace if label else base for label in labels]
    if router(embedding, *inputs).argmax(-1).tolist() != expected:
        raise RuntimeError("incorrect calibrated routes")
    args.out.mkdir(exist_ok=False, parents=True)
    torch.save(dict(routes=ROUTES, weights=router.state_dict()), args.out / "router.pt")
    result = dict(
        revision=REVISION,
        routes=ROUTES,
        mode="gated",
        parent_sha256=meta["sha256"],
        sha256=digest(args.out / "router.pt"),
        workspace_bias_delta=-offset,
        development_sha256=hashlib.sha256(json.dumps(examples).encode()).hexdigest(),
        development_workspace=sum(labels),
        development_chat=len(labels) - sum(labels),
    )
    (args.out / "training.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
