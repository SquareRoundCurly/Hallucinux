"""Package independently trained LoRA heads and an optional learned gate with the frozen VM."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from neural_vm.graft import FORMAT, SPACED, VM, check_identity, load_decoder
from neural_vm.graft_bundle import write_bundle
from neural_vm.graft_language import digest
from neural_vm.graft_pins import REVISION
from neural_vm.graft_router import MODES, ROUTED, ROUTES


def checkpoint(directory, *, gate=False):
    meta = json.loads((directory / "training.json").read_bytes())
    path = directory / ("router.pt" if gate else "adapter.pt")
    sha = digest(path)
    if meta["revision"] != REVISION or sha != meta["sha256" if gate else "adapter_sha256"]:
        raise ValueError(f"checkpoint identity mismatch in {directory}")
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if gate:
        if payload["routes"] != ROUTES or tuple(meta["routes"]) != ROUTES:
            raise ValueError("gate labels differ")
    else:
        check_identity(payload)
        if (
            payload["format"] not in (FORMAT, SPACED)
            or (payload["format"] == SPACED) != meta.get("separate_spaces", False)
            or meta["base_before"] != meta["base_after"]
            or not meta["vm_before"] == VM == meta["vm_after"]
            or any(meta[k] != payload[k] for k in ("rank", "layers"))
        ):
            raise ValueError("inconsistent training record")
    return payload, sha


def combine(mode, workspace, gate, context):
    if (
        mode not in ("shared", *MODES)
        or (mode != "shared") != bool(gate)
        or (mode == "experts") != bool(context)
    ):
        raise ValueError("shared requires only workspace, gated adds gate, experts adds context")
    model, sha = checkpoint(workspace)
    inputs = dict(workspace=sha)
    if gate:
        router, inputs["gate"] = checkpoint(gate, gate=True)
        if model["format"] == SPACED:
            model["separate_spaces"] = True
        model.update(
            format=ROUTED, mode=mode, routes=ROUTES, router=dict(router["weights"]), context=None
        )
    if context:
        expert, inputs["context"] = checkpoint(context)
        if expert["format"] != FORMAT:
            raise ValueError("context expert requires standard tokenization")
        model["context"] = {key: expert[key] for key in ("rank", "layers", "weights")}
    return model, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("shared", *MODES), required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--context", type=Path)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--base", type=Path, default=Path("artifacts/graft/base"))
    parser.add_argument(
        "--kernel", type=Path, default=Path("artifacts/unkernel/full-model/compact.pt")
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, inputs = combine(args.mode, args.workspace, args.gate, args.context)
    args.out.mkdir(exist_ok=False, parents=True)
    adapter = args.out / "adapter.pt"
    bundle = args.out / "linux-135m.nvm"
    torch.save(model, adapter)
    language = load_decoder(adapter, args.base, "cpu")
    write_bundle(bundle, args.base, args.kernel, model)
    with ZipFile(bundle) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    if manifest["adapter_sha256"] != digest(adapter):
        raise ValueError("packaged adapter differs from offline adapter")
    report = dict(
        mode=args.mode,
        inputs=inputs,
        vm=VM,
        base_cpu=language.base_digest(),
        bundle_sha256=digest(bundle),
        bundle_bytes=bundle.stat().st_size,
        **manifest,
    )
    (args.out / "bundle.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
