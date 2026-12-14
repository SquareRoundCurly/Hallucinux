"""Rebind verified Qwen weights to the pinned Goal 014 Linux guest."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
from package_graft_router import checkpoint

from neural_vm import graft_python_pins as micro
from neural_vm import graft_qwen_pins as qwen
from neural_vm.graft import check_identity, load_decoder
from neural_vm.graft_bundle import write_bundle
from neural_vm.graft_language import digest

PARENT = Path(__file__).resolve().parents[1] / "models/goal-013/selected/adapter.pt"
PARENT_SHA256 = "e2bf67b8a6a4e2343307764ff15db328373897206265a697cb96942e01d2995c"


def rebind(workspace=None, gate=None):
    """Only the packager crosses VM identities. Never modify a source checkpoint."""
    if digest(PARENT) != PARENT_SHA256:
        raise ValueError("Goal 013 adapter digest mismatch")
    adapter = torch.load(PARENT, weights_only=True, map_location="cpu")
    check_identity(adapter)
    if adapter["format"] != qwen.ROUTED:
        raise ValueError("expected the gated Goal 013 Qwen adapter")
    inputs = dict(parent=PARENT_SHA256)
    if workspace is not None:
        # Training uses the existing Goal 008 kernel for identity checks only.
        # No Linux state or weights are transferred from the training run.
        head, inputs["workspace"] = checkpoint(workspace, use_qwen=True)
        adapter.update({k: head[k] for k in ("rank", "layers", "weights")})
    if gate is not None:
        router, inputs["gate"] = checkpoint(gate, gate=True, use_qwen=True)
        adapter["router"] = router["weights"]
    adapter["kernel"] = micro.VM
    check_identity(adapter, vm=micro.VM)
    return adapter, inputs


def package(out, base, kernel, workspace=None, gate=None):
    """Write a portable bundle and the two files needed to restore it byte for byte."""
    if out.exists():
        raise FileExistsError(out)
    adapter, inputs = rebind(workspace, gate)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staged = Path(temp) / "package"
        staged.mkdir()
        bundle = staged / "linux-0.5b.nvm"
        saved = staged / "adapter.pt"
        write_bundle(bundle, base, kernel, adapter)
        with ZipFile(bundle) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            timestamp = archive.getinfo("manifest.json").date_time
            saved.write_bytes(archive.read("adapter.pt"))
        if digest(saved) != manifest["adapter_sha256"]:
            raise ValueError("packaged adapter digest mismatch")
        # Validate the decoder, LoRA and router using the same loader as evaluation.
        language = load_decoder(saved, base, "cpu")
        report = dict(
            mode="gated",
            inputs=inputs,
            vm=micro.VM,
            base_cpu=language.base_digest(),
            bundle_sha256=digest(bundle),
            bundle_bytes=bundle.stat().st_size,
            manifest_date_time=timestamp,
            **manifest,
        )
        (staged / "bundle.json").write_text(json.dumps(report, indent=2) + "\n")
        staged.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new package directory")
    parser.add_argument("--base", type=Path, default=Path("artifacts/goal012/base"))
    parser.add_argument("--kernel", type=Path, default=micro.KERNEL)
    parser.add_argument(
        "--workspace", type=Path, help="replace Goal 013 LoRA with a training trial"
    )
    parser.add_argument("--gate", type=Path, help="replace Goal 013 router with a trained gate")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(package(**vars(args))))


if __name__ == "__main__":
    main()
