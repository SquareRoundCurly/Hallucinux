"""Archive the selected routed Qwen adapter after verifying a byte-exact rebuild."""

import argparse
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import torch

from neural_vm import graft_qwen_pins as qwen
from neural_vm.graft import VM, check_identity
from neural_vm.graft_bundle import MAX_ADAPTER, _manifest, restore_bundle
from neural_vm.graft_language import digest
from neural_vm.graft_router import ROUTES

SELECTED = Path(__file__).resolve().parents[1] / "models/goal-013/selected"


def archive(source, out, base, kernel):
    """Keep the original adapter bytes and ZIP timestamp from package_graft_router.py."""
    if out.exists():
        raise FileExistsError(out)
    adapter = source / "adapter.pt"
    bundle = source / "linux-0.5b.nvm"
    if not 0 < adapter.stat().st_size <= MAX_ADAPTER:
        raise ValueError("invalid adapter size")
    report = json.loads((source / "bundle.json").read_bytes())
    expected = dict(
        mode="gated",
        vm=VM,
        bundle_bytes=bundle.stat().st_size,
        bundle_sha256=digest(bundle),
        **json.loads(_manifest(digest(adapter), use_qwen=True)),
    )
    if (
        not isinstance(report, dict)
        or report.keys() != expected.keys() | {"inputs", "base_cpu"}
        or any(report[k] != v for k, v in expected.items())
        or not isinstance(report["inputs"], dict)
        or report["inputs"].keys() != {"workspace", "gate"}
        or any(
            not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
            for value in (report["base_cpu"], *report["inputs"].values())
        )
    ):
        raise ValueError("gated Qwen package record mismatch")
    with ZipFile(bundle) as model:
        report["manifest_date_time"] = model.getinfo("manifest.json").date_time

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staged = Path(temp) / "checkpoint"
        staged.mkdir()
        saved = staged / "adapter.pt"
        shutil.copyfile(adapter, saved)
        (staged / "bundle.json").write_text(json.dumps(report, indent=2) + "\n")
        # Verify the original bundle hash from only the proposed checkpoint and
        # pinned frozen inputs before publishing anything under the selected name.
        sha = restore_bundle(Path(temp) / "rebuilt.nvm", base, kernel, staged)
        weights = torch.load(saved, map_location="cpu", weights_only=True)
        check_identity(weights)
        if (
            weights["format"] != qwen.ROUTED
            or weights.get("routes") != ROUTES
            or weights.get("context") is not None
            or not all(
                isinstance(weights.get(k), dict) and weights[k] for k in ("router", "weights")
            )
        ):
            raise ValueError("expected a routed Qwen adapter")
        staged.rename(out)
    return sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory produced by package_graft_router.py")
    parser.add_argument("--out", type=Path, default=SELECTED, help="new checkpoint directory")
    parser.add_argument("--base", type=Path, default=Path("artifacts/goal012/base"))
    parser.add_argument(
        "--kernel", type=Path, default=Path("artifacts/unkernel/full-model/compact.pt")
    )
    args = parser.parse_args()
    try:
        sha = archive(args.source, args.out, args.base, args.kernel)
    except FileExistsError:
        parser.error(f"{args.out} already exists. Choose an unused --out path.")
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"{sha}  {args.out}")


if __name__ == "__main__":
    main()
