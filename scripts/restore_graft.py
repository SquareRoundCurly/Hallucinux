"""Rebuild one of the recorded Goal 011 models from its trained weights."""

import argparse
from pathlib import Path

from neural_vm.graft_bundle import restore_bundle

CHECKPOINTS = Path(__file__).resolve().parents[1] / "models/goal-011"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=("expert4", "expert5"))
    parser.add_argument("--base", type=Path, default=Path("artifacts/graft/base"))
    parser.add_argument(
        "--kernel", type=Path, default=Path("artifacts/unkernel/full-model/compact.pt")
    )
    parser.add_argument("--output", type=Path, help="new .nvm file to create")
    args = parser.parse_args()
    path = args.output or Path("artifacts/goal011/restored") / args.candidate / "linux-135m.nvm"
    try:
        sha = restore_bundle(path, args.base, args.kernel, CHECKPOINTS / args.candidate)
    except FileExistsError:
        parser.error(f"{path} already exists. Choose an unused --output path.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{sha}  {path}")


if __name__ == "__main__":
    main()
