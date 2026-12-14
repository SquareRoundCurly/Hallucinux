"""Rebuild a recorded neural Linux model from its trained weights."""

import argparse
from pathlib import Path

from neural_vm.graft_bundle import restore_bundle

CHECKPOINTS = Path(__file__).resolve().parents[1] / "models"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=("expert4", "expert5", "gated3"))
    parser.add_argument("--base", type=Path)
    parser.add_argument(
        "--kernel", type=Path, default=Path("artifacts/unkernel/full-model/compact.pt")
    )
    parser.add_argument("--output", type=Path, help="new .nvm file to create")
    args = parser.parse_args()
    qwen = args.candidate == "gated3"
    goal, filename = ("012", "linux-0.5b.nvm") if qwen else ("011", "linux-135m.nvm")
    base = args.base or Path("artifacts/goal012/base" if qwen else "artifacts/graft/base")
    path = args.output or Path(f"artifacts/goal{goal}/restored") / args.candidate / filename
    directory = CHECKPOINTS / f"goal-{goal}" / args.candidate
    try:
        sha = restore_bundle(path, base, args.kernel, directory)
    except FileExistsError:
        parser.error(f"{path} already exists. Choose an unused --output path.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{sha}  {path}")


if __name__ == "__main__":
    main()
