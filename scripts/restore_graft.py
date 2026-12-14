"""Rebuild a recorded neural Linux model from its trained weights."""

import argparse
from pathlib import Path

from neural_vm import graft_python_pins as micro
from neural_vm.graft_bundle import restore_bundle

CHECKPOINTS = Path(__file__).resolve().parents[1] / "models"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("candidate", nargs="?", choices=("expert4", "expert5", "gated3"))
    selection.add_argument(
        "--goal013", action="store_true", help="restore the selected Goal 013 Qwen"
    )
    selection.add_argument(
        "--goal014", action="store_true", help="restore Qwen with the frozen MicroPython guest"
    )
    parser.add_argument("--base", type=Path)
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--output", type=Path, help="new .nvm file to create")
    args = parser.parse_args()
    candidate = args.candidate or "selected"
    goal = "014" if args.goal014 else {"selected": "013", "gated3": "012"}.get(candidate, "011")
    qwen = goal != "011"
    kernel = args.kernel or (
        micro.KERNEL if args.goal014 else Path("artifacts/unkernel/full-model/compact.pt")
    )
    filename = "linux-0.5b.nvm" if qwen else "linux-135m.nvm"
    base = args.base or Path("artifacts/goal012/base" if qwen else "artifacts/graft/base")
    path = args.output or Path(f"artifacts/goal{goal}/restored") / candidate / filename
    directory = CHECKPOINTS / f"goal-{goal}" / candidate
    try:
        sha = restore_bundle(path, base, kernel, directory)
    except FileExistsError:
        parser.error(f"{path} already exists. Choose an unused --output path.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{sha}  {path}")


if __name__ == "__main__":
    main()
