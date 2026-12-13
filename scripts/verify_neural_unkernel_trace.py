"""Compare a finished live driver trace to independent first-console evidence."""

import argparse
import json
from pathlib import Path

from neural_vm.kernel_driver_trace import verify_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument(
        "--recording",
        type=Path,
        default=Path("examples/unkernel/minimal/first-console-replay.json"),
    )
    parser.add_argument(
        "--reference", type=Path, default=Path("artifacts/unkernel/host-replay/reference.json")
    )
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    inputs = (args.trace, args.recording, args.reference, args.provenance)
    if args.output and args.output.resolve() in {path.resolve() for path in inputs}:
        parser.error("verification output must differ from its evidence inputs")
    try:
        report = verify_trace(*inputs)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        report = {"status": "failed", "error": str(exc)}
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")
    print(output)
    return 0 if report["status"] == "first_console_verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
