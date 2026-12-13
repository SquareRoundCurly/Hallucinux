"""Verify ordered live --trace segments against the minimal kernel's pinned ABI journal."""

import argparse
import json
from pathlib import Path

from neural_vm.kernel_continuation_trace import (
    ORACLE_FILES,
    PIN_FILES,
    PINS,
    verify_continuation,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+", help="ordered nonempty --trace JSONL files")
    parser.add_argument("--oracle-dir", type=Path, default=Path("artifacts/unkernel/host-trace"))
    parser.add_argument(
        "--provenance",
        type=Path,
        default=Path("artifacts/unkernel/full-model/compact.pt.provenance.json"),
    )
    parser.add_argument(
        "--transitions",
        type=Path,
        help="also check independent step counts, RAM hashes and globals at every import",
    )
    parser.add_argument("--require-complete", action="store_true", help="require a verified halt")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    inputs = [
        *args.traces,
        args.provenance,
        args.transitions,
        *(args.oracle_dir / name for name in ORACLE_FILES),
        *(PINS / name for name in PIN_FILES),
    ]
    if args.output and any(
        path
        and (
            args.output.resolve() == path.resolve()
            or (args.output.exists() and path.exists() and args.output.samefile(path))
        )
        for path in inputs
    ):
        parser.error("verification output must differ from its evidence inputs")
    try:
        report = verify_continuation(
            args.traces,
            args.oracle_dir,
            args.provenance,
            transitions=args.transitions,
            require_complete=args.require_complete,
        )
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        report = {"status": "failed", "error": str(exc)}
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")
    print(output)
    return int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
