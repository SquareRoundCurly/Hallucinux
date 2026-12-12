"""Verify an unchanged function extracted from the pinned unkernel artifact."""

import argparse
import json
from pathlib import Path

from neural_vm.unkernel_routine import verify_unkernel_routine

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--kernel", type=Path, help="Pinned unkernel-up.wasm; required for full acceptance"
)
parser.add_argument("--artifacts", type=Path, default=Path("artifacts/unkernel/routine"))
parser.add_argument("--report", type=Path, default=Path("artifacts/unkernel/routine.json"))
args = parser.parse_args()
try:
    report = verify_unkernel_routine(args.artifacts, kernel_path=args.kernel)
except (OSError, ValueError, RuntimeError, AssertionError) as error:
    print(json.dumps({"status": "failed", "error": str(error)}, indent=2))
    raise SystemExit(1) from error
args.report.parent.mkdir(parents=True, exist_ok=True)
args.report.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: value for key, value in report.items() if key != "modules"}, indent=2))
