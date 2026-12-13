"""Profile the exact reference while verifying every recorded external boundary."""

import argparse
import json
from pathlib import Path

from neural_vm.kernel_host_profile import profile_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/unkernel/host-replay/profile.json")
    )
    args = parser.parse_args()
    report = profile_reference(
        args.kernel.read_bytes(),
        json.loads(args.replay.read_text()),
        progress=lambda event: print(json.dumps(event), flush=True),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "transitions": report["transitions"],
                "executed_functions": report["executed_functions"],
                "bulk": report["bulk"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
