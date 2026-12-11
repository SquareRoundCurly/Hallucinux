"""Command-line entry point for neural-vm experiments."""

import argparse
import json

from neural_vm.doctor import check_environment


def main() -> int:
    parser = argparse.ArgumentParser(description="Weight-encoded virtual CPU experiments")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("doctor", help="Check the local CPU/PyTorch environment")
    parser.parse_args()

    try:
        report = check_environment()
    except (ImportError, OSError, RuntimeError, AssertionError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, indent=2))
        return 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
