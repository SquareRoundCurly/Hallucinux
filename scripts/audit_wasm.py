"""Inventory a concrete Wasm artifact without invoking or lowering its code."""

import argparse
import importlib.metadata
import json
from pathlib import Path

from neural_vm.wasm_audit import parse_audit_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--validate", action="store_true", help="Independently validate with Wasmtime"
    )
    args = parser.parse_args()
    binary = args.module.read_bytes()
    if args.validate:
        import wasmtime

        wasmtime.Module.validate(wasmtime.Engine(), binary)
    report = parse_audit_module(binary).report()
    report["independent_validation"] = (
        {
            "engine": "Wasmtime",
            "version": importlib.metadata.version("wasmtime"),
            "status": "passed",
            "execution": False,
        }
        if args.validate
        else None
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key
                in (
                    "status",
                    "sha256",
                    "module_bytes",
                    "function_count",
                    "instruction_count",
                    "distinct_opcodes",
                    "compatibility_gaps",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
