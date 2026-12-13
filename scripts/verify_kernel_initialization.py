"""Verify an actual pinned kernel initializer through saved frozen weights."""

import argparse
import json
from pathlib import Path

import torch

from neural_vm.kernel_initialization_probe import verify_initializer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--pages", type=int, default=768)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/unkernel/initialization"))
    parser.add_argument("--backend", choices=("byte", "packed"), default="byte")
    parser.add_argument("--schedule", choices=("dense", "conditional"), default="conditional")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    report = verify_initializer(
        args.kernel,
        expected_sha256=args.sha256,
        pages=args.pages,
        artifacts=args.artifacts,
        memory_backend=args.backend,
        memory_schedule=args.schedule,
    )
    args.artifacts.mkdir(parents=True, exist_ok=True)
    (args.artifacts / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
