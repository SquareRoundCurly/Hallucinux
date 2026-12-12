"""Download the pinned feasibility artifacts and unpack the matching Node package."""

import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/experiments/007-unkernel-manifest.json"


def checked(path, expected):
    data = path.read_bytes()
    if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError(f"Pinned artifact checksum/size mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts/unkernel")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    args.artifacts.mkdir(parents=True, exist_ok=True)
    for name, expected in manifest["artifacts"].items():
        destination = args.artifacts / name
        if not destination.exists():
            temporary = destination.with_suffix(destination.suffix + ".download")
            try:
                urllib.request.urlretrieve(expected["url"], temporary)
                checked(temporary, expected)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        checked(destination, expected)
    with tarfile.open(args.artifacts / "unkernel.tgz") as archive:
        archive.extractall(args.artifacts, filter="data")
    print(
        json.dumps(
            {"status": "passed", "release": manifest["release"], "artifacts": str(args.artifacts)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
