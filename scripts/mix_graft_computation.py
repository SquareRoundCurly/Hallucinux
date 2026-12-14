"""Rehearse file operations and list conversations alongside Goal 013 supervision."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from generate_graft_reasoning import REGRESSION, _normalize, _write
from train_graft import load_corpus

from neural_vm.graft_computation import _RESERVED_OPERANDS
from neural_vm.graft_data import rows
from neural_vm.graft_language import digest


def replay(seed, count, validation):
    """Use the Goal 010 teacher, with the arithmetic controls held out in both orders."""
    for row in rows(seed, count, ordinary=0, validation=validation):
        for role, frame in row["chat"]:
            if role == "assistant" and frame.startswith("linux\nexpr "):
                _, a, _, b = frame.splitlines()[1].split()
                if tuple(sorted((int(a), int(b)))) in _RESERVED_OPERANDS:
                    break
        else:
            yield row


def mix(out, computation, followups, seed=13014):
    if out.exists():
        raise FileExistsError("choose a new output directory")
    new = load_corpus(computation)
    old = load_corpus(followups)
    reserved = {_normalize(t["prompt"]) for t in json.loads(REGRESSION.read_bytes())["turns"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        format="neural-vm.graft-data.v1",
        source="Goal 013 computation, Goal 012 followups and Goal 010 synthetic file rehearsal.",
        seed=seed,
        parents=[new[2], old[2]],
        regression_sha256=digest(REGRESSION),
    )
    with TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / "mixed"
        root.mkdir()
        openings = set()
        for i, split in enumerate(("train", "validation")):
            records = [*new[i], *old[i], *replay(seed + i, 192 if i else 6000, bool(i))]
            metadata[split], prompts = _write(root / f"{split}.jsonl", records, reserved)
            if openings & prompts:
                raise ValueError("opening prompt shared across splits")
            openings.update(prompts)
        (root / "manifest.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        root.rename(out)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--computation", type=Path, default=Path("artifacts/goal013/computation"))
    parser.add_argument("--followups", type=Path, default=Path("artifacts/goal012/followups"))
    parser.add_argument("--seed", type=int, default=13014)
    args = parser.parse_args()
    report = mix(**vars(args))
    for split in ("train", "validation"):
        print(split, report[split]["chats"], report[split]["sha256"])
