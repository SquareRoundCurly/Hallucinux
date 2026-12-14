"""Generate offline Python teacher chats for the Linux workspace adapter."""

import argparse
import hashlib
import json
import re
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

from generate_graft_reasoning import REGRESSION, _normalize, _write

from neural_vm.graft_python_data import RESERVED_NUMBERS, rows


def _paths(records):
    return {
        basename
        for row in records
        for role, text in row["chat"]
        if role == "assistant" and text.startswith("linux\n")
        for basename in re.findall(r"/tmp/([a-z]+)", text)
    }


def generate(out, seed=14014, count=12_000, validation_count=384, rehearse=None):
    if out.exists():
        raise FileExistsError("choose a new output directory")
    old_train, old_valid, parent = (), (), None
    if rehearse is not None:
        from train_graft import load_corpus

        old_train, old_valid, parent = load_corpus(rehearse)
    fixture = REGRESSION.read_bytes()
    reserved = {_normalize(turn["prompt"]) for turn in json.loads(fixture)["turns"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / "corpus"
        root.mkdir()
        new_train = list(rows(seed, count))
        new_valid = list(rows(seed + 1, validation_count, split="dev"))
        train, train_prompts = _write(root / "train.jsonl", chain(new_train, old_train), reserved)
        valid, validation_prompts = _write(
            root / "validation.jsonl", chain(new_valid, old_valid), reserved
        )
        # A previous mixture can reuse a filename stem across different tasks.
        # Keep those rows intact, but disallow new leakage from either split.
        shared = set(train["basenames"]) & set(valid["basenames"])
        if train_prompts & validation_prompts or shared & (_paths(new_train) | _paths(new_valid)):
            raise ValueError("overlapping split openings or paths")
        report = dict(
            format="neural-vm.graft-data.v1",
            source="Goal 014 Python one-liners. All observations are synthetic.",
            seed=seed,
            validation_seed=seed + 1,
            train=train,
            validation=valid,
            regression_sha256=hashlib.sha256(fixture).hexdigest(),
            excluded_user_prompts=len(reserved),
            reserved_numbers=sorted(RESERVED_NUMBERS),
        )
        if parent is not None:
            report.update(
                source="Goal 014 synthetic Python one-liners followed by the rehearsal corpus.",
                parent=parent,
                python_chats=dict(train=count, validation=validation_count),
                inherited_shared_basenames=sorted(shared),
            )
        (root / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        root.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("--seed", type=int, default=14014)
    parser.add_argument("--count", type=int, default=12_000)
    parser.add_argument("--validation-count", type=int, default=384)
    parser.add_argument(
        "--rehearse", type=Path, help="append both verified splits of an older corpus"
    )
    args = parser.parse_args()
    try:
        report = generate(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for split in ("train", "validation"):
        print(split, report[split]["chats"], report[split]["sha256"])


if __name__ == "__main__":
    main()
