"""Generate an optional second-stage corpus with fresh challenges and interruptions."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from generate_graft_reasoning import REGRESSION, _normalize, _write

from neural_vm.graft_followups import rows

_EXCLUDED = re.compile(r"\b(milk|bread|eggs|butter)\b|/tmp/(mosaic|harbor|comet|lantern)", re.I)


def _checked(records):
    for record in records:
        if any(_EXCLUDED.search(text) for _, text in record["chat"]):
            raise ValueError("reserved evaluation item or path")
        yield record


def generate(out, seed=12013, count=8_000, validation_count=512):
    if out.exists():
        raise FileExistsError("choose a new output directory")
    fixture = REGRESSION.read_bytes()
    reserved = {_normalize(turn["prompt"]) for turn in json.loads(fixture)["turns"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / "corpus"
        root.mkdir()
        train, train_prompts = _write(root / "train.jsonl", _checked(rows(seed, count)), reserved)
        valid, validation_prompts = _write(
            root / "validation.jsonl",
            _checked(rows(seed + 1, validation_count, split="dev")),
            reserved,
        )
        if train_prompts & validation_prompts or set(train["basenames"]) & set(valid["basenames"]):
            raise ValueError("overlapping split openings or paths")
        report = dict(
            format="neural-vm.graft-data.v1",
            source="Goal 012 follow-ups and original reasoning. All observations are synthetic.",
            seed=seed,
            validation_seed=seed + 1,
            train=train,
            validation=valid,
            regression_sha256=hashlib.sha256(fixture).hexdigest(),
            excluded_user_prompts=len(reserved),
        )
        (root / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        root.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("--seed", type=int, default=12013)
    parser.add_argument("--count", type=int, default=8_000)
    parser.add_argument("--validation-count", type=int, default=512)
    args = parser.parse_args()
    try:
        report = generate(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for split in ("train", "validation"):
        print(split, report[split]["chats"], report[split]["sha256"])


if __name__ == "__main__":
    main()
