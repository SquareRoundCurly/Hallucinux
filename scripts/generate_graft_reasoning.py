"""Generate Goal 012 supervised chats, retaining the user regression for evaluation."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from neural_vm.graft_reasoning import rows

REGRESSION = Path(__file__).resolve().parents[1] / "examples/graft/goal-012-shopping.json"


def _normalize(text):
    return "".join(re.findall(r"[a-z0-9]+", text.lower()))


def _write(path, records, reserved):
    families, calls, turns = Counter(), Counter(), Counter()
    openings, basenames = set(), set()
    digest = hashlib.sha256()
    max_bytes = ordinary = pairs = 0
    with path.open("xb") as target:
        for record in records:
            chat = record["chat"]
            families[record["family"]] += 1
            ordinary += record["family"].startswith("ordinary_")
            pairs += "pair" in record
            openings.add(chat[0][1])
            n_calls = n_turns = 0
            for role, text in chat:
                if role == "user":
                    if _normalize(text) in reserved:
                        raise ValueError("reserved shopping regression prompt")
                    n_turns += 1
                elif role == "assistant":
                    max_bytes = max(max_bytes, len(text.encode()))
                    if text.startswith("linux\n"):
                        basenames.update(re.findall("/tmp/([a-z]+)", text))
                        n_calls += 1
                    else:
                        calls[n_calls] += 1
                        n_calls = 0
            turns[n_turns] += 1
            line = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
            digest.update(line)
            target.write(line)
    return dict(
        chats=sum(families.values()),
        families=families,
        ordinary_chats=ordinary,
        unique_openings=len(openings),
        basenames=sorted(basenames),
        calls_per_turn=calls,
        turns_per_chat=turns,
        pairs=pairs // 2,
        max_assistant_bytes=max_bytes,
        sha256=digest.hexdigest(),
    ), openings


def generate(out, seed=12012, count=24_000, validation_count=512):
    """Emit the two splits accepted by train_graft.load_corpus. Leave test unopened."""
    if out.exists():
        raise FileExistsError("choose a new output directory")
    fixture = REGRESSION.read_bytes()
    reserved = {_normalize(turn["prompt"]) for turn in json.loads(fixture)["turns"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / "corpus"
        root.mkdir()
        train, train_prompts = _write(root / "train.jsonl", rows(seed, count), reserved)
        valid, validation_prompts = _write(
            root / "validation.jsonl", rows(seed + 1, validation_count, split="dev"), reserved
        )
        if train_prompts & validation_prompts or set(train["basenames"]) & set(valid["basenames"]):
            raise ValueError("overlapping split openings or paths")
        report = dict(
            format="neural-vm.graft-data.v1",
            source="Goal 012 reasoning. All commands and observations are synthetic.",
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
    parser.add_argument("--seed", type=int, default=12012)
    parser.add_argument("--count", type=int, default=24_000)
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
