"""Write Goal 011 training transcripts and check split, prefix and token limits."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from neural_vm.graft_chat_probes import passages, probes
from neural_vm.graft_language import CONTEXT, SYSTEM
from neural_vm.graft_workflows import HELD_ITEMS, RESERVED, rows

MAX_GENERATION = 48


def _exclusions():
    cases = [case for split in ("dev", "test") for case in probes(split)]
    prompts = {text for case in cases for role, text in case.chat if role == "user"}
    prompts.update(question for split in ("dev", "test") for _, question, _ in passages(split))
    return prompts, {case.chat for case in cases}


def _pair(left, right):
    if left["pair"] != right.get("pair") or left["family"] != right["family"]:
        raise ValueError("unmatched observation pair")
    a, b = left["chat"], right["chat"]
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            if x[0] == y[0] == "tool" and a[i + 1] != b[i + 1]:
                return
            break
    raise ValueError("expected different observations and different immediate replies")


def _write(path, records, guard):
    prompts, prefixes = guard
    openings, names, unique = set(), set(), set()
    families, calls, turns = Counter(), Counter(), Counter()
    max_answer = max_context = paired = assistant = 0
    previous = None
    digest = hashlib.sha256()
    with path.open("xb") as target:
        for record in records:
            if previous is not None:
                _pair(previous, record)
                previous = None
                paired += 1
            elif "pair" in record:
                previous = record
            family = record["family"]
            families[family] += 1
            chat = tuple(record["chat"])
            openings.add(chat[0][1])
            users = commands = 0
            # A byte-level BPE starts with at most one token per UTF-8 byte.
            # Include START, role + LF, END, and the framing LF per message.
            limit = len(SYSTEM.encode()) + len("system") + 4
            for i, (role, text) in enumerate(chat):
                if role == "user":
                    if text in prompts:
                        raise ValueError("held-out conversation prompt")
                    users += 1
                elif role == "assistant":
                    assistant += 1
                    if chat[:i] in prefixes:
                        raise ValueError("held-out conversation prefix")
                    max_answer = max(max_answer, len(text.encode()) + 1)
                    max_context = max(max_context, limit + len(role) + 2 + MAX_GENERATION)
                    if text.startswith("linux\n"):
                        commands += 1
                    else:
                        calls[commands] += 1
                        commands = 0
                for filename in re.findall(r"/tmp/([a-z]+(?:/[a-z]+)?)", text):
                    names.update(filename.split("/"))
                if family.startswith("list_") and HELD_ITEMS.intersection(
                    re.findall("[a-z]+", text)
                ):
                    raise ValueError("held-out list item")
                limit += len(text.encode()) + len(role) + 4
            turns[users] += 1
            max_context = max(max_context, limit)
            if max_answer > MAX_GENERATION or max_context > CONTEXT or max(calls) > 2:
                raise ValueError(f"{family} exceeds message or call budget")
            line = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
            digest.update(line)
            target.write(line)
            unique.add(hashlib.sha256(json.dumps(chat).encode()).digest())
    if previous is not None:
        raise ValueError("incomplete observation pair")
    if names & RESERVED:
        raise ValueError("reserved path component")
    return dict(
        chats=sum(families.values()),
        ordinary_chats=0,
        unique_chats=len(unique),
        unique_openings=len(openings),
        basenames=sorted(names),
        families=families,
        calls_per_turn=calls,
        turns_per_chat=turns,
        pairs=paired,
        max_generation_bound=max_answer,
        max_context_bound=max_context,
        assistant_prefixes=assistant,
        sha256=digest.hexdigest(),
    ), openings


def generate(out, seed=1101, count=120_000, validation_count=1024, diverse=False):
    if out.exists():
        raise FileExistsError("choose a new workflow directory")
    if min(count, validation_count) < 1:
        raise ValueError("both splits must be nonempty")
    guard = _exclusions()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp)
        train, train_inputs = _write(
            root / "train.jsonl", rows(seed, count, diverse=diverse), guard
        )
        valid, valid_inputs = _write(
            root / "validation.jsonl",
            rows(seed + 1, validation_count, validation=True, diverse=diverse),
            guard,
        )
        if train_inputs & valid_inputs or set(train["basenames"]).intersection(valid["basenames"]):
            raise ValueError("training and validation share openings or path components")
        report = dict(
            format="neural-vm.graft-data.v1",
            source="Goal 011 workflows. All commands and observations are synthetic.",
            seed=seed,
            validation_seed=seed + 1,
            train=train,
            validation=valid,
            held_out_basenames=sorted(RESERVED),
            held_out_list_items=sorted(HELD_ITEMS),
            ordinary_prompt_guard=len(guard[0]),
            ordinary_prefix_guard=len(guard[1]),
        )
        if diverse:
            report["diverse"] = True
        (root / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        out.mkdir(exist_ok=False)
        for filename in ("train.jsonl", "validation.jsonl", "manifest.json"):
            (root / filename).rename(out / filename)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("--seed", type=int, default=1101)
    parser.add_argument("--count", type=int, default=120_000)
    parser.add_argument("--validation-count", type=int, default=1024)
    parser.add_argument(
        "--diverse", action="store_true", help="expand titles and items and double list weights"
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
