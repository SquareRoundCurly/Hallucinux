"""Generate Goal 010 synthetic training and validation conversations offline."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from neural_vm.graft_data import HELD_OUT_NAMES, Example, rows


def describe(data: list[Example]):
    counts = Counter(record["family"] for record in data)
    basenames, openings, unique = set(), set(), set()
    calls = Counter()
    turns = Counter()
    for record in data:
        chat = record["chat"]
        openings.add(chat[0][1])
        unique.add(tuple(chat))
        commands = 0
        users = 0
        for role, text in chat:
            basenames.update(re.findall(r"/tmp/([a-z]+)", text))
            if role == "user":
                users += 1
            elif role == "tool":
                commands += 1
            elif not text.startswith("linux\n"):
                calls[commands] += 1
                commands = 0
        turns[users] += 1
    stats = {
        "chats": len(data),
        "ordinary_chats": sum(
            value for key, value in counts.items() if key.startswith("ordinary_")
        ),
        "unique_chats": len(unique),
        "unique_openings": len(openings),
        "families": counts,
        "calls_per_turn": calls,
        "turns_per_chat": turns,
        "basenames": sorted(basenames),
    }
    arithmetic = [row for row in data if "two_digit" in row]
    if arithmetic:
        stats["two_digit"] = {
            "chats": len(arithmetic),
            "groups": Counter(row["two_digit"] for row in arithmetic),
            "families": Counter(row["family"] for row in arithmetic),
            "distinct_prompts": len({row["chat"][0][1] for row in arithmetic}),
        }
    return stats, openings


def generate(
    out: Path, seed: int, count: int, validation_count: int, ordinary: float, two_digit: float = 0
):
    if min(count, validation_count) <= 0:
        raise ValueError("both splits must be nonempty")
    training = rows(seed, count, ordinary=ordinary, two_digit=two_digit)
    validation = rows(
        seed + 1, validation_count, ordinary=ordinary, validation=True, two_digit=two_digit
    )
    train_stats, train_prompts = describe(training)
    valid_stats, valid_prompts = describe(validation)
    if not train_prompts.isdisjoint(valid_prompts):
        raise ValueError("opening prompts overlap across splits")
    names = set(train_stats["basenames"])
    valid_names = set(valid_stats["basenames"])
    if names & valid_names or HELD_OUT_NAMES & (names | valid_names):
        raise ValueError("path overlap between training, validation or evaluation")
    out.mkdir(parents=True, exist_ok=False)
    for split, data, stats in (
        ("train", training, train_stats),
        ("validation", validation, valid_stats),
    ):
        digest = hashlib.sha256()
        with (out / f"{split}.jsonl").open("xb") as target:
            for record in data:
                encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode() + b"\n"
                target.write(encoded)
                digest.update(encoded)
        stats["sha256"] = digest.hexdigest()
    report = {
        "format": "neural-vm.graft-data.v1",
        "source": "Synthetic conversations. All observations are generated offline.",
        "seed": seed,
        "validation_seed": seed + 1,
        "ordinary": ordinary,
        "held_out_basenames": sorted(HELD_OUT_NAMES),
        "train": train_stats,
        "validation": valid_stats,
    }
    if two_digit:
        report["two_digit"] = two_digit
    (out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/goal010/data"))
    parser.add_argument("--seed", type=int, default=1010)
    parser.add_argument("--count", type=int, default=25_000)
    parser.add_argument("--validation-count", type=int, default=256)
    parser.add_argument("--ordinary", type=float, default=0.35, help="fraction of no-tool chats")
    parser.add_argument(
        "--two-digit",
        type=float,
        default=0,
        help="balanced two-digit share of direct math and stories (0 keeps the original sampling)",
    )
    args = parser.parse_args()
    try:
        result = generate(
            args.out, args.seed, args.count, args.validation_count, args.ordinary, args.two_digit
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    for split in ("train", "validation"):
        print(args.out / f"{split}.jsonl", result[split]["chats"], result[split]["sha256"])


if __name__ == "__main__":
    main()
