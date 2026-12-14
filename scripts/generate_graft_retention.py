"""Generate optional language-retention data and audit its separation from evaluation."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from neural_vm.graft_data import HELD_OUT_NAMES, _sum_allowed
from neural_vm.graft_retention import retention_rows

RESERVED = HELD_OUT_NAMES | frozenset(
    "hazel onyx larch cobalt pebble nectar sparrow indigo".split()
)
_TOPICS = frozenset(
    "capital capitals country countries planet planets ocean continent chemical element "
    "spider insect legs puppy foal meow months month seconds hour hours minutes divided "
    "division opposite japan germany france".split()
)


def _normalize(text):
    return " ".join(re.findall(r"\w+|[+-]", text.casefold()))


def evaluation_guard():
    """Reference data can reject a corpus. It never feeds the generator."""
    from evaluate_graft_language import probes as old_probes

    from neural_vm.graft_probes import probes

    cases = [(tuple(chat), target) for _, chat, target, _ in old_probes()]
    cases.append(((("user", "What is the capital of France?"),), "Paris"))
    cases.extend((p.chat, p.target) for split in ("dev", "test") for p in probes(split))
    prefixes = {chat for chat, _ in cases}
    # Also block individual words from nonnumeric ordinary answers. Arithmetic
    # answers can legitimately match when the numbers in a question differ.
    words = {
        word
        for chat, target in cases
        if len(chat) == 1 and not target.startswith("linux\n") and not target.isdigit()
        for word in _normalize(target).split()
    }
    return prefixes, words | _TOPICS


def audit(records, guard):
    prefixes, blocked = guard
    pairs, openings = set(), set()
    checked = 0
    for i, record in enumerate(records):
        ordinary = record["family"].startswith("ordinary_")
        chat = tuple((role, text) for role, text in record["chat"])
        if ordinary:
            prompt = chat[0][1]
            if prompt in openings:
                raise ValueError(f"duplicate direct prompt at row {i}")
            openings.add(prompt)
        if "two_digit" in record:
            a, b = sorted(map(int, re.findall(r"\d+", chat[0][1])))
            if not (10 <= a < b <= 99 and _sum_allowed(a, b)):
                raise ValueError(f"unexpected direct pair at row {i}")
            pairs.add((a, b))
        for j, (role, text) in enumerate(chat):
            if role == "assistant":
                checked += 1
                if chat[:j] in prefixes:
                    raise ValueError(f"evaluation prefix at row {i}")
                # Direct answers embedded in workspace histories must also
                # pass the ordinary guards as standalone questions.
                if not ordinary and chat[j - 1][0] == "user" and not text.startswith("linux\n"):
                    question = chat[j - 1]
                    if (question,) in prefixes or blocked.intersection(
                        _normalize(question[1] + " " + text).split()
                    ):
                        raise ValueError(f"excluded interruption at row {i}")
            if RESERVED.intersection(re.findall(r"/tmp/(\w+)", text)):
                raise ValueError(f"reserved path at row {i}")
            if ordinary and blocked.intersection(_normalize(text).split()):
                raise ValueError(f"excluded ordinary topic or answer at row {i}")
            match = re.fullmatch(r"linux\nexpr (\d+) \+ (\d+)", text)
            if match:
                a, b = sorted(map(int, match.groups()))
                if not _sum_allowed(a, b):
                    raise ValueError(f"reserved shell pair at row {i}")
                if 10 <= a <= b < 100:
                    pairs.add((a, b))
    return dict(
        ordinary_openings=len(openings),
        assistant_prefixes=checked,
        evaluation_prefixes=len(prefixes),
        two_digit_pairs=len(pairs),
        prefix_hits=0,
        reserved_path_hits=0,
        blocked_word_hits=0,
    ), pairs


def generate(
    out: Path,
    seed: int,
    count: int,
    validation_count: int,
    ordinary: float,
    dialogues: float = 0,
    route_pairs: float = 0,
):
    from generate_graft_data import describe

    if out.exists():
        raise FileExistsError("choose a new output directory")
    options = dict(ordinary=ordinary, dialogues=dialogues, route_pairs=route_pairs)
    training = retention_rows(seed, count, **options)
    validation = retention_rows(seed + 1, validation_count, validation=True, **options)
    guard = evaluation_guard()
    train_stats, train_prompts = describe(training)
    valid_stats, valid_prompts = describe(validation)
    train_stats["audit"], train_pairs = audit(training, guard)
    valid_stats["audit"], valid_pairs = audit(validation, guard)
    if (
        train_prompts & valid_prompts
        or train_pairs & valid_pairs
        or set(train_stats["basenames"]).intersection(valid_stats["basenames"])
    ):
        raise ValueError("opening, arithmetic pair or filename overlap between splits")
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
        "source": "Synthetic retention curriculum v1 with local arithmetic and fictional context.",
        "seed": seed,
        "validation_seed": seed + 1,
        "ordinary": ordinary,
        "held_out_basenames": sorted(RESERVED),
        "train": train_stats,
        "validation": valid_stats,
    }
    if dialogues:
        report["dialogues"] = dialogues
    if route_pairs:
        report["route_pairs"] = route_pairs
    (out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--count", type=int, default=200_000)
    parser.add_argument("--validation-count", type=int, default=1024)
    parser.add_argument("--ordinary", type=float, default=0.75, help="direct conversation fraction")
    parser.add_argument(
        "--dialogues", type=float, default=0, help="share of workspace chats with 5-8 user turns"
    )
    parser.add_argument(
        "--route-pairs",
        type=float,
        default=0,
        help="fraction of short workspace rows paired with a mental calculation",
    )
    parser.add_argument("--seed", type=int, default=1014)
    args = parser.parse_args()
    try:
        report = generate(
            args.out,
            args.seed,
            args.count,
            args.validation_count,
            args.ordinary,
            args.dialogues,
            args.route_pairs,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for split in ("train", "validation"):
        print(args.out / f"{split}.jsonl", report[split]["chats"], report[split]["sha256"])


if __name__ == "__main__":
    main()
