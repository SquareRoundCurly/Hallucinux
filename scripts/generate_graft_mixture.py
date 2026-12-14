"""Combine independent, hash-checked training pools for shared or workspace LoRA."""

import argparse
import json
import re
from pathlib import Path
from random import Random

from generate_graft_context import save_splits
from train_graft import load_corpus

from neural_vm.graft_language import CALL


def turns(chat):
    boundaries = [i for i, (role, _) in enumerate(chat) if role == "user"]
    for i, start in enumerate(boundaries):
        yield chat[start : boundaries[i + 1] if i + 1 < len(boundaries) else len(chat)]


def explicit(turn):
    """Weak supervision from gold commands, used solely for corpus construction."""
    request = turn[0][1].casefold()
    outputs = [v for k, v in turn if k == "assistant" and v.startswith(CALL)]
    # For arithmetic after a read, only the first command names the source.
    # A two-file request must name both paths to stand alone.
    paths = {p for line in outputs for p in re.findall(r"/tmp/([a-z0-9_/.-]+)", line)}
    return bool(paths) and all(
        re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", request) for p in paths
    )


def unpack(row):
    return {"family": row["family"], "chat": [tuple(entry) for entry in row["chat"]]}


def workspace_sample(rng, row, single, *, standalone_interruptions=False):
    item = unpack(row)
    if rng.random() < single:
        choices = [
            t
            for t in turns(item["chat"])
            if explicit(t) or (standalone_interruptions and all(role != "tool" for role, _ in t))
        ]
        if choices:
            item["chat"] = rng.choice(choices)
            item["family"] += "_single"
    return item


def compose(
    workflows, previous, context, seed, *, shared, single, count, standalone_interruptions=False
):
    rng = Random(seed)
    old = [row for row in previous if not row["family"].startswith("ordinary_")]
    ordinary = [row for row in previous if row["family"].startswith("ordinary_")]
    samples = []
    for _ in range(count):
        family = workflows if rng.random() < 0.68 else old
        samples.append(
            workspace_sample(
                rng, rng.choice(family), single, standalone_interruptions=standalone_interruptions
            )
        )
    if shared:
        # Keep the identical draw of workspace rows across both fits.
        for _ in range(count // 2):
            samples.append(unpack(rng.choice(context if rng.random() < 0.45 else ordinary)))
    rng.shuffle(samples)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workflows", type=Path, default=Path("artifacts/goal011/workflows"))
    parser.add_argument("--previous", type=Path, default=Path("artifacts/goal010/data-expanded"))
    parser.add_argument("--context", type=Path, default=Path("artifacts/goal011/context"))
    parser.add_argument("--count", type=int, default=80000)
    parser.add_argument("--validation-count", type=int, default=512)
    parser.add_argument("--single", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=1105)
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--standalone-interruptions", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.single <= 1 or min(args.count, args.validation_count) < 1:
        parser.error("invalid split size or single-turn probability")
    sources = [load_corpus(path) for path in (args.workflows, args.previous, args.context)]
    train, valid = [
        compose(
            *(s[i] for s in sources),
            args.seed + i,
            shared=args.shared,
            single=args.single,
            count=n,
            standalone_interruptions=args.standalone_interruptions,
        )
        for i, n in enumerate([args.count, args.validation_count])
    ]
    training = {r["chat"][0][1] for r in train}
    valid = [r for r in valid if r["chat"][0][1] not in training]
    if not valid:
        raise ValueError("all validation openings overlap")
    report = save_splits(
        args.out,
        args.seed,
        train,
        valid,
        "Synthetic workspace examples and optional direct answers.",
    )
    if args.standalone_interruptions:
        report["standalone_interruptions"] = True
    report.update(
        shared=args.shared,
        single=args.single,
        requested=args.count,
        input_manifests=[s[2]["manifest_sha256"] for s in sources],
    )
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    for k in ("train", "validation"):
        print(k, report[k]["chats"], report[k]["sha256"])


if __name__ == "__main__":
    main()
