"""Generate answers given unseen synthetic histories. No Linux guest executes here."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from evaluate_graft_scenarios import greedy_score, store

from neural_vm.graft import load_decoder
from neural_vm.graft_language import digest
from neural_vm.graft_reasoning import rows


def evaluate(language, samples):
    # Score just the final answer. Even a perfect result cannot establish that
    # the model could have obtained these observations by generating commands.
    counts = defaultdict(lambda: {"n": 0, "exact": 0})
    pairs = defaultdict(list)
    failures = []
    for i, row in enumerate(samples):
        *history, (role, expected) = row["chat"]
        if role != "assistant" or history[-1][0] != "tool":
            raise ValueError("expected an assistant response to a tool result")
        score = greedy_score(language, history, expected)
        for group in ("all", row["family"]):
            counts[group]["n"] += 1
            counts[group]["exact"] += score["exact"]
        if "pair" in row:
            pairs[row["pair"]].append(score["exact"])
        if not score["exact"]:
            failures.append(dict(index=i, example=row, prediction=score))
    if not counts or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("empty evaluation or incomplete pairs")
    return dict(
        groups=dict(counts),
        pairs=len(pairs),
        both_exact=sum(all(pair) for pair in pairs.values()),
        failures=failures,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("artifacts/goal012/base"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--seed", type=int, default=12071)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.touch(exist_ok=False)
    torch.set_num_threads(1)
    language = load_decoder(args.adapter, args.base, args.device)
    samples = [
        row for row in rows(args.seed, args.count, split=args.split) if row["chat"][-2][0] == "tool"
    ]
    report = dict(
        format="neural-vm.conditional-answers.v1",
        scope="Greedy final answer given synthetic gold history. No VM execution.",
        split=args.split,
        count=args.count,
        seed=args.seed,
        device=args.device,
        torch=str(torch.__version__),
        adapter_sha256=digest(args.adapter),
        cases_sha256=hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest(),
        **evaluate(language, samples),
    )
    store(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}))


if __name__ == "__main__":
    main()
