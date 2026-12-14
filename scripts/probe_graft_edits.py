"""Diagnose mistaken reads after an edit request using synthetic development histories."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from random import Random

import torch
from evaluate_graft_skills import GOAL_009, decoder, dialogue_trials, predict

from neural_vm.graft_language import CALL, digest
from neural_vm.graft_probes import PATHS, Probe


def prefix(trials):
    history = []
    for trial in trials:
        history.append(("user", trial.prompt))
        for command, observation in trial.expected:
            history.extend([("assistant", CALL + command), ("tool", observation)])
        history.append(("assistant", trial.answer))
    return tuple(history)


def edits(seed=31010, *, history_controls=False):
    """Match the requested value across changes to wording and conversation history."""
    rng = Random(seed)
    src = "/tmp/" + PATHS["dev"][0]
    for _ in range(8):
        values = tuple(map(str, rng.sample(range(10000, 100000), 4)))
        trials = list(dialogue_trials("dev", values))
        updated = values[-1]
        target = CALL + trials[4].expected[0][0]
        if history_controls:
            first, second, ticket, copy, edit = trials[:5]
            for label, turns in (
                ("two_saves", (first, second)),
                ("ticket", (first, second, ticket)),
                ("short_copy", (first, copy)),
                ("copy_no_ticket", (first, second, copy)),
                ("copy_then_ticket", (first, second, copy, ticket)),
            ):
                yield Probe(label, (*prefix(turns), ("user", edit.prompt)), target)
            continue
        for n, label in ((0, "empty"), (1, "saved"), (4, "copied")):
            history = prefix(trials[:n])
            for wording, prompt in (
                ("write", trials[4].prompt),
                ("save", f"Save {updated} in {src}"),
                ("set", f"Set {src} to {updated}"),
                ("overwrite", f"Overwrite {src} with {updated}."),
            ):
                yield Probe(f"{label}_{wording}", (*history, ("user", prompt)), target)


def measure(model, cases):
    groups, rows = {}, []
    for case in cases:
        text, route, error = predict(model, case)
        exact = text == case.target
        read = bool(text and text.startswith(CALL + "cat "))
        counts = groups.setdefault(case.group, dict(n=0, exact=0, read=0))
        counts["n"] += 1
        counts["exact"] += int(exact)
        counts["read"] += int(read)
        rows.append(dict(text=text, route=route, error=error))
    return dict(groups=groups, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("artifacts/graft/base"))
    parser.add_argument("--reference", type=Path, default=Path("artifacts/graft/adapter.pt"))
    parser.add_argument(
        "--history-controls", action="store_true", help="hold the edit fixed and vary earlier turns"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new report file")
    torch.set_num_threads(1)
    cases = list(edits(history_controls=args.history_controls))
    data = [asdict(c) for c in cases]
    report = dict(
        scope="Exploratory one-message edit probes. Synthetic prefixes, no guest calls.",
        device="cpu",
        adapter_sha256=digest(args.adapter),
        reference_sha256=digest(args.reference),
        cases_sha256=hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(),
        cases=data,
    )
    if report["reference_sha256"] != GOAL_009:
        parser.error("expected the original Goal 009 adapter")
    for label, adapter in (("candidate", args.adapter), ("reference", args.reference)):
        result = measure(decoder(adapter, args.base, "cpu"), cases)
        report[label] = result
        print(label, result["groups"], flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
