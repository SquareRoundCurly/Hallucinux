"""Replay Goal 012's exact public shopping prompts in a clean neural guest."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from evaluate_graft_scenarios import _observed, blocked, routes, store, transport, verify_files

from neural_vm.graft import GraftedLinux
from neural_vm.graft_language import digest
from neural_vm.graft_shopping import BLIND, JOINED, READ, score_turn

CASE = Path(__file__).resolve().parents[1] / "examples/graft/goal-012-shopping.json"


def replay(model, report, save, max_calls=4):
    """Run one uninterrupted chat. Only the live decoder supplies conversational turns."""
    session = model.open()
    if session.chat:
        raise RuntimeError("expected an empty chat")
    turns = report["turns"] = []
    stopped = already_joined = False
    for step in json.loads(CASE.read_bytes())["turns"]:
        kind, prompt = step["kind"], step["prompt"]
        row = dict(kind=kind, prompt=prompt, calls=[], blind=[], passed=False)
        turns.append(row)
        if stopped:
            row["skipped"] = "previous turn aborted"
            continue
        row.update(prior_messages=len(session.chat), emitted=[])
        started = perf_counter()
        with transport(model, row["calls"]), routes(model.language, row):
            try:
                turn = model.turn(
                    session, prompt, max_calls=max_calls, observe=row["emitted"].append
                )
            except (ValueError, RuntimeError) as exc:
                row["error"] = str(exc)
                stopped = True
            else:
                if row["calls"] != [_observed(c.command, c.result) for c in turn.calls] or row[
                    "emitted"
                ] != [c.command for c in turn.calls]:
                    raise RuntimeError("reported calls differ from observed transport")
                row["answer"] = turn.answer
        row["seconds"] = perf_counter() - started
        score = score_turn(kind, row.get("answer", ""), row["calls"], already_joined=already_joined)
        row.update(score)
        save()
        if kind in BLIND:
            # Separate restored copies cannot influence later assistant messages.
            verify_files(model, session, [(READ, BLIND[kind])], row, save)
            if kind == "remove":
                already_joined = row["blind"][0].get("text") == JOINED
        row["passed"] = row["autonomous_passed"] and all(c["passed"] for c in row["blind"])
        save()
        print(kind, "pass" if row["passed"] else "fail", flush=True)

    blind = [c for t in turns for c in t["blind"]]
    report["summary"] = dict(
        turns=len(turns),
        passed_turns=sum(t["passed"] for t in turns),
        skipped_turns=sum("skipped" in t for t in turns),
        autonomous_calls=sum(len(t["calls"]) for t in turns),
        autonomous_passed=sum(t.get("autonomous_passed", False) for t in turns),
        turn_seconds=sum(t.get("seconds", 0) for t in turns),
        blind_checks=len(BLIND),
        passed_blind_checks=sum(c["passed"] for c in blind),
        passed=len(blind) == len(BLIND) and all(t["passed"] for t in turns),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt"))
    parser.add_argument("--output", type=Path, required=True, help="new report file")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-calls", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = dict(
        format="neural-vm.shopping-live.v1",
        scope="Autonomous live turns. Blind reads use separate restored guests.",
        complete=False,
        device=args.device,
        torch=str(torch.__version__),
        max_calls=args.max_calls,
        bundle_sha256=digest(args.bundle),
        ready_sha256=digest(args.ready),
        case_sha256=digest(CASE),
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.touch(exist_ok=False)

    def save():
        store(args.output, report)

    save()
    started = perf_counter()
    model = GraftedLinux.load(args.bundle, args.ready, device=args.device)
    report["load_seconds"] = perf_counter() - started
    report["vm_before"] = model.check_vm()
    with patch.object(subprocess, "Popen", blocked), patch.object(os, "system", blocked):
        replay(model, report, save, args.max_calls)
    report["vm_after"] = model.check_vm()
    if report["vm_before"] != report["vm_after"]:
        raise RuntimeError("frozen Linux identity changed")
    report["complete"] = True
    save()
    print(json.dumps(report["summary"]))
    return 0 if report["summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
