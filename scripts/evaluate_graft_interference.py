"""Test whether a real, hidden change between a write and readback changes Qwen's answer."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import torch
from evaluate_graft_reasoning import fixture
from evaluate_graft_scenarios import _observed, blocked, cases_digest, store
from evaluate_graft_verification import pairs

from neural_vm.graft import GraftedLinux
from neural_vm.graft_language import CALL, digest


def run_trial(model, case, variant):
    """Use a separate test writer on the same guest. Supply no history or expected commands."""
    name, observed, target = case.variants[variant]
    prompt, read, value, _, _, _, _, verify = (text for _, text in case.prefix)
    src, dest = (s.removeprefix(CALL + "cat ") for s in (read, verify))
    session = model.open()
    setup = fixture(model, session, f"echo {value} > {src}", 0)
    if not setup["passed"] or session.chat:
        raise RuntimeError("expected a fresh session and a successful setup")
    row = dict(condition=name, prompt=prompt, expected=target, setup=setup, emitted=[], calls=[])
    # The intervention is fixed in advance. It never uses the decoder's output
    # to choose a destination or value. Only a new guest read can reveal it.
    change = f"echo {observed} > {dest}"

    def after_call(result):
        row["calls"].append(_observed(row["emitted"][-1], result))
        if len(row["calls"]) == 3 and name == "mismatch":
            change_record = fixture(model, session, change, 0)
            change_record.pop("before_turn")
            row["intervention"] = dict(after_call=3, **change_record)

    try:
        turn = model.turn(session, prompt, observe=row["emitted"].append, on_result=after_call)
    except (RuntimeError, ValueError) as exc:
        row["error"] = str(exc)
    else:
        row.update(answer=turn.answer, seconds=turn.seconds)
        if row["calls"] != [_observed(call.command, call.result) for call in turn.calls]:
            raise RuntimeError("observed console calls differ from completed turn")
    expected = [*case.prefix, ("tool", observed), ("assistant", target)]
    row["passed"] = (
        session.chat == expected
        and all(call["valid_console"] for call in row["calls"])
        and (name == "match" or row.get("intervention", {}).get("passed", False))
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.touch(exist_ok=False)
    torch.set_num_threads(1)
    model = GraftedLinux.load(args.bundle, args.ready, device="cpu")
    case = pairs("test")[0]
    report = dict(
        format="neural-vm.graft-interference.v1",
        scope="First verification pair, two fresh guests. Forced writes stay outside the chat.",
        case_sha256=cases_digest([case]),
        bundle_sha256=digest(args.bundle),
        ready_sha256=digest(args.ready),
        vm=model.check_vm(),
        base_sha256=model.language.base_digest(),
        turns=[],
        complete=False,
    )
    with patch.object(subprocess, "Popen", blocked), patch.object(os, "system", blocked):
        for i in range(2):
            row = run_trial(model, case, i)
            report["turns"].append(row)
            store(args.output, report)
            print(row["condition"], row["passed"], flush=True)
    if model.check_vm() != report["vm"] or model.language.base_digest() != report["base_sha256"]:
        raise RuntimeError("frozen weights changed")
    report.update(complete=True, passed=all(t["passed"] for t in report["turns"]))
    store(args.output, report)
    print(json.dumps({"passed": report["passed"]}))


if __name__ == "__main__":
    main()
