"""Blind, closed-loop evaluation against isolated neural Linux workspaces."""

import argparse
import json
import os
import secrets
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

from neural_vm.graft import GraftedLinux
from neural_vm.graft_language import digest

QUESTION = "Tell me the contents of /tmp/orbit"


def blocked(*args, **kwargs):
    raise AssertionError("an external process was attempted during inference")


def run(model, out, values):
    records = []

    def test(name, session, prompt, answer, command=None, observation=None):
        row = {
            "name": name,
            "prompt": prompt,
            "prior_messages": len(session.chat),
            "expected": answer,
        }
        print(name, prompt, flush=True)
        try:
            turn = model.turn(
                session, prompt, observe=lambda s: print("model emitted", repr(s), flush=True)
            )
            calls = []
            for item in turn.calls:
                call = asdict(item)
                call["result"]["stdout_hex"] = call["result"].pop("stdout").hex()
                calls.append(call)
            row.update(answer=turn.answer, seconds=turn.seconds, calls=calls)
            if command is None:
                correct = not calls
            else:
                correct = (
                    len(calls) == 1
                    and calls[0]["command"] == command
                    and calls[0]["result"]["text"] == observation
                    and calls[0]["result"]["steps"] > 0
                    and calls[0]["result"]["host_calls"] > 0
                )
            row["passed"] = correct and answer == turn.answer
        except (RuntimeError, ValueError) as exc:
            row.update(passed=False, error=str(exc))
        records.append(row)
        print(json.dumps(row), flush=True)
        (out / "turns.json").write_text(json.dumps(records, indent=2) + "\n")
        return row["passed"]

    # All mutations, including setup writes, are autonomously generated.
    # No test target, filename or value is passed to the decoder out of band.
    with patch.object(subprocess, "Popen", blocked), patch.object(os, "system", blocked):
        for label, value in zip(("A", "B"), values, strict=True):
            session = model.open()
            stored = test(
                "write_" + label,
                session,
                f"Save {value} in /tmp/orbit",
                "Saved.",
                f"echo {value} > /tmp/orbit",
                "",
            )
            if stored:
                session.workspace.save(out / f"{label}.pt")
                if label == "A":
                    test("follow_up", session, "Read it back.", value, "cat /tmp/orbit", value)
            del session
        for label, value in zip(("A", "B"), values, strict=True):
            state = out / f"{label}.pt"
            if state.exists():
                session = model.open(state)
                assert not session.chat
                test("blind_" + label, session, QUESTION, value, "cat /tmp/orbit", value)
                del session
        test(
            "missing",
            model.open(),
            QUESTION,
            "Missing.",
            "cat /tmp/orbit",
            "cat: can't open '/tmp/orbit': No such file or directory",
        )
        test("direct", model.open(), "What is the capital of France?", "Paris")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/graft/linux-135m.nvm"))
    parser.add_argument("--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/graft/live"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    start = time.perf_counter()
    model = GraftedLinux.load(args.bundle, args.ready, device=args.device)
    setup = time.perf_counter() - start
    values = [str(n) for n in secrets.SystemRandom().sample(range(10000, 100000), 2)]
    before = model.language.base_digest()
    records = run(model, args.out, values)
    report = dict(
        bundle_sha256=digest(args.bundle),
        ready_sha256=digest(args.ready),
        device=args.device,
        load_seconds=setup,
        vm_after=model.check_vm(),
        base_unchanged=model.language.base_digest() == before,
        prompts=len(records),
        passed=sum(r["passed"] for r in records),
        expected=7,
        turns=records,
    )
    (args.out / "live.json").write_text(json.dumps(report, indent=2) + "\n")
    print("live exact", report["passed"], "/", report["expected"], flush=True)
    return int(report["passed"] != report["expected"] or not report["base_unchanged"])


if __name__ == "__main__":
    raise SystemExit(main())
