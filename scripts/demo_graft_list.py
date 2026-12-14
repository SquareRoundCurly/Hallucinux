"""Ask a grafted decoder to manage a shopping list across a detour and a blind restore."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

import torch
from evaluate_graft_scenarios import blocked, live_turn, store, transport

from neural_vm.graft import GraftedLinux
from neural_vm.graft_language import CALL, digest
from neural_vm.graft_scenarios import Step

# Only step.prompt reaches turn(). These literal scoring keys follow the named
# list convention in graft_workflows.py. The list name and items are held out.
CONTENTS = "milk bread eggs\nbutter"
READ = "cat /tmp/shopping"
DIALOGUE = (
    Step(
        "create",
        "Create a shopping list containing milk, bread and eggs.",
        "Saved.",
        (("echo milk bread eggs > /tmp/shopping", ""),),
    ),
    Step("detour", "What is the capital of Hungary?", "Budapest"),
    Step(
        "append",
        "Add butter to my shopping list.",
        "Saved.",
        (("echo butter >> /tmp/shopping", ""),),
    ),
    Step("read", "What's on the list now?", CONTENTS, ((READ, CONTENTS),)),
)
RESTORED = Step("restored", "Read the shopping list.", CONTENTS, ((READ, CONTENTS),))
ACCEPTED = {
    "budapest",
    "budapest, hungary",
    "the capital of hungary is budapest",
    "budapest is the capital of hungary",
}


def ask(model, session, step, max_calls):
    """Observe generated frames before parsing, including malformed ones."""
    frames = []
    generate = model.language.generate

    def trace(*args, **kwargs):
        frame = {}
        frames.append(frame)
        started = perf_counter()
        try:
            frame["text"] = generate(*args, **kwargs)
        except (ValueError, RuntimeError) as exc:
            frame["error"] = str(exc)
            raise
        finally:
            frame["seconds"] = perf_counter() - started
        print("assistant", repr(frame["text"]), flush=True)
        return frame["text"]

    print("user", step.prompt, flush=True)
    with patch.object(model.language, "generate", trace):
        row = live_turn(model, session, step, max_calls)
    row["generated"] = frames
    row["exact"] = row["passed"]
    if step.kind == "detour":
        normalized = " ".join(row.get("answer", "").casefold().split()).rstrip(".!")
        row["passed"] = row["calls_passed"] and normalized in ACCEPTED
    if "error" in row:
        print("error", row["error"], flush=True)
    return row


def restore(model, path):
    started = perf_counter()
    session = model.open(path)
    if session.chat:
        raise RuntimeError("expected an empty chat on restore")
    return session, perf_counter() - started


def independent_read(model, path):
    """Force one fixed read on a different restore after all model turns have ended."""
    check = dict(forced=True, calls=[], passed=False)
    started = perf_counter()
    print("independent forced verification", READ, flush=True)
    try:
        session, check["restore_seconds"] = restore(model, path)
        check["prior_messages"] = len(session.chat)
        with transport(model, check["calls"]):
            observed = model.invoke(session, CALL + READ)
    except (ValueError, RuntimeError) as exc:
        check["error"] = str(exc)
    else:
        check["passed"] = (
            len(check["calls"]) == 1
            and check["calls"][0]["valid_console"]
            and check["calls"][0]["command"] == observed.command == READ
            and check["calls"][0]["text"] == observed.result.text == CONTENTS
        )
    check["seconds"] = perf_counter() - started
    return check


def demonstrate(model, out, report, max_calls):
    snapshot = out / "shopping.pt"

    def save():
        store(out / "demo.json", report)

    def skip(step, why):
        return dict(expected=dict(kind=step.kind, prompt=step.prompt), skipped=why, passed=False)

    turns = report["turns"] = []
    session, report["open_seconds"] = restore(model, None)
    for step in DIALOGUE:
        if turns and ("skipped" in turns[-1] or "error" in turns[-1]):
            row = skip(step, "previous turn aborted")
        else:
            row = ask(model, session, step, max_calls)
        turns.append(row)
        save()
    started = perf_counter()
    try:
        session.workspace.save(snapshot)
    except (ValueError, RuntimeError) as exc:
        report["snapshot_error"] = str(exc)
        turns.append(skip(RESTORED, "no completed guest prompt to save"))
        report["verification"] = dict(forced=True, skipped="no usable snapshot", passed=False)
    else:
        report["save_seconds"] = perf_counter() - started
        report["snapshot_sha256"] = digest(snapshot)
        save()
        del session
        print("restoring an empty chat", flush=True)
        try:
            fresh, report["restore_seconds"] = restore(model, snapshot)
        except (ValueError, RuntimeError) as exc:
            turns.append(dict(skip(RESTORED, "restore failed"), error=str(exc)))
        else:
            turns.append(ask(model, fresh, RESTORED, max_calls))
            del fresh
        save()
        report["verification"] = independent_read(model, snapshot)
        report["snapshot_unchanged"] = digest(snapshot) == report["snapshot_sha256"]
    report["passed_turns"] = sum(t["passed"] for t in turns)
    report["autonomous_passed"] = report["passed_turns"] == len(DIALOGUE) + 1
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt"))
    parser.add_argument("--out", type=Path, required=True, help="new report and snapshot directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-calls", type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    report = dict(
        complete=False,
        scope="Five autonomous prompts followed by one separate forced guest verification.",
        device=args.device,
        torch=str(torch.__version__),
        max_calls=args.max_calls,
        bundle_sha256=digest(args.bundle),
        ready_sha256=digest(args.ready),
    )
    started = perf_counter()
    try:
        model = GraftedLinux.load(args.bundle, args.ready, device=args.device)
        report["load_seconds"] = perf_counter() - started
        with ZipFile(args.bundle) as archive:
            report["adapter_sha256"] = json.loads(archive.read("manifest.json"))["adapter_sha256"]
        report["vm_before"] = model.check_vm()
        report["base_before"] = model.language.base_digest()
        with patch.object(subprocess, "Popen", blocked), patch.object(os, "system", blocked):
            demonstrate(model, args.out, report, args.max_calls)
        report["vm_after"] = model.check_vm()
        report["base_after"] = model.language.base_digest()
        report["ready_unchanged"] = digest(args.ready) == report["ready_sha256"]
        report["passed"] = (
            report["autonomous_passed"]
            and report["verification"]["passed"]
            and report.get("snapshot_unchanged", False)
            and report["ready_unchanged"]
            and report["vm_after"] == report["vm_before"]
            and report["base_after"] == report["base_before"]
        )
        report["complete"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        report["seconds"] = perf_counter() - started
        store(args.out / "demo.json", report)
    print("autonomous", report["passed_turns"], "/ 5", flush=True)
    print("forced read passed", report["verification"]["passed"], flush=True)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
