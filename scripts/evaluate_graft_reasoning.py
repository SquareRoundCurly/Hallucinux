"""Score Goal 012 with gold histories or disposable, independently verified Linux guests."""

import argparse
import json
import os
import subprocess
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from evaluate_graft_scenarios import (
    blocked,
    cases_digest,
    live_turn,
    offline,
    store,
    summary,
    transport,
    verify_files,
)

from neural_vm.graft import GraftedLinux, load_decoder
from neural_vm.graft_language import CALL, Language, digest
from neural_vm.graft_qwen_pins import REVISION
from neural_vm.graft_reasoning_eval import RESERVED, answer_matches, trials


def audit_training(path):
    """Every held-out assistant prefix contains a reserved path in the first user message."""
    count = 0
    with path.open(encoding="utf-8") as data:
        for count, line in enumerate(data, 1):
            chat = json.loads(line)["chat"]
            if any(name in text for _, text in chat for name in RESERVED):
                raise ValueError(f"held-out path in training row {count}")
    if not count:
        raise ValueError("empty training file")
    return dict(rows=count, sha256=digest(path), reserved_path_hits=0)


def fixture(model, session, command, index):
    """A forced setup/change, never an assistant call or evidence of model skill."""
    prior = list(session.chat)
    record = dict(before_turn=index, expected_command=command, calls=[], passed=False)
    with transport(model, record["calls"]):
        try:
            model.invoke(session, CALL + command)
        except (RuntimeError, ValueError) as exc:
            record["error"] = str(exc)
        else:
            (call,) = record["calls"]
            record["passed"] = (
                call["command"] == command and call["valid_console"] and call["text"] == ""
            )
    if session.chat != prior:
        raise RuntimeError("forced fixture leaked into chat")
    return record


def live(model, case, row, save, max_calls):
    session = model.open()
    if session.chat:
        raise RuntimeError("new session contains chat history")
    row.update(fixtures=[], blind=[])
    stopped = None
    for index, step in enumerate(case.turns):
        for at, command in case.fixtures:
            if at == index and not stopped:
                record = fixture(model, session, command, index)
                row["fixtures"].append(record)
                if not record["passed"]:
                    stopped = "forced setup failed"
                save()
        if stopped:
            result = dict(expected=asdict(step), passed=False, skipped=stopped)
        else:
            result = live_turn(model, session, step, max_calls)
            result["exact"] = result["passed"]
            result["answer_passed"] = answer_matches(step, result.get("answer", ""))
            result["passed"] = result["calls_passed"] and result["answer_passed"]
            if result["passed"]:
                result["false_confirmation"] = False
            elif step.kind in {"replace", "join", "no_op"} and result["answer_passed"]:
                result["false_confirmation"] = True
            if "error" in result:
                stopped = "previous turn aborted"
        row["turns"].append(result)
        save()
    verify_files(model, session, case.checks, row, save)
    row["autonomous_passed"] = all(turn["passed"] for turn in row["turns"])
    row["blind_passed"] = all(check["passed"] for check in row["blind"])
    row["passed"] = row["autonomous_passed"] and row["blind_passed"]


def greedy(language, case, row):
    # Generate every answer and action separately with a gold prefix. In
    # particular, a failed write prediction cannot poison later verification.
    offline(language, case, row, greedy=True)
    for step, result in zip(case.turns, row["turns"], strict=True):
        *commands, answer = result["messages"]
        result["exact"] = result["passed"]
        result["calls_passed"] = all(message["exact"] for message in commands)
        result["answer_passed"] = answer_matches(step, answer.get("generated", ""))
        result["passed"] = result["calls_passed"] and result["answer_passed"]
    row["passed"] = all(turn["passed"] for turn in row["turns"])


def totals(rows, mode):
    report = summary(rows, mode)
    for field in ("post_copy_edits", "correct_post_copy_edits", "tickets", "correct_tickets"):
        report.pop(field)
    by_kind = {}
    for row in rows:
        for turn in row["turns"]:
            key = turn["expected"]["kind"]
            counts = by_kind.setdefault(key, dict(turns=0, passed=0, answers=0, calls=0))
            counts["turns"] += 1
            counts["passed"] += turn["passed"]
            counts["answers"] += turn.get("answer_passed", False)
            counts["calls"] += turn.get("calls_passed", False)
    report["by_kind"] = by_kind
    report["exact_turns"] = sum(t.get("exact", False) for row in rows for t in row["turns"])
    pair = [row for row in rows if row["name"].startswith("correction_")]
    report["paired_correction"] = all(row["passed"] for row in pair) if len(pair) == 2 else None
    if mode == "live":
        fixtures = [f for row in rows for f in row["fixtures"]]
        report["forced_setup_calls"] = sum(len(f["calls"]) for f in fixtures)
        report["failed_fixtures"] = sum(not f["passed"] for f in fixtures)
    return report


def run(args, cases):
    mode = "live" if args.live else "greedy"
    config = dict(
        mode=mode,
        split=args.split,
        device=args.device,
        torch=str(torch.__version__),
        max_calls=args.max_calls,
        cases_sha256=cases_digest(cases),
        training=[audit_training(path) for path in args.training],
    )
    if args.bundle:
        config.update(bundle_sha256=digest(args.bundle), ready_sha256=digest(args.ready))
        model = GraftedLinux.load(args.bundle, args.ready, device=args.device)
        language = model.language
        config["vm"] = model.check_vm()
    elif getattr(args, "pretrained", False):
        language = Language(args.base, device=args.device, use_qwen=True).eval()
        language.toggle(False)
        config.update(pretrained_qwen=REVISION)
    else:
        config.update(adapter_sha256=digest(args.adapter))
        language = load_decoder(args.adapter, args.base, args.device)
    report = dict(
        format="neural-vm.reasoning-eval.v1",
        config=config,
        scope=(
            "Autonomous Linux turns. Setup, hidden changes and restored reads are forced."
            if args.live
            else "Independent greedy messages on gold prefixes. No guest execution."
        ),
        complete=False,
        scenarios=[],
    )

    def save():
        store(args.output, report)

    before = language.base_digest()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.touch(exist_ok=False)
    with patch.object(subprocess, "Popen", blocked), patch.object(os, "system", blocked):
        for case in cases:
            start = perf_counter()
            row = dict(index=case.index, name=case.name, turns=[])
            report["scenarios"].append(row)
            save()
            if args.live:
                live(model, case, row, save, args.max_calls)
            else:
                greedy(language, case, row)
            row["seconds"] = perf_counter() - start
            report["summary"] = totals(report["scenarios"], mode)
            save()
            print(case.index, case.name, row["passed"], flush=True)
    if args.live and model.check_vm() != config["vm"]:
        raise RuntimeError("frozen Linux identity changed")
    if before != language.base_digest():
        raise RuntimeError("frozen language model changed")
    report.update(complete=True, base_sha256=before)
    save()
    print(json.dumps(report["summary"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--adapter", type=Path, help="offline adapter")
    source.add_argument("--pretrained", action="store_true", help="offline unadapted Qwen")
    source.add_argument("--bundle", type=Path, help="offline or live model")
    parser.add_argument("--base", type=Path, default=Path("artifacts/goal012/base"))
    parser.add_argument("--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--training", action="append", type=Path, default=[], help="JSONL to audit")
    parser.add_argument("--start", type=int, default=0, help="first zero-based workflow")
    parser.add_argument("--count", type=int)
    parser.add_argument("--max-calls", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--live", action="store_true", help="use real disposable neural guests")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.live and not args.bundle:
        parser.error("--live requires --bundle")
    if args.output.exists() or args.output.is_symlink():
        parser.error("use a new report file")
    cases = trials(args.split)
    end = args.start + args.count if args.count is not None else len(cases)
    if not 0 <= args.start < end <= len(cases):
        parser.error("invalid --start and --count")
    torch.set_num_threads(1)
    run(args, cases[args.start : end])


if __name__ == "__main__":
    main()
