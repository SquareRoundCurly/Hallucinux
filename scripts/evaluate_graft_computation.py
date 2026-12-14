"""Matched gold-prefix or autonomous Linux and Python evaluation with shard verification."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

import torch
from evaluate_graft_reasoning import fixture
from evaluate_graft_scenarios import (
    MAX_TOKENS,
    blocked,
    cases_digest,
    live_turn,
    offline,
    store,
    summary,
    verify_files,
)
from merge_graft_scenarios import (
    BOUNDS,
    canonical,
    check_call,
    check_files,
    check_turns,
    duration,
    require,
    sha,
)

from neural_vm import graft_python_eval, graft_python_pins
from neural_vm.graft import MAX_CALLS, VM, GraftedLinux, load_decoder, uses_qwen
from neural_vm.graft_computation_eval import RESERVED, answer_matches, trials
from neural_vm.graft_language import CALL, QWEN_SYSTEM, digest
from neural_vm.graft_qwen_pins import REVISION

FORMAT = "neural-vm.computation-eval.v1"
SCOPES = {
    "live": "Autonomous Linux. Setup and independent snapshot checks are forced.",
    "greedy": "Independent greedy messages on gold prefixes. No guest execution.",
}


def _operands(command):
    _, left, _, right = command.split()
    return tuple(sorted((int(left), int(right))))


def audit_python(path):
    """Reserve prompts and paths throughout the mix and literals in Python tasks."""
    prompts = {
        c.turns[0].prompt.casefold() for s in ("dev", "test") for c in graft_python_eval.trials(s)
    }
    paths = {fields[-1] for fields in graft_python_eval.INPUTS.values()}
    numbers = {str(n) for fields in graft_python_eval.INPUTS.values() for n in fields[:-1]}
    count = 0
    with path.open(encoding="utf-8") as data:
        for count, line in enumerate(data, 1):
            for role, text in json.loads(line)["chat"]:
                if any(name in text for name in paths):
                    raise ValueError(f"held-out path in training row {count}")
                if role == "user" and text.strip().casefold() in prompts:
                    raise ValueError(f"held-out prompt in training row {count}")
                if role == "assistant" and text.startswith(
                    (CALL + "python ", CALL + "micropython ")
                ):
                    if numbers.intersection(re.findall(r"\d+", text)):
                        raise ValueError(f"held-out Python input in training row {count}")
    require(count, "empty training file")
    return dict(rows=count, sha256=digest(path), held_out_hits=0)


def audit_training(path):
    """Check both splits, including paraphrases sharing arithmetic operands."""
    steps = [case.turns[0] for split in ("dev", "test") for case in trials(split)]
    prompts = {step.prompt.casefold() for step in steps}
    pairs = {
        _operands(cmd) for step in steps if "/tmp/" not in step.prompt for cmd, _ in step.calls
    }
    count = 0
    with path.open(encoding="utf-8") as data:
        for count, line in enumerate(data, 1):
            actions = []
            for role, text in json.loads(line)["chat"]:
                if any(prefix in text for prefix in RESERVED):
                    raise ValueError(f"held-out path in training row {count}")
                if role == "user":
                    actions = []
                    if text.strip().casefold() in prompts:
                        raise ValueError(f"held-out prompt in training row {count}")
                elif role == "assistant" and text.startswith(CALL):
                    command = text.removeprefix(CALL)
                    actions.append(command.split()[0])
                    if command.startswith("expr ") and _operands(command) in pairs:
                        raise ValueError(f"held-out operands in training row {count}")
                    if actions[-5:] == ["cat", "cat", "expr", "echo", "cat"]:
                        raise ValueError(f"held-out composition in training row {count}")
    require(count, "empty training file")
    return dict(rows=count, sha256=digest(path), held_out_hits=0)


def _score(step, turn):
    # A lucky final number, a correct trace and a persisted write are separate metrics.
    turn["exact"] = turn["passed"]
    if "messages" in turn:
        *commands, answer = turn["messages"]
        turn["calls_passed"] = all(message["exact"] for message in commands)
        turn["answer"] = answer.get("generated")
    turn["answer_passed"] = answer_matches(step, turn.get("answer"))
    turn["passed"] = turn["calls_passed"] and turn["answer_passed"]


def greedy(language, case, row):
    offline(language, case, row, greedy=True)
    _score(case.turns[0], row["turns"][0])
    row["passed"] = row["turns"][0]["passed"]


def live(model, case, row, save, max_calls):
    session = model.open()
    require(not session.chat, "fresh guest contains chat history")
    row.update(fixtures=[], blind=[])
    for index, command in case.fixtures:
        setup = fixture(model, session, command, index)
        row["fixtures"].append(setup)
        save()
        require(setup["passed"], "guest fixture failed, invalid benchmark setup")
    step = case.turns[0]
    turn = live_turn(model, session, step, max_calls)
    _score(step, turn)
    row["turns"].append(turn)
    save()
    if case.checks:
        verify_files(model, session, case.checks, row, save)
    row["autonomous_passed"] = turn["passed"]
    row["blind_passed"] = all(check["passed"] for check in row["blind"])
    row["passed"] = turn["passed"] and row["blind_passed"]


def totals(rows, mode):
    result = summary(rows, mode)
    for field in ("post_copy_edits", "correct_post_copy_edits", "tickets", "correct_tickets"):
        result.pop(field)
    by_kind, by_subset, pairs = {}, {}, {}
    for row in rows:
        turn = row["turns"][0]
        subset = "controls" if row["control"] else "workspace"
        for table, key in ((by_kind, turn["expected"]["kind"]), (by_subset, subset)):
            counts = table.setdefault(key, dict(turns=0, passed=0, answers=0, calls=0))
            counts["turns"] += 1
            counts["passed"] += row["passed"]
            counts["answers"] += turn["answer_passed"]
            counts["calls"] += turn["calls_passed"]
        if row["pair"]:
            pairs.setdefault(row["pair"], []).append(row["passed"])
    result.update(
        by_kind=by_kind,
        by_subset=by_subset,
        pairs={key: all(values) if len(values) == 2 else None for key, values in pairs.items()},
        answers=sum(row["turns"][0]["answer_passed"] for row in rows),
        exact_turns=sum(row["turns"][0]["exact"] for row in rows),
    )
    if mode == "live":
        result.update(
            forced_setup_calls=sum(len(row["fixtures"]) for row in rows),
            errors=sum("error" in row["turns"][0] for row in rows),
            deepest_pass=max(
                (len(row["turns"][0]["calls"]) for row in rows if row["passed"]), default=0
            ),
        )
    return result


def _check_live(case, row, turn, limit):
    for (index, command), setup in zip(case.fixtures, row["fixtures"], strict=True):
        (call,) = setup["calls"]
        check_call(call)
        require(
            setup["before_turn"] == index
            and setup["expected_command"] == call["command"] == command
            and call["valid_console"]
            and call["text"] == ""
            and setup["passed"] is True
            and "error" not in setup,
            "invalid fixture",
        )
    # The shared console validator checks literal answers. Restore that score
    # here, then check numeric answer normalization separately below.
    check_turns(case, [dict(turn, passed=turn["exact"])], limit)
    if case.checks:
        check_files(case, row)
    else:
        require(row["blind"] == [], "unexpected verification")
    require(
        row["autonomous_passed"] is turn["passed"]
        and row["blind_passed"] is all(c["passed"] for c in row["blind"]),
        "autonomous or persisted score mismatch",
    )


def _check_greedy(step, turn):
    messages = turn["messages"]
    expected = [text for role, text in step.messages() if role == "assistant"]
    for target, message in zip(expected, messages, strict=True):
        require(
            message["target"] == target
            and ("generated" in message) != ("error" in message)
            and message["exact"] is (message.get("generated") == target),
            "message score mismatch",
        )
    require(
        turn["exact"] is all(m["exact"] for m in messages)
        and turn["calls_passed"] is all(m["exact"] for m in messages[:-1])
        and turn["answer"] == messages[-1].get("generated"),
        "greedy score mismatch",
    )


def validate(report):
    """Recompute evidence-dependent scores before accepting a complete shard."""
    cfg = report["config"]
    mode = cfg["mode"]
    require(report["complete"] is True and report["format"] == FORMAT, "unfinished or wrong report")
    require(mode in SCOPES and report["scope"] == SCOPES[mode], "invalid report mode")
    require(
        cfg["device"] in ("cpu", "cuda")
        and cfg["torch"]
        and cfg["revision"] == REVISION
        and cfg["system"] == QWEN_SYSTEM
        and cfg["max_tokens"] == MAX_TOKENS
        and type(cfg["max_calls"]) is int
        and 1 <= cfg["max_calls"] <= MAX_CALLS,
        "invalid runtime configuration",
    )
    sha(report["base_sha256"])
    sha(cfg["adapter_sha256"])
    for audit in cfg["training"]:
        sha(audit["sha256"])
        require(audit["rows"] > 0 and audit["held_out_hits"] == 0, "training overlaps evaluation")
    python = cfg.get("suite") == "python"
    require(cfg.get("suite", "computation") in ("python", "computation"), "invalid suite")
    if mode == "live" or "bundle_sha256" in cfg:
        sha(cfg["bundle_sha256"])
        sha(cfg["ready_sha256"])
        require(
            cfg["vm"] == (graft_python_pins.VM if python else VM), "kernel fingerprint mismatch"
        )
    cases = graft_python_eval.trials(cfg["split"]) if python else trials(cfg["split"])
    start, count = cfg["start"], cfg["count"]
    require(
        type(start) is int and type(count) is int and 0 <= start < start + count <= len(cases),
        "invalid shard bounds",
    )
    subset = cases[start : start + count]
    require(cfg["cases_sha256"] == cases_digest(subset), "case digest mismatch")
    rows = report["scenarios"]
    for case, row in zip(subset, rows, strict=True):
        duration(row["seconds"])
        require(
            type(row["index"]) is int
            and row["index"] == case.index
            and row["name"] == case.name
            and row["control"] is case.control
            and row["pair"] == case.pair,
            "case identity mismatch",
        )
        (turn,) = row["turns"]
        step = case.turns[0]
        require(canonical(turn["expected"]) == canonical(asdict(step)), "turn key mismatch")
        if mode == "live":
            _check_live(case, row, turn, cfg["max_calls"])
        else:
            _check_greedy(step, turn)
        require(
            turn["answer_passed"] is answer_matches(step, turn.get("answer"))
            and turn["passed"] is (turn["answer_passed"] and turn["calls_passed"])
            and row["passed"] is (turn["passed"] and (mode != "live" or row["blind_passed"])),
            "answer or workflow score mismatch",
        )
    require(canonical(report["summary"]) == canonical(totals(rows, mode)), "summary mismatch")
    return cases


def merge(paths, *, split=None):
    """Combine exactly one complete suite, preserving hashes of the source shards."""
    require(paths, "missing reports")
    shards, rows = [], []
    identity = None
    for path in paths:
        raw = path.read_bytes()
        try:
            report = json.loads(raw)
            cases = validate(report)
            cfg = report["config"]
            require(split is None or cfg["split"] == split, "unexpected report split")
            common = {k: v for k, v in cfg.items() if k not in BOUNDS}
            key = canonical([common, report["base_sha256"]])
            if identity is None:
                identity = key
            require(key == identity, "different models or configurations")
            shards.append(
                dict(sha256=hashlib.sha256(raw).hexdigest(), start=cfg["start"], count=cfg["count"])
            )
            rows.extend(report["scenarios"])
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    rows.sort(key=lambda row: row["index"])
    require([r["index"] for r in rows] == list(range(len(cases))), "missing or overlapping cases")
    return dict(
        format=FORMAT,
        scope=SCOPES[cfg["mode"]],
        complete=True,
        config=dict(common, start=0, count=len(cases), cases_sha256=cases_digest(cases)),
        base_sha256=report["base_sha256"],
        summary=totals(rows, cfg["mode"]),
        scenarios=rows,
        shards=sorted(shards, key=lambda source: source["start"]),
    )


def run(args, cases):
    mode = "live" if args.live else "greedy"
    python = getattr(args, "python", False)
    audit = audit_python if python else audit_training
    config = dict(
        mode=mode,
        split=args.split,
        start=args.start,
        count=len(cases),
        device=args.device,
        torch=str(torch.__version__),
        revision=REVISION,
        system=QWEN_SYSTEM,
        max_tokens=MAX_TOKENS,
        max_calls=args.max_calls,
        cases_sha256=cases_digest(cases),
        training=[audit(path) for path in args.training],
    )
    if python:
        config["suite"] = "python"
    if args.bundle:
        model = GraftedLinux.load(args.bundle, args.ready, device=args.device)
        language = model.language
        with ZipFile(args.bundle) as archive:
            adapter = json.loads(archive.read("manifest.json"))["adapter_sha256"]
        config.update(
            bundle_sha256=digest(args.bundle),
            adapter_sha256=adapter,
            ready_sha256=digest(args.ready),
            vm=model.check_vm(),
        )
    else:
        language = load_decoder(args.adapter, args.base, args.device)
        config.update(adapter_sha256=digest(args.adapter))
    require(uses_qwen(language), "expected Qwen 0.5B")
    before = language.base_digest()
    report = dict(format=FORMAT, config=config, scope=SCOPES[mode], complete=False, scenarios=[])

    def save():
        store(args.output, report)

    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.touch(exist_ok=False)
    with patch.object(subprocess, "Popen", blocked), patch.object(os, "system", blocked):
        for case in cases:
            start = perf_counter()
            row = dict(
                index=case.index, name=case.name, control=case.control, pair=case.pair, turns=[]
            )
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
    require(before == language.base_digest(), "frozen language model changed")
    if args.bundle:
        require(model.check_vm() == config["vm"], "frozen Linux identity changed")
    report.update(complete=True, base_sha256=before)
    validate(report)
    save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--adapter", type=Path, help="offline adapter")
    source.add_argument("--bundle", type=Path, help="offline or live model")
    source.add_argument("--merge", type=Path, nargs="+", help="complete disjoint JSON reports")
    parser.add_argument("--base", type=Path, default=Path("artifacts/goal012/base"))
    parser.add_argument("--ready", type=Path)
    parser.add_argument("--python", action="store_true", help="Goal 014 MicroPython challenges")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--training", action="append", type=Path, default=[], help="JSONL to audit")
    parser.add_argument("--start", type=int, default=0, help="first zero-based trial")
    parser.add_argument("--count", type=int)
    parser.add_argument("--max-calls", type=int, choices=range(1, MAX_CALLS + 1), default=MAX_CALLS)
    parser.add_argument("--live", action="store_true", help="use real disposable neural guests")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.live and not args.bundle:
        parser.error("--live requires --bundle")
    if args.output.exists() or args.output.is_symlink():
        parser.error("use a new report file")
    if args.ready is None:
        args.ready = (
            graft_python_pins.READY if args.python else Path("artifacts/unkernel/driver/ready.pt")
        )
    cases = graft_python_eval.trials(args.split) if args.python else trials(args.split)
    end = args.start + args.count if args.count is not None else len(cases)
    if not 0 <= args.start < end <= len(cases):
        parser.error("invalid --start and --count")
    if args.merge:
        if args.start or args.count is not None or args.training:
            parser.error("--merge requires whole-suite coverage and uses the recorded data audits")
        try:
            report = merge(args.merge, split=args.split)
            require((report["config"].get("suite") == "python") == args.python, "unexpected suite")
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.touch(exist_ok=False)
        store(args.output, report)
    else:
        torch.set_num_threads(1)
        report = run(args, cases[args.start : end])
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
