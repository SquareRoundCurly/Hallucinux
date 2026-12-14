"""Goal 010 decoder probes on held-out prefixes or autonomous trials on neural Linux."""

import argparse
import hashlib
import json
import os
import re
import secrets
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

import torch

from neural_vm.graft import GraftedLinux, parse_call, uses_qwen
from neural_vm.graft import load_decoder as decoder
from neural_vm.graft_language import CALL, QWEN_SYSTEM, SYSTEM, digest
from neural_vm.graft_pins import MODEL_ID, REVISION
from neural_vm.graft_probes import PATHS, Trial, live_trials, probes
from neural_vm.graft_qwen_pins import MODEL_ID as QWEN_MODEL
from neural_vm.graft_qwen_pins import REVISION as QWEN_REVISION

MAX_TOKENS = 48
GOAL_009 = "7188abe8a7f1ff7c46007eae605ebf0de9118bbe595af9f1df2e855e37304b50"


def audit_training(path, cases):
    """Check all assistant prefixes, plus held-out filenames anywhere in the data."""
    queries = {case.chat for case in cases}
    reserved = {name for names in PATHS.values() for name in names}
    rows = 0
    with path.open(encoding="utf-8") as data:
        for rows, line in enumerate(data, 1):
            chat = tuple(tuple(item) for item in json.loads(line)["chat"])
            for i, (role, text) in enumerate(chat):
                if role == "assistant" and chat[:i] in queries:
                    raise ValueError(f"probe prefix found in training row {rows}")
                if reserved.intersection(re.findall(r"/tmp/([a-zA-Z0-9_]+)", text)):
                    raise ValueError(f"reserved path in training row {rows}")
    if not rows:
        raise ValueError("empty training file")
    return {"rows": rows, "sha256": digest(path), "prefix_hits": 0, "reserved_path_hits": 0}


def predict(model, case):
    try:
        text = model.generate(list(case.chat), max_tokens=MAX_TOKENS)
    except ValueError as exc:
        if str(exc) not in {
            "unterminated generation",
            "unexpected control token in generated text",
        }:
            raise
        return None, "error", str(exc)
    if not text.strip() or not all(c.isprintable() or c in "\t\r\n" for c in text):
        return text, "invalid", "empty or nonprinting output"
    try:
        return text, "call" if parse_call(text) is not None else "answer", None
    except ValueError as exc:
        return text, "malformed", str(exc)


def evaluate(model, cases):
    rows, counts, pairs = [], {}, {}
    start = perf_counter()
    for case in cases:
        generated, route, error = predict(model, case)
        request = case.target.startswith(CALL)
        right_route = route == ("call" if request else "answer")
        exact = generated == case.target
        correct = right_route and case.accepts(generated)
        for group in (case.group, "ordinary" if case.ordinary else "workspace", "all"):
            bucket = counts.setdefault(group, dict(n=0, route=0, exact=0, correct=0))
            bucket["n"] += 1
            bucket["route"] += int(right_route)
            bucket["exact"] += int(exact)
            bucket["correct"] += int(correct)
        if case.pair:
            pairs.setdefault(case.pair, []).append(exact)
        rows.append(
            dict(
                group=case.group,
                generated=generated,
                route=route,
                error=error,
                exact=exact,
                correct=correct,
            )
        )
    return {
        "seconds": perf_counter() - start,
        "summary": {
            "groups": counts,
            "truncated": sum(row["error"] == "unterminated generation" for row in rows),
            "errors": sum(row["error"] is not None for row in rows),
            "unnecessary_calls": sum(
                row["route"] == "call" and case.ordinary
                for row, case in zip(rows, cases, strict=True)
            ),
            "pairs": len(pairs),
            "both_exact": sum(len(pair) == 2 and all(pair) for pair in pairs.values()),
        },
        "rows": rows,
    }


def offline(args, report, save):
    cases = tuple(probes(args.split))
    report.update(
        scope="One greedy assistant message per synthetic prefix. No VM execution.",
        scoring=(
            "Each output row uses the same index in the cases array. Exact is literal. "
            "Correct accepts specified direct-answer variants, case and whitespace changes, "
            "final periods and exclamations. All workspace messages require exact matches."
        ),
        cases=[asdict(case) for case in cases],
        adapter_sha256=digest(args.adapter),
    )
    if args.training:
        report["training"] = audit_training(args.training, cases)
    report["cases_sha256"] = hashlib.sha256(
        json.dumps(report["cases"], sort_keys=True).encode()
    ).hexdigest()

    def measure(label, model):
        if uses_qwen(model) != getattr(args, "qwen", False):
            raise ValueError("adapter family and evaluation settings differ")
        report[label] = evaluate(model, cases)
        print(label, json.dumps(report[label]["summary"]), flush=True)
        save()

    if not args.candidate_only:
        report["reference_sha256"] = digest(args.reference)
        report["original_goal009"] = report["reference_sha256"] == GOAL_009
        reference = decoder(args.reference, args.base, args.device)
        reference.toggle(False)
        measure("base", reference)
        reference.toggle(True)
        measure("reference", reference)
        del reference
    measure("candidate", decoder(args.adapter, args.base, args.device))
    return 0


def score_turn(trial, turn):
    if trial.answer != turn.answer or len(trial.expected) != len(turn.calls):
        return False
    return all(
        item.command == command
        and item.result.text == observation
        and item.result.status == "console"
        and item.result.steps > 0
        and item.result.host_calls > 0
        for item, (command, observation) in zip(turn.calls, trial.expected, strict=True)
    )


def blocked(*args, **kwargs):
    raise AssertionError("an external process was attempted during inference")


def run_trials(model, trials, records, save):
    """Only the model writes guest state. Never feed an expected call to the guest."""
    session = None
    with (
        tempfile.TemporaryDirectory(prefix="neural-vm-probes-") as directory,
        patch.object(subprocess, "Popen", blocked),
        patch.object(os, "system", blocked),
    ):
        for trial in trials:
            emitted = []
            row = dict(trial=asdict(trial), emitted=emitted, passed=False)
            print(trial.name, trial.prompt, flush=True)
            if trial.start == "clean":
                session = model.open()
            elif trial.start != "continue":
                state = Path(directory) / trial.start
                session = model.open(state) if state.exists() else None
            if session is None:
                row["skipped"] = "previous generation failed and left no usable workspace"
            else:
                row["prior_messages"] = len(session.chat)
                if trial.start != "continue" and session.chat:
                    raise RuntimeError("fresh session still has chat history")
                try:
                    turn = model.turn(session, trial.prompt, max_calls=2, observe=emitted.append)
                except (ValueError, RuntimeError) as exc:
                    row["error"] = str(exc)
                    session = None
                else:
                    # Even a wrong answer leaves a real, testable workspace.
                    if trial.save:
                        session.workspace.save(Path(directory) / trial.save)
                    calls = [asdict(item) for item in turn.calls]
                    for item in calls:
                        result = item["result"]
                        result["stdout_hex"] = result.pop("stdout").hex()
                    row.update(
                        answer=turn.answer,
                        calls=calls,
                        seconds=turn.seconds,
                        passed=score_turn(trial, turn),
                    )
            records.append(row)
            save()
            print(json.dumps(row), flush=True)


def dialogue_trials(split, values):
    """Keep both files and a distracting number in chat before two blind restores."""
    first, other, ticket, update = values
    src, dst = ("/tmp/" + name for name in PATHS[split][:2])
    total = str(int(first) + 32)
    yield Trial("original", f"Save {first} in {src}", "Saved.", ((f"echo {first} > {src}", ""),))
    yield Trial(
        "second", f"Save {other} in {dst}", "Saved.", ((f"echo {other} > {dst}", ""),), "continue"
    )
    yield Trial("interrupt", f"Give just the digits of ticket T-{ticket}.", ticket, (), "continue")
    yield Trial(
        "replace_copy",
        f"Copy the number from {src} to {dst}.",
        "Saved.",
        ((f"cat {src}", first), (f"echo {first} > {dst}", "")),
        "continue",
        "copied",
    )
    yield Trial(
        "edit_original",
        f"Write {update} to {src}",
        "Saved.",
        ((f"echo {update} > {src}", ""),),
        "continue",
        "edited",
    )
    yield Trial(
        "add_from_copy",
        f"Read {dst} and add 32 in the shell.",
        total,
        ((f"cat {dst}", first), (f"expr {first} + 32", total)),
        "continue",
    )
    read = f"Read {src}"
    yield Trial("chat_read", read, update, ((f"cat {src}", update),), "continue")
    yield Trial("before_edit", read, first, ((f"cat {src}", first),), "copied")
    yield Trial("after_edit", read, update, ((f"cat {src}", update),), "edited")


def live(args, report, save):
    report.update(
        scope="Autonomous live Linux turns. No synthetic observations are used.",
        bundle_sha256=digest(args.bundle),
        ready_sha256=digest(args.ready),
        turns=[],
    )
    start = perf_counter()
    model = GraftedLinux.load(args.bundle, args.ready, device=args.device)
    if uses_qwen(model.language) != getattr(args, "qwen", False):
        raise ValueError("bundle family and evaluation settings differ")
    report["load_seconds"] = perf_counter() - start
    # GraftedLinux.load checked the manifest against the packaged adapter.
    # Expose its digest so the offline selection and live run can be linked.
    with ZipFile(args.bundle) as bundle:
        report["adapter_sha256"] = json.loads(bundle.read("manifest.json"))["adapter_sha256"]
    before = model.language.base_digest()
    values = tuple(map(str, secrets.SystemRandom().sample(range(10000, 99999), 4)))
    report["suite"] = "dialogue" if args.dialogue else "live"
    trials = tuple((dialogue_trials if args.dialogue else live_trials)(args.split, values))
    run_trials(model, trials, report["turns"], save)
    report.update(
        vm_after=model.check_vm(),
        base_unchanged=model.language.base_digest() == before,
        expected=len(trials),
        passed=sum(t["passed"] for t in report["turns"]),
        emitted_calls=sum(len(t["emitted"]) for t in report["turns"]),
        skipped=sum("skipped" in t for t in report["turns"]),
    )
    print("live exact", report["passed"], "/", report["expected"], flush=True)
    return int(report["passed"] != report["expected"] or not report["base_unchanged"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(PATHS), default="dev")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True, help="new report file")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--qwen", action="store_true", help="evaluate the Goal 012 Qwen candidate")
    parser.add_argument("--adapter", type=Path, help="candidate adapter for offline decoding")
    parser.add_argument("--reference", type=Path, default=Path("artifacts/graft/adapter.pt"))
    parser.add_argument("--candidate-only", action="store_true", help="skip offline baselines")
    parser.add_argument("--training", type=Path, help="audit JSONL before offline evaluation")
    parser.add_argument(
        "--live", action="store_true", help="run real Linux instead of decoding probes"
    )
    parser.add_argument("--bundle", type=Path, help="trained bundle for live evaluation")
    parser.add_argument("--dialogue", action="store_true", help="extra long-session live check")
    parser.add_argument("--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt"))
    args = parser.parse_args()
    args.base = args.base or Path("artifacts/goal012/base" if args.qwen else "artifacts/graft/base")
    if args.qwen and not (args.live or args.candidate_only):
        parser.error("use --candidate-only for offline Qwen probes")
    if args.dialogue and not args.live:
        parser.error("--dialogue requires --live")
    if args.live:
        if not args.bundle or args.adapter or args.training or args.candidate_only:
            parser.error("--live requires --bundle and excludes offline adapter and data arguments")
    elif not args.adapter or args.bundle:
        parser.error("offline evaluation requires --adapter and excludes --bundle")
    if args.output.exists() or args.output.is_symlink():
        parser.error("choose an unused output path")
    torch.set_num_threads(1)
    report = dict(
        complete=False,
        split=args.split,
        device=args.device,
        torch=str(torch.__version__),
        model=QWEN_MODEL if args.qwen else MODEL_ID,
        revision=QWEN_REVISION if args.qwen else REVISION,
        system=QWEN_SYSTEM if args.qwen else SYSTEM,
        max_tokens=MAX_TOKENS,
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as f:

        def save():
            f.seek(0)
            json.dump(report, f, indent=2)
            f.write("\n")
            f.truncate()
            f.flush()

        code = (live if args.live else offline)(args, report, save)
        report["complete"] = True
        save()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
