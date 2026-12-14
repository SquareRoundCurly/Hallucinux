"""Score independent long dialogues on gold prefixes or the live neural Linux guest."""

import argparse
import hashlib
import json
import os
import re
import resource
import subprocess
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

import torch

from neural_vm.graft import GraftedLinux, load_decoder, uses_qwen
from neural_vm.graft_language import CALL, END, SYSTEM, digest
from neural_vm.graft_pins import MODEL_ID, REVISION
from neural_vm.graft_scenarios import NAMES, scenarios
from neural_vm.graft_workspace import PROMPT

MAX_TOKENS = 48
MODES = {
    "teacher": "Synthetic gold transcript. One causal pass with gold history at every token.",
    "greedy": "Synthetic gold history before each independently generated assistant message.",
    "live": "Autonomous live Linux turns. Separately forced reads from fresh snapshot copies.",
}


def cases_digest(cases):
    payload = json.dumps([asdict(c) for c in cases], sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def audit_training(path, cases):
    queries = set()
    for case in cases:
        transcript = case.transcript()
        queries.update(
            tuple(transcript[:i]) for i, (role, _) in enumerate(transcript) if role == "assistant"
        )
    reserved = {name for split in NAMES.values() for name in split}
    count = 0
    with path.open(encoding="utf-8") as data:
        for count, line in enumerate(data, 1):
            chat = tuple(tuple(item) for item in json.loads(line)["chat"])
            for i, (role, text) in enumerate(chat):
                if role == "assistant" and chat[:i] in queries:
                    raise ValueError(f"evaluation prefix found in row {count}")
                for path_text in re.findall(r"/tmp/([a-zA-Z0-9_/]+)", text):
                    if not reserved.isdisjoint(path_text.split("/")):
                        raise ValueError(f"held-out path found in row {count}")
    if not count:
        raise ValueError("empty training file")
    return dict(rows=count, sha256=digest(path), prefix_hits=0, reserved_path_hits=0)


@torch.no_grad()
def teacher_scores(language, case):
    """Predict only assistant payloads and EOS. No autoregressive or guest execution."""
    if hasattr(language, "route"):
        raise ValueError("routed models require --greedy or --live")
    ids, labels = language.codec.encode(case.transcript())
    positions = [i - 1 for i, target in enumerate(labels) if target != -100]
    inputs = torch.tensor([ids], device=language.embedding.device)
    index = torch.tensor(positions, device=inputs.device)
    logits = language(inputs, (torch.zeros_like(index), index))
    predicted = logits.argmax(-1).tolist()
    result = []
    matches = 0
    mismatch = None
    length = 0
    for pos, guess in zip(positions, predicted, strict=True):
        target = labels[pos + 1]
        if target == guess:
            matches += 1
        elif mismatch is None:
            mismatch = dict(index=length, expected_id=target, predicted_id=guess)
        length += 1
        if target == getattr(language.codec, "end", END):
            result.append(
                dict(
                    tokens=length,
                    exact_tokens=matches,
                    exact=length == matches,
                    first_mismatch=mismatch,
                )
            )
            length = matches = 0
            mismatch = None
    return iter(result)


@contextmanager
def routes(language, row):
    """Observe the model's real gate without selecting an expert or a context."""
    if not hasattr(language, "decision"):
        yield
        return
    decide = language.decision

    def trace(chat):
        expert, current = decide(chat)
        row.setdefault("routes", []).append(dict(expert=expert, current_turn_only=current))
        return expert, current

    with patch.object(language, "decision", trace):
        yield


def greedy_score(language, chat, target):
    row = {}
    try:
        with routes(language, row):
            text = language.generate(list(chat), max_tokens=MAX_TOKENS)
    except ValueError as exc:
        if str(exc) not in {
            "unterminated generation",
            "unexpected control token in generated text",
            "insufficient remaining context",
            "conversation exceeds the trial context limit",
        }:
            raise
        return dict(error=str(exc), exact=False, **row)
    return dict(generated=text, exact=text == target, **row)


def offline(language, case, row, greedy):
    scores = None if greedy else teacher_scores(language, case)
    history = []
    for step in case.turns:
        messages = []
        for role, text in step.messages():
            if role == "assistant":
                score = greedy_score(language, history, text) if greedy else next(scores)
                messages.append(dict(target=text, **score))
            history.append((role, text))
        result = dict(
            expected=asdict(step), messages=messages, passed=all(m["exact"] for m in messages)
        )
        if greedy:
            commands = [
                m["generated"].removeprefix(CALL)
                for m in messages
                if m.get("generated", "").startswith(CALL)
            ]
            result.update(
                predicted_wrong_file_commands=sum(
                    _wrong_file(step, cmd) is True for cmd in commands
                ),
                predicted_unwanted_calls=len(commands) if not step.calls else 0,
            )
        row["turns"].append(result)
    if not greedy and next(scores, None) is not None:
        raise ValueError("assistant message count mismatch")
    row["passed"] = all(t["passed"] for t in row["turns"])


# Post-hoc diagnostics only. None of these functions can choose or modify a command.
_PATH = r"/[a-zA-Z0-9_./-]+"
_CONFIRMATION = re.compile(
    r"\b(saved|created|appended|added|copied|renamed|deleted|removed|moved|updated|done|written)\b",
    re.IGNORECASE,
)


def _writes(line):
    """Return canonical mutation targets. Unknown shell syntax stays unclassified."""
    if match := re.fullmatch(rf"echo [A-Za-z0-9 ]+ >>? ({_PATH})", line):
        return {match[1]}
    if match := re.fullmatch(rf"(?:rm|mkdir -p) ({_PATH})", line):
        return {match[1]}
    if match := re.fullmatch(rf"(cp|mv) ({_PATH}) ({_PATH})", line):
        return {match[2], match[3]} if match[1] == "mv" else {match[3]}
    if re.fullmatch(
        rf"(?:cat|ls -1(?: --color=never)?) {_PATH}|expr \d+ (?:[+-]|\\[*>]) \d+|pwd|uname -s",
        line,
    ):
        return set()
    return None


def _wrong_file(step, command):
    targets = _writes(command)
    writes = [_writes(line) for line, _ in step.calls]
    if targets is None or None in writes:
        return None
    expected = set().union(*writes)
    # Moving A onto B and moving B onto A touch the same two paths.
    # Preserve the distinction between the source and destination roles.
    if command.startswith("mv ") and targets == expected:
        return command not in {line for line, _ in step.calls}
    return bool(targets - expected)


def _observed(command, result):
    raw = result.stdout.removeprefix(b"\x1b[6n")
    body = (result.text.replace("\n", "\r\n") + "\r\n").encode() if result.text else b""
    valid = (
        result.status == "console"
        and result.steps > 0
        and result.host_calls > 0
        and raw == command.encode() + b"\r\n" + body + PROMPT
    )
    return dict(
        command=command,
        text=result.text,
        status=result.status,
        stdout_hex=result.stdout.hex(),
        steps=result.steps,
        host_calls=result.host_calls,
        seconds=result.seconds,
        valid_console=valid,
    )


@contextmanager
def transport(model, observed):
    """Keep actual bytes even on a lost prompt or a later generation error."""
    execute = model.engine.execute

    def trace(workspace, command, **options):
        result = execute(workspace, command, **options)
        observed.append(_observed(command, result))
        return result

    with patch.object(model.engine, "execute", trace):
        yield


def live_turn(model, session, step, max_calls):
    observed = []
    emitted = []
    row = dict(
        expected=asdict(step), prior_messages=len(session.chat), calls=observed, emitted=emitted
    )
    start = perf_counter()
    with transport(model, observed), routes(model.language, row):
        try:
            turn = model.turn(session, step.prompt, max_calls=max_calls, observe=emitted.append)
        except (ValueError, RuntimeError) as exc:
            row["error"] = str(exc)
        else:
            row["answer"] = turn.answer
            if observed != [_observed(c.command, c.result) for c in turn.calls]:
                raise RuntimeError("reported tool results differ from the live transport")
    row["seconds"] = perf_counter() - start
    return score_live_turn(step, row)


def score_live_turn(step, row):
    """Derive scores from captured evidence, also used to verify persisted shards."""
    emitted, observed = row["emitted"], row["calls"]
    row["calls_passed"] = (
        emitted == [cmd for cmd, _ in step.calls]
        and tuple((c["command"], c["text"]) for c in observed) == step.calls
        and all(c["valid_console"] for c in observed)
    )
    row["passed"] = row["calls_passed"] and row.get("answer") == step.answer
    row["unwanted_calls"] = len(emitted) if not step.calls else 0
    row["wrong_file_mutations"] = 0
    row["unclassified_commands"] = 0
    for call in observed:
        wrong = _wrong_file(step, call["command"])
        call["wrong_file_target"] = wrong
        if wrong is None:
            row["unclassified_commands"] += 1
        elif wrong and call["valid_console"] and not call["text"]:
            row["wrong_file_mutations"] += 1
    answer = row.get("answer", "")
    claim = _CONFIRMATION.search(answer) and answer != step.answer
    row["false_confirmation"] = bool(
        (claim or answer == "Saved.") and not (step.answer == "Saved." and row["calls_passed"])
    )
    return row


def verify_files(model, session, checks, row, save):
    """Each observation uses its own blind restore. Never return bytes to the decoder."""
    with TemporaryDirectory(prefix="neural-scenario-") as directory:
        path = Path(directory) / "final.pt"
        try:
            session.workspace.save(path)
        except (ValueError, RuntimeError) as exc:
            row["snapshot_error"] = str(exc)
        else:
            row["snapshot_sha256"] = digest(path)
        for command, text in checks:
            check = dict(expected=[command, text], passed=False)
            if "snapshot_error" in row:
                check["skipped"] = "no completed guest prompt to restore"
            else:
                copy = model.open(path)
                if copy.chat:
                    raise RuntimeError("restored session contains chat history")
                observed = []
                try:
                    with transport(model, observed):
                        call = model.invoke(copy, CALL + command)
                except (ValueError, RuntimeError) as exc:
                    check["error"] = str(exc)
                    if observed:
                        check["failed_calls"] = observed
                else:
                    if observed != [_observed(call.command, call.result)]:
                        raise RuntimeError("verification differs from the live transport")
                    check.update(observed[0])
                    check["passed"] = (
                        call.command == command
                        and call.result.text == text
                        and check["valid_console"]
                    )
                del copy
            row["blind"].append(check)
            save()
        if "snapshot_sha256" in row and digest(path) != row["snapshot_sha256"]:
            raise RuntimeError("snapshot changed during verification")


def live(model, case, row, save, max_calls):
    session = model.open()
    if session.chat:
        raise RuntimeError("new session contains chat history")
    row["blind"] = []
    stopped = False
    for step in case.turns:
        if stopped:
            result = dict(expected=asdict(step), passed=False, skipped="previous turn aborted")
        else:
            result = live_turn(model, session, step, max_calls)
            stopped = "error" in result
        row["turns"].append(result)
        save()
    verify_files(model, session, case.checks, row, save)
    row["autonomous_passed"] = all(t["passed"] for t in row["turns"])
    row["blind_passed"] = all(check["passed"] for check in row["blind"])
    row["passed"] = row["autonomous_passed"] and row["blind_passed"]


def summary(rows, mode):
    turns = [t for row in rows for t in row["turns"]]
    report = dict(
        workflows=len(rows),
        passed=sum(r["passed"] for r in rows),
        turns=len(turns),
        passed_turns=sum(t["passed"] for t in turns),
        skipped_turns=sum("skipped" in t for t in turns),
    )
    for kind, field in (("post_copy_edit", "post_copy_edits"), ("ticket", "tickets")):
        subset = [t for t in turns if t["expected"]["kind"] == kind]
        report[field] = len(subset)
        report["correct_" + field] = sum(t["passed"] for t in subset)
    if mode == "live":
        checks = [check for row in rows for check in row["blind"]]
        calls = [call for turn in turns for call in turn.get("calls", [])]
        report.update(
            autonomous_passed=sum(r["autonomous_passed"] for r in rows),
            autonomous_calls=len(calls),
            turn_seconds=sum(t.get("seconds", 0) for t in turns),
            guest_seconds=sum(c["seconds"] for c in calls),
            guest_steps=sum(c["steps"] for c in calls),
            blind_checks=len(checks),
            passed_blind_checks=sum(c["passed"] for c in checks),
            skipped_blind_checks=sum("skipped" in c for c in checks),
            unwanted_calls=sum(t.get("unwanted_calls", 0) for t in turns),
            wrong_file_attempts=sum(c["wrong_file_target"] is True for c in calls),
            wrong_file_mutations=sum(t.get("wrong_file_mutations", 0) for t in turns),
            unclassified_commands=sum(t.get("unclassified_commands", 0) for t in turns),
            false_confirmations=sum(t.get("false_confirmation", False) for t in turns),
        )
    else:
        messages = [m for t in turns for m in t["messages"]]
        report.update(messages=len(messages), exact_messages=sum(m["exact"] for m in messages))
        if mode == "teacher":
            report.update(
                tokens=sum(m["tokens"] for m in messages),
                exact_tokens=sum(m["exact_tokens"] for m in messages),
            )
        else:
            report.update(
                predicted_wrong_file_commands=sum(
                    t["predicted_wrong_file_commands"] for t in turns
                ),
                predicted_unwanted_calls=sum(t["predicted_unwanted_calls"] for t in turns),
            )
    return report


def blocked(*args, **kwargs):
    raise AssertionError("an external process was attempted during inference")


def store(path, report):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        target = Path(temp.name)
        try:
            json.dump(report, temp, indent=2)
            temp.write("\n")
            temp.close()
            target.replace(path)
        finally:
            target.unlink(missing_ok=True)


def run(args, cases, mode, report):
    def save():
        store(args.output, report)

    started = perf_counter()
    if args.bundle:
        model = GraftedLinux.load(args.bundle, args.ready, device=args.device)
        language = model.language
        if args.live:
            vm = model.check_vm()
            if report.setdefault("vm_before", vm) != vm:
                raise RuntimeError("resumed guest has a different kernel identity")
        else:
            del model
    else:
        language = load_decoder(args.adapter, args.base, args.device)
    if uses_qwen(language):
        raise ValueError("use evaluate_graft_reasoning.py for the Goal 012 Qwen model")
    if args.base_only:
        if hasattr(language, "route"):
            language = language.base
        else:
            language.toggle(False)
    report["load_seconds"] = perf_counter() - started
    before = language.base_digest()
    if mode == "teacher" and hasattr(language, "route"):
        raise ValueError("routed models require --greedy or --live")
    if report.get("current"):
        report["interrupted"].append(report["current"])
    with patch.object(subprocess, "Popen", blocked), patch.object(os, "system", blocked):
        for case in cases[len(report["scenarios"]) :]:
            row = dict(index=case.index, name=case.name, turns=[])
            report["current"] = row
            save()
            started = perf_counter()
            if args.live:
                live(model, case, row, save, args.max_calls)
            else:
                offline(language, case, row, args.greedy)
            row["seconds"] = perf_counter() - started
            row["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            row["peak_cuda_bytes"] = (
                torch.cuda.max_memory_allocated() if args.device == "cuda" else 0
            )
            report["scenarios"].append(row)
            report["current"] = None
            report["summary"] = summary(report["scenarios"], mode)
            save()
            print(case.index, case.name, json.dumps(report["summary"]), flush=True)
    if args.live:
        report["vm_after"] = model.check_vm()
        if report["vm_before"] != report["vm_after"]:
            raise RuntimeError("frozen Linux identity changed")
    report["base_unchanged"] = before == language.base_digest()
    if not report["base_unchanged"]:
        raise RuntimeError("frozen decoder weights changed")
    report["complete"] = True
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=tuple(NAMES),
        default="dev",
        help="historical dev/test or independent transfer after freezing the candidate",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0, help="first zero-based workflow")
    parser.add_argument("--count", type=int, help="number of workflows, default through the end")
    parser.add_argument("--seed", type=int, default=11011)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--base", type=Path, default=Path("artifacts/graft/base"))
    parser.add_argument("--base-only", action="store_true", help="disable an offline LoRA")
    parser.add_argument("--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt"))
    parser.add_argument("--training", type=Path, help="audit a training JSONL before decoding")
    parser.add_argument("--max-calls", type=int, choices=range(1, 9), default=2)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--adapter", type=Path, help="offline adapter or routed checkpoint")
    source.add_argument("--bundle", type=Path, help="complete model for offline or live scoring")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--greedy", action="store_true", help="generate once per gold prefix")
    group.add_argument("--live", action="store_true", help="run autonomous Linux sessions")
    args = parser.parse_args()
    if args.live and (not args.bundle or args.base_only):
        parser.error("--live requires --bundle and excludes --base-only")
    if args.output.is_symlink() or args.output.exists() != args.resume:
        parser.error("use a new report file or --resume an existing regular report")
    all_cases = list(scenarios(args.split, args.seed))
    count = len(all_cases) - args.start if args.count is None else args.count
    if args.start < 0 or count <= 0 or args.start + count > len(all_cases):
        parser.error("invalid --start and --count")
    cases = all_cases[args.start : args.start + count]
    mode = "live" if args.live else "greedy" if args.greedy else "teacher"
    config = dict(
        format="neural-vm.graft-scenarios.v1",
        mode=mode,
        split=args.split,
        seed=args.seed,
        start=args.start,
        count=count,
        device=args.device,
        torch=str(torch.__version__),
        model=MODEL_ID,
        revision=REVISION,
        system=SYSTEM,
        max_tokens=MAX_TOKENS,
        max_calls=args.max_calls,
        base_only=args.base_only,
        cases_sha256=cases_digest(cases),
    )
    if args.bundle:
        config.update(bundle_sha256=digest(args.bundle), ready_sha256=digest(args.ready))
        with ZipFile(args.bundle) as archive:
            config["adapter_sha256"] = json.loads(archive.read("manifest.json"))["adapter_sha256"]
    else:
        config["adapter_sha256"] = digest(args.adapter)
    if args.training:
        config["training"] = audit_training(args.training, all_cases)
    if args.resume:
        report = json.loads(args.output.read_text(encoding="utf-8"))
        if report["config"] != config:
            parser.error("resume configuration, case or artifact mismatch")
        if [r["index"] for r in report["scenarios"]] != [
            c.index for c in cases[: len(report["scenarios"])]
        ]:
            parser.error("resume report has invalid workflow ordering")
        if report["complete"]:
            print(json.dumps(report["summary"]))
            return 0
    else:
        report = dict(
            config=config,
            scope=MODES[mode],
            complete=False,
            scenarios=[],
            interrupted=[],
            current=None,
        )
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.touch(exist_ok=False)
        store(args.output, report)
    torch.set_num_threads(1)
    run(args, cases, mode, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
