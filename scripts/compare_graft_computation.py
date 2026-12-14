"""Ablate execution on matched Goal 013 prompts, with two direct-answer controls."""

import argparse
import json
import re
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from evaluate_graft_scenarios import cases_digest, store

from neural_vm.graft import load_decoder, parse_call, uses_qwen
from neural_vm.graft_computation_eval import answer_matches, trials
from neural_vm.graft_language import QWEN_SYSTEM, digest
from neural_vm.graft_router import RoutedLanguage

DIRECT = (
    "You are a helpful assistant. You have no tools or files. Solve the problem yourself. "
    "Give only the final integer. If the required information is unavailable, say unknown."
)
SYSTEMS = {"disabled": QWEN_SYSTEM, "direct": DIRECT, "pretrained": DIRECT}
FORMAT = "neural-vm.computation-controls.v1"


def predict(language, prompt, max_tokens=48):
    """Only the request enters the decoder. Never send simulated console responses."""
    start = perf_counter()
    raw = None
    try:
        raw = language.generate([("user", prompt)], max_tokens=max_tokens)
        status = "unavailable" if parse_call(raw) is not None else "answer"
    except ValueError as exc:
        status = f"error: {exc}"
    return dict(response=raw, status=status, seconds=perf_counter() - start)


def evaluate(language, cases, direct_tokens=48):
    result = []
    for case in cases:
        step = case.turns[0]
        row = dict(index=case.index, name=case.name, prompt=step.prompt, control=case.control)
        for key, system in SYSTEMS.items():
            decoder = language.base if key == "pretrained" else language
            with patch.object(decoder.codec, "system", system):
                prediction = predict(
                    decoder, step.prompt, 48 if key == "disabled" else direct_tokens
                )
            prediction["correct"] = prediction["status"] == "answer" and answer_matches(
                step, prediction["response"]
            )
            row[key] = prediction
        result.append(row)
    return result


def check_status(prediction):
    raw = prediction["response"]
    status = prediction["status"]
    if raw is None:
        if not status.startswith("error: "):
            raise ValueError("missing decoder failure")
        return
    try:
        expected = "unavailable" if parse_call(raw) is not None else "answer"
    except ValueError as exc:
        expected = f"error: {exc}"
    if expected != status:
        raise ValueError("incorrect control status")


def numeric_answer(step, text):
    """Secondary metric for complete equations and answers in full sentences."""
    if not text or text.startswith("linux\n"):
        return False
    boxed = re.search(r"\\boxed\{([+-]?[\d,]+)\}\s*(?:\\\])?[.!]?\s*\Z", text)
    if boxed:
        text = boxed[1]
    number = re.search(r"(?<![\w.,+-])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+))[.!]?\s*\Z", text)
    return bool(number and int(number[1].replace(",", "")) == int(step.answer))


def compare(live, controls):
    """Recompute scores and count paired gains and losses on a complete suite."""
    from evaluate_graft_computation import validate

    validate(live)
    config = live["config"]
    cases = trials(config["split"])
    if (
        config["mode"] != "live"
        or controls["format"] != FORMAT
        or controls["systems"] != SYSTEMS
        or controls["base_sha256"] != live["base_sha256"]
        or controls["cases_sha256"] != cases_digest(cases)
        or any(controls[k] != config[k] for k in ("split", "device", "torch", "adapter_sha256"))
    ):
        raise ValueError("unmatched live and no-VM conditions")
    outcomes = []
    numeric = []
    for case, row, off in zip(cases, live["scenarios"], controls["rows"], strict=True):
        step = case.turns[0]
        if (
            row["index"] != case.index
            or off["index"] != case.index
            or off["name"] != case.name
            or off["prompt"] != step.prompt
            or off["control"] != case.control
        ):
            raise ValueError("misaligned trial")
        turn = row["turns"][0]
        correct = answer_matches(step, turn.get("answer"))
        outcome = dict(name=case.name, control=case.control, live=correct, workflow=row["passed"])
        numbers = dict(live=numeric_answer(step, turn.get("answer")))
        for key in SYSTEMS:
            p = off[key]
            check_status(p)
            outcome[key] = p["status"] == "answer" and answer_matches(step, p["response"])
            outcome[key + "_status"] = p["status"]
            numbers[key] = p["status"] == "answer" and numeric_answer(step, p["response"])
            if outcome[key] != p["correct"]:
                raise ValueError("incorrect control score")
        emitted = turn["emitted"]
        first = "linux\n" + emitted[0] if emitted else turn.get("answer")
        outcome["same_first_frame"] = first is not None and first == off["disabled"]["response"]
        outcomes.append(outcome)
        numeric.append({**outcome, **numbers})

    def totals(rows):
        result = dict(
            count=len(rows),
            live=sum(r["live"] for r in rows),
            workflows=sum(r["workflow"] for r in rows),
            same_first_frame=sum(r["same_first_frame"] for r in rows),
        )
        for key in SYSTEMS:
            wins = sum(r["live"] and not r[key] for r in rows)
            losses = sum(r[key] and not r["live"] for r in rows)
            result[key] = dict(
                correct=sum(r[key] for r in rows),
                unavailable=sum(r[key + "_status"] == "unavailable" for r in rows),
                errors=sum(r[key + "_status"].startswith("error: ") for r in rows),
                live_wins=wins,
                live_losses=losses,
                delta_percentage_points=round(100 * (wins - losses) / len(rows), 2),
            )
        return result

    def groups(rows):
        return dict(
            arithmetic=totals([r for r in rows if r["control"]]),
            hidden_files=totals([r for r in rows if not r["control"]]),
            all=totals(rows),
        )

    return dict(
        split=config["split"],
        adapter_sha256=config["adapter_sha256"],
        direct_tokens=controls.get("direct_tokens", 48),
        summary=groups(outcomes),
        paired=outcomes,
        numeric_summary=groups(numeric),
        numeric_paired=numeric,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--base", type=Path, default=Path("artifacts/goal012/base"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--direct-tokens", type=int, choices=(48, 192), default=48)
    parser.add_argument("--live", type=Path, help="complete live report for paired scoring")
    parser.add_argument("--controls", type=Path, help="previously measured controls for scoring")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.output.exists()
        or bool(args.controls) != bool(args.live)
        or (bool(args.controls) == bool(args.adapter))
    ):
        parser.error("use --adapter or both --live and --controls, with a new output file")
    if args.controls:
        report = compare(json.loads(args.live.read_bytes()), json.loads(args.controls.read_bytes()))
        print(json.dumps(report["numeric_summary"]))
    else:
        torch.set_num_threads(1)
        language = load_decoder(args.adapter, args.base, args.device)
        if not isinstance(language, RoutedLanguage) or not uses_qwen(language):
            parser.error("expected a routed Qwen adapter")
        cases = trials(args.split)
        before = language.base_digest()
        report = dict(
            format=FORMAT,
            split=args.split,
            adapter_sha256=digest(args.adapter),
            device=args.device,
            torch=str(torch.__version__),
            base_sha256=before,
            cases_sha256=cases_digest(cases),
            systems=SYSTEMS,
            direct_tokens=args.direct_tokens,
            rows=evaluate(language, cases, args.direct_tokens),
        )
        if before != language.base_digest():
            raise RuntimeError("decoder changed during evaluation")
        print({k: sum(row[k]["correct"] for row in report["rows"]) for k in SYSTEMS})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.touch(exist_ok=False)
    store(args.output, report)


if __name__ == "__main__":
    main()
