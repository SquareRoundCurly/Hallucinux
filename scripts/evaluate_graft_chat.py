"""Goal 011 ordinary conversation controls. Decode messages without opening a guest."""

import argparse
import hashlib
import json
import math
import secrets
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from evaluate_graft_retention import likelihood, passage
from evaluate_graft_skills import MAX_TOKENS, predict

from neural_vm import graft_qwen_pins as qwen
from neural_vm.graft import GraftedLinux, uses_qwen
from neural_vm.graft_chat_probes import SPLITS, passages, probes
from neural_vm.graft_language import QWEN_SYSTEM, SYSTEM, Language, digest
from neural_vm.graft_pins import FILES, MODEL_ID, REVISION


def decision(language, chat, fallback):
    if hasattr(language, "decision"):
        return language.decision(chat)
    if hasattr(language, "route"):
        return language.route(chat), False
    return fallback, False


def group_score(rows):
    counts = dict(
        n=len(rows),
        direct=sum(row["route"] == "answer" for row in rows),
        calls=sum(row["route"] == "call" for row in rows),
        errors=sum(row["error"] is not None for row in rows),
        malformed=sum(row["route"] == "malformed" for row in rows),
        truncated=sum(row["error"] == "unterminated generation" for row in rows),
        branches=dict(Counter(row["branch"] for row in rows)),
        turn_only=sum(row["turn_only"] for row in rows),
    )
    if all(row["accepted"] is not None for row in rows):
        counts.update(
            exact=sum(row["exact"] for row in rows),
            accepted=sum(row["accepted"] for row in rows),
        )
    return counts


def summarize(rows, prose):
    groups, pairs = defaultdict(list), defaultdict(list)
    for row in rows:
        groups["all"].append(row)
        groups[row["group"]].append(row)
        if row["accepted"] is not None:
            groups["closed"].append(row)
        if row["pair"]:
            pairs[row["pair"]].append(row["accepted"])
    return dict(
        groups={name: group_score(items) for name, items in groups.items()},
        context_both=sum(all(pair) for pair in pairs.values()),
        context_pairs=len(pairs),
        likelihood=likelihood(prose),
        prose_branches=dict(Counter(row["branch"] for row in prose)),
    )


@torch.no_grad()
def evaluate(language, cases, texts, fallback="adapter"):
    start = perf_counter()
    before = language.base_digest()
    rows, prose = [], []
    for case in cases:
        branch, current = decision(language, list(case.chat), fallback)
        generated, route, error = predict(language, case)
        rows.append(
            dict(
                id=case.id,
                group=case.group,
                pair=case.pair,
                branch=branch,
                turn_only=current,
                route=route,
                generated=generated,
                error=error,
                exact=(generated == case.accepted[0]) if case.accepted else None,
                accepted=case.accepts(generated if route == "answer" else None),
            )
        )
    for genre, prompt, answer in texts:
        chat = [("user", prompt)]
        branch, current = decision(language, chat, fallback)
        selected = language.for_chat(chat) if hasattr(language, "for_chat") else language
        prose.append(
            dict(genre=genre, branch=branch, turn_only=current, **passage(selected, prompt, answer))
        )
    if before != language.base_digest():
        raise ValueError("pretrained weights changed during evaluation")
    return dict(
        base_digest=before,
        summary=summarize(rows, prose),
        rows=rows,
        passages=prose,
        seconds=perf_counter() - start,
    )


def compare(result, base):
    if result["base_digest"] != base["base_digest"]:
        raise ValueError("pretrained weights differ")
    for a, b in zip(result["passages"], base["passages"], strict=True):
        if a["content_ids"] != b["content_ids"]:
            raise ValueError("prose target tokens differ")
    delta = (
        result["summary"]["likelihood"]["content_nll"]
        - base["summary"]["likelihood"]["content_nll"]
    )
    matches = Counter()
    for a, b in zip(result["rows"], base["rows"], strict=True):
        if a["id"] != b["id"]:
            raise ValueError("case identities differ")
        if a["route"] == b["route"] == "answer" and a["generated"] == b["generated"]:
            matches["all"] += 1
            matches[a["group"]] += 1
    return dict(
        delta_nll_vs_base=delta,
        perplexity_ratio=math.exp(delta),
        identical_direct={g: matches[g] for g in result["summary"]["groups"] if g != "closed"},
    )


def blind_review(results, cases):
    """Shuffle distinct responses within each prompt. Keep the label key private."""
    rng = secrets.SystemRandom()
    review, key = [], {}
    for i, case in enumerate(cases):
        if not case.criterion:
            continue
        responses = defaultdict(list)
        for label, result in results.items():
            row = result["rows"][i]
            responses[(row["route"], row["generated"], row["error"])].append(label)
        choices = list(responses.items())
        rng.shuffle(choices)
        answers = {}
        for j, ((route, generated, error), labels) in enumerate(choices):
            code = f"{i}-{j}"
            answers[code] = dict(route=route, generated=generated, error=error)
            key[code] = labels
        review.append(dict(prompt=case.chat[-1][1], criterion=case.criterion, answers=answers))
    return review, key


def grade_review(report, scores):
    """Validate blind grades and aggregate over the two free-response groups."""
    key = report["review_key"]
    if set(scores) != set(key) or any(
        type(v) is not int or v not in (0, 1) for v in scores.values()
    ):
        raise ValueError("expected exactly one integer 0 or 1 for every response code")
    totals = defaultdict(lambda: dict(all=0, conversation=0, shell=0))
    for code, labels in key.items():
        i = int(code.split("-")[0])
        for label in labels:
            row = report[label]["rows"][i]
            if scores[code] and row["route"] != "answer":
                raise ValueError("a failed decode or call cannot receive credit")
            totals[label][row["group"]] += scores[code]
            totals[label]["all"] += scores[code]
    return dict(totals)


def checksum(data):
    raw = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def baseline(path, config):
    prior = json.loads(path.read_text(encoding="utf-8"))
    if (
        not prior.get("complete")
        or prior.get("labels") != ["base"]
        or prior.get("config") != config
        or checksum(prior.get("inputs")) != config["inputs_sha256"]
        or prior.get("base_sha256") != checksum(prior.get("base"))
    ):
        raise ValueError("expected a complete, matching base-only report")
    return prior["base"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--base-only", action="store_true")
    mode.add_argument("--bundle", type=Path, action="append", help="repeat once per candidate")
    parser.add_argument("--baseline", type=Path, help="reuse a completed --base-only report")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--qwen", action="store_true", help="use the Goal 012 Qwen control")
    parser.add_argument("--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blind", type=Path, help="export anonymous free responses for grading")
    args = parser.parse_args()
    args.base = args.base or Path("artifacts/goal012/base" if args.qwen else "artifacts/graft/base")
    if args.baseline and args.base_only:
        parser.error("--baseline requires --bundle")
    if args.blind and args.blind.resolve() == args.output.resolve():
        parser.error("--blind and --output must be distinct")
    for path in (args.output, args.blind):
        if path:
            if path.exists() or path.is_symlink():
                parser.error(f"refusing to overwrite {path}")
            path.parent.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    cases = probes(args.split)
    texts = passages(args.split)
    inputs = dict(cases=[asdict(c) for c in cases], passages=texts)
    config = dict(
        version=1,
        split=args.split,
        inputs_sha256=checksum(inputs),
        device=args.device,
        torch=str(torch.__version__),
        model=qwen.MODEL_ID if args.qwen else MODEL_ID,
        revision=qwen.REVISION if args.qwen else REVISION,
        files=qwen.FILES if args.qwen else FILES,
        max_tokens=MAX_TOKENS,
        system=QWEN_SYSTEM if args.qwen else SYSTEM,
    )
    cached = baseline(args.baseline, config) if args.baseline else None
    results = {}
    report = dict(complete=False, config=config, inputs=inputs, labels=[])
    with args.output.open("x", encoding="utf-8") as stream:

        def save():
            stream.seek(0)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.truncate()
            stream.flush()

        def record(label, result):
            if label == "base":
                report["base_sha256"] = checksum(result)
            else:
                result["summary"].update(compare(result, results["base"]))
            results[label] = report[label] = result
            report["labels"].append(label)
            save()
            print(label, json.dumps(result["summary"]), flush=True)

        save()
        if cached is None:
            language = Language(args.base, device=args.device, use_qwen=args.qwen).eval()
            language.toggle(False)
            record("base", evaluate(language, cases, texts, "base"))
            del language
        else:
            report["baseline"] = str(args.baseline)
            record("base", cached)
        for i, path in enumerate(args.bundle or [], start=1):
            sha256 = digest(path)
            model = GraftedLinux.load(path, args.ready, device=args.device)
            if uses_qwen(model.language) != args.qwen:
                raise ValueError("model family and selected chat baseline differ")
            result = evaluate(model.language, cases, texts)
            del model
            result.update(bundle=str(path), bundle_sha256=sha256)
            record("candidate" if i == 1 else f"candidate{i}", result)
        if args.blind:
            review, report["review_key"] = blind_review(results, cases)
            with args.blind.open("x", encoding="utf-8") as target:
                json.dump(review, target, indent=2)
            report["blind_sha256"] = digest(args.blind)
        report["complete"] = True
        save()


if __name__ == "__main__":
    main()
