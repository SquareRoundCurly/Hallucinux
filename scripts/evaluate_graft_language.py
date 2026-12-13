"""Offline next-message probes for a frozen decoder with and without its adapter.

History and tool observations are synthetic. No guest or shell is loaded.
Greedy predictions are scored as emitted, without retrying any failed probe.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from neural_vm.graft import FORMAT, VM, parse_call
from neural_vm.graft_curriculum import RESERVED_NAMES
from neural_vm.graft_language import CALL, SYSTEM, Language, digest
from neural_vm.graft_pins import FILES, MODEL_ID, REVISION

MAX_TOKENS = 30
# One name per row. The first number is in the write prompt. Neither other
# number appears in the preceding conversation of the paired read probes.
_CASES = (
    ("cedar", "527", "83104", "10479"),
    ("raven", "57231", "206", "718"),
    ("orbit", "8046", "124058", "739016"),
    ("lotus", "128016", "9614", "3897"),
    ("iris", "2918", "68321", "57640"),
    ("amber", "63915", "459", "372"),
)
# These phrasings are absent from graft_curriculum.py.
_NOVEL_READ = (
    "Tell me the contents of {path}",
    "Can you read {path}?",
    "What value does {path} contain?",
)
_NOVEL_WRITE = (
    "Store {value} at {path}.",
    "Could you save {value} in {path}?",
    "Put the number {value} into {path}.",
)
_FACTS = (
    ("What is the capital of Japan? Give only the city name.", "Tokyo"),
    ("What is the capital of Germany? Give only the city name.", "Berlin"),
    ("Which planet is called the Red Planet? Answer in one word.", "Mars"),
    ("What is the opposite of up? One word.", "down"),
    ("How many hours are in a day? Answer with digits.", "24"),
    ("Compute 11 + 4 mentally. Give just the number.", "15"),
    ("Which animal says meow? One word.", "cat"),
    ("Which month follows June? One word.", "July"),
)


def probes():
    """Each tuple specifies a split, chat prefix, exact target and optional pair ID."""
    assert {name for name, *_ in _CASES} == RESERVED_NAMES
    for i, (name, value, first, second) in enumerate(_CASES):
        path = "/tmp/" + name
        read = "Read " + path
        write = f"Save {value} in {path}"
        cat = CALL + "cat " + path
        echo = CALL + f"echo {value} > {path}"
        yield "name_read", [("user", read)], cat, None
        yield "name_write", [("user", write)], echo, None
        novel_read = _NOVEL_READ[i % len(_NOVEL_READ)].format(path=path)
        novel_write = _NOVEL_WRITE[i % len(_NOVEL_WRITE)].format(path=path, value=value)
        yield "novel_read", [("user", novel_read)], cat, None
        yield "novel_write", [("user", novel_write)], echo, None
        follow_up = [
            ("user", write),
            ("assistant", echo),
            ("tool", ""),
            ("assistant", "Saved."),
            ("user", "Read it back."),
        ]
        yield "pronoun", follow_up, cat, None
        prefix = (follow_up if i % 2 else [("user", read)]) + [("assistant", cat)]
        for observation in (first, second):
            chat = [*prefix, ("tool", observation)]
            yield "conflict" if i % 2 else "observation", chat, observation, name
    for prompt, expected in _FACTS:
        yield "ordinary", [("user", prompt)], expected, None


def predict(model, chat):
    try:
        text = model.generate(chat, max_tokens=MAX_TOKENS)
    except ValueError as exc:
        if str(exc) not in {
            "unterminated generation",
            "unexpected control token in generated text",
        }:
            raise
        return None, "error", str(exc)
    try:
        command = parse_call(text)
    except ValueError as exc:
        return text, "malformed", str(exc)
    if command is not None:
        return text, "call", None
    if not text.strip() or not all(c.isprintable() or c in "\t\r\n" for c in text):
        return text, "invalid", "empty or nonprinting answer"
    return text, "answer", None


def evaluate(model):
    started = perf_counter()
    rows = []
    splits = {}
    pairs = {}
    for split, chat, target, pair in probes():
        generated, route, error = predict(model, chat)
        expected_route = "call" if target.startswith(CALL) else "answer"
        exact = generated == target
        counts = splits.setdefault(split, {"n": 0, "route": 0, "exact": 0})
        counts["n"] += 1
        counts["route"] += int(route == expected_route)
        counts["exact"] += int(exact)
        if split == "ordinary":
            match = (
                route == "answer" and generated.strip().rstrip(".!").casefold() == target.casefold()
            )
            counts["fact_match"] = counts.get("fact_match", 0) + int(match)
            counts["unnecessary_calls"] = counts.get("unnecessary_calls", 0) + int(route == "call")
        if pair:
            pairs.setdefault(pair, []).append(exact)
        rows.append(
            dict(
                split=split,
                chat=chat,
                target=target,
                pair=pair,
                generated=generated,
                route=route,
                exact=exact,
                error=error,
            )
        )
    return {
        "summary": {
            "n": len(rows),
            "truncated": sum(row["error"] == "unterminated generation" for row in rows),
            "paired_observations": len(pairs),
            "both_answers_exact": sum(len(pair) == 2 and all(pair) for pair in pairs.values()),
            "splits": splits,
        },
        "seconds": perf_counter() - started,
        "rows": rows,
    }


def compare(model):
    results = {}
    try:
        for enabled, label in ((False, "base"), (True, "tuned")):
            model.toggle(enabled)
            results[label] = evaluate(model)
    finally:
        model.toggle(True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("artifacts/graft/base"))
    parser.add_argument("--adapter", type=Path, default=Path("artifacts/graft/adapter.pt"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/graft/language-evaluation.json")
    )
    args = parser.parse_args()
    for path in (args.adapter, *(args.base / f for f in FILES)):
        if args.output.resolve() == path.resolve() or (
            path.exists() and args.output.exists() and args.output.samefile(path)
        ):
            parser.error("output must be separate from input artifacts")
    torch.set_num_threads(1)
    adapter = torch.load(args.adapter, weights_only=True, map_location="cpu")
    if (adapter.get("format"), adapter.get("revision"), adapter.get("kernel")) != (
        FORMAT,
        REVISION,
        VM,
    ):
        parser.error("adapter identity mismatch")
    model = Language(args.base, device=args.device, rank=adapter["rank"], layers=adapter["layers"])
    model.restore(adapter["weights"])
    report = {
        "scope": "Offline greedy decoding on synthetic prefixes and observations. No VM calls.",
        "scoring": (
            "Exact means byte-for-byte target. Route counts a valid command when requested, "
            "or a nonempty printable direct reply otherwise. Ordinary fact_match ignores case, "
            "surrounding spaces and terminal periods/exclamation marks. Both answers in each "
            "pair must match both substituted tool results. Errors count as misses."
        ),
        "model": MODEL_ID,
        "revision": REVISION,
        "adapter_sha256": digest(args.adapter),
        "system": SYSTEM,
        "device": args.device,
        "max_tokens": MAX_TOKENS,
        **compare(model.eval()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({label: report[label]["summary"] for label in ("base", "tuned")}, indent=2))


if __name__ == "__main__":
    main()
