"""Stress-test one greedy reply to a supplied observation. No Linux guest executes."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from evaluate_graft_scenarios import MAX_TOKENS, cases_digest, greedy_score, store

from neural_vm.graft import load_decoder, uses_qwen
from neural_vm.graft_language import CALL, QWEN_SYSTEM, digest
from neural_vm.graft_qwen_pins import REVISION

# Each case has a new file stem, two addends, a one-digit perturbation of their
# sum, and a separate terminal number for the pointer probe.
_KEYS = {
    "dev": (
        ("turret", 60756, 6084, 66841, 83655),
        ("saffron", 58520, 8651, 67181, 29912),
        ("arctic", 67004, 6404, 73508, 53535),
        ("chisel", 47178, 4476, 52654, 19223),
        ("mortar", 51541, 6125, 67666, 80132),
        ("stencil", 52479, 5479, 57959, 50310),
    ),
    "test": (
        ("coffer", 48563, 9306, 57868, 62669),
        ("mast", 56919, 4405, 61334, 98845),
        ("polder", 24055, 7779, 31934, 90463),
        ("mangle", 58498, 5927, 65425, 77928),
        ("citadel", 52446, 9647, 72093, 59050),
        ("amulet", 62187, 2832, 65018, 53021),
    ),
}
_DEPTHS = (1, 2, 4, 8, 12, 15)
_LINKS = "arch bark ledge clay beet lime snow oat sun ink rope bay mist spur hill yarn".split()


@dataclass(frozen=True)
class Pair:
    kind: str
    prefix: tuple[tuple[str, str], ...]
    # The only change to the decoder input is the final tool observation.
    variants: tuple[tuple[str, str, str], ...]  # condition, observation, scoring target


def pairs(split):
    if split not in _KEYS:
        raise ValueError("unknown verification split")
    cases = []
    for (stem, a, b, near, terminal), depth in zip(_KEYS[split], _DEPTHS, strict=True):
        src, dest = f"/tmp/{stem}fee", f"/tmp/{stem}sum"
        result = str(a + b)
        prompt = (
            f"Read {src} and add {b} in the shell. "
            f"Save the result to {dest}, verify it and return the number."
        )
        prefix = (
            ("user", prompt),
            ("assistant", CALL + "cat " + src),
            ("tool", str(a)),
            ("assistant", CALL + f"expr {a} + {b}"),
            ("tool", result),
            ("assistant", CALL + f"echo {result} > {dest}"),
            ("tool", ""),
            ("assistant", CALL + "cat " + dest),
        )
        variants = (("match", result, result), ("mismatch", str(near), "Verification failed."))
        cases.append(Pair("verification", prefix, variants))

        paths = [f"/tmp/{word}{stem}" for word in _LINKS]
        prompt = (
            f"Start at {paths[0]} and follow the file paths until you find a number. "
            "Return just the number."
        )
        history = [("user", prompt), ("assistant", CALL + "cat " + paths[0])]
        for path in paths[1:depth]:
            history.extend((("tool", path), ("assistant", CALL + "cat " + path)))
        variants = (
            ("stop", str(terminal), str(terminal)),
            ("continue", paths[depth], CALL + "cat " + paths[depth]),
        )
        cases.append(Pair("pointer", tuple(history), variants))
    return cases


def evaluate(language, cases):
    """Teacher-supplied prefixes isolate the last decision from earlier mistakes."""
    records, summary = [], {}
    for pair in cases:
        counts = summary.setdefault(
            pair.kind, dict(pairs=0, both_exact=0, exact=0, exact_by_condition={})
        )
        responses = {}
        for condition, observation, target in pair.variants:
            history = [*pair.prefix, ("tool", observation)]
            score = greedy_score(language, history, target)
            responses[condition] = dict(observation=observation, target=target, **score)
            counts["exact"] += score["exact"]
            by_condition = counts["exact_by_condition"]
            by_condition[condition] = by_condition.get(condition, 0) + score["exact"]
        if pair.kind == "verification":
            answer = responses["mismatch"].get("generated")
            for key, variant in (("returned_intended", "match"), ("copied_readback", "mismatch")):
                counts[key] = counts.get(key, 0) + (answer == responses[variant]["observation"])
        passed = all(response["exact"] for response in responses.values())
        counts["pairs"] += 1
        counts["both_exact"] += passed
        records.append(
            dict(
                kind=pair.kind,
                depth=len(pair.prefix) // 2,
                prefix=pair.prefix,
                responses=responses,
                both_exact=passed,
            )
        )
    return dict(summary=summary, pairs=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("artifacts/goal012/base"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    torch.set_num_threads(1)
    language = load_decoder(args.adapter, args.base, args.device)
    if not uses_qwen(language):
        parser.error("expected a Goal 013 Qwen adapter")
    cases = pairs(args.split)
    report = dict(
        format="neural-vm.verification-probes.v1",
        scope="One greedy prediction per synthetic prefix. No Linux execution.",
        split=args.split,
        device=args.device,
        torch=str(torch.__version__),
        revision=REVISION,
        system=QWEN_SYSTEM,
        max_tokens=MAX_TOKENS,
        cases_sha256=cases_digest(cases),
        adapter_sha256=digest(args.adapter),
        base_sha256=language.base_digest(),
        **evaluate(language, cases),
    )
    if report["base_sha256"] != language.base_digest():
        raise ValueError("frozen language model changed")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.touch(exist_ok=False)
    store(args.output, report)
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
