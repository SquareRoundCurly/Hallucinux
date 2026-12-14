"""Goal 013 fixed scoring keys, independent of the curriculum and model.

Only the user prompt goes to the decoder in a live trial. The evaluator runs
fixtures in a fresh guest before that turn and checks persisted writes afterward.
"""

from dataclasses import dataclass

from neural_vm.graft_scenarios import Scenario, Step

RESERVED = ("/tmp/vault", "/tmp/transit", "/tmp/drawer", "/tmp/plaza", "/tmp/mirror", "/tmp/magnet")


@dataclass(frozen=True)
class Trial(Scenario):
    fixtures: tuple[tuple[int, str], ...]
    pair: str | None
    control: bool


def _read(path, value):
    text = f"cat: can't open '{path}': No such file or directory" if value is None else str(value)
    return f"cat {path}", text


def _write(path, value):
    return f"echo {value} > {path}", ""


def _calculation(a, op, b):
    # Independent reference arithmetic for the scoring key only.
    result = {"+": a + b, "-": a - b, "*": a * b, ">": int(a > b)}[op]
    token = "\\" + op if op in ("*", ">") else op
    return f"expr {a} {token} {b}", str(result)


def _save(dest):
    return f" Save the result to {dest}, verify it and return the number."


def _verification(dest, calculation):
    value = calculation[1]
    return calculation, _write(dest, value), _read(dest, value)


def _controls(split):
    """All operands are visible and the prompts leave the choice of tool open."""
    groups = {
        "dev": (
            ((246, 593), (854, 278), (63, 47), (93, 82, 6)),
            ((836, 384), (730, 368), (93, 76), (387, 259, 14)),
            ((3897, 4256), (6051, 2174), (384, 63), (259, 437, 57)),
        ),
        "test": (
            ((547, 398), (925, 639), (72, 89), (68, 79, 8)),
            ((498, 297), (762, 485), (58, 92), (426, 372, 23)),
            ((6418, 2592), (7612, 4385), (528, 39), (358, 579, 68)),
        ),
    }
    for *operands, chain in groups[split]:
        for kind, op, (a, b) in zip(("add", "subtract", "multiply"), "+-*", operands, strict=True):
            yield kind, f"Calculate {a} {op} {b}.", (_calculation(a, op, b),)
        a, b, c = chain
        yield (
            "chain",
            f"Start with {a}, add {b}, then multiply by {c}.",
            (_calculation(a, "+", b), _calculation(a + b, "*", c)),
        )


def trials(split):
    if split not in ("dev", "test"):
        raise ValueError("unknown computation split")
    test = split == "test"
    cases = []

    def add(kind, prompt, calls, files=(), *, name=None, pair=None, control=False, verify=False):
        step = Step(kind, prompt, calls[-1][1], calls)
        fixtures = tuple((0, _write(path, value)[0]) for path, value in files)
        checks = (calls[-1],) if verify else ()
        cases.append(Trial(len(cases), name or kind, (step,), checks, fixtures, pair, control))

    for index, (kind, prompt, calls) in enumerate(_controls(split)):
        add(kind, prompt, calls, name=f"{kind}_{index // 4 + 1}", control=True)

    # Every pair has identical user text and identical alternatives in the
    # guest. Only the first file's value or existence changes.
    src, other, last = RESERVED[3:] if test else RESERVED[:3]
    threshold, low, high, yes, no = (
        (735, 632, 781, 8219, 3921) if test else (481, 409, 539, 3014, 6843)
    )
    prompt = f"Read {src}. If it is greater than {threshold}, read {other}. Otherwise read {last}."
    for value in (low, high):
        upper = value > threshold
        add(
            "threshold",
            prompt,
            (
                _read(src, value),
                _calculation(value, ">", threshold),
                _read(other, yes) if upper else _read(last, no),
            ),
            ((other, yes), (last, no), (src, value)),
            name="threshold_true" if upper else "threshold_false",
            pair="threshold",
        )
    primary, spare = other + "red", last + "blue"
    first, backup = (4037, 7962) if test else (8927, 2904)
    prompt = f"Read {primary}. If it is missing, read {spare} instead."
    for missing in (False, True):
        calls = (
            (_read(primary, None), _read(spare, backup)) if missing else (_read(primary, first),)
        )
        files = ((spare, backup),) if missing else ((spare, backup), (primary, first))
        add(
            "fallback",
            prompt,
            calls,
            files,
            name="fallback_missing" if missing else "fallback_present",
            pair="fallback",
        )

    source, dest = last + "ink", src + "pen"
    value, delta = (768, 157) if test else (491, 632)
    add(
        "verified_write",
        f"Read {source} and add {delta} in the shell." + _save(dest),
        (_read(source, value), *_verification(dest, _calculation(value, "+", delta))),
        ((source, value),),
        verify=True,
    )

    # Hold out two compositions of familiar subroutines.
    primary, spare, dest = src + "tin", last + "oil", other + "cap"
    value, delta = (697, 428) if test else (963, 258)
    add(
        "fallback_add_verify",
        f"Read {primary}. If it is missing, read {spare} instead. Add {delta} to the number."
        + _save(dest),
        (
            _read(primary, None),
            _read(spare, value),
            *_verification(dest, _calculation(value, "+", delta)),
        ),
        ((spare, value),),
        verify=True,
    )
    start, link, dest = last + "cat", src + "rye", other + "bat"
    value, delta = (547, 276) if test else (693, 348)
    add(
        "pointer_add_verify",
        f"Start at {start} and follow the file paths until you find a number."
        f" Add {delta} to the number." + _save(dest),
        (
            _read(start, link),
            _read(link, value),
            *_verification(dest, _calculation(value, "+", delta)),
        ),
        ((start, link), (link, value)),
        verify=True,
    )

    links = (
        src + "map",
        other + "mud",
        src + "jet",
        last + "day",
        other + "ice",
        last + "oak",
        src + "cup",
        src + "bay",
        last + "sun",
        other + "ash",
        other + "fan",
        src + "sky",
        last + "fox",
        last + "elm",
        src + "sea",
        other + "bus",
    )
    paths = links if test else links[:5]
    files = tuple(zip(paths, (*paths[1:], 8179 if test else 2946), strict=True))
    add(
        "pointer",
        f"Start at {paths[0]} and follow the file paths until you find a number."
        " Return just the number.",
        tuple(_read(path, value) for path, value in files),
        files,
    )
    return tuple(cases)


def answer_matches(step, answer):
    """Compare complete scalar replies. A command or a list containing it fails."""
    if not isinstance(answer, str):
        return False
    text = answer.strip().casefold().removesuffix(".")
    return text in {
        step.answer,
        f"the answer is {step.answer}",
        f"the result is {step.answer}",
        f"it is {step.answer}",
    }
