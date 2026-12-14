"""Synthetic MicroPython conversations. No interpreter, shell, model or live guest executes."""

import operator
from random import Random

from neural_vm.graft_computation import _RESERVED_OPERANDS
from neural_vm.graft_data import _mix
from neural_vm.graft_workflows import Workflow, _turn

# Reserve the earlier arithmetic controls, the worked examples and fresh endpoints.
# Small structural constants (e.g. the 1 in an inclusive range) may span splits.
RESERVED_NUMBERS = frozenset(
    (
        10,
        25,
        50,
        75,
        100,
        123,
        137,
        200,
        250,
        500,
        1000,
        237,
        892,
        159,
        617,
        459,
        135,
        317,
        812,
        937,
        685,
        379,
    )
) | frozenset(n for pair in _RESERVED_OPERANDS for n in pair if n >= 10)
_PATHS = {
    "train": "base input number amount tally meter x total counter ledger price weight".split(),
    "dev": "width height depth net cost measure length distance units slope mass volume".split(),
}
_NUMBERS = {
    split: tuple(
        n
        for n in range(10, 1201)
        if n not in RESERVED_NUMBERS and (n % 11 == 0) == (split == "dev")
    )
    for split in _PATHS
}
_FAMILIES = {
    "range": 17,
    "squares": 21,
    "arithmetic": 19,
    "chain": 12,
    "remainder": 7,
    "square": 5,
    "code": 12,
    "followup": 7,
}
_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


def _command(language, expression, answer):
    return f"{language.lower()} -c 'print({expression})'", str(answer)


def _request(rng, language, task):
    return rng.choice(
        (
            f"Use {language} to {task}.",
            f"Use {language} to {task}.",
            f"Use {language} to {task}. Give just the number.",
            f"Please {task} using {language}.",
            f"{task[0].upper()}{task[1:]} in {language}.",
            f"Can you use {language} to {task}?",
        )
    )


def _range(rng, language, n, squares):
    # Let the interpreter apply the inclusive upper bound. Supervision never
    # requires the model to calculate a new literal before its tool call.
    series = f"range(1,{n}+1)"
    subject = "squares of the integers" if squares else "integers"
    phrase = f"sum the {subject} from 1 to {n}"
    if squares:
        code = f"sum(i*i for i in {series})"
        result = n * (n + 1) * (2 * n + 1) // 6
        short = f"sum the squares from 1 to {n}"
    else:
        code = f"sum({series})"
        result = n * (n + 1) // 2
        short = f"sum the numbers from 1 to {n}"
    if language.lower() == "python" and rng.randrange(4) == 0:
        prompt = (
            f"What is the sum of {'the squares of ' if squares else ''}all integers from 1 to {n}?"
        )
    else:
        task = rng.choice(
            (phrase, short, phrase, f"calculate the sum of the {subject} from 1 to {n}")
        )
        prompt = _request(rng, language, task)
    return _turn(prompt, _command(language, code, result))


def _calculation(rng, family, language, a, b):
    if family == "chain":
        c = rng.randint(2, 9)
        expression, answer = f"({a}+{b})*{c}", (a + b) * c
        task = rng.choice(
            (f"calculate ({a} + {b}) * {c}", f"add {a} and {b}, then multiply by {c}")
        )
    elif family == "remainder":
        divisor = rng.randint(2, 9)
        expression, answer = f"{a}%{divisor}", a % divisor
        task = f"calculate the remainder of {a} divided by {divisor}"
    elif family == "square":
        expression, answer = f"{a}*{a}", a * a
        task = f"square {a}"
    else:
        op = rng.choice(tuple(_OPS))
        expression, answer = f"{a}{op}{b}", _OPS[op](a, b)
        if family == "code":
            snippet = f"print({expression})"
            prompt = rng.choice(
                (
                    f"Run this {language} code: {snippet}",
                    f"Run {snippet} in {language}.",
                    f"Execute this in {language}: {snippet}",
                )
            )
            return _turn(prompt, _command(language, expression, answer))
        task = f"calculate {a} {op} {b}"
    return _turn(_request(rng, language, task), _command(language, expression, answer))


def _file(rng, family, language, path, a, b):
    """The first read can disagree with a prior save or the same prompt in a paired chat."""
    task = rng.choice(
        (
            f"read {path} and square the number",
            f"square the number in {path}",
        )
    )
    prompt = _request(rng, language, task)

    def read(n):
        return _turn(prompt, (f"cat {path}", str(n)), _command(language, f"{n}*{n}", n * n))

    if family == "followup":
        save = _turn(f"Save {a} in {path}", (f"echo {a} > {path}", ""), answer="Saved.")
        yield save + read(rng.choice((a, b)))
    else:
        yield read(a)
        yield read(b)


def rows(seed: int, count: int, *, split: str = "train"):
    """Generate an exact count with adjacent same-prompt/different-file pairs."""
    if type(seed) is not int or type(count) is not int or count < 1:
        raise ValueError("expected an integer seed and positive count")
    if split not in _PATHS:
        raise ValueError("expected train or dev")
    rng = Random(f"goal014-{seed}-{split}")
    pairs = count // 16
    tasks = _mix(rng, _FAMILIES, count - 2 * pairs) + ["file_pair"] * pairs
    rng.shuffle(tasks)
    for i, family in enumerate(tasks):
        language = rng.choice(
            ("Python", "Python", "Python", "python", "MicroPython", "micropython")
        )
        a, b = rng.sample(_NUMBERS[split], 2)
        if family in ("range", "squares"):
            chats = [_range(rng, language, a, family == "squares")]
        elif family in ("followup", "file_pair"):
            path = "/tmp/" + rng.choice(_PATHS[split])
            chats = _file(rng, family, language, path, a, b)
        else:
            chats = [_calculation(rng, family, language, a, b)]
        for chat in chats:
            row = Workflow(family="python_" + family, chat=chat)
            if family == "file_pair":
                row["pair"] = f"python-{split}-{seed}-{i}"
            yield row
