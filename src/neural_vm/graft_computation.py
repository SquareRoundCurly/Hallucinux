"""Goal 013 synthetic teacher targets. Never consulted by the decoder or guest."""

import operator
from dataclasses import dataclass
from random import Random

from neural_vm.graft_data import _ADD, _CONDITIONAL, _mix, _sum_allowed
from neural_vm.graft_workflows import RESERVED, Workflow, _turn

# Reserve the earlier evaluations and both sets of Goal 013 path prefixes.
RESERVED_PATHS = RESERVED | frozenset(
    "mosaic harbor lantern vault transit drawer plaza mirror magnet".split()
)
_NAMES = {
    "train": (
        "ledger amount weight price toll link head trail target page key stack field order "
        "batch meter flag token mailbox input output source total product sample value "
        "temp size number index code path next last result backup primary bench glass "
        "snow pearl wave tree tin lid crank scale point line step cable row table team "
        "first second third west south main end coin book lamp seat oven fuel gas rank "
        "tiger eagle crane rate button circuit beam block drive unit bank credit tax "
        "count sum mark card stock spare box hut rock pond creek sail tube task speed"
    ),
    "dev": (
        "margin random entry tail batcher alert origin sumtext storehouse ticket linkup "
        "tray invoice branch series panel stone brush pricebook tag totality budget "
        "planet north east moon planetarium claw cup rain desk ash cornfield"
    ),
}
_PATHS = {split: ["/tmp/" + name for name in words.split()] for split, words in _NAMES.items()}

# Include pairwise compositions, but never combine pointer/fallback lookup,
# arithmetic AND a verified write in one example. Reserve those triples for transfer.
_SINGLE = {
    "direct": 13,
    "chain": 10,
    "file": 9,
    "two_files": 4,
    "file_chain": 5,
    "save": 6,
    "file_save": 13,
    "fallback": 6,
    "fallback_math": 6,
    "fallback_save": 4,
    "pointer": 5,
    "pointer_math": 5,
    "pointer_save": 3,
    "deep_pointer": 2,
}
_PAIRS = {
    "conditional": 4,
    "threshold": 6,
    "verification": 3,
    "fallback_pair": 3,
    "file_pair": 3,
    "stop_pair": 2,
}
_RESERVED_OPERANDS = {
    tuple(sorted(pair))
    for pair in (
        (246, 593),
        (854, 278),
        (63, 47),
        (93, 82),
        (175, 6),
        (547, 398),
        (925, 639),
        (72, 89),
        (68, 79),
        (147, 8),
        (3897, 4256),
        (6051, 2174),
        (384, 63),
        (259, 437),
        (6418, 2592),
        (7612, 4385),
        (528, 39),
        (358, 579),
        (836, 384),
        (730, 368),
        (93, 76),
        (387, 259),
        (498, 297),
        (762, 485),
        (58, 92),
        (426, 372),
        (646, 14),
        (696, 57),
        (798, 23),
        (937, 68),
    )
}
_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


def _allowed(a, b, split):
    """Separate arithmetic operands even across paraphrases and operand swaps."""
    x, y = sorted((a, b))
    return (
        _sum_allowed(a, b)
        and (x, y) not in _RESERVED_OPERANDS
        and ((x * 3 + y) % 11 == 0) == (split == "dev")
    )


@dataclass(frozen=True)
class _Expression:
    a: int
    op: str
    b: int

    @property
    def result(self):
        return _OPS[self.op](self.a, self.b)

    @property
    def call(self):
        token = r"\*" if self.op == "*" else self.op
        return f"expr {self.a} {token} {self.b}", str(self.result)

    def action(self, subject):
        return {
            "+": f"add {self.b} to {subject}",
            "-": f"subtract {self.b} from {subject}",
            "*": f"multiply {subject} by {self.b}",
        }[self.op]

    def request(self, rng):
        expr = f"{self.a} {self.op} {self.b}"
        words = {
            "+": f"add {self.a} and {self.b}",
            "-": f"subtract {self.b} from {self.a}",
            "*": f"multiply {self.a} by {self.b}",
        }[self.op]
        return rng.choice(
            (
                f"Calculate {expr}.",
                f"Calculate {expr}.",
                f"Calculate {expr} in the shell.",
                f"What is {expr}?",
                f"Please {words} with the shell.",
                f"{words.capitalize()}.",
                f"Use Linux to compute {expr}.",
                f"Compute {expr}. Give just the number.",
            )
        )

    def read(self, rng, src):
        if self.op == "+" and rng.randrange(2):
            return rng.choice(_ADD).format(path=src, delta=self.b)
        return rng.choice(
            (
                f"Read {src} and {self.action('it')}.",
                f"Read {src}. {self.action('the number').capitalize()}.",
                self.action("the number in " + src).capitalize() + ".",
            )
        )


def _expression(rng, split, *, a=None, op=None, b=None, exclude=None):
    op = op or rng.choice("++-*")
    while True:
        x = a if a is not None else rng.randint(10, rng.choice((99, 999, 999, 9999, 99999)))
        limits = (9, 99, 99) if op == "*" else (9, 99, 99, 99, 999, 9999)
        y = b if b is not None else rng.randint(2, rng.choice(limits))
        if x != exclude and _allowed(x, y, split):
            return _Expression(x, op, y)


def _missing(path):
    return f"cat {path}", f"cat: can't open '{path}': No such file or directory"


def _verified(rng, prompt, calls, dest, *, pair=False):
    """Counterfactual failed checks share even the same write acknowledgement."""
    prompt += rng.choice(
        (
            f" Save the result to {dest}, verify it and return the number.",
            f" Save the result to {dest}, verify it and return the number.",
            f" Write the result to {dest}. Read it back and return the verified number.",
            f" Store the result in {dest}, check it and tell me the number.",
        )
    )
    result = calls[-1][1]
    write = (f"echo {result} > {dest}", "")
    yield _turn(prompt, *calls, write, ("cat " + dest, result))
    if pair:
        wrong = str(int(result) + rng.choice((1, 10, 100, 1000)))
        yield _turn(prompt, *calls, write, ("cat " + dest, wrong), answer="Verification failed.")


def _lookup(rng, family, paths, number):
    """A missing file or an unexpected continuation changes the very next action."""
    src, second, third = paths[:3]
    if family.startswith("fallback"):
        prompt = rng.choice(
            (
                f"Read {src}. If it is missing, read {second} instead.",
                f"Read {src}. If it is missing, read {second} instead.",
                f"Read {src}, falling back to {second} if it doesn't exist.",
                f"Try {src} first. If missing, use {second}.",
            )
        )
        if family == "fallback_pair":
            yield prompt, [(f"cat {src}", str(number))]
            yield prompt, [_missing(src), (f"cat {second}", str(number + 1))]
            return
        calls = [_missing(src)] if rng.randrange(5) else []
        if family == "fallback" and rng.randrange(2):
            prompt += f" If both are missing, try {third}."
            calls = [_missing(src), _missing(second)]
        path = paths[len(calls)]
        if family == "fallback" and calls and rng.randrange(5) == 0:
            yield prompt, [*calls, _missing(path)]
        else:
            yield prompt, [*calls, (f"cat {path}", str(number))]
        return

    prompt = rng.choice(
        (
            f"Start at {src} and follow the file paths until you find a number.",
            f"Start at {src} and follow the file paths until you find a number.",
            f"Follow the paths starting at {src} until you reach a number.",
            f"Read {src}. While the result is a path, read that file too.",
        )
    )
    n = rng.randint(8, 16) if family == "deep_pointer" else rng.randint(2, 6)
    calls = [(f"cat {paths[i]}", paths[i + 1]) for i in range(n - 1)]
    yield prompt, [*calls, (f"cat {paths[n - 1]}", str(number))]
    if family == "stop_pair":
        end = rng.randrange(n - 1)
        yield prompt, [*calls[:end], (f"cat {paths[end]}", str(number + 1))]


def _examples(rng, split, family):
    paths = rng.sample(_PATHS[split], 17)
    src, yes, no = paths[:3]
    dest = paths[-1]
    x = _expression(rng, split)
    read = ("cat " + src, str(x.a))
    if family == "conditional":
        prompt = rng.choice(_CONDITIONAL).format(path=src, value=x.b)
        yield _turn(prompt, read)
        yield _turn(prompt, _missing(src), (f"echo {x.b} > {src}", ""), answer="Saved.")
    elif family == "threshold":
        limit = rng.randint(20, 999)
        prompt = rng.choice(
            (
                f"Read {src}. If it is greater than {limit}, read {yes}. Otherwise read {no}.",
                f"If the number in {src} exceeds {limit}, read {yes}. Otherwise read {no}.",
            )
        )
        # The independent audit checks all expr arguments, including comparisons.
        while True:
            low, high = rng.randint(0, limit), rng.randint(limit + 1, limit + 1000)
            if not _RESERVED_OPERANDS.intersection(((low, limit), (limit, high))):
                break
        for value in (low, high):
            flag = value > limit
            yield _turn(
                prompt,
                (f"cat {src}", str(value)),
                (rf"expr {value} \> {limit}", str(int(flag))),
                ("cat " + (yes if flag else no), str(rng.randint(10, 99999))),
            )
    elif family in {"direct", "save"}:
        prompt = x.request(rng)
        if family == "direct":
            yield _turn(prompt, x.call)
        else:
            yield from _verified(rng, prompt, [x.call], dest)
    elif family in {"chain", "file_chain"}:
        if rng.randrange(2):
            x = _expression(rng, split, op="+")
            y = _expression(rng, split, a=x.result, op="*")
        else:
            y = _expression(rng, split, a=x.result)
        start = f"Read {src}" if family == "file_chain" else f"Start with {x.a}"
        calls = [(f"cat {src}", str(x.a))] if family == "file_chain" else []
        actions = {"+": "add", "-": "subtract", "*": "multiply by"}
        prompt = f"{start}, {actions[x.op]} {x.b}, then {actions[y.op]} {y.b}."
        yield _turn(prompt, *calls, x.call, y.call)
    elif family == "two_files":
        action = {"+": "add", "-": "subtract the second from the first", "*": "multiply"}
        prompt = f"Read {src} and {yes}, then {action[x.op]}" + ("." if x.op == "-" else " them.")
        yield _turn(prompt, read, (f"cat {yes}", str(x.b)), x.call)
    elif family in {"file", "file_pair", "file_save", "verification"}:
        prompt = x.read(rng, src)
        if family in {"file_save", "verification"}:
            yield from _verified(rng, prompt, [read, x.call], dest, pair=family == "verification")
        elif family == "file_pair":
            other = _expression(rng, split, op=x.op, b=x.b, exclude=x.a)
            for e in (x, other):
                yield _turn(prompt, ("cat " + src, str(e.a)), e.call)
        elif rng.randrange(6) == 0:
            yield _turn(prompt, _missing(src), answer="Missing.")
        else:
            yield _turn(prompt, read, x.call)
    else:
        for prompt, calls in _lookup(rng, family, paths, x.a):
            if family.endswith("_math"):
                prompt += " " + x.action("the number").capitalize() + "."
                yield _turn(prompt, *calls, x.call)
            elif family.endswith("_save"):
                yield from _verified(rng, prompt, calls, dest)
            elif "No such file" in calls[-1][1]:
                yield _turn(prompt, *calls, answer="Missing.")
            else:
                if not family.startswith("fallback"):
                    prompt += " Return just the number."
                yield _turn(prompt, *calls)


def rows(seed: int, count: int, *, split: str = "train"):
    """Emit exactly count deterministic chats, including adjacent counterfactual pairs."""
    if type(seed) is not int or type(count) is not int or count < 1:
        raise ValueError("expected an integer seed and positive count")
    if split not in _PATHS:
        raise ValueError("expected train or dev")
    rng = Random(f"goal013-{split}-{seed}")
    pairs = count // 6
    tasks = _mix(rng, _SINGLE, count - 2 * pairs) + _mix(rng, _PAIRS, pairs)
    rng.shuffle(tasks)
    for i, family in enumerate(tasks):
        for chat in _examples(rng, split, family):
            row = Workflow(family=family, chat=chat)
            if family in _PAIRS:
                row["pair"] = f"{split}-{seed}-{i}"
            yield row
