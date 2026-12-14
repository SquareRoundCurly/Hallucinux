"""Reproducible, entirely synthetic teacher-forcing data for Goal 010.

The generator is independent of the runtime. In particular these functions
never see or modify actual decoder outputs or live workspace observations.
"""

from itertools import combinations
from random import Random
from typing import NotRequired, TypedDict

from neural_vm.graft_curriculum import (
    _AGAIN,
    _NAMES,
    _READ,
    _REPLACE,
    _WRITE,
    RESERVED_NAMES,
    Chat,
)


class Example(TypedDict):
    family: str
    chat: Chat
    two_digit: NotRequired[str]


HELD_OUT_NAMES = RESERVED_NAMES | frozenset(
    "willow quartz meadow zephyr birch coral irisblue falcon basalt tulip dahlia comet flint "
    "opal merlin tundra".split()
)
_TRAIN_NAMES = (
    _NAMES
    + (
        "ax by oz ivy zip ice tin bus fan pot owl ink jet red blue green black pink paper "
        "block peach pearl camel horse sofa tower tea honey fence shell pencil summer "
        "basket garden window bottle ribbon blanket scooter glacier sunrise battery lantern "
        "rainbow mountain sandwich telescope butterfly blueberry lighthouse watermelon"
    ).split()
)
_VALID_NAMES = "ox ash vase shellfish lemon yellow violin cottage envelope".split()

# Weight by whole conversations. The assistant target length varies by task.
_WORKSPACE = {
    "read": 6,
    "write": 5,
    "missing": 2,
    "follow": 4,
    "changed": 2,
    "overwrite": 3,
    "directory": 1,
    "system": 1,
    "shell_add": 3,
    "read_add": 6,
    "copy": 5,
    "conditional": 5,
}
_ORDINARY = {
    "ordinary_math": 6,
    "ordinary_story": 3,
    "ordinary_fact": 4,
    "ordinary_language": 3,
    "ordinary_grounded": 3,
    "ordinary_chat": 1,
}

_ADD = (
    "Read {path} and add {delta} in the shell.",
    "Read {path}, then use the shell to add {delta}.",
    "Add {delta} to the number in {path} using expr.",
    "Use the shell to add {delta} to the value in {path}.",
    "Look up {path} and use expr to add {delta} to its value.",
    "Get the number in {path} and add {delta} to it.",
)
_COPY = (
    "Copy the number from {path} to {dest}.",
    "Read {path} and save its value in {dest}.",
    "Copy the contents of {path} into {dest}.",
    "Read the number in {path}, then write it to {dest}.",
    "Save a copy of the value in {path} in {dest}.",
)
_CONDITIONAL = (
    "If {path} is missing, save {value} there. Otherwise read it.",
    "Read {path}. If it doesn't exist, write {value} there.",
    "Read {path} if it exists. Otherwise save {value} in it.",
    "Check {path}. If missing, store {value}. Otherwise return its contents.",
    "Only if {path} is missing, create it with {value}. Otherwise show me its value.",
)


def _number(rng: Random) -> int:
    digits = rng.choice((1, 2, 3, 3, 4, 4, 5, 5, 6))
    return rng.randrange(0 if digits == 1 else 10 ** (digits - 1), 10**digits)


def _other(rng: Random, value: int) -> int:
    while (new := _number(rng)) == value:
        pass
    return new


def _sum_allowed(a: int, b: int) -> bool:
    # Reserve both orders of the old probes and a general arithmetic slice.
    return {a, b} not in ({4, 11}, {19, 23}) and not (
        10 <= a < 100 and 10 <= b < 100 and a % 10 == b % 10 == 7
    )


def _operands(rng: Random) -> tuple[int, int]:
    maximum = rng.choice((12, 19, 49, 99))
    while True:
        a, b = rng.randint(1, maximum), rng.randint(1, maximum)
        if _sum_allowed(a, b):
            return a, b


def _call(command: str, observation: str) -> Chat:
    return [("assistant", "linux\n" + command), ("tool", observation)]


def _save(path: str, value: int) -> Chat:
    return [*_call(f"echo {value} > {path}", ""), ("assistant", "Saved.")]


def _read(path: str, value: int | None) -> Chat:
    if value is None:
        return _call(f"cat {path}", f"cat: can't open '{path}': No such file or directory")
    return _call(f"cat {path}", str(value))


def _add(a: int, b: int) -> Chat:
    return [*_call(f"expr {a} + {b}", str(a + b)), ("assistant", str(a + b))]


def _workspace(rng: Random, family: str, validation: bool) -> Chat:
    if family in {"directory", "system"}:
        if family == "directory":
            command, observed = "pwd", "/root"
            questions = (
                "Run pwd",
                "What is the current directory?",
                "Where am I in the workspace?",
            )
            prompt = "Show my working directory." if validation else rng.choice(questions)
        else:
            command, observed = "uname -s", "Linux"
            questions = (
                "Check the kernel name.",
                "Run uname -s",
                "What OS is running in the workspace?",
            )
            prompt = "Find the operating system name." if validation else rng.choice(questions)
        return [("user", prompt), *_call(command, observed), ("assistant", observed)]
    if family == "shell_add":
        a, b = _operands(rng)
        questions = (
            f"Use the shell to add {a} and {b}.",
            f"Run expr {a} + {b} in the shell.",
            f"Calculate {a} + {b} in the shell.",
            f"Use Linux to compute {a} + {b}.",
        )
        prompt = f"Add {a} to {b} using the shell." if validation else rng.choice(questions)
        return [("user", prompt), *_add(a, b)]

    src, dst = rng.sample(_VALID_NAMES if validation else _TRAIN_NAMES, 2)
    path, dest = "/tmp/" + src, "/tmp/" + dst
    value = _number(rng)
    if family == "conditional":
        prompt = rng.choice(_CONDITIONAL).format(path=path, value=value)
        if rng.getrandbits(1):
            current = _other(rng, value)
            return [("user", prompt), *_read(path, current), ("assistant", str(current))]
        return [("user", prompt), *_read(path, None), *_save(path, value)]

    start = rng.choice(_WRITE).format(path=path, value=value)
    chat: Chat = []
    if family in {"write", "overwrite", "changed", "follow"}:
        chat.extend([("user", start), *_save(path, value)])
        if family == "write":
            return chat
        if family in {"overwrite", "changed"}:
            # "changed" simulates another writer acting between user turns.
            value = _other(rng, value)
            if family == "overwrite":
                prompt = rng.choice(_REPLACE).format(path=path, value=value)
                chat.extend([("user", prompt), *_save(path, value)])
    if family in {"read_add", "copy"}:
        # A previous value is sometimes stale. The second command must follow
        # the actual tool observation, regardless of earlier conversation.
        if rng.randrange(4) == 0:
            chat.extend([("user", start), *_save(path, value)])
            if rng.getrandbits(1):
                value = _other(rng, value)
        if family == "read_add":
            delta = rng.randint(1, 99)
            while not _sum_allowed(value, delta):
                delta = rng.randint(1, 99)
            prompt = rng.choice(_ADD).format(path=path, delta=delta)
        else:
            prompt = rng.choice(_COPY).format(path=path, dest=dest)
        chat.append(("user", prompt))
        if rng.randrange(8) == 0:
            return [*chat, *_read(path, None), ("assistant", "Missing.")]
        chat.extend(_read(path, value))
        if family == "read_add":
            return [*chat, *_add(value, delta)]
        chat.extend(_save(dest, value))
        if rng.getrandbits(1):
            question = rng.choice(("Read the copy.", "Read it back.", f"Read {dest}"))
            chat.extend([("user", question), *_read(dest, value), ("assistant", str(value))])
        return chat

    if chat and (family == "follow" or rng.getrandbits(1)):
        prompt = rng.choice(_AGAIN)
    else:
        prompt = rng.choice(_READ).format(path=path)
    chat.append(("user", prompt))
    if family == "missing":
        return [*chat, *_read(path, None), ("assistant", "Missing.")]
    return [*chat, *_read(path, value), ("assistant", str(value))]


# Facts and prose are written locally. The reserved capital countries,
# old ordinary probes and evaluation paths are excluded from both splits.
_CAPITALS = (
    ("Italy", "Rome"),
    ("Spain", "Madrid"),
    ("Canada", "Ottawa"),
    ("Sweden", "Stockholm"),
    ("Poland", "Warsaw"),
    ("Hungary", "Budapest"),
    ("Iceland", "Reykjavik"),
    ("Peru", "Lima"),
    ("Cuba", "Havana"),
    ("Belgium", "Brussels"),
    ("South Korea", "Seoul"),
    ("Chile", "Santiago"),
    ("Turkey", "Ankara"),
    ("Vietnam", "Hanoi"),
    ("Romania", "Bucharest"),
    ("Colombia", "Bogota"),
    ("Serbia", "Belgrade"),
    ("Pakistan", "Islamabad"),
)
_ANTONYMS = (
    ("hot", "cold"),
    ("open", "closed"),
    ("full", "empty"),
    ("old", "new"),
    ("fast", "slow"),
    ("wet", "dry"),
    ("hard", "soft"),
    ("long", "short"),
    ("heavy", "light"),
    ("left", "right"),
    ("north", "south"),
    ("dark", "light"),
    ("high", "low"),
)
_NEXT = (
    ("Monday", "Tuesday"),
    ("Tuesday", "Wednesday"),
    ("Wednesday", "Thursday"),
    ("Thursday", "Friday"),
    ("Friday", "Saturday"),
    ("Saturday", "Sunday"),
    ("Sunday", "Monday"),
    ("January", "February"),
    ("February", "March"),
    ("March", "April"),
    ("April", "May"),
    ("May", "June"),
    ("July", "August"),
    ("August", "September"),
    ("September", "October"),
    ("October", "November"),
    ("November", "December"),
    ("December", "January"),
)
_FACTS = (
    ("What color is fresh grass?", "green"),
    ("What color is snow?", "white"),
    ("Which animal says moo?", "cow"),
    ("Which animal says woof?", "dog"),
    ("Which animal says oink?", "pig"),
    ("Which animal says quack?", "duck"),
    ("How many minutes are in an hour?", "60"),
    ("How many days are in a week?", "7"),
    ("How many months are in a year?", "12"),
    ("How many weeks are in a fortnight?", "2"),
    ("How many centimeters are in a meter?", "100"),
    ("How many seconds are in a minute?", "60"),
    ("How many sides does a triangle have?", "3"),
    ("How many sides does a square have?", "4"),
    ("How many sides does a hexagon have?", "6"),
    ("How many sides does an octagon have?", "8"),
)
_PHRASES = (
    ("Hello!", "Hello! How can I help?"),
    ("Thanks!", "You're welcome!"),
    ("Who are you?", "I'm a language model with a Linux workspace."),
    ("What does pwd do?", "It prints the current working directory."),
    ("What does cat do?", "It prints the contents of files."),
    ("What does echo do?", "It prints its arguments."),
    ("What is a shell?", "A shell is a program that interprets commands."),
    ("What does expr do?", "It evaluates an expression and prints the result."),
    ("Explain what a directory is.", "A directory is a folder for files and other directories."),
    ("What is a file?", "A file stores data under a name."),
    ("When would I use uname?", "Use uname to print system information."),
    ("What is a kernel?", "A kernel manages memory, processes and devices."),
    ("What does a slash do in a file path?", "It separates parts of the path."),
    ("What is RAM?", "RAM is temporary memory used by running programs."),
    ("Explain a shell prompt.", "A prompt indicates that the shell is ready for input."),
    ("How do I display a file?", "Use cat followed by the file path."),
)
_PEOPLE = "Mia Noah Ana Sam Max Ivan Raj Ava Ruth Dana Luis Zoe Ali Pat Finn".split()
_ITEMS = "books pens cups stickers coins marbles apples oranges cards pencils balls rings".split()


def _fact(rng: Random, validation: bool) -> tuple[str, str]:
    kind = rng.randrange(4)
    if kind == 0:
        country, answer = rng.choice(_CAPITALS)
        prompt = rng.choice(
            (f"What is the capital of {country}?", f"Name the capital of {country}.")
        )
    elif kind == 1:
        word, answer = rng.choice(_ANTONYMS)
        prompt = rng.choice((f"What is the opposite of {word}?", f"Give an antonym for {word}."))
    elif kind == 2:
        before, answer = rng.choice(_NEXT)
        prompt = rng.choice((f"What comes after {before}?", f"Which comes next after {before}?"))
    else:
        prompt, answer = rng.choice(_FACTS)
    if validation:
        return "Give the shortest possible answer. " + prompt, answer
    suffix = " Use digits." if answer.isdigit() else " One word."
    return prompt + rng.choice(("", suffix, " Give only the answer.", " Be brief.")), answer


def _ordinary(rng: Random, family: str, validation: bool, *, small_operand: bool = False) -> Chat:
    if family == "ordinary_fact":
        prompt, answer = _fact(rng, validation)
        return [("user", prompt), ("assistant", answer)]
    if family == "ordinary_chat":
        prompt, answer = rng.choice(_PHRASES)
        if validation:
            prompt = "One quick question. " + prompt
        return [("user", prompt), ("assistant", answer)]
    name = rng.choice(_PEOPLE)
    item = rng.choice(_ITEMS)
    if family in {"ordinary_math", "ordinary_story"}:
        a, b = _operands(rng)
        # Story noun phrases stay plural.
        while (family == "ordinary_story" and min(a, b) == 1) or (
            small_operand and min(a, b) >= 10
        ):
            a, b = _operands(rng)
        adding = bool(rng.getrandbits(1))
        if not adding:
            a, b = max(a, b), min(a, b)
        answer = str(a + b if adding else a - b)
        if family == "ordinary_math":
            expression = f"{a} {'+' if adding else '-'} {b}"
            words = f"Add {a} and {b}" if adding else f"Subtract {b} from {a}"
            prompt = rng.choice(
                (
                    f"What is {expression}?",
                    f"{words} mentally.",
                    f"Compute {expression}.",
                    f"{expression} = ?",
                    f"Calculate {expression} in your head.",
                    f"{words} without using a tool.",
                )
            )
        else:
            action = f"gets {b} more" if adding else f"gives away {b}"
            first_person = f"get {b} more" if adding else f"give away {b}"
            prompt = rng.choice(
                (
                    f"{name} has {a} {item} and {action}. How many does {name} have now?",
                    f"I start with {a} {item}. I {first_person}. How many remain?",
                )
            )
        prompt += rng.choice(("", " Give just the number.", " Use digits.", " Answer briefly."))
    elif family == "ordinary_language":
        first, second, third = rng.sample(_TRAIN_NAMES if not validation else _VALID_NAMES, 3)
        prompt, answer = rng.choice(
            (
                (f"Write {first} in uppercase.", first.upper()),
                (f"Write {first.upper()} in lowercase.", first),
                (f"Repeat the word {first}.", first),
                (f"Give the middle word of {first}, {second}, {third}.", second),
                (
                    f"Reverse the order of these words. {first} {second} {third}",
                    f"{third} {second} {first}",
                ),
            )
        )
    else:
        a, b = _operands(rng)
        while a == b:
            a, b = _operands(rng)
        room = rng.choice(("kitchen", "study", "hallway", "garden", "attic", "porch"))
        prompt, answer = rng.choice(
            (
                (f"{name} left the {item} in the {room}. Where are the {item}?", room),
                (f"{name} found some {item} in the {room}. Who found the {item}?", name),
                (f"Which number is larger, {a} or {b}?", str(max(a, b))),
                (f"Which number is smaller, {a} or {b}?", str(min(a, b))),
            )
        )
    if validation:
        prompt = "Answer directly. " + prompt
    return [("user", prompt), ("assistant", answer)]


_STORY_NAMES = (
    _PEOPLE + "Nina Ben Kai Jade Rita Tess Leo Maya Theo Mila Luka Eli Clara Rosa".split()
)
_STORY_OBJECTS = _ITEMS + (
    "stamps tickets notebooks ribbons buttons postcards blocks magnets shells "
    "boxes candles folders beads tokens badges bookmarks toys posters".split()
)


def _pair_pools(validation: bool):
    """Split unordered pairs first so both operations and operand orders stay together."""
    pairs = [(a, b) for b, a in combinations(range(10, 100), 2) if _sum_allowed(a, b)]
    Random("goal010-math-partition").shuffle(pairs)
    pools = {"add_plain": [], "add_carry": [], "sub_plain": [], "sub_borrow": []}
    for i, (a, b) in enumerate(pairs):
        if (i % 10 == 0) != validation:
            continue
        carry = a + b >= 100 or a % 10 + b % 10 >= 10
        pools["add_carry" if carry else "add_plain"].append((a, b))
        pools["sub_borrow" if a % 10 < b % 10 else "sub_plain"].append((a, b))
    return pools


def _problem(rng, family, group, a, b, version):
    adding = group.startswith("add")
    if adding and rng.getrandbits(1):
        a, b = b, a
    if family == "ordinary_math":
        expr = f"{a} {'+' if adding else '-'} {b}"
        words = f"add {a} and {b}" if adding else f"subtract {b} from {a}"
        questions = (
            f"What is {expr}?",
            f"Compute {expr}.",
            f"Calculate {expr} mentally.",
            f"Work out {expr} in your head.",
            f"Can you solve {expr}?",
            f"What do you get for {expr}?",
            f"{expr} = ?",
            f"Please {words}.",
            f"{words.capitalize()} without using a tool.",
            f"What is {a} {'plus' if adding else 'minus'} {b}?",
            f"Find the {'sum' if adding else 'difference'} of {a} and {b}.",
            f"Do this in your head. {expr}.",
        )
    else:
        name = rng.choice(_STORY_NAMES)
        obj = rng.choice(_STORY_OBJECTS)
        change = f"gets {b} more" if adding else f"gives away {b}"
        move = f"adds {b} more" if adding else f"removes {b}"
        event = f"{b} more arrive" if adding else f"{b} are sold"
        action = f"buy {b} more" if adding else f"give away {b}"
        questions = (
            f"{name} has {a} {obj} and {change}. How many does {name} have now?",
            f"{name} starts with {a} {obj}, then {change}. How many {obj} are there now?",
            f"There are {a} {obj} in a box. {name} {move}. How many are in the box now?",
            f"A shop has {a} {obj}. Then {event}. How many {obj} are in stock?",
            f"I have {a} {obj}. If I {action}, how many will I have?",
            f"{name} has {a} {obj}. If {name} {change}, how many {obj} will {name} have?",
            f"I own {a} {obj} and {action}. How many {obj} do I own now?",
            f"On a shelf are {a} {obj}. {name} {move}. How many {obj} are on the shelf?",
        )
    suffixes = ("", " Answer with digits.", " Give just the number.", " Only give the result.")
    cycle, variant = divmod(version, len(questions))
    prompt = questions[variant] + suffixes[cycle % len(suffixes)]
    answer = str(a + b if adding else a - b)
    return Example(family=family, two_digit=group, chat=[("user", prompt), ("assistant", answer)])


def _balance_math(data: list[Example], rng: Random, fraction: float, validation: bool):
    # Replace only the two targeted families. The regular curriculum and
    # unrelated examples at the same seed stay byte-identical.
    pools = _pair_pools(validation)
    for family in ("ordinary_math", "ordinary_story"):
        indices = [i for i, row in enumerate(data) if row["family"] == family]
        rng.shuffle(indices)
        n = round(len(indices) * fraction)
        groups = list(pools)
        rng.shuffle(groups)
        remaining = {group: [] for group in pools}
        variants = {}
        for i, index in enumerate(indices[:n]):
            group = groups[i % len(groups)]
            deck = remaining[group]
            if not deck:
                deck.extend(pools[group])
                rng.shuffle(deck)
            a, b = deck.pop()
            # Exhaust the current pair deck before resampling, then rotate
            # phrasing on each subsequent visit to the same arithmetic task.
            key = group, a, b
            # 96 is divisible by both the 48 direct and 32 story variants.
            version = variants.setdefault(key, rng.randrange(96))
            variants[key] = version + 1
            data[index] = _problem(rng, family, group, a, b, version)
        for index in indices[n:]:
            data[index]["chat"] = _ordinary(rng, family, validation, small_operand=True)


def _mix(rng: Random, weights: dict[str, int], count: int) -> list[str]:
    block = [name for name, weight in weights.items() for _ in range(weight)]
    cycles, extra = divmod(count, len(block))
    return block * cycles + rng.sample(block, extra)


def rows(
    seed: int, count: int, *, ordinary: float = 0.35, validation: bool = False, two_digit: float = 0
) -> list[Example]:
    """Generate an exact rounded fraction of direct chats using a local RNG."""
    if type(seed) is not int or type(count) is not int or count < 0:
        raise ValueError("expected an integer seed and nonnegative integer count")
    if type(ordinary) not in (int, float) or not 0 <= ordinary <= 1:
        raise ValueError("ordinary must be a fraction in [0, 1]")
    if type(two_digit) not in (int, float) or not 0 <= two_digit <= 1:
        raise ValueError("two_digit must be a fraction in [0, 1]")
    if type(validation) is not bool:
        raise ValueError("expected a boolean validation flag")
    rng = Random(seed)
    direct = round(count * ordinary)
    families = _mix(rng, _ORDINARY, direct) + _mix(rng, _WORKSPACE, count - direct)
    rng.shuffle(families)
    output = []
    for family in families:
        sample = _ordinary if family in _ORDINARY else _workspace
        output.append(Example(family=family, chat=sample(rng, family, validation)))
    if two_digit:
        _balance_math(output, Random(f"math/{seed}"), two_digit, validation)
    return output


def training_chats(
    seed: int, count: int, *, ordinary: float = 0.35, two_digit: float = 0
) -> list[Chat]:
    return [row["chat"] for row in rows(seed, count, ordinary=ordinary, two_digit=two_digit)]
