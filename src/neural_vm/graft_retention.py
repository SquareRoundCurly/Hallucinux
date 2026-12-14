"""An optional synthetic curriculum for short answers and contextual language skills.

All non-numeric facts in the ordinary tasks come from the supplied conversation.
No evaluation prompts, model-generated text or external corpora enter this module.
"""

import re
from random import Random

from neural_vm.graft_data import (
    _TRAIN_NAMES,
    _VALID_NAMES,
    _WORKSPACE,
    Example,
    _add,
    _mix,
    _pair_pools,
    _problem,
    _read,
    _save,
    _workspace,
)

_WEIGHTS = {
    "ordinary_math": 20,
    "ordinary_story": 10,
    "ordinary_strategy": 10,
    "ordinary_copy": 10,
    "ordinary_sequence": 8,
    "ordinary_reading": 12,
    "ordinary_rule": 10,
    "ordinary_revision": 10,
    "ordinary_composition": 10,
}
_MATH = ("ordinary_math", "ordinary_story", "ordinary_strategy")
_NAMES = (
    "Cora Nina Jess Alex Dara Ben Ruby Kai Mina Sara Luis Chris Jean Pat Mal Lee Mika Sam "
    "Ada Isaac Ella Jack Zoe Dana Cody Gina Erin Kim Nia Theo Ravi Lila Hugo Petra".split(),
    "Ray Hana Luca Tess Jac Minae Leo Riya Yan Bella Molly Ty".split(),
)
_ITEMS = (
    "pen pencil key mug book ticket note jacket folder bag cap stamp box brush ruler "
    "glass camera map laptop parcel photo card case scarf coin watch basket wallet "
    "bottle bell candle phone chair cushion blanket plate".split(),
    "badge poster radio shirt backpack drum mirror bowl lamp present guitar letter".split(),
)
_PLACES = (
    "hall office store study lab gallery kitchen attic studio workshop lobby classroom "
    "garden theater library bakery garage cafeteria depot shed cabin market gym".split(),
    "museum station factory basement shop yard lounge hotel clinic arena".split(),
)
_COLORS = "red blue black white pink purple yellow green brown gray silver orange".split()


def _strategy(rng, group, a, b, validation):
    """Ask about an operation or a place value before asking for the full result."""
    add = group.startswith("add")
    answer = str(a + b if add else a - b)
    name = rng.choice(_NAMES[validation])
    word = rng.choice(_ITEMS[validation])
    expr = f"{a} {'+' if add else '-'} {b}"
    kind = rng.randrange(3)
    if kind == 0:
        action = f"adds {b} more" if add else f"uses {b} of them"
        prompt = (
            f"{name} has {a} tokens and {action}. To find how many tokens remain, "
            "should I add or subtract? Give one word."
        )
        reply = "add" if add else "subtract"
        follow = f"How many tokens does {name} have now? Give the number."
    elif kind == 1:
        purpose = "combined cost" if add else "difference in cost"
        prompt = (
            f"A {word} costs {a} credits and a notebook costs {b} credits. "
            f"Write the expression for their {purpose}, without evaluating it."
        )
        reply = expr
        follow = "Now evaluate the expression. Give only the integer."
    else:
        place = rng.choice(("ones", "tens"))
        prompt = f"In the result of {expr}, what is the {place} digit?"
        reply = answer.zfill(2)[-1 if place == "ones" else -2]
        follow = "Give the full result now."
    return [("user", prompt), ("assistant", reply), ("user", follow), ("assistant", answer)]


def _copy(rng, validation):
    first, second = rng.sample(_ITEMS[validation], 2)
    left, right = rng.sample(range(10000, 100000), 2)
    a, b = f"{first}-{left}", f"{second}-{right}"
    return rng.choice(
        (
            (f"Repeat {a} exactly, including the hyphen.", a),
            (f"The codes are {a} and {b}. Return the second code in uppercase.", b.upper()),
            (
                f"Take the numeric part of {a} and attach it to {second} with a hyphen.",
                f"{second}-{left}",
            ),
            (f"Write just the digits of {a} in reverse order.", str(left)[::-1]),
            (f"The old reference was {a}. The current one is {b}. Copy the current reference.", b),
            (
                f"Extract the two numbers in {a} and {b}. Separate them with a comma and a space.",
                f"{left}, {right}",
            ),
        )
    )


def _sequence(rng, validation):
    a, b, c = rng.sample(_ITEMS[validation], 3)
    words = f"{a}, {b}, {c}"
    return rng.choice(
        (
            (
                f"Sort {words} alphabetically. Separate words with spaces.",
                " ".join(sorted((a, b, c))),
            ),
            (f"Reverse the order of {words}. Use spaces between words.", f"{c} {b} {a}"),
            (f"Write {words} in uppercase, keeping the commas.", words.upper()),
            (f"Move the first word of {words} to the end. Use spaces.", f"{b} {c} {a}"),
            (f"Keep the first and last words of {words} and join them with a slash.", f"{a}/{c}"),
            (
                f"Remove repeated words from {a} {b} {a} {c} {b}. Keep the first occurrence.",
                f"{a} {b} {c}",
            ),
        )
    )


def _context(rng, family, validation):
    person, other = rng.sample(_NAMES[validation], 2)
    item, spare = rng.sample(_ITEMS[validation], 2)
    start, end = rng.sample(_PLACES[validation], 2)
    old, new = rng.sample(_COLORS, 2)
    if family == "ordinary_reading":
        story = (
            f"{person} put the {item} and the {spare} in the {start}. "
            f"{other} then moved only the {item} to the {end}."
        )
        question, answer = rng.choice(
            (
                (f"Where is the {item} now?", end),
                (f"Where is the {spare} now?", start),
                (f"Who first put the {spare} in the {start}?", person),
                (f"Who moved the {item} to the {end}?", other),
                (f"Which item stayed in the {start}?", spare),
                ("Which item changed locations?", item),
            )
        )
        return [("user", f"{story} {question} Give a single word."), ("assistant", answer)]
    if family == "ordinary_rule":
        match = bool(rng.getrandbits(1))
        actual = old if match else new
        prompt = (
            rng.choice(
                (
                    f"All {old} passes and no others grant entry to the {start}. "
                    f"{person} has a single {actual} pass. Does it grant entry?",
                    f"At the {start}, every {old} pass is accepted. All others are rejected. "
                    f"Will the {actual} pass that {person} brought work?",
                    f"Every pass to the {start} is valid exactly when it is {old}. "
                    f"{person} brought a pass that is {actual}. Is it valid?",
                )
            )
            + " Answer yes or no."
        )
        answer = "Yes" if match else "No"
        reason = (
            f"The pass is {old}, which is the required color."
            if match
            else f"The pass is {actual}, but the required color is {old}."
        )
        return [
            ("user", prompt),
            ("assistant", answer),
            ("user", "Why? Use one sentence."),
            ("assistant", reason),
        ]
    if family == "ordinary_revision":
        prompt = (
            f"{person} chose the {old} {item} and {other} chose the {new} {item}. "
            f"Which color did {person} choose? Give one word."
        )
        change, answer = rng.choice(
            (
                (f"They traded. Which color does {person} have now?", new),
                (f"They traded. Which color does {other} have now?", old),
                (
                    f"Correction. {person} chose {new} too. "
                    f"What color should I record for {person}?",
                    new,
                ),
                (
                    f"They kept their original choices. Which color should I record for {person}?",
                    old,
                ),
            )
        )
        return [("user", prompt), ("assistant", old), ("user", change), ("assistant", answer)]
    question, answer = rng.choice(
        (
            (
                f"Make this a yes or no question. {person} left the {item} in the {start}.",
                f"Did {person} leave the {item} in the {start}?",
            ),
            (
                f"Rewrite in the past tense. {person} brings the {old} {item} to the {end}.",
                f"{person} brought the {old} {item} to the {end}.",
            ),
            (
                f"Write a polite reminder to {person} to bring the {old} {item} to the {end}.",
                f"{person}, please remember to bring the {old} {item} to the {end}.",
            ),
            (
                f"Combine these sentences using 'and'. {person} packed the {item}. "
                f"{person} packed the {spare}.",
                f"{person} packed the {item} and the {spare}.",
            ),
            (
                f"Write a short thank-you to {other} for finding my {old} {item}.",
                f"Thank you for finding my {old} {item}, {other}!",
            ),
        )
    )
    return [("user", question), ("assistant", answer)]


def _language(rng, family, validation):
    if family in {"ordinary_copy", "ordinary_sequence"}:
        question, answer = (_copy if family == "ordinary_copy" else _sequence)(rng, validation)
        return [("user", question), ("assistant", answer)]
    return _context(rng, family, validation)


def _problems(rng, family, n, pools, validation):
    groups = list(pools)
    rng.shuffle(groups)
    decks = {group: [] for group in groups}
    starts = {}
    seen = set()
    for i in range(n):
        group = groups[i % len(groups)]
        if not decks[group]:
            decks[group] = rng.sample(pools[group], len(pools[group]))
        a, b = decks[group].pop()
        for _ in range(100):
            if family == "ordinary_strategy":
                chat = _strategy(rng, group, a, b, validation)
                row = Example(family=family, two_digit=group, chat=chat)
            else:
                # Rotate phrasings on repeated visits to the same pair.
                key = group, a, b
                version = starts.setdefault(key, rng.randrange(96))
                starts[key] = version + 1
                row = _problem(rng, family, group, a, b, version)
            prompt = row["chat"][0][1]
            if prompt not in seen:
                seen.add(prompt)
                yield row
                break
        else:
            raise ValueError(f"exhausted unique {family} prompts")


def _dialogue(rng, validation):
    """Two files, an interruption and optional outside writes between turns."""
    first, second = (
        "/tmp/" + name for name in rng.sample(_VALID_NAMES if validation else _TRAIN_NAMES, 2)
    )
    # Distinct values make stale reads visible. Three or more digits also
    # keep these expressions outside the held-out two-digit pair sets.
    a, b, fallback, replacement, hidden, later, ticket = rng.sample(range(100, 1_000_000), 7)
    turns = [[("user", f"Record {a} in {first}."), *_save(first, a)]]
    if rng.getrandbits(1):
        a = replacement
        turns.append([("user", f"Replace the contents of {first} with {a}."), *_save(first, a)])

    present = rng.getrandbits(1)
    question = f"Read {second} if available. If absent, save {fallback} there."
    check = _read(second, b if present else None)
    if present:
        check.append(("assistant", str(b)))
    else:
        b = fallback
        check.extend(_save(second, b))
    turns.append([("user", question), *check])

    if rng.getrandbits(1):
        first, second, a = second, first, b
    if rng.getrandbits(1):
        a = hidden
    turns.append(
        [
            ("user", f"Read {first} and copy that number to {second}."),
            *_read(first, a),
            *_save(second, a),
        ]
    )
    if rng.getrandbits(1):
        turns.append([("user", "Show the copy."), *_read(second, a), ("assistant", str(a))])

    # One direct turn between workspace requests, with an unrelated number.
    prompt = rng.choice(
        (
            f"Give just the digits of ticket T-{ticket}.",
            f"My label is B{ticket}. What is its numeric part?",
            f"Extract the number from tag {ticket}-K. Reply with digits only.",
        )
    )
    turns.insert(rng.randint(1, len(turns)), [("user", prompt), ("assistant", str(ticket))])
    value = later if rng.getrandbits(1) else a
    delta = rng.randint(1, 99)
    prompt = rng.choice(
        (
            f"Read the copy and add {delta} using expr.",
            f"Check {second} again and add {delta} in the shell.",
        )
    )
    turns.append([("user", prompt), *_read(second, value), *_add(value, delta)])
    if rng.getrandbits(1):
        turns.append(
            [("user", "Read the source file again."), *_read(first, a), ("assistant", str(a))]
        )
    return Example(
        family="dialogue_present" if present else "dialogue_missing",
        chat=[message for turn in turns for message in turn],
    )


def _route_pairs(data, rng, fraction):
    """Use matched instructions, changing just the requested calculation method."""
    plain = [
        i
        for i, row in enumerate(data)
        if row["family"] == "ordinary_math" and row["two_digit"].startswith("add")
    ]
    short = [
        i for i, row in enumerate(data) if not row["family"].startswith(("ordinary_", "dialogue_"))
    ]
    n = round(len(short) * fraction)
    if n > len(plain):
        raise ValueError("not enough ordinary additions to match the requested shell pairs")
    used = {row["chat"][0][1] for row in data}
    for i, j in zip(rng.sample(plain, n), rng.sample(short, n), strict=True):
        a, b = map(int, re.findall(r"\d+", data[i]["chat"][0][1]))
        for _ in range(100):
            task = rng.choice(
                (
                    f"Add {a} and {b}",
                    f"Compute {a} + {b}",
                    f"Find the sum of {a} and {b}",
                    f"Calculate {a} plus {b}",
                    f"Work out {a} + {b}",
                )
            )
            direct, shell = rng.choice(
                (
                    ("in your head", "in the shell"),
                    ("mentally", "using Linux"),
                    ("without a tool", "using the shell"),
                    ("directly", "with expr"),
                )
            )
            left, right = (f"{task} {method}. Return the number." for method in (direct, shell))
            if left not in used and right not in used:
                used.update((left, right))
                data[i] = Example(
                    family="ordinary_paired",
                    two_digit=data[i]["two_digit"],
                    chat=[("user", left), ("assistant", str(a + b))],
                )
                data[j] = Example(family="shell_paired", chat=[("user", right), *_add(a, b)])
                break
        else:
            raise ValueError("exhausted distinct route prompts")


def retention_rows(
    seed: int, count: int, *, ordinary=0.75, validation=False, dialogues=0, route_pairs=0
) -> list[Example]:
    """Keep distinct ordinary openings and partition two-digit pairs before expansion."""
    if type(seed) is not int or type(count) is not int or count < 1:
        raise ValueError("expected an integer seed and a positive count")
    if type(ordinary) not in (int, float) or not 0 <= ordinary <= 1:
        raise ValueError("ordinary must be a fraction in [0, 1]")
    if type(dialogues) not in (int, float) or not 0 <= dialogues <= 1:
        raise ValueError("dialogues must be a fraction in [0, 1]")
    if type(route_pairs) not in (int, float) or not 0 <= route_pairs <= 1:
        raise ValueError("route_pairs must be a fraction in [0, 1]")
    if type(validation) is not bool:
        raise ValueError("expected a boolean validation flag")
    rng = Random(seed)
    direct = round(count * ordinary)
    tasks = _mix(rng, _WEIGHTS, direct)
    pools = _pair_pools(validation)
    result = []
    for family in _MATH:
        result.extend(_problems(rng, family, tasks.count(family), pools, validation))
    openings = {row["chat"][0][1] for row in result}
    for family in tasks:
        if family in _MATH:
            continue
        for _ in range(100):
            chat = _language(rng, family, validation)
            if chat[0][1] not in openings:
                openings.add(chat[0][1])
                result.append(Example(family=family, chat=chat))
                break
        else:
            raise ValueError(f"exhausted unique {family} prompts")

    # Keep held-out direct operand pairs out of shell expression examples too.
    allowed = set(pools["add_plain"]) | set(pools["add_carry"])
    for family in _mix(rng, _WORKSPACE, count - direct):
        while True:
            chat = _workspace(rng, family, validation)
            matches = [re.fullmatch(r"linux\nexpr (\d\d) \+ (\d\d)", text) for _, text in chat]
            if all(
                tuple(sorted(map(int, m.groups()), reverse=True)) in allowed for m in matches if m
            ):
                result.append(Example(family=family, chat=chat))
                break
    if dialogues:
        # A separate RNG preserves the order and bytes of all unmodified rows.
        extra = Random(f"dialogues/{seed}")
        for i in extra.sample(range(direct, count), round((count - direct) * dialogues)):
            result[i] = _dialogue(extra, validation)
    if route_pairs:
        _route_pairs(result, Random(f"route/{seed}"), route_pairs)
    rng.shuffle(result)
    return result
