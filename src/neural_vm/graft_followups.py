"""Optional Goal 012 second-stage supervision for changed reads and follow-up edits."""

from itertools import groupby
from random import Random

from neural_vm.graft_data import _mix
from neural_vm.graft_reasoning import (
    _CHALLENGES,
    _ORDINALS,
    _VOCAB,
    _contents,
    _count,
    _join,
    _List,
    _ordinary,
)
from neural_vm.graft_reasoning import rows as reasoning_rows
from neural_vm.graft_workflows import Workflow

# Each category supplies path stems and items. Keep compounds and less familiar
# spellings to exercise copying across punctuation, spaces and newlines.
_THEMES = {
    "train": [
        (
            "produce vegetables groceries orchard farmersmarket",
            "artichoke cauliflower zucchini potatoes cucumber blueberries asparagus "
            "chickpeas grapes lettuce celery carrots parsnip rosemary cabbage "
            "tangerine mushrooms strawberries cinnamon pepper onions nectarines",
        ),
        (
            "travel luggage packing backpack excursions",
            "toothbrush passport charger sunglasses suitcase tickets headphones cardigan "
            "sandals shampoo umbrella raincoat flashlight binoculars compass blanket "
            "sunscreen handkerchief notebook shoelaces wallet adapter jacket",
        ),
        (
            "supplies stationery classroom painting workshop",
            "highlighter scissors envelopes pencils eraser stapler calendar folders "
            "paintbrush crayons staples labels binder calculator markers chalkboard "
            "clipboard notepad watercolors stencils ribbons postcards",
        ),
        (
            "instruments rehearsal orchestra festival music",
            "violin trumpet piano guitar flute drums cello clarinet keyboard "
            "saxophone ukulele cymbals xylophone accordion harp oboe banjo recorder "
            "tambourine mandolin harmonica trombone",
        ),
        (
            "zoo wildlife safari aquarium birdwatching",
            "penguin cheetah rabbit seagull dolphin shark turtle raccoon jaguar "
            "beaver tiger zebra elephant octopus orangutan fox pelican kangaroo "
            "alligator butterfly ladybug salamander",
        ),
        (
            "tools repairs garage toolbox assembly",
            "screwdriver wrench hammer ladder spanner pliers hacksaw spade "
            "crowbar level calipers screws bolts sandpaper handrail nails "
            "shovel drill hinges socket clamps goggles",
        ),
    ],
    "dev": [
        (
            "playground athletics tournament stadium",
            "basketball volleyball tennis badminton racket helmet sneakers trampoline "
            "skates hockey paddles baseball jersey whistle rugby",
        ),
        (
            "shelving furniture apartment bedroom",
            "sofa bookcase pillow armchair cushion table chair dresser lampshade "
            "cupboard ottoman mattress curtain handles",
        ),
    ],
}
_SUFFIXES = {"train": ("list", "notes", "log", "box", "plan"), "dev": ("bag", "record", "data")}

# Changes after the first read are simulated only in the second member of a pair.
_PAIRS = {"reverse": 10, "items": 2, "lines": 2, "contents": 1}
_TASKS = {"replace": 6, "join": 4, "position": 5, "create": 2, "read": 2, "count": 2}


def _case(rng, split, size):
    names, items = rng.choice(_THEMES[split])
    name = rng.choice(names.split())
    if rng.randrange(3) == 0:
        name += rng.choice(_SUFFIXES[split])
    path = "/tmp/" + name
    title = path if rng.randrange(4) else f"my {name} list"
    # Also mix short and multi-token words within the same observation.
    words = items.split()
    if rng.randrange(2):
        words += _VOCAB[split][1].split()
    spare, *values = rng.sample(words, size + 1)
    return _List(path, title, values, spare)


def _layout(rng, words, *, multiline=False):
    """Mix fully horizontal, vertical and ragged arrangements."""
    n = len(words)
    lines = rng.choice((2, 2, rng.randint(2, n), n, 2 if multiline else 1))
    breaks = set(rng.sample(range(1, n), lines - 1))
    return words[0] + "".join(
        ("\n" if i in breaks else " ") + w for i, w in enumerate(words[1:], 1)
    )


def _position(rng, title, index):
    if index < 0:
        ordinal = _ORDINALS[-index - 1]
        return rng.choice(
            (
                f"Give me the {ordinal} entry from the end of {title}.",
                f"What is the {ordinal} item on {title} from the back?",
                f"Counting from the end, which item comes {ordinal} in {title}?",
                f"What's the {ordinal} from the last in {title}?",
                f"Which is the {ordinal} to last item in {title}?"
                if index < -1
                else f"What's last in {title}?",
            )
        )
    ordinal = _ORDINALS[index]
    return rng.choice(
        (
            f"Which is the {ordinal} item in {title}?",
            f"Read just the {ordinal} entry of {title}.",
            f"What's at position {index + 1} in {title}?",
        )
    )


def _challenge(rng, task, kind):
    old = _layout(rng, task.words)
    new = old + "\n" + task.spare
    if kind == "reverse":
        index = -rng.choice(
            (2, 2, rng.randint(1, len(task.words)), rng.randint(1, len(task.words)))
        )
        prompt = _position(rng, task.title, index)
        first, changed = old.split()[index], new.split()[index]
    elif kind == "items":
        prompt = _count(rng, task.title)
        first, changed = str(len(old.split())), str(len(new.split()))
    elif kind == "lines":
        prompt = f"How many lines does {task.title} have?"
        first, changed = str(len(old.splitlines())), str(len(new.splitlines()))
    else:
        prompt = _contents(rng, task.title)
        first, changed = old, new
    retry = rng.choice(
        (
            *_CHALLENGES,
            "Check once more, please.",
            "Could you read it again and make sure?",
            "I might have changed that. Double check your answer.",
            "That doesn't look right, retry.",
        )
    )
    chat = task.read(prompt, old, first)
    return [
        chat + task.read(retry, text, answer) for text, answer in ((old, first), (new, changed))
    ]


def _detour(rng, split):
    # Avoid introducing another list in the middle of a reference to "it".
    while True:
        chat = _ordinary(rng, split)
        if not chat[0][1].startswith(("How many words", "In the phrase")):
            return chat


def _replace(rng, split, task):
    old = " ".join(task.words)
    position = rng.randrange(len(task.words))
    previous = task.words[position]
    words = task.words.copy()
    words[position] = task.spare
    new = " ".join(words)
    prompt = _position(rng, task.title, position)
    chat = task.read(prompt, old, previous)
    before = rng.randrange(2)
    if before:
        chat += _detour(rng, split)
    target = rng.choice((task.path, task.title, "the list"))
    request = rng.choice(
        (
            f"Replace {previous} with {task.spare} in {target}.",
            f"In {target}, change {previous} to {task.spare}.",
            f"Swap out {previous} for {task.spare} on {target}.",
        )
    )
    chat += task.edit(request, old, new)
    if not before:
        chat += _detour(rng, split)
    # Sometimes the follow-up asks for an unaffected item.
    index = rng.choice((position, position, rng.randrange(len(words))))
    ordinal = _ORDINALS[index]
    followup = rng.choice(
        (
            f"What's the {ordinal} item now?",
            f"And which item is {ordinal} on the list now?",
            f"Tell me the {ordinal} entry after the edit.",
            _position(rng, task.path, index),
        )
    )
    return chat + task.read(followup, new, words[index])


def _join_and_check(rng, task):
    old = _layout(rng, task.words, multiline=True)
    flat = " ".join(task.words)
    chat = task.read(_contents(rng, task.title), old)
    if rng.randrange(2):
        chat += task.read(_count(rng, "the list"), old, str(len(task.words)))
    request = rng.choice(
        (_join(rng, task.title), "Remove those line breaks.", "Put everything on a single line.")
    )
    chat += task.edit(request, old, flat)
    if rng.randrange(2):
        repeat = rng.choice(
            ("Make it one line, please.", "Join those lines again.", _join(rng, task.path))
        )
        return chat + task.read(repeat, flat, "Already on one line.")
    return chat + task.read(rng.choice(("Show it again.", "Read it back.")), flat)


def _single(rng, split, task, kind):
    if kind == "join":
        return _join_and_check(rng, task)
    if kind == "replace":
        return _replace(rng, split, task)
    if kind == "create":
        return task.create(rng, task.words)
    current = _layout(rng, task.words)
    if kind == "read":
        return task.read(_contents(rng, task.title), current)
    if kind == "count":
        return task.read(_count(rng, task.title), current, str(len(task.words)))
    index = rng.randrange(len(task.words))
    if rng.randrange(2):
        index -= len(task.words)
    return task.read(_position(rng, task.title, index), current, task.words[index])


def rows(seed: int, count: int, *, split: str = "train"):
    """Mix fresh one-line changes and interrupted edits with the original curriculum."""
    if type(seed) is not int or type(count) is not int or count < 1:
        raise ValueError("expected an integer seed and positive count")
    if split not in _THEMES:
        raise ValueError("expected train or dev")
    rng = Random(f"followups-{split}-{seed}")
    regular = count // 4
    pairs = count // 6
    groups = []
    if regular:
        previous = reasoning_rows(seed, regular, split=split)
        # Keep each adjacent counterfactual pair together when shuffling.
        for _, group in groupby(previous, key=lambda row: row.get("pair", object())):
            groups.append(list(group))
    for i, kind in enumerate(_mix(rng, _PAIRS, pairs)):
        task = _case(rng, split, rng.randint(2, 6))
        groups.append(
            [
                Workflow(family=f"extra_{kind}_pair", chat=chat, pair=f"extra-{split}-{seed}-{i}")
                for chat in _challenge(rng, task, kind)
            ]
        )
    for kind in _mix(rng, _TASKS, count - regular - 2 * pairs):
        task = _case(rng, split, rng.randint(2, 7))
        groups.append([Workflow(family=f"extra_{kind}", chat=_single(rng, split, task, kind))])
    rng.shuffle(groups)
    for group in groups:
        yield from group
