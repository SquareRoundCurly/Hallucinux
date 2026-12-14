"""Goal 012 synthetic supervision. No runtime decisions or live guest observations."""

import re
from dataclasses import dataclass
from random import Random

from neural_vm.graft_curriculum import Chat
from neural_vm.graft_data import _mix
from neural_vm.graft_workflows import Workflow, _turn

# Reserve the four regression items and the exact dialogue. The familiar /tmp/shopping
# convention occurs in training, while validation and test use unrelated list names.
_VOCAB = {
    "train": (
        "shopping grocery pantry school snack office market dinner store desk lunch kitchen",
        "rice oats bun tea peas corn pear beans soup pasta ham tuna salt soda apple plum "
        "onion rolls cream mango lemon honey kale salad sauce sugar pie lime chips pen pad "
        "pins paper tape clips glue ruler ink notes paint pens tags cards wire file string "
        "brush yarn bags chalk pin tacks wood foil felt cord",
        ("Italy", "Rome", "Japan", "Tokyo", "Spain", "Madrid", "Germany", "Berlin"),
        ("Hi!", "Hello friend!", "Good morning.", "hey", "Hello there", "Hi again.", "hi there"),
    ),
    "dev": (
        "brunch craft project suitcase treats",
        "rye coffee bacon fish wool soap water cap silk key spice gloves hat tie bean",
        ("Portugal", "Lisbon", "Poland", "Warsaw"),
        ("Morning!", "Hey there."),
    ),
    "test": (
        "dining weekly picnic bakery garden",
        "juice dates sugarcane lemons peach fork mug coat purse skirt scarf card apron coin",
        ("Norway", "Oslo", "Canada", "Ottawa"),
        ("Good afternoon!", "Howdy!"),
    ),
}

# Counts are weights per independent conversation. Pairs form a separate stratum.
_FAMILIES = {
    "ordinary_chat": 9,
    "create": 5,
    "append": 3,
    "contents": 5,
    "position": 11,
    "reverse": 13,
    "count": 7,
    "line_count": 2,
    "contains": 5,
    "missing": 3,
    "absent_position": 2,
    "join": 6,
    "noop": 4,
    "replace": 5,
    "remove": 3,
    "challenge": 5,
    "notice": 4,
    "history": 5,
    "dialogue": 4,
}
_PAIRS = {"item_pair": 4, "count_pair": 2, "join_pair": 2, "verify_pair": 2, "challenge_pair": 2}
_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh")
_CHALLENGES = (
    "that sounds wrong, check our list again",
    "I don't think that's right. Can you look again?",
    "Are you sure? Please recheck the file.",
    "That seems incorrect. Revisit the list and make sure.",
    "check again, I think you made a mistake",
    "Please verify your answer against the list.",
)
_NOTICES = (
    "There's a line break in there!",
    "Look, the list has a linebreak.",
    "there is a newline there",
    "Did you notice the line break?",
    "One of them is on the next line!",
)


def _ordinary(rng, split):
    _, items, capitals, greetings = _VOCAB[split]
    # Explicit, in-message lists call for no filesystem access.
    if rng.randrange(6) == 0:
        choices = rng.sample(items.split(), rng.randint(2, 5))
        n = len(choices)
        if rng.randrange(2):
            prompt = f"How many words are here? {' '.join(choices)}"
            return _turn(prompt, answer=str(n))
        prompt = f"In the phrase '{' '.join(choices)}', what is the last word?"
        return _turn(prompt, answer=choices[-1])
    if rng.randrange(2):
        return _turn(rng.choice(greetings), answer="Hello! How can I help?")
    i = 2 * rng.randrange(len(capitals) // 2)
    country, capital = capitals[i : i + 2]
    question = rng.choice(
        ("What is the capital of {}?", "what's the capital of {}?", "Which city is {}'s capital?")
    ).format(country)
    return _turn(question, answer=f"The capital of {country} is {capital}.")


@dataclass(frozen=True)
class _List:
    path: str
    title: str
    words: list[str]
    spare: str

    def read(self, question, text, answer=None):
        return _turn(question, ("cat " + self.path, text), answer=answer)

    def save(self, request, text, *, append=False):
        operator = ">>" if append else ">"
        return _turn(request, (f"echo {text} {operator} {self.path}", ""), answer="Saved.")

    def edit(self, request, old, updated, *, observed=None):
        check = updated if observed is None else observed
        return _turn(
            request,
            ("cat " + self.path, old),
            (f"echo {updated} > {self.path}", ""),
            ("cat " + self.path, check),
            answer="Saved." if check == updated else "Verification failed.",
        )

    def create(self, rng, words):
        values = ", ".join(words[:-1]) + rng.choice((" and ", ", and ")) + words[-1]
        request = rng.choice(
            (
                f"Create {self.title} containing {values}.",
                f"Start {self.title} with {values}.",
                f"Make {self.title} with {', '.join(words)}.",
            )
        )
        return self.save(request, " ".join(words))

    def append(self, rng, title):
        word = self.words[-1]
        request = rng.choice(
            (f"Add {word} to {title}.", f"Append {word} to {title}.", f"Put {word} on {title}.")
        )
        return self.save(request, word, append=True)


def _layout(rng, words, *, multiline=False):
    """Space-delimited items can cross any number of console lines."""
    style = rng.randrange(1 if multiline else 0, 5)
    if style == 0:
        return " ".join(words)
    if style == 1:
        return "\n".join(words)
    cut = rng.randint(1, len(words) - 1) if style == 2 else len(words) - 1
    return " ".join(words[:cut]) + "\n" + " ".join(words[cut:])


def _position(rng, title, size, reverse):
    # Include ambiguous colloquial phrasings alongside precise counting directions.
    n = rng.choice([1, 2, 2, *range(1, size + 1)])
    word = _ORDINALS[n - 1]
    if reverse:
        prompt = rng.choice(
            (
                f"What is the {word} item from the end of {title}?",
                f"Which item is {word} from last on {title}?",
                f"remind me of the {word} item on {title} from the last",
                f"Counting backwards, what's the {word} entry in {title}?",
                f"Tell me the {word} item in {title} counting from the end.",
                f"What is the {word} to last item on {title}?"
                if n > 1
                else f"What's last on {title}?",
            )
        )
        return prompt, -n
    return rng.choice(
        (
            f"What's the {word} item on {title}?",
            f"Which entry is {word} in {title}?",
            f"Tell me item number {n} in {title}.",
            f"remind me of the {word} item from the start of {title}",
        )
    ), n - 1


def _count(rng, title):
    return rng.choice(
        (
            f"How many items are in {title}?",
            f"Count the items on {title}.",
            f"How many entries does {title} have?",
            f"What's the total number of items on {title}?",
        )
    )


def _contents(rng, title):
    return rng.choice(
        (f"What's on {title} now?", f"Show {title}.", f"Read {title}.", f"whats on {title} now?")
    )


def _join(rng, title, last=None):
    requests = [
        f"Put {title} on one line.",
        f"Join all lines of {title} with spaces.",
        f"Remove the line breaks in {title}.",
        f"make {title} a single line",
    ]
    if last:
        requests += [
            f"Remove the line break before {last} in {title}.",
            f"remove the linebreak before {last} on {title}",
            f"Get rid of the newline in {title}.",
        ]
    return rng.choice(requests)


def _history(rng, split, task, family):
    """Follow a previous list across conversational detours and changed guest state."""
    before = " ".join(task.words[:-1])
    old = before + "\n" + task.words[-1]
    target = rng.choice(
        (task.path, "our list", "my list", "the list", "our " + task.path[5:] + " list")
    )
    if family in ("challenge", "challenge_pair", "notice") and rng.randrange(2):
        chat = task.read(_contents(rng, task.title), old)
    else:
        chat = task.create(rng, task.words[:-1])
        if rng.randrange(2):
            chat += _ordinary(rng, split)
            if family == "dialogue" and rng.randrange(2):
                chat += _ordinary(rng, split)
        if family == "dialogue" or rng.randrange(3) == 0:
            chat += task.read(_contents(rng, target), before)
        chat += task.append(rng, target)
        if rng.randrange(2):
            chat += _ordinary(rng, split)

    if family == "history":
        if rng.randrange(2):
            return [chat + task.read(_contents(rng, target), old)]
        return [chat + task.read(_count(rng, target), old, str(len(task.words)))]

    if family != "notice":
        question, i = _position(rng, target, len(task.words), rng.randrange(3) != 0)
        chat += task.read(question, old, task.words[i])
        retry = rng.choice(_CHALLENGES)
        if family == "challenge_pair":
            changed = task.words.copy()
            changed[i] = task.spare
            new = " ".join(changed[:-1]) + "\n" + changed[-1]
            return [
                chat + task.read(retry, old, task.words[i]),
                chat + task.read(retry, new, task.spare),
            ]
        chat += task.read(retry, old, task.words[i])
        if family == "challenge":
            return [chat]

    last = task.words[-1]
    chat += task.read(rng.choice(_NOTICES), old, f"There is a line break before {last}.")
    if family == "notice":
        return [chat]
    request = rng.choice(("remove that line break", "join those lines", _join(rng, target, last)))
    new = " ".join(task.words)
    chat += task.edit(request, old, new)
    chat += task.read(_join(rng, target, last), new, "Already on one line.")
    return [chat]


def _examples(rng, split, family) -> list[Chat]:
    if family == "ordinary_chat":
        return [_ordinary(rng, split)]
    names, items, _, _ = _VOCAB[split]
    name = rng.choice(names.split())
    if split == "train" and rng.randrange(4) == 0:
        name = "shopping"
    path = "/tmp/" + name
    article = "an" if name[0] in "aeiou" else "a"
    if rng.randrange(2):
        title = path
    elif family in ("create", "history", "dialogue", "notice", "challenge", "challenge_pair"):
        title = rng.choice((article, "my", "our")) + " " + name + " list"
    else:
        title = rng.choice(("the", "my", "our")) + " " + name + " list"
    n = (
        rng.choice((3, 4, 4, 5))
        if family.startswith(("history", "dialogue", "challenge", "notice"))
        else rng.randint(2, 6)
    )
    spare, *words = rng.sample(items.split(), n + 1)
    task = _List(path, title, words, spare)
    flat = " ".join(words)
    visible = _layout(rng, words)

    if family == "create":
        return [task.create(rng, words)]
    if family == "append":
        return [task.append(rng, title)]
    if family in ("history", "dialogue", "challenge", "challenge_pair", "notice"):
        return _history(rng, split, task, family)
    if family == "contents":
        return [task.read(_contents(rng, title), visible)]
    if family in ("position", "reverse", "item_pair"):
        reverse = family == "reverse" or (family == "item_pair" and rng.randrange(2))
        question, index = _position(rng, title, n, reverse)
        original = task.read(question, visible, words[index])
        if family == "item_pair":
            changed = re.sub(rf"\b{words[index]}\b", spare, visible)
            return [original, task.read(question, changed, spare)]
        return [original]
    if family in ("count", "count_pair"):
        question = _count(rng, title)
        original = task.read(question, visible, str(n))
        if family == "count_pair":
            return [original, task.read(question, visible + "\n" + spare, str(n + 1))]
        return [original]
    if family == "line_count":
        return [
            task.read(f"How many lines are in {title}?", visible, str(len(visible.splitlines())))
        ]
    if family == "contains":
        word = rng.choice((spare, rng.choice(words)))
        question = rng.choice((f"Is {word} on {title}?", f"Does {title} contain {word}?"))
        return [task.read(question, visible, "Yes." if word in words else "No.")]
    if family == "absent_position":
        question = f"What is the {_ORDINALS[n]} item on {title}?"
        return [task.read(question, visible, "No such item.")]
    if family == "missing":
        question = rng.choice((_contents(rng, title), _count(rng, title), _join(rng, title)))
        return [
            task.read(question, f"cat: can't open '{path}': No such file or directory", "Missing.")
        ]
    if family in ("join", "noop", "join_pair", "verify_pair"):
        old = _layout(rng, words, multiline=True)
        request = _join(
            rng,
            title,
            words[-1] if old.endswith("\n" + words[-1]) and old.count("\n") == 1 else None,
        )
        if family == "noop":
            return [task.read(request, flat, "Already on one line.")]
        original = task.edit(request, old, flat)
        if family == "join_pair":
            return [original, task.read(request, flat, "Already on one line.")]
        if family == "verify_pair":
            return [
                original,
                task.edit(request, old, flat, observed=rng.choice((old, flat + " " + spare))),
            ]
        return [original]
    if family in ("remove", "replace"):
        updated = words.copy()
        i = rng.randrange(n)
        if family == "remove":
            request = f"Remove {updated.pop(i)} from {title}"
        else:
            request = f"Replace {words[i]} with {spare} in {title}"
            updated[i] = spare
        if "\n" in visible:
            request += rng.choice(
                (" and put all items on one line", " and keep the result on a single line")
            )
        return [task.edit(request + ".", visible, " ".join(updated))]
    raise ValueError(f"unknown reasoning task {family}")


def rows(seed: int, count: int, *, split: str = "train"):
    """Generate an exact number of chats, including adjacent counterfactual pairs."""
    if type(seed) is not int or type(count) is not int or count < 1:
        raise ValueError("expected an integer seed and positive count")
    if split not in _VOCAB:
        raise ValueError("expected train, dev or test")
    rng = Random(f"goal012-{split}-{seed}")
    pairs = count // 8
    tasks = _mix(rng, _FAMILIES, count - 2 * pairs) + _mix(rng, _PAIRS, pairs)
    rng.shuffle(tasks)
    for i, family in enumerate(tasks):
        for chat in _examples(rng, split, family):
            row = Workflow(family=family, chat=chat)
            if family in _PAIRS:
                row["pair"] = f"{split}-{seed}-{i}"
            yield row
