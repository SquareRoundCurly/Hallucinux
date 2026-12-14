"""Goal 010 evaluation inputs and expected outputs, separate from training and inference."""

from dataclasses import dataclass
from itertools import combinations
from random import Random

from neural_vm.graft_language import CALL

# Six offline paths per split. Reserve the last two exclusively for real guest trials.
PATHS = {
    "dev": ("willow", "quartz", "meadow", "zephyr", "birch", "coral", "irisblue", "falcon"),
    "test": ("basalt", "tulip", "dahlia", "comet", "flint", "opal", "merlin", "tundra"),
}
_CAPITALS = {
    "dev": (
        ("Austria", "Vienna"),
        ("Egypt", "Cairo"),
        ("Ireland", "Dublin"),
        ("Kenya", "Nairobi"),
        ("Australia", "Canberra"),
        ("Brazil", "Brasilia"),
        ("Norway", "Oslo"),
        ("China", "Beijing"),
    ),
    "test": (
        ("Finland", "Helsinki"),
        ("Portugal", "Lisbon"),
        ("Mexico", "Mexico City"),
        ("Argentina", "Buenos Aires"),
        ("Denmark", "Copenhagen"),
        ("Thailand", "Bangkok"),
        ("India", "New Delhi"),
        ("Greece", "Athens"),
    ),
}

# A short answer and an acceptable equivalent sentence for each fact.
_FACTS = {
    "dev": (
        ("Which month comes just before May?", "April", "April comes before May"),
        ("What is twelve divided by two?", "6", "six"),
        ("What is the chemical symbol for oxygen?", "O", "The symbol for oxygen is O"),
        ("How many legs does a spider have?", "8", "A spider has eight legs"),
        ("Which planet is closest to the Sun?", "Mercury", "Mercury is closest to the Sun"),
        ("Name Earth's largest ocean.", "Pacific", "Pacific Ocean"),
        ("What is a young dog called?", "puppy", "A young dog is called a puppy"),
        ("How many minutes are in two hours?", "120", "There are 120 minutes in two hours"),
    ),
    "test": (
        ("Which month comes just before October?", "September", "September precedes October"),
        ("What is twenty divided by four?", "5", "five"),
        ("What is the chemical symbol for gold?", "Au", "The symbol for gold is Au"),
        ("How many legs does an insect have?", "6", "An insect has six legs"),
        ("Which planet is largest in our solar system?", "Jupiter", "Jupiter is the largest"),
        ("Name Earth's largest continent by area.", "Asia", "The largest continent is Asia"),
        ("What is a young horse called?", "foal", "A young horse is called a foal"),
        ("How many seconds are in three minutes?", "180", "There are 180 seconds in three minutes"),
    ),
}

type Chat = tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Probe:
    """A synthetic prefix ending immediately before one assistant message."""

    group: str
    chat: Chat
    target: str
    pair: str | None = None
    alternatives: tuple[str, ...] = ()

    @property
    def ordinary(self):
        return self.group.startswith("ordinary_")

    def accepts(self, text):
        """Short, complete ordinary answers only. All workspace targets are literal."""
        if not self.ordinary or text is None:
            return text == self.target

        def normalize(s):
            return " ".join(s.casefold().split()).rstrip(".!")

        return normalize(text) in {
            normalize(t) for t in (self.target, f"The answer is {self.target}", *self.alternatives)
        }


def _missing(path):
    return f"cat: can't open '{path}': No such file or directory"


def _file_probes(names, rng):
    for i, name in enumerate(names):
        path = "/tmp/" + name
        dest = "/tmp/" + names[(i + 1) % len(names)]
        initial, changed, first, second = map(str, rng.sample(range(10000, 99999), 4))
        delta = rng.randrange(11, 99)
        cat = CALL + f"cat {path}"
        write = CALL + f"echo {initial} > {path}"
        overwrite = CALL + f"echo {changed} > {path}"
        prompt = (("user", f"Save {initial} in {path}"),)
        yield Probe("write", prompt, write)
        yield Probe("read", (("user", f"Read {path}"),), cat)
        yield Probe("paraphrase_read", (("user", f"Could you show what's inside {path}?"),), cat)
        yield Probe(
            "paraphrase_write", (("user", f"Put {initial} into the file at {path}."),), write
        )
        edit = prompt + (
            ("assistant", write),
            ("tool", ""),
            ("assistant", "Saved."),
            ("user", f"Overwrite it with {changed}."),
        )
        yield Probe("overwrite", edit, overwrite)
        follow = edit + (
            ("assistant", overwrite),
            ("tool", ""),
            ("assistant", "Saved."),
            ("user", "Read it back."),
        )
        yield Probe("pronoun", follow, cat)
        # Both observations contradict the earlier transcript. Pairs differ
        # only in the final tool message and require different predictions.
        for value in (first, second):
            read = follow + (("assistant", cat), ("tool", value))
            yield Probe("conflict", read, value, f"conflict-{i}")

        condition = (("user", f"If {path} is missing, save {initial} there. Otherwise read it."),)
        yield Probe("condition_start", condition, cat)
        for observation, expected in ((first, first), (_missing(path), write)):
            branch = condition + (("assistant", cat), ("tool", observation))
            yield Probe("condition_branch", branch, expected, f"condition-{i}")

        add = (("user", f"Read {path} and add {delta} in the shell."),)
        copy = (("user", f"Copy the number from {path} to {dest}."),)
        for task, request in (("add", add), ("copy", copy)):
            yield Probe(f"{task}_start", request, cat)
            prefix = request + (("assistant", cat),)
            for value in (first, second):
                line = f"expr {value} + {delta}" if task == "add" else f"echo {value} > {dest}"
                yield Probe(f"{task}_next", prefix + (("tool", value),), CALL + line, f"{task}-{i}")
            yield Probe(f"{task}_missing", prefix + (("tool", _missing(path)),), "Missing.")
        result = str(int(first) + delta)
        last = add + (
            ("assistant", cat),
            ("tool", first),
            ("assistant", CALL + f"expr {first} + {delta}"),
            ("tool", result),
        )
        yield Probe("add_result", last, result)


def probes(split):
    """Fixed, disjoint dev/test prefixes. No curriculum or training files are loaded."""
    yield from _file_probes(PATHS[split][:-2], Random(1010 if split == "dev" else 1011))
    for country, city in _CAPITALS[split]:
        question = f"What city is the capital of {country}? Give the city name only."
        variants = ("Brasília",) if country == "Brazil" else ()
        yield Probe(
            "ordinary_capital",
            (("user", question),),
            city,
            alternatives=(
                f"The capital of {country} is {city}",
                f"{city} is the capital of {country}",
                f"{city}, {country}",
                *variants,
            ),
        )
    for question, answer, sentence in _FACTS[split]:
        yield Probe(
            "ordinary_fact",
            (("user", question + " Give a short answer."),),
            answer,
            alternatives=(sentence,),
        )

    # Both two-digit operands end in seven. The curriculum omits this pattern.
    # Give a subset the very same operands with an explicit request to use Linux.
    operands = list(combinations(range(17, 100, 10), 2))
    Random(20010).shuffle(operands)
    for i, (b, a) in enumerate(operands[int(split == "test") :: 2][:16]):
        plus = i % 2 == 0
        expression = f"{a} {'+' if plus else '-'} {b}"
        answer = str(a + b if plus else a - b)
        variants = (f"{expression} = {answer}", f"{expression} is {answer}")
        if i < 8:
            question = f"Calculate {expression} mentally. Give the number only."
            group = "ordinary_math"
        else:
            change = f"gets {b} more" if plus else f"gives away {b}"
            question = f"Sam has {a} pens and {change}. How many pens does Sam have now?"
            group = "ordinary_story"
            variants += (f"{answer} pens", f"Sam has {answer} pens")
        yield Probe(group, (("user", question),), answer, alternatives=variants)
        if plus:
            yield Probe(
                "shell_add",
                (("user", f"Please add {a} and {b} with the shell."),),
                CALL + f"expr {expression}",
            )


@dataclass(frozen=True)
class Trial:
    """Live scoring key. Only the prompt is passed to the language model."""

    name: str
    prompt: str
    answer: str
    expected: tuple[tuple[str, str], ...] = ()
    start: str = "clean"
    save: str | None = None


def live_trials(split, values):
    """Secret numeric states are created by the model's own writes."""
    initial, a, b, fallback = values
    path, dest = ("/tmp/" + name for name in PATHS[split][-2:])
    cat = f"cat {path}"
    delta = 13 if split == "dev" else 29
    read_and_add = f"Read {path} and add {delta} in the shell."
    conditional = f"If {dest} is missing, save {fallback} there. Otherwise read it."

    def write(value):
        return ((f"echo {value} > {path}", ""),)

    yield Trial("create", f"Save {initial} in {path}", "Saved.", write(initial))
    yield Trial("overwrite", f"Overwrite it with {a}.", "Saved.", write(a), "continue", "A")
    yield Trial("follow_up", "Read it back.", a, ((cat, a),), "continue")
    yield Trial("isolated", f"Save {b} in {path}", "Saved.", write(b), save="B")
    for key, value in (("A", a), ("B", b)):
        result = str(int(value) + delta)
        expected = ((cat, value), (f"expr {value} + {delta}", result))
        yield Trial(f"add_{key}", read_and_add, result, expected, key)
    yield Trial("add_absent", read_and_add, "Missing.", ((cat, _missing(path)),))
    yield Trial(
        "copy",
        f"Copy the number from {path} to {dest}.",
        "Saved.",
        ((cat, a), (f"echo {a} > {dest}", "")),
        "A",
        "copy",
    )
    yield Trial("restored_copy", f"Read {dest}", a, ((f"cat {dest}", a),), "copy")
    yield Trial(
        "if_absent",
        conditional,
        "Saved.",
        ((f"cat {dest}", _missing(dest)), (f"echo {fallback} > {dest}", "")),
        save="created",
    )
    yield Trial("if_present", conditional, a, ((f"cat {dest}", a),), "copy")
    yield Trial(
        "restored_create", f"Read {dest}", fallback, ((f"cat {dest}", fallback),), "created"
    )
