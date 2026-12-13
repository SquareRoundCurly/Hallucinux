"""Synthetic, teacher-forced transcripts for the language side of Goal 009.

Only the training data generator supplies simulated observations. Evaluation
must route model-generated commands to a live, independent neural workspace.
"""

from random import Random

type Chat = list[tuple[str, str]]

RESERVED_NAMES = frozenset({"cedar", "raven", "orbit", "lotus", "iris", "amber"})
_NAMES = (
    "note book desk apple sky moon sun star tree map flag card coin stone field river lake hill "
    "leaf cloud key door ship fish bird cat dog fox bear lion duck rose mint lime plum oak "
    "pine sand snow bell drum song ball light clock cake bread milk beach wind rain seed"
).split()

_WRITE = (
    "Save {value} in {path}",
    "Save {value} in {path}.",
    "Write {value} to {path}",
    "Put {value} in {path}.",
    "Store {value} in {path}",
    "Please save {value} to {path}.",
    "Write the number {value} into {path}.",
    "Set {path} to {value}",
    "Create a file called {path} containing {value}.",
    "In the workspace, save {value} in {path}.",
)
_READ = (
    "Read {path}",
    "Read {path}.",
    "Show me {path}",
    "What's in {path}?",
    "What is in {path}?",
    "Please read {path}.",
    "Read the file {path}",
    "Show the contents of {path}.",
    "What number is stored in {path}?",
    "Get the value from {path}.",
    "Print the contents of {path}",
    "Read {path} and return only the value.",
)
_AGAIN = (
    "Read it back.",
    "Read it.",
    "What does it contain?",
    "What's in that file now?",
    "Check the file again.",
    "Now read it back.",
)
_REPLACE = (
    "Overwrite it with {value}.",
    "Replace the contents of {path} with {value}.",
    "Save {value} in {path}",
    "Change it to {value}.",
)

# Four additional ordinary chats per complete block of 20.
_TASKS = (
    "write",
    "write",
    "write",
    "read",
    "read",
    "read",
    "read",
    "missing",
    "pair",
    "pronoun",
    "pronoun",
    "changed",
    "overwrite",
    "directory",
    "system",
    "arithmetic",
)
_SMALL_TALK = (
    ("Hello!", "Hello! How can I help?"),
    ("Hi there.", "Hi! How can I help?"),
    ("Thanks!", "You're welcome!"),
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Italy?", "Rome"),
    ("What color is grass?", "Green"),
    ("How many days are in a week?", "7"),
    ("What is the opposite of cold?", "Hot"),
    ("What does pwd do?", "It prints the current working directory."),
    ("What does cat do?", "It prints the contents of files."),
    ("Explain what a directory is.", "A directory is a folder for files and other directories."),
    ("What is a shell?", "A shell is a program that interprets commands."),
)


def _number(rng: Random) -> int:
    digits = rng.randint(3, 6)
    return rng.randrange(10 ** (digits - 1), 10**digits)


def _ordinary(rng: Random) -> Chat:
    a, b = rng.randint(1, 10), rng.randint(1, 10)
    prompt, answer = rng.choice(
        [
            *rng.sample(_SMALL_TALK, 5),
            (f"What is {a} + {b}?", str(a + b)),
            (f"Add {a} and {b} mentally.", str(a + b)),
        ]
    )
    return [("user", prompt), ("assistant", answer)]


def _call(prompt: str, command: str, observation: str, answer: str | None = None) -> Chat:
    return [
        ("user", prompt),
        ("assistant", "linux\n" + command),
        ("tool", observation),
        ("assistant", observation if answer is None else answer),
    ]


def _workspace(rng: Random, kind: str) -> Chat:
    if kind == "directory":
        return _call(
            rng.choice(
                ("What is the current directory?", "Where am I in the workspace?", "Run pwd")
            ),
            "pwd",
            "/root",
        )
    if kind == "system":
        return _call(
            rng.choice(
                ("What OS is running in the workspace?", "Run uname -s", "Check the kernel name.")
            ),
            "uname -s",
            "Linux",
        )
    if kind == "arithmetic":
        a, b = rng.randint(1, 49), rng.randint(1, 49)
        prompt = rng.choice(
            (
                f"Use the shell to add {a} and {b}.",
                f"Calculate {a} + {b} in the shell.",
                f"Run expr {a} + {b} in the shell.",
            )
        )
        return _call(prompt, f"expr {a} + {b}", str(a + b))

    path = "/tmp/" + rng.choice(_NAMES)
    value = _number(rng)
    chat = []
    if kind not in {"read", "missing"}:
        prompt = rng.choice(_WRITE).format(value=value, path=path)
        chat.extend(_call(prompt, f"echo {value} > {path}", "", "Saved."))
        if kind == "write":
            return chat
        if kind in {"changed", "overwrite"}:
            # "changed" models a file modified between turns. Trust the
            # observed bytes even if an earlier turn suggested another answer.
            previous = value
            while value == previous:
                value = _number(rng)
            if kind == "overwrite":
                prompt = rng.choice(_REPLACE).format(value=value, path=path)
                chat.extend(_call(prompt, f"echo {value} > {path}", "", "Saved."))
    prompt = rng.choice(_READ).format(path=path)
    if kind == "pronoun" or (kind in {"overwrite", "changed"} and rng.getrandbits(1)):
        prompt = rng.choice(_AGAIN)
    if kind == "missing":
        error = f"cat: can't open '{path}': No such file or directory"
        chat.extend(_call(prompt, f"cat {path}", error, "Missing."))
    else:
        chat.extend(_call(prompt, f"cat {path}", str(value)))
    return chat


def training_chats(seed: int, count: int) -> list[Chat]:
    """Sample reproducible transcripts with one no-tool chat per five chats."""
    if type(seed) is not int or type(count) is not int or count < 0:
        raise ValueError("seed must be an integer and count a nonnegative integer")
    rng = Random(seed)
    tasks = []
    while len(tasks) < count - count // 5:
        tasks.extend(rng.sample(_TASKS, len(_TASKS)))
    tasks = tasks[: count - count // 5] + ["ordinary"] * (count // 5)
    rng.shuffle(tasks)
    return [_ordinary(rng) if kind == "ordinary" else _workspace(rng, kind) for kind in tasks]
