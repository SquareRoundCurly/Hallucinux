"""Memory3. Mix freshly sampled Memory2 conversations with new contrastive recall tasks."""

import argparse
from pathlib import Path
from random import Random

from generate_graft_context import (
    _DIGRESSIONS,
    _ITEMS,
    _JOBS,
    _NAMES,
    _RESPONSES,
    memory2_example,
    save_splits,
)

_TERMS = (
    "asp ax bay bog bud bun cog cub dawn dew dock dune elk elmwood eve fin firkin flax fog "
    "gem glen gum harp hive hut ibis ink ivy jet jig jug kelp kite lark ledge loom luck "
    "lyre maze mint mist mop musk nest nix orb otter owl paw pit pix pond puff "
    "quill reed reef rook rug seed sky spark star surf thrift urn vale veil vinewood "
    "waxen web wick wolf yarn yew zest zinc".split(),
    "ark braid clove den fig frost harpist husk reedbed jazz lynx cogwheel oar wit "
    "pinecone quilted rift sock twig urns vixen wasp wisp".split(),
)
_SURNAMES = (
    "Shaw Patel Bloom Hall Page Swift Cole Miles Lane Park Lowe Ford Rice Dunn Vale Wells".split(),
    "Hayes Chan Noorland Costa North Swiftson Kent".split(),
)
_UNITS = ("shelf", "locker", "aisle", "drawer", "crate", "rack", "counter", "zone", "table")
_SCENES = (
    "locator",
    "number_change",
    "assistant_location",
    "catalog",
    "who",
    "attribute",
    "short_order",
    "phrase",
    "alias_change",
    "assistant_change",
    "tool_text",
    "tool_number",
)


def extra_example(rng, index, validation=False):
    family = _SCENES[index % len(_SCENES)]
    pick = rng.choice
    names = rng.sample(_NAMES[validation], 2)
    items = rng.sample(_ITEMS[validation], 2)
    words = rng.sample(_TERMS[validation], 4)
    jobs = rng.sample(_JOBS[validation], 2)
    digits = 10 ** rng.randint(1, 3)
    pool = range(8 * digits, 10 * digits) if validation else range(digits, 8 * digits)
    numbers = list(map(str, rng.sample(pool, 3)))
    unit = pick(_UNITS)
    labels = [f"{unit} {n}" for n in numbers]
    a, b = items
    x, y = names
    p, q, r, s = words
    i = rng.randrange(2)
    chat = []

    def say(user, reply=None):
        chat.extend((("user", user), ("assistant", reply or pick(_RESPONSES))))

    def numeric(question, selected):
        if rng.getrandbits(1):
            style = pick((" Digits only.", " Omit the label.", " Use just digits."))
            return question + style, numbers[selected]
        style = pick((" Include the label.", f" Include the word {unit}."))
        return question + style, labels[selected]

    if family == "locator":
        say(pick((f"I found the {a} at {labels[0]}.", f"The {a} is at {labels[0]}.")))
        say(f"I left the {b} at {labels[1]}.")
        question, answer = numeric(
            pick(
                (
                    f"What's the location of the {items[i]}?",
                    f"Where was the {items[i]}?",
                    f"Which {unit} goes with the {items[i]}?",
                )
            ),
            i,
        )
    elif family == "number_change":
        say(f"I put {x} at {labels[0]} and {y} at {labels[1]}.")
        say(f"A small change. {x} is going to {labels[2]} now.")
        selected = rng.randrange(3)
        question, answer = numeric(
            (
                f"Where did I put {x} originally?",
                f"Where did I put {y}?",
                f"Where is {x} after the change?",
            )[selected],
            selected,
        )
    elif family == "assistant_location":
        say(
            f"Help me allocate space for {jobs[0]} and {jobs[1]}.",
            f"Try {labels[0]} for {jobs[0]} and {labels[1]} for {jobs[1]}.",
        )
        question, answer = numeric(f"Which place did you assign to {jobs[i]}?", i)
    elif family == "catalog":
        say(f"In my catalogue the {a} has the tag {p}, and the {b} has the tag {q}.")
        if rng.getrandbits(1):
            question, answer = f"What tag goes with the {items[i]}?", words[i]
        else:
            question, answer = f"Which item did I tag {words[i]}?", items[i]
    elif family == "who":
        surnames = rng.sample(_SURNAMES[validation], 2)
        people = [f"{x} {surnames[0]}", f"{y} {surnames[1]}"]
        say(f"{people[0]} signed for the {a}. {people[1]} signed for the {b}.")
        field, choices = pick((("full name", people), ("first name", names), ("surname", surnames)))
        question, answer = f"Who signed for the {items[i]}? Give the {field} only.", choices[i]
    elif family == "attribute":
        say(f"For the {a} I chose the {p} motif.", f"Anything special for the {b}?")
        say(f"Yes, I chose the {q} motif for that one.")
        question, answer = f"Name the motif I chose for the {items[i]}.", words[i]
    elif family == "short_order":
        say(f"My notes for {x} begin with this row. " + pick((" | ", ", ", " / ")).join(words))
        question, answer = pick(
            (
                ("Which term starts the row?", p),
                ("What follows the opening term?", q),
                ("Which term is next to last?", r),
                ("What closes the row?", s),
            )
        )
    elif family == "phrase":
        say(f"The phrases I chose are '{p} {q}' for {x} and '{r} {s}' for {y}.")
        left, right = words[2 * i : 2 * i + 2]
        part, answer = pick(
            (("opening word", left), ("ending word", right), ("whole phrase", f"{left} {right}"))
        )
        question = f"Quote the {part} for {names[i]}."
    elif family in ("alias_change", "assistant_change"):
        titles = [p.capitalize() + " " + q.capitalize(), r.capitalize() + " " + s.capitalize()]
        if family == "alias_change":
            say(f"The {a} exhibit was called {titles[0]}.")
            say(f"We renamed it to {titles[1]}.")
            question = (
                "What was the original exhibit title?",
                "What did we rename the exhibit to?",
            )[i]
        else:
            say(f"Suggest a short title for my sketch of a {a}.", f"How about {titles[0]}?")
            say("I'd prefer something different.", f"Then I'd suggest {titles[1]}.")
            question = ("Tell me your earlier title idea.", "Tell me your later title idea.")[i]
        answer = titles[i]
    else:
        # A separate writer can change the stored value between two observations.
        path = "/tmp/log" + a
        observations = labels if family == "tool_number" else [f"{p} {q}", f"{r} {s}"]
        for request, observed in zip(
            (f"Show {path}.", f"Check {path} once more."), observations[:2], strict=True
        ):
            chat.extend(
                (
                    ("user", request),
                    ("assistant", "linux\ncat " + path),
                    ("tool", observed),
                    ("assistant", pick(("Checked.", "I saw the output."))),
                )
            )
        question = (
            "Quote the earlier result from the history.",
            "Quote the later result from the history.",
        )[i]
        if family == "tool_number":
            question, answer = numeric(question, i)
        else:
            answer = observations[i]

    for aside, reply in rng.sample(_DIGRESSIONS, pick((0, 0, 1, 1, 2))):
        say(aside, reply)
    say(question, answer)
    return dict(family="ordinary_extra_" + family, chat=chat)


def mixed(seed, count, validation=False):
    if count < 2 or count % 2:
        raise ValueError("use positive even split sizes for an equal mix")
    base = Random(seed)
    extra = Random(f"memory3-extra/{seed}")
    rows = [memory2_example(base, i, validation) for i in range(count // 2)]
    rows.extend(extra_example(extra, i, validation) for i in range(count // 2))
    Random(f"memory3-order/{seed}").shuffle(rows)
    return rows


def generate(out, seed=1113, count=24_000, validation_count=512):
    if out.exists():
        raise FileExistsError("choose a new output directory")
    return save_splits(
        out,
        seed,
        mixed(seed, count),
        mixed(seed + 1, validation_count, validation=True),
        "Memory3. Equal parts resampled Memory2 and new synthetic final-reply recall tasks.",
        audit=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1113)
    parser.add_argument("--count", type=int, default=24_000)
    parser.add_argument("--validation-count", type=int, default=512)
    args = parser.parse_args()
    try:
        report = generate(**vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for name in ("train", "validation"):
        print(name, report[name]["chats"], report[name]["sha256"])


if __name__ == "__main__":
    main()
