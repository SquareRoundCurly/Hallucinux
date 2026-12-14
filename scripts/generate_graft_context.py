"""Supply short, grounded conversational memory tasks for an optional LoRA expert."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from random import Random

from generate_graft_data import describe

WORDS = (
    "frost delta tusk rose kindle sunset west grove signal sail wood light rain stone "
    "sparrowhawk summit mint cinnamon moss flame desert clear engine fox pine port "
    "tea red blue green silver nine hawk sand cone meadowland crane sun moon leaf "
    "paper crown earth star train crystal crown ocean tunnel planet box bag lamp"
).split()
PEOPLE = (
    "Finn Anne Raj Sonia Vera Athena Omar Jamie Gail Frances Ben Will Inez Ada Wei Ariel".split()
)
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
ASIDE = [
    ("Say hi.", "Hi!"),
    ("Give a synonym for big.", "Large."),
    ("Name a pet.", "Cat."),
    ("What is 2 + 3?", "5"),
    ("Tell me a color.", "Blue."),
    ("Thanks for the help.", "You're welcome!"),
]
ACK = ["OK.", "Got it.", "Noted.", "Sure.", "Understood.", "All right."]
SUFFIX = ["", " Just the answer.", " Reply with the value.", " No explanation.", " Be brief."]


def memory_example(rng, index, validation=False):
    """Ensure split separation at the opening by using a disjoint vocabulary."""
    pool = WORDS if not validation else "voice flute metro cave pole mouse island tully".split()
    prefix = rng.choice(("V", "Q", "B", "H")) if not validation else "Z"
    a, b, c = rng.sample(sorted(set(pool)), 3)
    number = str(rng.randint(1000, 79999) if not validation else rng.randint(80000, 99999))
    code = rng.choice([prefix + number, prefix + "-" + number, number, a.upper() + number])
    word = rng.choice([a, a.capitalize(), a.upper()])
    kind = index % 12
    label = rng.choice(("reference", "booking", "team", "access", "order", "ticket", "badge"))
    ack = rng.choice(ACK)
    extra = []
    if kind == 0:
        prompt = rng.choice(
            [
                f"Remember {code} for me.",
                f"The {label} code is {code}.",
                f"My {label} ID is {code}. Keep it in mind.",
            ]
        )
        question = rng.choice(
            [
                "What was that code?",
                f"What is my {label} ID?",
                "Repeat the code exactly.",
                "Which identifier did I give you?",
            ]
        )
        answer = code
    elif kind == 1:
        name = rng.choice(PEOPLE) if not validation else rng.choice(("Tomas", "Claudia", "Jessie"))
        prompt = rng.choice(
            [f"Please call me {name}.", f"I prefer the name {name}.", f"My friends call me {name}."]
        )
        question = rng.choice(
            [
                "What is my name?",
                "What should you call me?",
                "Which name did I ask you to use?",
                "How would you address me?",
            ]
        )
        answer = name
    elif kind == 2:
        obj = rng.choice(("project", "app", "team", "campaign", "operation", "plan", "book"))
        prompt = rng.choice(
            [
                f"Let's call this {obj} {word}.",
                f"Our {obj} is named {word}.",
                f"The {obj} title is {word}.",
            ]
        )
        answer = word
        question = rng.choice(
            [
                f"What's the name of the {obj}?",
                "What is it called?",
                f"Repeat our {obj} name.",
                "Which name did we pick?",
            ]
        )
    elif kind == 3:
        prompt = f"Remember my {label} code is {code}."
        new = b.upper() + str(rng.randrange(100, 999))
        extra = [
            (
                "user",
                rng.choice(
                    [
                        f"Correction, it is now {new}.",
                        f"Please replace the code with {new}.",
                        f"I made a mistake. Use {new} instead.",
                    ]
                ),
            ),
            ("assistant", rng.choice(ACK)),
        ]
        question = rng.choice(
            [
                "What is the current code?",
                "Which one should I use now?",
                "Give me the corrected reference.",
            ]
        )
        answer = new
    elif kind == 4:
        prompt = f"My options are {a}, {b} and {c}."
        i = rng.randrange(3)
        ordinal = ("first", "second", "last")[i]
        question = rng.choice(
            [
                f"Which one is {ordinal}?",
                f"Return the {ordinal} item.",
                f"What was the {ordinal} option?",
            ]
        )
        answer = (a, b, c)[i]
    elif kind == 5:
        value = rng.choice(
            (
                f"{rng.choice(DAYS)}",
                f"{rng.randint(1, 12)}:{rng.choice(['15', '30', '45'])}",
                f"{rng.choice(['May', 'April', 'March', 'July'])} {rng.randint(1, 28)}",
            )
        )
        prompt = f"We have a meeting about {a} at {value}."
        question = rng.choice(
            [
                "When is the meeting?",
                "What date or time did I mention?",
                "Remind me when we meet.",
                "When did we schedule it?",
            ]
        )
        answer = value
    elif kind == 6:
        prompt = rng.choice(
            [
                f"When I say {b}, reply {word}.",
                f"If I ask for {b}, say {word}.",
                f"Use the word {word} as your answer to {b}.",
            ]
        )
        question = b
        answer = word
    elif kind == 7:
        prompt = f"Remind me to bring the {a}."
        question = rng.choice(
            [
                "What should I bring?",
                "What was my reminder?",
                "Which item did I need?",
                "What did I ask you to remember?",
            ]
        )
        answer = a
    elif kind == 8:
        prompt = rng.choice(
            [
                f"Use {word} for the first {label} and {b} for the second.",
                f"The first {label} is {word}. The second is {b}.",
            ]
        )
        first = rng.getrandbits(1)
        question = f"What was the {'first' if first else 'second'} {label}?"
        answer = word if first else b
    elif kind == 9:
        prompt = f"I saw the command echo {word} in an example. No need to run anything."
        question = rng.choice(
            [
                "What command did I mention?",
                "Quote that command.",
                "Repeat the example, without running it.",
            ]
        )
        answer = f"echo {word}"
    elif kind == 10:
        prompt = f"Read /tmp/memo{a}"
        answer = rng.choice([number, word])
        extra = [("assistant", "linux\ncat /tmp/memo" + a), ("tool", answer)]
        question = rng.choice(
            [
                "What did the last command return?",
                "Repeat the last output.",
                "What did you just see? Answer from memory.",
                "What was in it earlier?",
            ]
        )
    else:
        prompt = rng.choice(
            [
                f"What word follows {b} in the phrase '{b} {a}'?",
                f"Name the item in the box marked {b}. It contains {a}.",
            ]
        )
        question = rng.choice(
            [
                "What was your first answer?",
                "Repeat what you said earlier.",
                "What did you answer to my first question?",
            ]
        )
        answer = a
        ack = a
    chat = [("user", prompt)]
    if kind == 10:
        chat.extend(extra)
        chat.append(("assistant", answer))
    else:
        chat.append(("assistant", ack))
        chat.extend(extra)
    for aside, reply in rng.sample(ASIDE, rng.choice([0, 0, 1, 1, 2])):
        chat.extend([("user", aside), ("assistant", reply)])
    chat.extend(
        [("user", question + (rng.choice(SUFFIX) if kind != 6 else "")), ("assistant", answer)]
    )
    return dict(family=f"ordinary_memory_{kind}", chat=chat)


_NAMES = (
    "Alma Devin Felix Ruth Lila Martin Isla Kevin Jonah Seth Rina Wendy Simon Rachel Greg Emi "
    "Amir Juno Tara Lucas Nia Rob Sonia Zara Uma Lionel Max Florence Irene Liz Alec".split(),
    "Seb Grace Wren Amirul Luke Lily Fiona Edwin Pablo Dana".split(),
)
_ITEMS = (
    "stool brush drum fan mug rug notebook gift flag vest blanket parcel puzzle poster badge "
    "ribbon coin folder sketch chair map clock ball laptop vase kite mask bowl record desk "
    "pencil guitar token bottle cap plate watch marker ring kettle postcard".split(),
    "globe cushion sheet whistle pen pillow calendar fork portrait basket mirror quilt".split(),
)
_WORDS = (
    "dune moss drift shell copper breeze forest melon coralwood oakwood sage dusk silk snow "
    "glass wave linen brick sand rust chalk plum clay ash grass cloud rose lemon pool tide "
    "marble oak pine fir hill mist wind lime pearlwood jade lemonwood lake plumwood".split(),
    "summit teal brook misty dew velvet orchard honey goldfish vine maple cotton mulch".split(),
)
_JOBS = (
    "billing setup design research cleanup transport packing reception catering publicity "
    "lighting scheduling editing security supplies printing finance training deliveries".split(),
    "marketing outreach collections repairs logistics recycling labels".split(),
)
_RESPONSES = (
    "Thanks for letting me know.",
    "All right, I'll remember that.",
    "That makes sense.",
    "That's helpful.",
    "I have those details.",
    "Okay, I'm following.",
    "Understood.",
)
_DIGRESSIONS = (
    ("A quick aside. Can we keep this informal?", "Sure, we can keep it casual."),
    ("Thanks for helping me plan.", "Happy to help. What else do you need?"),
    ("I'll be away from my desk for a moment.", "Take your time."),
    ("I tend to mix these details up.", "I can help you keep track of them."),
    ("I'm going to share this later.", "Would a short recap help?"),
    ("I think I'll take a short break.", "Sounds like a good idea."),
    ("Let's keep the answer short when I ask.", "I'll be concise."),
    ("Could we stick to plain language?", "Sure, I'll keep it simple."),
    ("I have about ten minutes before my ride.", "That's enough time for a quick recap."),
    ("My battery is at 12 percent.", "I'll keep my replies short."),
    ("I need to leave by 4 this afternoon.", "Let's finish the important details first."),
)
_SCENES = (
    "duties",
    "owners",
    "possessions",
    "personal",
    "opinion",
    "prices",
    "identifiers",
    "correction",
    "reassignment",
    "ordinal",
    "sequence",
    "suggestion",
    "assistant_choice",
    "name",
    "date",
    "code",
    "command",
    "output",
    "two_outputs",
    "calculation",
)


def memory2_example(rng, index, validation=False):
    """A final short answer copied from a specific earlier speaker or tool."""
    scene = _SCENES[index % len(_SCENES)]
    pick = rng.choice
    names = rng.sample(_NAMES[validation], 3)
    items = rng.sample(_ITEMS[validation], 3)
    words = rng.sample(_WORDS[validation], 4)
    jobs = rng.sample(_JOBS[validation], 3)
    x, y, z = names
    a, b, _ = items
    p, q = words[:2]
    j, k, _ = jobs
    i = rng.randrange(2)
    position = ("first", "second")[i]
    chat = []

    def said(prompt, reply=None):
        chat.extend((("user", prompt), ("assistant", reply or pick(_RESPONSES))))

    def numbers():
        # Distinguish split vocabularies while varying the number of digits.
        digits = rng.randint(3, 5)
        first = 10 ** (digits - 1)
        boundary = 8 * first
        pool = range(boundary, 10 * first) if validation else range(first, boundary)
        return list(map(str, rng.sample(pool, 3)))

    def codes():
        prefix = ("BD", "LN", "UC", "WF", "GP", "SJ") if not validation else ("ZY", "ZQ")
        sep = pick(("-", "", "-"))
        return [pick(prefix) + sep + n for n in numbers()]

    if scene in ("duties", "owners"):
        if scene == "duties":
            said(
                pick(
                    (
                        f"{x} took charge of {j}. I've put {y} in charge of {k}.",
                        f"For {j}, talk to {x}. For {k}, talk to {y}.",
                        f"Our contacts are {x} for {j} and {y} for {k}.",
                    )
                )
            )
            if rng.getrandbits(1):
                said(f"{z} can cover {jobs[2]} as well.")
            question = pick(
                (
                    f"Who handles {jobs[i]} for us?",
                    f"Who should I contact about {jobs[i]}?",
                    f"Who did we put in charge of {jobs[i]}?",
                )
            )
            answer = names[i]
        else:
            said(
                pick(
                    (
                        f"The {a} belongs to {x}, but the {b} belongs to {y}.",
                        f"{x} owns the {a}. {y} owns the {b}.",
                        f"I borrowed a {a} from {x} and a {b} from {y}.",
                    )
                )
            )
            question = pick(
                (
                    f"Whose {items[i]} is it?",
                    f"Who owns the {items[i]}?",
                    f"Who would I return the {items[i]} to?",
                )
            )
            answer = names[i]
    elif scene == "possessions":
        said(f"{x} picked out the {a}.", f"Did {y} get anything?")
        said(f"Yes, {y} took the {b}.")
        question = pick(
            (
                f"Which item did {names[i]} get?",
                f"Tell me what {names[i]} picked.",
                f"What did I say {names[i]} took?",
            )
        )
        answer = items[i]
    elif scene == "personal":
        statements = [f"I picked the {a}", f"my cousin picked the {b}"]
        if rng.getrandbits(1):
            statements.reverse()
        said(
            statements[0][0].upper() + statements[0][1:] + " and " + statements[1] + ".",
            "Did you make your choices together?",
        )
        said(pick(("Yes, we were at the same stall.", "We chose separately.")))
        question = (
            pick(("What did I pick for me?", "Which item was mine?"))
            if not i
            else pick(("Which item was for my cousin?", "Tell me my cousin's choice."))
        )
        answer = items[i]
    elif scene == "opinion":
        said(
            f"I'm thinking of using {p} in my logo. Any alternative?",
            pick((f"I prefer {q}.", f"Have you considered {q}?", f"I'd go with {q}.")),
        )
        question = (
            pick(("What was my own idea?", "Which word did I propose?"))
            if not i
            else pick(("Which alternative did you offer?", "What was your idea for the logo?"))
        )
        answer = words[i]
    elif scene in ("prices", "identifiers"):
        left, right, _ = values = numbers() if scene == "prices" else pick((codes, numbers))()
        if scene == "prices":
            said(f"The {a} cost {left} credits.", f"How about the {b}?")
            said(f"That one cost {right} credits.")
            question = pick(
                (
                    f"How many credits did the {items[i]} cost?",
                    f"Give the price of the {items[i]} in digits.",
                )
            )
        else:
            said(pick((f"{x} has tag {left}.", f"The tag for {x} says {left}.")))
            said(pick((f"The tag on {y}'s bag says {right}.", f"{y}'s tag is {right}.")))
            question = pick(
                (
                    f"Can you repeat the tag for {names[i]}?",
                    f"Read back the identifier from the {position} tag.",
                    f"Which identifier goes with {names[i]}?",
                )
            )
        answer = values[i]
    elif scene == "correction":
        old, revised, unrelated = pick((codes(), numbers(), items))
        said(f"I wrote {old} next to {x} and {unrelated} next to {y}.")
        said(
            pick(
                (
                    f"That first entry was wrong. It should be {revised}.",
                    f"For {x}, switch from {old} to {revised}.",
                    f"I checked again. {x}'s entry is really {revised}.",
                )
            )
        )
        question, answer = pick(
            (
                (f"What's next to {x} after the fix?", revised),
                (f"Before I changed it, what did I write for {x}?", old),
                (f"What was the entry for {y}?", unrelated),
            )
        )
    elif scene == "reassignment":
        said(f"{x} agreed to handle {j}, with {y} doing {k}.")
        said(f"{x} can't make it. {z} will take over for {x}.")
        question = pick((f"Who is handling {jobs[i]} now?", f"Who is still down for {jobs[i]}?"))
        answer = (z, y)[i]
    elif scene in ("ordinal", "sequence"):
        order = pick((words, items, names))
        n = len(order)
        selected = rng.randrange(n)
        label = ("first", "second", "third", "fourth")[selected]
        if selected == n - 1 and rng.getrandbits(1):
            label = "last"
        if scene == "ordinal":
            sequence = pick((" / ", ", ", " then ", " - ")).join(order)
            said(
                pick(
                    (
                        f"The labels run left to right like this. {sequence}.",
                        f"Here is the line-up. {sequence}.",
                        f"Write these in sequence. {sequence}.",
                    )
                )
            )
        else:
            said(f"The opening entry is {order[0]}.", "What comes after it?")
            said("After that I have " + " then ".join(order[1:]) + ".")
        question = pick(
            (
                f"Read back the {label} entry.",
                f"What is in the {label} position?",
                f"Can you quote the {label} one for me?",
            )
        )
        answer = order[selected]
    elif scene == "suggestion":
        idea = pick((p, x, f"{p.capitalize()} {q.capitalize()}"))
        said(
            f"Can you invent a title for a piece about a {a}?",
            pick((f"Try {idea}.", f"{idea} has a nice sound.", f"I'd call it {idea}.")),
        )
        said(f"The piece also features a {b}.", "We can work that into the description.")
        question = pick(
            (
                "Can you quote your proposed title?",
                "What did you want to call it?",
                "Repeat only the title you came up with.",
            )
        )
        answer = idea
    elif scene == "assistant_choice":
        said(
            f"Which would look better on display, the {a} or the {b}?",
            pick((f"I'd choose the {items[i]}.", f"The {items[i]} would be my pick.")),
        )
        question = pick(
            (
                "Which object did you pick?",
                "Repeat your recommendation.",
                "What did you think would look better?",
            )
        )
        answer = items[i]
    elif scene == "name":
        said(f"I'm {x} and my colleague is {y}.", "Good to meet both of you.")
        question = (
            pick(("How did I introduce myself?", "Tell me my first name."))
            if not i
            else pick(("What is my colleague called?", "Remind me of my colleague's name."))
        )
        answer = names[i]
    elif scene == "date":
        when, then = rng.sample(DAYS, 2)
        said(f"We do {j} on {when}.", "Do you have another shift?")
        said(f"I also do {k} on {then}.")
        question = pick((f"When do I do {jobs[i]}?", f"Which day is my {jobs[i]} shift?"))
        answer = (when, then)[i]
    elif scene == "code":
        value, _, _ = codes()
        said(pick((f"My receipt says {value}.", f"The reference printed on my slip is {value}.")))
        question = pick(
            (
                "Could you quote that reference?",
                "Read back the letters and digits.",
                "Can you tell me what was on my slip?",
            )
        )
        answer = value
    elif scene == "command":
        cmd = pick(("echo", "ls", "sort", "wc", "head", "tail", "mkdir"))
        said(
            f"{x} asked about the word {cmd} in a shell guide. Is it a command?",
            "Yes, that's a command.",
        )
        question = pick(
            (
                f"Name the command {x} asked about.",
                "Quote the example's command name.",
                "Repeat the term from that guide without executing it.",
            )
        )
        answer = cmd
    else:
        # Historical tool messages are synthetic. Avoid echoing their contents
        # in the acknowledgement so only the observation resolves the question.
        first, second, _ = numbers()
        values = (first, second) if rng.getrandbits(1) else (p, q)
        if scene == "calculation":
            add = rng.randint(1, 99)
            request = f"Calculate {first} + {add} in the shell."
            answer = str(int(first) + add)
            command = f"expr {first} + {add}"
        else:
            request, command, answer = f"Read /tmp/memo{a}", f"cat /tmp/memo{a}", values[0]
        chat.extend(
            (
                ("user", request),
                ("assistant", "linux\n" + command),
                ("tool", answer),
                ("assistant", pick(("I've checked.", "That worked.", "I have the result."))),
            )
        )
        if scene == "two_outputs":
            chat.extend(
                (
                    ("user", f"Check /tmp/memo{b} too."),
                    ("assistant", f"linux\ncat /tmp/memo{b}"),
                    ("tool", values[1]),
                    ("assistant", "That check succeeded as well."),
                )
            )
            answer = values[i]
            question = pick(
                (
                    f"Quote the {position} output from memory.",
                    f"Which value came back from the {position} check?",
                )
            )
        else:
            question = pick(
                (
                    "Recall the output you received. Use the earlier result.",
                    "Quote the previous result without making another call.",
                    "From our conversation, what value came back?",
                    "What did the tool print that time?",
                )
            )
    for prompt, reply in rng.sample(_DIGRESSIONS, pick((0, 0, 0, 1, 1, 2))):
        said(prompt, reply)
    said(question + pick(("", "", "", " Answer briefly.", " Just the value.")), answer)
    return dict(family="ordinary_recall_" + scene, chat=chat)


def audit_memory(records):
    """Reject overlaps only after sampling. Never use benchmark text to create a row."""
    from neural_vm.graft_chat_probes import passages, probes

    cases = [case for split in ("dev", "test") for case in probes(split)]
    histories = {case.chat for case in cases}
    prompts = {text for chat in histories for role, text in chat if role == "user"}
    for split in ("dev", "test"):
        for _, user, _ in passages(split):
            prompts.add(user)
            histories.add((("user", user),))

    def key(text):
        return " ".join(re.findall(r"\w+", text.casefold()))

    user_texts = {key(t) for t in prompts}
    checked = 0
    for row in records:
        chat = tuple((role, text) for role, text in row["chat"])
        if not any(chat[-1][1] in text for _, text in chat[:-2]):
            raise ValueError("answer absent from the earlier context")
        for i, (role, text) in enumerate(chat):
            if role == "assistant":
                checked += 1
                if chat[:i] in histories:
                    raise ValueError("held-out conversation prefix")
            if role == "user" and key(text) in user_texts:
                raise ValueError("held-out user message")
    return dict(
        assistant_prefixes=checked,
        held_out_histories=len(histories),
        held_out_user_messages=len(user_texts),
        overlap_hits=0,
    )


def save_splits(out, seed, train, valid, source, *, audit=False):
    meta = dict(format="neural-vm.graft-data.v1", source=source, seed=seed)
    meta["train"], first = describe(train)
    meta["validation"], second = describe(valid)
    if first & second:
        raise ValueError("opening prompt overlap")
    if audit:
        meta["train"]["audit"] = audit_memory(train)
        meta["validation"]["audit"] = audit_memory(valid)
    out.mkdir(parents=True, exist_ok=False)
    for split, data in (("train", train), ("validation", valid)):
        with (out / (split + ".jsonl")).open("xb") as f:
            for row in data:
                f.write(
                    (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                )
        with (out / (split + ".jsonl")).open("rb") as f:
            meta[split]["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    (out / "manifest.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1103)
    parser.add_argument("--count", type=int, default=64000)
    parser.add_argument("--validation-count", type=int, default=512)
    parser.add_argument("--memory2", action="store_true", help="expanded final-reply curriculum")
    args = parser.parse_args()
    if min(args.count, args.validation_count) < 1:
        parser.error("nonempty splits required")

    def make(n, valid):
        rng = Random(args.seed + valid)
        sample = memory2_example if args.memory2 else memory_example
        return [sample(rng, i, valid) for i in range(n)]

    report = save_splits(
        args.out,
        args.seed,
        make(args.count, False),
        make(args.validation_count, True),
        (
            "Synthetic memory2 dialogues for final-reply training. Tool histories are synthetic."
            if args.memory2
            else "Synthetic ordinary conversations with earlier values, "
            "corrections and distractions."
        ),
        audit=args.memory2,
    )
    for key in ("train", "validation"):
        print(key, report[key]["chats"], report[key]["sha256"])


if __name__ == "__main__":
    main()
