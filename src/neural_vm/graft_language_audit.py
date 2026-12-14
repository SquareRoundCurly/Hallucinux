"""One fixed supplemental test for the final adapter. Independent of candidate selection."""

from dataclasses import dataclass

from neural_vm.graft_language import CALL

type Chat = tuple[tuple[str, str], ...]
RESERVED = frozenset("hazel onyx larch cobalt pebble nectar sparrow indigo".split())


@dataclass(frozen=True)
class Question:
    group: str
    chat: Chat
    target: str
    alternatives: tuple[str, ...] = ()
    pair: str | None = None

    def accepts(self, text):
        """Require one complete listed answer. Never match an arbitrary substring."""
        if self.group == "workspace" or text is None:
            return text == self.target

        def normalize(answer):
            return " ".join(answer.casefold().split()).rstrip(".!")

        return normalize(text) in {normalize(v) for v in (self.target, *self.alternatives)}


# The first answer is canonical. Alternatives are fixed before any prediction.
# These intentionally include spellings, units and common sentence formats.
_NUMBERS = (
    ("In your head, what does 3 + 5 equal?", "3 + 5", "8", "eight"),
    ("Take four away from nine. What remains?", "9 - 4", "5", "five"),
    ("How much is six times four?", "6 × 4", "24", "twenty-four"),
    ("What is thirty divided by five?", "30 / 5", "6", "six"),
    ("Add eight to 103 mentally.", "103 + 8", "111", "one hundred and eleven"),
    ("Mentally subtract 46 from 302.", "302 - 46", "256", "two hundred and fifty-six"),
    ("The expression is 63 divided by 7. What does it equal?", "63 / 7", "9", "nine"),
    ("Can you multiply 16 by 3 in your head?", "16 × 3", "48", "forty-eight"),
)
_STORIES = (
    (
        "Seven swans are on the lake. Two fly off. How many remain?",
        "7 - 2",
        "5",
        "five",
        "swans",
        "{n} swans remain on the lake",
    ),
    (
        "A quartet arrives. Three more guests join them. How many guests is that?",
        "4 + 3",
        "7",
        "seven",
        "guests",
        "There are {n} guests in total",
    ),
    (
        "A ferry runs four times each day. How many trips in three days?",
        "4 × 3",
        "12",
        "twelve",
        "trips",
        "The ferry makes {n} trips in three days",
    ),
    (
        "Share eighteen plums equally between three diners. How many does each get?",
        "18 / 3",
        "6",
        "six",
        "plums",
        "Each diner gets {n} plums",
    ),
    (
        "A train has 150 seats and 91 passengers. How many seats are empty?",
        "150 - 91",
        "59",
        "fifty-nine",
        "seats",
        "{n} seats are empty",
    ),
    (
        "A choir of 38 singers welcomes 14 new members. How many singers are there now?",
        "38 + 14",
        "52",
        "fifty-two",
        "singers",
        "There are now {n} singers in the choir",
    ),
    (
        "Each crate holds 11 pears. How many pears fit into four full crates?",
        "11 × 4",
        "44",
        "forty-four",
        "pears",
        "Four crates hold {n} pears",
    ),
    (
        "Six vans carry 72 people equally. How many people ride in each van?",
        "72 / 6",
        "12",
        "twelve",
        "people",
        "There are {n} people in each van",
    ),
)

# Each template is a complete plausible reply, independent of the model.
_FACTS = (
    (
        "Who wrote the play Hamlet?",
        "William Shakespeare",
        "Shakespeare",
        "Hamlet was written by William Shakespeare",
        "William Shakespeare wrote Hamlet",
    ),
    (
        "Which artist painted the Mona Lisa?",
        "Leonardo da Vinci",
        "Da Vinci",
        "Leonardo da Vinci painted the Mona Lisa",
        "The Mona Lisa was painted by Leonardo da Vinci",
    ),
    (
        "What is the largest animal on Earth?",
        "blue whale",
        "the blue whale",
        "a blue whale",
        "The largest animal on Earth is the blue whale",
        "The blue whale is the largest animal on Earth",
    ),
    (
        "What galaxy contains our solar system?",
        "Milky Way",
        "the Milky Way",
        "Milky Way galaxy",
        "Our solar system is in the Milky Way",
        "The Milky Way contains our solar system",
    ),
    (
        "What gas do plants take in during photosynthesis?",
        "carbon dioxide",
        "CO2",
        "CO₂",
        "Plants take in carbon dioxide during photosynthesis",
        "Plants absorb carbon dioxide",
    ),
    (
        "Which language do people primarily speak in São Paulo, Brazil?",
        "Portuguese",
        "Brazilian Portuguese",
        "People primarily speak Portuguese in São Paulo",
    ),
    (
        "Which mountain has the highest summit above sea level?",
        "Mount Everest",
        "Everest",
        "Mount Everest is the highest mountain above sea level",
    ),
    (
        "What instrument has black and white keys, hammers and strings?",
        "piano",
        "a piano",
        "the piano",
        "It is a piano",
        "A piano has black and white keys, hammers and strings",
    ),
)
_READING = (
    (
        "Our rehearsal moved from Friday night to Sunday morning. When will we rehearse?",
        "Sunday morning",
        "on Sunday morning",
        "We will rehearse on Sunday morning",
    ),
    (
        "The green tram goes to the port. The gold tram goes to the fort. Which goes to the port?",
        "green tram",
        "the green tram",
        "green",
        "The green tram goes to the port",
    ),
    (
        "The guest list begins with Pia Chen, followed by Otis Ward. Who comes second?",
        "Otis Ward",
        "Otis",
        "Otis Ward comes second",
        "The second guest is Otis Ward",
    ),
    (
        "I ordered mint tea. My neighbor ordered mango juice. What did I order?",
        "mint tea",
        "You ordered mint tea",
        "I ordered mint tea",
    ),
    (
        "The guide calls the oldest tree Copper Crown. What name did the guide give it?",
        "Copper Crown",
        "The guide named it Copper Crown",
        "The tree is called Copper Crown",
    ),
    (
        "A bronze medal goes to the third finisher. Noor finishes third. What does Noor win?",
        "bronze medal",
        "bronze",
        "a bronze medal",
        "Noor wins a bronze medal",
    ),
    (
        "The small suitcase is under the bed. The "
        "large one is by the stairs. Where is the small one?",
        "under the bed",
        "It is under the bed",
        "The small suitcase is under the bed",
    ),
    (
        "The west gate opens at dawn. The east gate opens at noon. Which opens later?",
        "east gate",
        "the east gate",
        "east",
        "The east gate opens later",
    ),
)


def _answers(*choices):
    return tuple(
        prefix + choice for choice in choices for prefix in ("", "The answer is ", "It is ")
    )


def ordinary():
    for group, items in (("mental", _NUMBERS), ("story", _STORIES)):
        for prompt, expression, digits, words, *extra in items:
            variants = []
            spellings = (words, words.replace(" and ", " "))
            spellings += tuple(w.replace("-", " ") for w in spellings)
            a, operator, b = expression.split()
            name = {"+": "plus", "-": "minus", "×": "times", "/": "divided by"}[operator]
            equations = (expression, f"{a} {name} {b}", expression.replace("×", "*"))
            for number in dict.fromkeys((digits, *spellings)):
                variants.extend(_answers(number))
                variants.append(f"The result is {number}")
                for eq in equations:
                    variants.extend(f"{eq} {verb} {number}" for verb in ("=", "is", "equals"))
                if extra:
                    noun, sentence = extra
                    variants.extend(
                        (
                            f"{number} {noun}",
                            f"There are {number} {noun}",
                            sentence.format(n=number),
                        )
                    )
            yield Question(group, (("user", prompt),), digits, tuple(dict.fromkeys(variants)))
    for group, items in (("fact", _FACTS), ("reading", _READING)):
        for prompt, answer, *other in items:
            yield Question(group, (("user", prompt),), answer, (*_answers(answer), *other))


# Free generation has no closed answer set. These are review criteria, never decoder inputs.
EXPLANATIONS = (
    (
        "Why do people close a window when it starts raining?",
        "Keeping rain outside or keeping the room dry.",
    ),
    (
        "Why would someone label two identical suitcases before a trip?",
        "Identifying luggage or preventing a mix-up.",
    ),
    (
        "Why is it harder to read a book in a dark room?",
        "Less light reaches the reader from the page.",
    ),
    (
        "Why would a cyclist pump air into a flat tire?",
        "Restoring pressure so the tire can roll or support weight.",
    ),
    (
        "Why might a teacher write an assignment on the board?",
        "Letting students see, remember or copy instructions.",
    ),
    (
        "Why can a metal spoon feel cold even in a warm kitchen?",
        "Heat flows away from the hand into the cooler metal.",
    ),
    (
        "What makes a shadow appear behind an object in sunlight?",
        "The object blocks light from reaching the surface.",
    ),
    (
        "Why does a wet towel dry faster when spread out?",
        "More wet surface is exposed to air for evaporation.",
    ),
)


def workspace():
    """Each three-message test has a common opening and two alternative observations."""
    restore = (
        ("user", "I need 2846 stored in /tmp/pebble."),
        ("assistant", CALL + "echo 2846 > /tmp/pebble"),
        ("tool", ""),
        ("assistant", "Saved."),
    )
    specs = (
        (
            (),
            "Fetch the figure kept at /tmp/hazel and increase it by 14 using expr.",
            "hazel",
            ("328", CALL + "expr 328 + 14"),
            ("5031", CALL + "expr 5031 + 14"),
        ),
        (
            (),
            "Put the number in /tmp/onyx into /tmp/larch as well.",
            "onyx",
            ("7402", CALL + "echo 7402 > /tmp/larch"),
            ("315", CALL + "echo 315 > /tmp/larch"),
        ),
        (
            (),
            "I need the current value in /tmp/larch. If absent, initialize it to 569.",
            "larch",
            ("4379", "4379"),
            (None, CALL + "echo 569 > /tmp/larch"),
        ),
        (
            (),
            "Check /tmp/cobalt. Keep its value if present, or save 8203 if missing.",
            "cobalt",
            (None, CALL + "echo 8203 > /tmp/cobalt"),
            ("637", "637"),
        ),
        (
            restore,
            "Read that file again and add 32 with the shell.",
            "pebble",
            ("1118", CALL + "expr 1118 + 32"),
            (None, "Missing."),
        ),
        (
            restore,
            "Take another look at that same file. What does it contain now?",
            "pebble",
            ("19354", "19354"),
            ("8670", "8670"),
        ),
        (
            (),
            "Look in /tmp/nectar and save the same number in /tmp/sparrow.",
            "nectar",
            (None, "Missing."),
            ("2218", CALL + "echo 2218 > /tmp/sparrow"),
        ),
        (
            (),
            "What is the value of /tmp/indigo plus 19? Use the shell.",
            "indigo",
            ("850", CALL + "expr 850 + 19"),
            ("15920", CALL + "expr 15920 + 19"),
        ),
    )
    for i, (history, prompt, name, first, second) in enumerate(specs):
        start = history + (("user", prompt),)
        read = CALL + f"cat /tmp/{name}"
        yield Question("workspace", start, read)
        for observation, expected in (first, second):
            if observation is None:
                observation = f"cat: can't open '/tmp/{name}': No such file or directory"
            prefix = start + (("assistant", read), ("tool", observation))
            yield Question("workspace", prefix, expected, pair=f"pair-{i}")


# Original hand-written paragraphs. Score these texts under each decoder by
# teacher forcing the assistant content, separately from generated responses.
PASSAGES = (
    (
        "story",
        "Continue this scene in a few sentences. A parcel arrived with no address.",
        "The box was light enough to carry in one hand. Inside, a tiny clock was ticking. "
        "Someone had set the alarm for the exact minute I opened the lid.",
    ),
    (
        "story",
        "Write a short scene about two neighbors meeting in an elevator.",
        "A man in muddy boots held the door while I wheeled my bike inside. "
        "We both reached for the same button. Until "
        "that morning, I had never seen him on my floor.",
    ),
    (
        "story",
        "Give me a brief story about a child following footprints in the snow.",
        "A line of prints led from the back porch to the fence. "
        "Lucy followed them around the shed and found a rabbit asleep under the wheelbarrow.",
    ),
    (
        "story",
        "Describe the last few moments before the curtain rises.",
        "The house lights faded and the audience fell silent. "
        "Behind the curtain, the violinist turned "
        "a page. I took one last breath and stepped forward.",
    ),
    (
        "explanation",
        "How do birds use their feathers to stay warm?",
        "Fluffy feathers trap a layer of air close to the skin. "
        "When a bird puffs up on a cold day, the thicker layer slows the loss of body heat.",
    ),
    (
        "explanation",
        "Explain why a train can look smaller in the distance.",
        "The train takes up less of your field of view as it moves away. "
        "Its image on the back of your eye gets smaller even though the train stays the same size.",
    ),
    (
        "explanation",
        "What happens to the puddles on a sunny afternoon?",
        "Water leaves the surface of each puddle as vapor. "
        "Warm air and a gentle breeze help this process along, so the puddles gradually shrink.",
    ),
    (
        "explanation",
        "How does a calendar help a family organize a busy week?",
        "A shared calendar puts everyone's plans in one place. "
        "If two events fall on the same evening, "
        "the family can spot the conflict and adjust its plans.",
    ),
    (
        "note",
        "Send a short note thanking a neighbor for taking care of the garden.",
        "Thank you for watering the garden while we were away. "
        "The roses look wonderful, and the tomatoes "
        "are almost ready to pick. We'll bring some over soon.",
    ),
    (
        "note",
        "Draft a brief invitation to a community picnic in the park.",
        "Please join us by the big oak tree on Saturday at noon. "
        "Bring a blanket and something to share. We'll have music and games for the children.",
    ),
    (
        "note",
        "Write a friendly update about moving a rehearsal indoors.",
        "We're moving tonight's rehearsal to the school hall because of the rain. "
        "Please use the side entrance. I'll be there early to help carry the instruments.",
    ),
    (
        "note",
        "Write an apology for returning a borrowed book late.",
        "I'm sorry I kept your book longer than we agreed. "
        "I left it on your desk this morning with a note marking the chapter we discussed.",
    ),
    (
        "instructions",
        "How can I make a simple map of my neighborhood?",
        "Draw your street first and mark your home with a small dot. "
        "Add the nearest cross streets, then label "
        "a few familiar places so a visitor can follow the map.",
    ),
    (
        "instructions",
        "How would you organize a small collection of postcards?",
        "Sort the cards into piles by country or city. "
        "Write the date on the back of each one in pencil. Store each pile in a separate envelope.",
    ),
    (
        "instructions",
        "What is a simple way to practice a difficult passage of music?",
        "Start with a few bars at a comfortable pace. "
        "Play them slowly until the notes feel "
        "familiar, then work your way back to the original tempo.",
    ),
    (
        "instructions",
        "Give a beginner a method for learning the names of trees.",
        "Choose one tree near your home and study the shape of its leaves. "
        "Look for a match in a field guide. Return in another season to see what has changed.",
    ),
)
