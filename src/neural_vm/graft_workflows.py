"""Synthetic training chats for Goal 011. No model, workspace or shell execution."""

from random import Random
from typing import NotRequired

from neural_vm.graft_curriculum import Chat
from neural_vm.graft_data import HELD_OUT_NAMES, Example, _mix

RESERVED = HELD_OUT_NAMES | frozenset(
    "hazel onyx larch cobalt pebble nectar sparrow indigo nimbus lyric jasper citron "
    "agate robin elm slate finch peony atlas cliff shopping camping packing sailing spruce "
    "garnet petal sprout magpie fern holiday picnic hiking reading".split()
)
HELD_ITEMS = frozenset(
    "milk bread eggs butter lantern rope torch matches towel jeans socks jacket compass anchor "
    "sail gloves berries cake nuts jam juice peaches biscuits lemonade boots flask tent scarf "
    "novels comics poems atlas".split()
)

# Each split has independent words, list names and path components. The same
# component may appear in a flat filename or as part of a nested path.
_FILES = (
    "desk sky note card work lake flags pocket tablet music river sketch paper recipes "
    "bookmark notebook memo draft album guide photo puzzle register address archive "
    "postbox price report bulletin receipt cactus apricot stencil calendar feedback "
    "avocado cupcake penguin badge castle backpack sketchbook laundry diary orchard".split(),
    "loft gum bark valley drone stamp winter sample zebra chalk review grocerybox "
    "pillow parcel summary passport cabbage marble notebookcase".split(),
)
_PREFIX = (
    "red blue tiny tidy old big art car bus home job ice cat fox top pin oak sea sand rain".split(),
    "wet low odd dim air wild dry toy day hot".split(),
)
_SUFFIX = (
    "bag box tag log bin lab mat day room pad book file list map card spot desk pen lamp".split(),
    "hat hub sock set pot hill mill wall mark rack page".split(),
)
_LISTS = (
    (
        (
            "grocery pantry lunch dinner weekly market breakfast dessert snack recipe supper "
            "food fruit cooking meal bakery party drinks kitchen weekend takeaway".split(),
            "rice oats bun tea peas corn pear beans soup pasta ham tuna salt soda apple plum "
            "onion rolls cream mango lemon honey kale salad sauce sugar pie lime chips".split(),
        ),
        (
            "office school supply project class work craft desk studio paint printing hobby "
            "errand task workshop art homework drawing supplies equipment stationery".split(),
            "pen pad pins paper tape clips glue ruler ink notes paint pens tags cards wire "
            "file string brush yarn bags chalk pin tacks wood foil felt cord".split(),
        ),
    ),
    (
        (
            "brunch buffet treats canteen cafe fridge".split(),
            "fish beef cheese rye water bean yogurt grape melon olive fig bacon ginger".split(),
        ),
        (
            "college sewing design writing materials".split(),
            "wax nib silk cloth bolts thread dye spools lace wool quilt floss".split(),
        ),
    ),
)


# Lowercase names occur after a space in ordinary prose and directly after
# a slash in commands. Both spellings must represent the very same label.
_ACTIVITIES = """
acting adding adopting aiming airing altering angling answering applying archiving arranging
asking auditing awarding backing bagging baking balancing banking bathing batting beating
bending biking binding birding blending blocking boating boiling booking bouncing bowling
boxing branding breaking brewing bringing brushing building burning buying calling carrying
carving catching changing charging chasing checking choosing cleaning clearing climbing
closing coaching coding coloring comparing composting computing counting covering crafting
creating crossing cutting cycling dancing dating decorating digging dining diving donating
draining driving drying earning eating editing emailing ending entering escaping exploring
feeding fencing filling filming finding finishing fishing fixing flying folding following
framing freezing funding gaming gardening gathering gifting giving gliding golfing grading
growing guiding handling hanging heading heating helping hiding holding hosting hunting
ironing joining jogging jumping kayaking keeping kicking knitting labeling landing leading
learning leaving lending lifting lighting listening loading locking logging mailing making
managing mapping marking matching measuring meeting mixing modeling moving naming noting
opening ordering organizing paddling painting parking paying peeling picking planning
planting playing posting pouring preparing pressing pricing producing pulling pushing racing
raising recording recycling renting repairing resting returning riding rolling rowing running
saving scanning scoring sealing searching selling sending serving setting sharing shipping
showing singing skating skiing sleeping slicing sorting speaking spinning starting staying
storing studying styling surfing swimming taking talking teaching testing throwing timing
tracking trading training traveling trying turning typing using visiting waiting walking
washing watching wearing weighing winning working wrapping zooming
""".split()
_LABELS = """
summer autumn spring family support daily evening morning reunion fitness adventure
stitching movie weekend wildlife nursery travel museum theater campaign science flowers
mountain riverside snowstorm cabin beach bike club practice choir banquet delivery
performance schedule rehearsal parade rally cinema garden outdoor rainfall classroom
conference stage university team league errands tournament debate tournament
roadtrip outfit session voyage journey foodtruck playground
childcare exhibition household wedding birthday barbecue softball
festival fall football baseball hockey soccer tennis sports games
bathroom bedroom closet storage cart citybreak toolkit
medicine linen cupboard weekendtrip suitcase toolbox inventory bookstore
projector sunshine wishlist springtime basket charity soccerteam cookout restaurant
schooltrip outdoors artshow business concert showtime course
lucas sophia samuel felix nadia joyce alec emily joseph alex jamie taylor casey
ruby clara jonah nora evelyn violet matthew maya elena henry elise bruno gwen simon
""".split()
_THINGS = """
apples pears lemons grapes banana melon orange grape cherry peach berry kiwi lime
carrot carrots potato tomato celery pepper garlic dill basil thyme mint sage chives pea yam
onion lettuce radish peas spinach beet ginger nutmeg spices cheese toast
bagel bacon muffin biscuit waffle pizza pie cookies roll bun coffee cocoa sugar
honey syrup broth corn beans popcorn cream yogurt cups plates forks spoons knives
bowls bottle jar lid bottle mugs glasses trays tin tins jars bag bags box boxes sack cans
handbag purse wallet keys key phone charger cable cords plugs camera lens tripod watch
headset radio tablet laptop mouse clock lamp tools drill hammer screws nails brush wipes
pail bucket sponge soap paste cloth rags broom mop cleaner polish wax towels sheets mats
clothes shirt shirts pants shoes coats dress skirt shorts sweater belt caps hats ties
glove helmet mask glasses pads skates racket ball bats kite cards games dice dolls blocks
books book maps diary guide labels posters folders pens clips glue markers tape paints foil
eraser chalk pad pencil flag ribbon stickers tags stamps tickets receipt stamps brush frame
balloon vase flowers candles gift gifts lights bulbs cable stool table chair cushion rug
pillow rock stone shell shells sand soil seeds roots leaves grass mulch hose pot pots shovel
twine pliers wrench saw bends hinges chain timer tape pins beads string thread fabric zip
rubber wheels basket cones wheel bell horn whistle flute guitar drum music photo photos
parcel package radios fan lock button buttons mirror comb apron cap sunhat
paper wrap treats ham soup rolls apple scent apricot freezer
""".split()


def _expanded_vocab():
    # Reserve both original vocabularies before partitioning the expansion.
    # Split the sorted words reproducibly with a separate random stream.
    seen = set(RESERVED | HELD_ITEMS)
    for split in (0, 1):
        seen.update(_FILES[split])
        seen.update(a + b for a in _PREFIX[split] for b in _SUFFIX[split])
        for titles, items in _LISTS[split]:
            seen.update(titles)
            seen.update(items)
    rng = Random("goal011-diverse-v1")
    vocab = []
    for words, limit in ((_ACTIVITIES, 11), (_LABELS, 11), (_THINGS, 7)):
        fresh = sorted({word for word in words if len(word) <= limit} - seen)
        seen.update(fresh)
        rng.shuffle(fresh)
        boundary = len(fresh) // 6
        vocab.append((fresh[boundary:], fresh[:boundary]))
    return tuple((vocab[0][i] + vocab[1][i], vocab[2][i]) for i in (0, 1))


_EXPANDED = _expanded_vocab()


class Workflow(Example):
    pair: NotRequired[str]


def _paths(rng, validation, diverse=False):
    def name():
        if diverse and rng.random() < 0.45:
            return rng.choice(_EXPANDED[validation][0])
        if rng.randrange(2):
            return rng.choice(_FILES[validation])
        return rng.choice(_PREFIX[validation]) + rng.choice(_SUFFIX[validation])

    a = name()
    b = name()
    while a == b:
        b = name()
    return "/tmp/" + a, "/tmp/" + b


def _number(rng, validation):
    # Keep concrete input values and ticket codes out of the other split.
    while True:
        n = rng.randint(100, rng.choice((9999, 99999, 99999, 999999)))
        if (n % 11 == 0) == validation:
            return str(n)


def _turn(prompt, *calls, answer=None) -> Chat:
    """Write known target messages for a turn, never interpret command strings."""
    messages = [("user", prompt)]
    for command, output in calls:
        messages.extend([("assistant", "linux\n" + command), ("tool", output)])
    messages.append(("assistant", calls[-1][1] if answer is None else answer))
    return messages


def _change(prompt, command):
    return _turn(prompt, (command, ""), answer="Saved.")


def _read(prompt, path, value):
    if value is None:
        error = f"cat: can't open '{path}': No such file or directory"
        return _turn(prompt, ("cat " + path, error), answer="Missing.")
    return _turn(prompt, ("cat " + path, value))


def _interrupt(rng, validation):
    code = _number(rng, validation)
    question = rng.choice(
        (
            f"Give just the digits of ticket T-{code}.",
            f"Quick detour. Which digits are in code R{code}?",
            f"Repeat the digits of label {code}-A without the letter.",
        )
    )
    return _turn(question, answer=code)


def _write(rng, path, value):
    prompt = rng.choice(
        (
            f"Save {value} in {path}",
            f"Write {value} to {path}",
            f"Put {value} in {path}.",
            f"Store {value} in a file named {path[5:]}.",
            f"Create a file called {path[5:]} containing {value}.",
        )
    )
    return _change(prompt, f"echo {value} > {path}")


def _lists(rng, validation, family, diverse=False):
    names, items = rng.choice(_LISTS[validation])
    if diverse and rng.random() < 0.85:
        names, items = _EXPANDED[validation]
    name = rng.choice(names)
    path = "/tmp/" + name
    title = name + " list"
    article = "an" if name[0] in "aeiou" else "a"
    # Bound even the longest commands before BPE merges.
    while True:
        values = rng.sample(items, rng.randint(2, 3))
        line = " ".join(values)
        if len(line) <= 16 and len(set(values)) == len(values):
            break
    more, last, unseen = rng.sample([item for item in items if item not in values], 3)
    conjunction = ", and " if len(values) > 2 and rng.getrandbits(1) else " and "
    phrase = ", ".join(values[:-1]) + conjunction + values[-1]
    request = rng.choice(
        (
            f"Create {article} {title} containing {phrase}.",
            f"Start {article} {title} with {phrase}.",
            f"Make me {article} {title} with {phrase}.",
            f"Start my {title} with {phrase}.",
            f"Create my {title} with {', '.join(values)}.",
        )
    )
    create = _change(request, f"echo {line} > {path}")

    def append(item, named):
        target = title if named else "list"
        prompt = rng.choice(
            (
                f"Add {item} to my {target}.",
                f"Append {item} to the {target}.",
                f"Add {item} to the {target}.",
                f"Put {item} at the end of my {target}.",
            )
        )
        return _change(prompt, f"echo {item} >> {path}")

    def question(named):
        target = title if named else "list"
        return rng.choice(
            (
                f"Read the {target}.",
                f"Show me my {target}.",
                f"What's on the {target} now?",
                f"What’s on the {target} now?",
                f"What is on my {target}?",
                f"Show the {target}.",
            )
        )

    if family == "list_create":
        return [create]
    if family == "list_append":
        return [append(more, True)]
    if family == "list_read":
        return [_read(question(True), path, rng.choice((line, line + "\n" + more, None)))]
    named = rng.random() < 0.65
    chat = create
    if rng.randrange(4) == 0:
        chat += _interrupt(rng, validation)
    chat += append(more, named)
    visible = line + "\n" + more
    if family == "list_replace":
        chat += _change(
            f"Replace my {title} with {last} and {unseen}.", f"echo {last} {unseen} > {path}"
        )
        visible = last + " " + unseen
    elif rng.randrange(4) == 0:
        chat += append(last, named)
        visible += "\n" + last
    ask = question(named)
    ordinary = chat + _read(ask, path, visible)
    if family == "list_pair":
        # A writer outside the conversation changed the final line.
        changed = visible.rsplit("\n", 1)[0] + "\n" + unseen
        return [ordinary, chat + _read(ask, path, changed)]
    return [ordinary]


def _copy(rng, source, dest):
    return _change(
        rng.choice(
            (
                f"Copy {source} to {dest}.",
                f"Make a copy of {source} at {dest}.",
                f"Copy the file {source} into {dest}.",
            )
        ),
        f"cp {source} {dest}",
    )


def _files(rng, validation, family, diverse=False):
    a, b = _paths(rng, validation, diverse)
    _, words = rng.choice(_LISTS[validation])
    first, second, third = rng.sample(words, 3)
    value = first + " " + second if rng.getrandbits(1) else first
    new = third
    if rng.randrange(3) == 0:
        value = _number(rng, validation)
        new = _number(rng, validation)
        while new == value:
            new = _number(rng, validation)
    start = _write(rng, a, value)
    prompt = rng.choice((f"Read {a}", f"Show me {a}.", f"Read the file named {a[5:]}."))
    if family == "write":
        return [start]
    if family == "append":
        return [_change(f"Append {new} to {a}.", f"echo {new} >> {a}")]
    if family == "read":
        return [_read(prompt, a, rng.choice((value, value + "\n" + new, None)))]
    if family == "verify":
        return [
            _turn(
                f"Write {value} to {a} and read it back.",
                (f"echo {value} > {a}", ""),
                ("cat " + a, value),
            )
        ]
    if family == "copy":
        return [_copy(rng, a, b)]
    if family in ("error_pair", "recovery"):
        command, request, verb = rng.choice(
            (
                (f"cp {a} {b}", f"Copy {a} to {b}.", "stat"),
                (f"mv {a} {b}", f"Rename {a} to {b}.", "rename"),
                (f"rm {a}", f"Delete {a}.", "remove"),
            )
        )
        error = f"{command[:2]}: can't {verb} '{a}': No such file or directory"
        failed = _turn(request, (command, error), answer="Missing.")
        success = _change(request, command)
        if family == "error_pair":
            return [success, failed]
        return [failed + start + success]
    if family in ("rename", "move"):
        action = rng.choice(("Rename", "Move"))
        move = _change(f"{action} {a} to {b}.", f"mv {a} {b}")
        if family == "rename":
            return [move]
        old = rng.choice((f"Read {a}", "Read the old path."))
        latest = rng.choice((f"Read {b}", "Read the renamed file."))
        return [start + move + _read(old, a, None) + _read(latest, b, value)]
    if family in ("remove", "delete"):
        remove = _change(rng.choice((f"Delete {a}.", f"Remove {a}.")), "rm " + a)
        if family == "remove":
            return [remove]
        chat = start + remove + _read(prompt, a, None) + _write(rng, a, new)
        return [chat + _read("Read it back.", a, new)]
    if family == "conditional_pair":
        request = f"If {a} is missing, save {value} there. Otherwise read it."
        missing = f"cat: can't open '{a}': No such file or directory"
        return [
            _read(request, a, new),
            _turn(request, ("cat " + a, missing), (f"echo {value} > {a}", ""), answer="Saved."),
        ]
    if family == "file_pair":
        ask = rng.choice((prompt, "Read it back.", "Check the file again."))
        return [start + _read(ask, a, text) for text in (value, new)]
    if family == "earlier":
        chat = start + _write(rng, b, new)
        if rng.getrandbits(1):
            chat += _interrupt(rng, validation)
        if rng.getrandbits(1):
            return [chat + _read(rng.choice((prompt, "Read the first file again.")), a, value)]
        return [chat + _read(rng.choice((f"Read {b}", "Read the second file.")), b, new)]
    if family == "copy_edit":
        chat = start + _copy(rng, a, b)
        edit_source = rng.getrandbits(1)
        path = a if edit_source else b
        role = "original" if edit_source else "copy"
        target = rng.choice((path, path, "the " + role))
        if rng.getrandbits(1):
            chat += _change(f"Append {new} to {target}.", f"echo {new} >> {path}")
            edited = value + "\n" + new
        else:
            chat += _change(f"Overwrite {target} with {new}.", f"echo {new} > {path}")
            edited = new
        original = rng.choice((f"Read {a}", "Read the original.", "Read the original file again."))
        copy = rng.choice((f"Read {b}", "Read the copy.", "Show me the copied file."))
        reads = [
            _read(original, a, edited if edit_source else value),
            _read(copy, b, value if edit_source else edited),
        ]
        rng.shuffle(reads)
        return [chat + reads[0] + reads[1]]
    raise ValueError(f"unknown file task {family}")


def _directory(rng, validation, family, diverse=False):
    path, other = _paths(rng, validation, diverse)
    child = other[5:]
    nested = path + "/" + child
    make = rng.choice(
        (
            f"Create the directory {path}.",
            f"Make a folder called {path[5:]}.",
            f"Create a folder at {path}.",
        )
    )
    mkdir = _change(make, "mkdir -p " + path)
    show = rng.choice((f"List the files in {path}.", f"What's in the directory {path}?"))
    sibling = rng.choice([n for n in _FILES[validation] if n not in (child, path[5:])])
    both = rng.getrandbits(1)
    names = "\n".join(sorted((child, sibling))) if both else child
    listing = _turn(show, ("ls -1 --color=never " + path, names))
    if family == "mkdir":
        return [mkdir]
    if family == "listing":
        return [listing]
    value = rng.choice(("ink", "tea") if not validation else ("rye", "wax"))
    save = _change(f"Write {value} to {nested}", f"echo {value} > {nested}")
    if both:
        dest = path + "/" + sibling
        save += _change(f"Save {value} in {dest}", f"echo {value} > {dest}")
    return [mkdir + save + listing + _read(f"Read {nested}", nested, value)]


def _numbers(rng, validation, family, diverse=False):
    a, b = _paths(rng, validation, diverse)
    value = _number(rng, validation)
    other = _number(rng, validation)
    while value == other:
        other = _number(rng, validation)
    prompt = rng.choice(
        (f"Copy the number from {a} to {b}.", f"Read {a} and save its value in {b}.")
    )

    def copy(n):
        return _turn(prompt, ("cat " + a, n), (f"echo {n} > {b}", ""), answer="Saved.")

    if family == "number_copy":
        return [copy(value)]
    start = _write(rng, a, value)
    if family == "number_edit":
        updated = _number(rng, validation)
        while updated in (value, other):
            updated = _number(rng, validation)
        chat = start + _write(rng, b, other) + copy(value)
        edit_source = rng.getrandbits(1)
        chat += _write(rng, a if edit_source else b, updated)
        if rng.getrandbits(1):
            return [
                chat + _read("Read the original file again.", a, updated if edit_source else value)
            ]
        return [chat + _read("Read the copy.", b, value if edit_source else updated)]
    if rng.randrange(3) == 0:
        start += _interrupt(rng, validation)
    if family == "number_copy_pair":
        return [start + copy(n) for n in (value, other)]
    delta = rng.randint(1, 99)
    ask = f"Read {a} and add {delta} in the shell."

    def add(n):
        return _turn(ask, ("cat " + a, n), (f"expr {n} + {delta}", str(int(n) + delta)))

    if family == "number_add":
        return [add(value)]
    return [start + add(n) for n in (value, other)]


_TASKS = {
    "list_create": 7,
    "list_append": 7,
    "list_read": 5,
    "list_series": 9,
    "list_replace": 2,
    "write": 5,
    "append": 3,
    "read": 4,
    "verify": 3,
    "earlier": 4,
    "copy": 4,
    "copy_edit": 7,
    "move": 3,
    "rename": 3,
    "remove": 3,
    "delete": 3,
    "mkdir": 3,
    "listing": 2,
    "directory": 4,
    "number_copy": 3,
    "number_edit": 6,
    "number_add": 3,
    "recovery": 3,
}
_PAIRS = {
    "list_pair": 3,
    "file_pair": 2,
    "conditional_pair": 2,
    "number_copy_pair": 2,
    "number_add_pair": 1,
    "error_pair": 2,
}


def rows(seed: int, count: int, *, validation: bool = False, diverse: bool = False):
    """Yield adjacent observation pairs and independent chats in a shuffled task order."""
    if type(seed) is not int or type(count) is not int or count < 1:
        raise ValueError("expected an integer seed and positive count")
    rng = Random(seed)
    pairs = count // 8

    def weights(tasks):
        if not diverse:
            return tasks
        return {key: n * (2 if key.startswith("list_") else 1) for key, n in tasks.items()}

    tasks = _mix(rng, weights(_TASKS), count - 2 * pairs) + _mix(rng, weights(_PAIRS), pairs)
    rng.shuffle(tasks)
    for i, family in enumerate(tasks):
        if family.startswith("list_"):
            render = _lists
        elif family.startswith("number_"):
            render = _numbers
        elif family in ("directory", "listing", "mkdir"):
            render = _directory
        else:
            render = _files
        examples = render(rng, validation, family, diverse)
        if len(examples) != 1 + (family in _PAIRS):
            raise ValueError("unexpected task multiplicity")
        for chat in examples:
            row = Workflow(family=family, chat=chat)
            if family in _PAIRS:
                row["pair"] = ("validation" if validation else "train") + f"-{i}"
            yield row
