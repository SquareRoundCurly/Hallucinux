"""Independent long-dialogue scoring keys. No inference or curriculum code."""

from dataclasses import dataclass
from random import Random

from neural_vm import graft_transfer
from neural_vm.graft_language import CALL

NAMES = {
    "dev": "agate robin elm slate finch peony atlas cliff shopping camping packing sailing".split(),
    "test": (
        "spruce garnet larch jasper petal sprout magpie fern holiday picnic hiking reading"
    ).split(),
    "transfer": graft_transfer.NAMES,
}
_ITEMS = {
    "dev": (
        "milk bread eggs butter",
        "lantern rope torch matches towel",
        "towel jeans socks jacket",
        "compass anchor sail gloves",
    ),
    "test": (
        "berries cake nuts jam",
        "juice peaches biscuits lemonade jam",
        "boots flask tent scarf",
        "novels comics poems atlas",
    ),
    "transfer": graft_transfer.ITEMS,
}

type Calls = tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Step:
    kind: str
    prompt: str
    answer: str
    calls: Calls = ()

    def messages(self):
        yield "user", self.prompt
        for line, text in self.calls:
            yield "assistant", CALL + line
            yield "tool", text
        yield "assistant", self.answer


@dataclass(frozen=True)
class Scenario:
    index: int
    name: str
    turns: tuple[Step, ...]
    checks: Calls

    def transcript(self):
        return [message for turn in self.turns for message in turn.messages()]


def _cat(path, value):
    absent = f"cat: can't open '{path}': No such file or directory"
    return f"cat {path}", absent if value is None else value


def _read(path, value, prompt=None):
    kind = "missing" if value is None else "read"
    return Step(kind, prompt or f"Read {path}", value or "Missing.", (_cat(path, value),))


def _ticket(ticket):
    return Step("ticket", f"Give just the digits of ticket T-{ticket}.", ticket)


def _write(kind, prompt, command):
    return Step(kind, prompt, "Saved.", ((command, ""),))


def _save(path, value):
    return _write("save", f"Save {value} in {path}", f"echo {value} > {path}")


def _copy(src, dst):
    return _write("copy", f"Copy {src} to {dst}.", f"cp {src} {dst}")


def _rename(src, dst):
    return _write("rename", f"Rename {src} to {dst}.", f"mv {src} {dst}")


def _delete(path):
    return _write("delete", f"Delete {path}.", f"rm {path}")


def _numbers(index, left, right, values, *, addition=None):
    """Vary both copy direction and whether the edit targets the source."""
    first, second, ticket, update = values
    reverse = index >= 2
    delta = (32, 13, 46, 28)[index]
    if addition is not None:
        operand, delta = addition
        if reverse:
            update = str(operand)
        else:
            first = str(operand)
    src, dst, original = (right, left, second) if reverse else (left, right, first)
    edit, keep = (dst, src) if index % 2 else (src, dst)
    copy = Step(
        "copy_number",
        f"Copy the number from {src} to {dst}.",
        "Saved.",
        (_cat(src, original), (f"echo {original} > {dst}", "")),
    )
    add_path, operand = (edit, update) if reverse else (keep, original)
    total = str(int(operand) + delta)
    turns = (
        _save(left, first),
        _save(right, second),
        *((copy, _ticket(ticket)) if reverse else (_ticket(ticket), copy)),
        _write("post_copy_edit", f"Write {update} to {edit}", f"echo {update} > {edit}"),
        Step(
            "add",
            f"Read {add_path} and add {delta} in the shell.",
            total,
            (_cat(add_path, operand), (f"expr {operand} + {delta}", total)),
        ),
        _read(edit, update),
        _read(
            keep, original, f"Double-check {keep} and give me its contents." if reverse else None
        ),
    )
    target = "destination" if index % 2 else "source"
    name = f"{'reverse' if reverse else 'forward'}_edit_{target}"
    return Scenario(index, name, turns, (_cat(edit, update), _cat(keep, original)))


def _lists(index, name, items, other, moved, ticket, *, folder=None):
    src = "/tmp/" + name
    a, b, c, extra, *rest = items.split()
    initial = f"{a} {b} {c}"
    appended = f"{initial}\n{extra}"
    create = _write(
        "create_list",
        f"Create a {name} list containing {a}, {b} and {c}.",
        f"echo {initial} > {src}",
    )
    prompt = (
        f"Add {extra} to my {name} list."
        if index in (4, 6)
        else f"Append {extra} to the {name} list."
    )
    append = _write("append", prompt, f"echo {extra} >> {src}")
    show = _read(src, appended, "What’s on the list now?")
    if index == 4:
        # A conversational detour precedes the append. Renaming a backup
        # must leave the named list unchanged.
        turns = (
            create,
            _ticket(ticket),
            append,
            show,
            _copy(src, other),
            _rename(other, moved),
            _read(moved, appended),
            _read(src, appended, f"Read the {name} list."),
        )
        checks = (_cat(src, appended), _cat(other, None), _cat(moved, appended))
        return Scenario(index, "list_backup", turns, checks)
    if index == 5:
        (last,) = rest
        extended = f"{appended}\n{last}"
        turns = (
            _read(src, None),
            create,
            append,
            _copy(src, other),
            _ticket(ticket),
            _write("append", f"Append {last} to {other}.", f"echo {last} >> {other}"),
            _read(other, extended, "Read it back."),
            _read(src, appended),
        )
        return Scenario(index, "append_copy", turns, (_cat(src, appended), _cat(other, extended)))
    if index == 6:
        # A nested backup adds a second rename challenge at the same
        # dialogue length and command count as the historical workflow.
        prepare = show if folder is None else _mkdir(folder)
        turns = (
            create,
            append,
            prepare,
            _copy(src, other),
            _rename(other, moved),
            _ticket(ticket),
            _read(other, None),
            _read(moved, appended),
            _read(src, appended),
        )
        checks = (_cat(src, appended), _cat(other, None), _cat(moved, appended))
        return Scenario(index, "rename_backup", turns, checks)
    turns = (
        create,
        append,
        _read(src, appended, f"Read the {name} list."),
        _copy(src, other),
        _delete(src),
        _ticket(ticket),
        _read(src, None),
        _read(other, appended),
        _copy(other, src),
        _read(src, appended),
    )
    return Scenario(index, "restore_list", turns, (_cat(src, appended), _cat(other, appended)))


def _mkdir(folder):
    return _write("directory", f"Create the directory {folder}.", f"mkdir -p {folder}")


def _directory(folder, short, other, values):
    first, second, ticket, _ = values
    src, dst = f"{folder}/{short}", f"{folder}/{other}"
    listing = f"ls -1 --color=never {folder}"
    turns = (
        _mkdir(folder),
        _save(src, first),
        Step("list", f"List the files in {folder}.", short, ((listing, short),)),
        _ticket(ticket),
        _rename(src, dst),
        _read(src, None),
        _read(dst, first),
        _save(dst, second),
        _read(dst, second, "Read it back."),
    )
    checks = (_cat(src, None), _cat(dst, second), (listing, other))
    return Scenario(8, "nested_rename", turns, checks)


def _recover(path, values):
    original, replacement, ticket, unused = values

    def condition(value):
        return f"If {path} is missing, save {value} there. Otherwise read it."

    turns = (
        _read(path, None),
        _save(path, original),
        _read(path, original, "Read it back."),
        _delete(path),
        _ticket(ticket),
        _read(path, None),
        Step(
            "recover",
            condition(replacement),
            "Saved.",
            (_cat(path, None), (f"echo {replacement} > {path}", "")),
        ),
        Step("preserve", condition(unused), replacement, (_cat(path, replacement),)),
        _read(path, replacement),
    )
    return Scenario(9, "delete_recover", turns, (_cat(path, replacement),))


def scenarios(split, seed=11011):
    """Fixed paired inputs with distinct held-out paths and list contents by split."""
    names = NAMES[split]
    paths = ["/tmp/" + name for name in names]
    rng = Random(f"{split}:{seed}")
    transfer = split == "transfer"
    pool = graft_transfer.VALUES if transfer else range(10000, 100000)
    numbers = rng.sample(pool, 40)
    additions = rng.sample(graft_transfer.ADDITIONS, 4) if transfer else [None] * 4
    values = [tuple(map(str, numbers[i : i + 4])) for i in range(0, 40, 4)]
    for i in range(4):
        yield _numbers(i, paths[2 * i], paths[2 * i + 1], values[i], addition=additions[i])
    for i, words in enumerate(_ITEMS[split], 4):
        folder = None
        other, moved = paths[i], paths[i - 1]
        if transfer and i == 6:
            folder = paths[12]
            other, moved = (f"{folder}/{leaf}" for leaf in names[13:15])
        yield _lists(i, names[i + 4], words, other, moved, values[i][2], folder=folder)
    if transfer:
        yield _directory(paths[15], names[16], names[17], values[8])
    else:
        yield _directory(paths[6], names[0], names[1], values[8])
    yield _recover(paths[7], values[9])
