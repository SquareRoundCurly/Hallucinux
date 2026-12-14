"""Follow-up trial after freezing the first Goal 011 evaluation. No evaluation paths as inputs."""

import argparse
import json
from pathlib import Path
from random import Random

from generate_graft_context import save_splits
from generate_graft_mixture import unpack
from train_graft import load_corpus

from neural_vm.graft_workflows import _change, _read


def component(rng, validation):
    # Disjoint generated names, with both single and multi-token pieces.
    start = rng.choice("vwxyz" if validation else "bcdfghjklmnprst")
    return (
        start
        + rng.choice(("el", "in", "an", "or", "ub", "ul", "ar", "er", "ot"))
        + rng.choice(
            (
                "ma",
                "ti",
                "sen",
                "ton",
                "dol",
                "ra",
                "ley",
                "rin",
                "ker",
                "ber",
                "win",
                "lan",
                "ron",
                "pes",
                "ven",
                "sis",
                "lin",
                "sto",
                "nal",
                "now",
                "bar",
                "mis",
                "ce",
                "ella",
                "sky",
                "king",
                "ness",
                "der",
                "f",
                "mp",
                "ch",
                "th",
                "ish",
                "ed",
                "ary",
                "ify",
                "ing",
                "ment",
            )
        )
    )


def nested(rng, validation):
    def parent(depth):
        return (
            "/tmp/" + "/".join(component(rng, validation) for _ in range(depth)) + "/"
            if depth
            else "/tmp/"
        )

    # Balance shared, disjoint, shortened and extended target prefixes.
    src = parent(rng.choice((0, 1, 1, 1, 2)))
    dst = src if rng.random() < 0.56 else parent(rng.choice((0, 1, 1, 2)))
    first = src + component(rng, validation)
    second = dst + component(rng, validation)
    while first == second:
        second = dst + component(rng, validation)
    task = rng.choice(("rename", "rename", "move", "move", "copy", "copy", "write", "read"))
    if task in ("rename", "move", "copy"):
        verb = task.capitalize()
        prompt = f"{verb} {first} to {second}."
        command = "cp" if task == "copy" else "mv"
        chat = _change(prompt, f"{command} {first} {second}")
    else:
        text = str(rng.randint(1000, 99999))
        if task == "write":
            chat = _change(f"Save {text} in {first}", f"echo {text} > {first}")
        else:
            chat = _read(f"Read {first}", first, text)
    return dict(family=f"nested_{task}", chat=chat)


def augment(pool, seed, n, validation):
    rng = Random(seed)
    retained = [unpack(row) for row in rng.sample(pool, n * 3 // 5)]
    retained.extend(nested(rng, validation) for _ in range(n - len(retained)))
    rng.shuffle(retained)
    return retained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, default=Path("artifacts/goal011/tool3"))
    parser.add_argument("--seed", type=int, default=1121)
    args = parser.parse_args()
    train, valid, meta = load_corpus(args.parent)
    rows = augment(train, args.seed, 16000, False)
    validation = augment(valid, args.seed + 1, 640, True)
    result = save_splits(
        args.out,
        args.seed,
        rows,
        validation,
        "Synthetic path-copying tasks and workspace rehearsal.",
    )
    result.update(parent=meta["manifest_sha256"])
    (args.out / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for group in ("train", "validation"):
        print(group, result[group]["chats"], result[group]["sha256"])


if __name__ == "__main__":
    main()
