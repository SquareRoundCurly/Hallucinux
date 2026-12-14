"""Rehearse file workflows while broadening additive shell requests for the workspace expert."""

import argparse
import json
from pathlib import Path
from random import Random

from generate_graft_context import save_splits
from generate_graft_mixture import unpack
from train_graft import load_corpus

from neural_vm.graft_data import _add


def arithmetic(rng, validation):
    # Exclude pairs from the public two-digit arithmetic probes and split on operands.
    choices = [i for i in range(10, 100) if i % 10 != 7 and (i % 5 == 1) == validation]
    a, b = rng.sample(choices, 2)
    activity = rng.choice(
        (
            f"add {a} and {b}",
            f"sum {a} and {b}",
            f"calculate {a} + {b}",
            f"compute {a} plus {b}",
            f"evaluate {a} + {b}",
            f"add {a} to {b}",
        )
    )
    how = rng.choice(
        (
            "in a shell",
            "with a shell",
            "with the Linux shell",
            "using the terminal",
            "via the shell",
            "using the shell",
            "with Linux",
            "in the workspace shell",
            "on the command line",
            "with the terminal",
        )
    )
    pre = rng.choice(("Please ", "Could you ", "Can you ", "I need you to ", "Just ", ""))
    request = rng.choice((f"{pre}{activity} {how}.", f"{how}, {pre.lower()}{activity}."))
    return dict(
        family="shell_rehearsal", chat=[("user", request[0].upper() + request[1:]), *_add(a, b)]
    )


def augment(pool, seed, n, validation):
    rng = Random(seed)
    retained = [unpack(row) for row in rng.sample(pool, n - n // 4)]
    retained.extend(arithmetic(rng, validation) for _ in range(n // 4))
    rng.shuffle(retained)
    return retained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, default=Path("artifacts/goal011/tool2"))
    parser.add_argument("--seed", type=int, default=1118)
    args = parser.parse_args()
    train, valid, meta = load_corpus(args.parent)
    rows = augment(train, args.seed, 14400, False)
    validation = augment(valid, args.seed + 1, 512, True)
    result = save_splits(
        args.out, args.seed, rows, validation, "Synthetic workflow rehearsal and shell sums."
    )
    result.update(parent=meta["manifest_sha256"])
    (args.out / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for group in ("train", "validation"):
        print(group, result[group]["chats"], result[group]["sha256"])


if __name__ == "__main__":
    main()
