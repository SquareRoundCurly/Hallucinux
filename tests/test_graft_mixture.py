"""Current-turn supervision is derived from gold training rows only."""

import importlib
from pathlib import Path
from random import Random

import pytest


@pytest.fixture
def mix(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("generate_graft_mixture")


def test_standalone_sample_cannot_drop_required_referents(mix):
    short = [
        ("user", "Read /tmp/pot"),
        ("assistant", "linux\ncat /tmp/pot"),
        ("tool", "5"),
        ("assistant", "5"),
    ]
    assert mix.explicit(short)
    assert not mix.explicit([("user", "Read /tmp/pottery"), *short[1:]])
    assert not mix.explicit([("user", "Read it back."), *short[1:]])
    assert not mix.explicit(
        [("user", "Copy /tmp/pot"), ("assistant", "linux\ncp /tmp/pot /tmp/pond")]
    )
    interrupt = [("user", "What number is in A-182?"), ("assistant", "182")]
    row = dict(family="demo", chat=interrupt + [("user", "Read it back."), *short[1:]])
    assert list(mix.turns(row["chat"])) == [interrupt, row["chat"][2:]]
    assert mix.workspace_sample(Random(1), row, 1) == row
    sample = mix.workspace_sample(Random(1), row, 1, standalone_interruptions=True)
    assert sample == {"family": "demo_single", "chat": interrupt}


def test_mixed_and_private_draw_same_workspace_rows(mix):
    old = [dict(family="old", chat=[("user", "hey"), ("assistant", "hi")])]
    new = [dict(family="new", chat=[("user", "other"), ("assistant", "yes")])]
    ordinary = [dict(family="ordinary_math", chat=[("user", "a"), ("assistant", "b")])]

    def sample(shared):
        return mix.compose(new, old + ordinary, ordinary, 11, shared=shared, single=0, count=50)

    assert len(sample(True)) == 75
    assert sorted(x["family"] for x in sample(True) if x["family"] != "ordinary_math") == sorted(
        x["family"] for x in sample(False)
    )


def test_shell_rehearsal_preserves_workflows_and_excludes_probe_operands(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    curriculum = importlib.import_module("generate_graft_arithmetic")
    rows = [dict(family="old", chat=[["user", str(i)], ["assistant", "ok"]]) for i in range(500)]
    used = []
    for validation in (True, False):
        sample = curriculum.augment(rows, 91, 400, validation)
        assert len(sample) == 400 and sample == curriculum.augment(rows, 91, 400, validation)
        assert sum(r["family"] == "old" for r in sample) == 300
        numbers = set()
        for row in sample:
            if row["family"] == "old":
                continue
            prompt, command, observed, answer = row["chat"]
            assert command[0] == "assistant"
            assert command[1].startswith("linux\nexpr ")
            a, b = map(int, command[1].removeprefix("linux\nexpr ").split(" + "))
            numbers.update((a, b))
            assert str(a) in prompt[1] and str(b) in prompt[1]
            assert observed == ("tool", str(a + b))
            assert answer == ("assistant", str(a + b))
        assert not any(n % 10 == 7 for n in numbers)
        used.append(numbers)
    assert used[0].isdisjoint(used[1])


def test_path_rehearsal_preserves_full_prefixes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    curriculum = importlib.import_module("generate_graft_paths")
    sets = []
    variations = set()
    for validation in (False, True):
        rng = Random(918)
        used = set()
        for _ in range(500):
            prompt, frame, output, final = curriculum.nested(rng, validation)["chat"]
            if prompt[1].startswith(("Read", "Save")):
                continue
            verb, source, _, dest = prompt[1].removesuffix(".").split()
            command = "cp" if verb == "Copy" else "mv"
            assert frame == ("assistant", f"linux\n{command} {source} {dest}")
            assert output == ("tool", "") and final == ("assistant", "Saved.")
            assert source != dest
            for path in (source, dest):
                assert path.startswith("/tmp/")
                used.update(path[5:].split("/"))
            variations.add(source.count("/") - dest.count("/"))
        sets.append(used)
    assert sets[0].isdisjoint(sets[1])
    assert {-2, -1, 0, 1, 2} <= variations
