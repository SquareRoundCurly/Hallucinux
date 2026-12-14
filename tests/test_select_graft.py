"""Development-only ranking, with no pretrained inputs or test results."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "select_graft", Path(__file__).resolve().parents[1] / "scripts/select_graft.py"
)
selector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selector)


def row(name, **changes):
    return (
        dict(
            name=name,
            device="cpu",
            cases="same",
            workspace=128,
            paired=24,
            ordinary=32,
            unwanted=0,
            trainable=1024,
        )
        | changes
    )


def test_select_only_eligible_runs_when_available():
    rows = [
        row("one", unwanted=1),
        row("two", workspace=121),
        row("three", paired=21),
        row("four", workspace=122, paired=22, ordinary=0),
    ]
    assert selector.rank(rows)[0]["name"] == "four"
    assert selector.score(rows[0]) == 1
    assert selector.score(row("example", workspace=64, paired=12, ordinary=16)) == 0.5
    assert not any(selector.eligible(r) for r in selector.rank(rows[:-1]))


def test_selection_tiebreaks_prefer_ordinary_then_size_then_name():
    rows = [
        row("z", trainable=100),
        row("a", trainable=100),
        row("b"),
        row("c", ordinary=31),
        row("d", workspace=126),
    ]
    assert [r["name"] for r in selector.rank(rows)] == ["a", "z", "b", "d", "c"]


@pytest.mark.parametrize("changes", [dict(name="first"), dict(device="cuda"), dict(cases="test")])
def test_mixed_conditions_rejected(changes):
    with pytest.raises(ValueError):
        selector.rank([row("first"), row("second") | changes])
