"""Memory curriculum checks with synthetic messages only."""

import importlib
import json
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def context(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("generate_graft_context")


def _examples(context, count=1200):
    rng = random.Random(1105)
    for i in range(count):
        yield context.memory2_example(rng, i)


def test_memory2_preserves_prior_sample_and_grounds_every_final_reply(context):
    assert context.memory_example(random.Random(1103), 0)["chat"] == [
        ("user", "Remember H-62385 for me."),
        ("assistant", "Got it."),
        ("user", "What is my ticket ID? No explanation."),
        ("assistant", "H-62385"),
    ]
    state = random.getstate()
    rows = list(_examples(context))
    assert rows == list(_examples(context)) and random.getstate() == state
    assert len({r["family"] for r in rows}) == 20
    assert {sum(role == "user" for role, _ in r["chat"]) for r in rows} == {2, 3, 4, 5}
    for row in rows:
        messages = row["chat"]
        assert row["family"].startswith("ordinary_recall_")
        role, value = messages[-1]
        assert role == "assistant" and value and not value.startswith("linux\n")
        assert any(value in text for _, text in messages[:-2])


def test_role_choices_and_reassignments(context):
    personal, changed, title = set(), set(), set()
    for row in _examples(context):
        chat = row["chat"]
        intro, ask, answer = chat[0][1], chat[-2][1], chat[-1][1]
        family = row["family"]
        if family == "ordinary_recall_personal":
            picks = re.findall(r"(I|[Mm]y cousin) picked the (\w+)", intro)
            choices = {who.lower(): item for who, item in picks}
            target = "my cousin" if "cousin" in ask else "i"
            assert answer == choices[target]
            personal.add((target, intro.startswith("I")))
        elif family == "ordinary_recall_reassignment":
            old, job, second, other = re.fullmatch(
                r"(\w+) agreed to handle (\w+), with (\w+) doing (\w+)\.", intro
            ).groups()
            new = chat[2][1].split(". ")[1].split()[0]
            assert answer == (new if job in ask.split("?")[0].split() else second)
            assert answer != old and (job in ask or other in ask)
            changed.add(answer == new)
        elif family == "ordinary_recall_suggestion":
            assert answer in chat[1][1]
            title.add(len(answer.split()))
    assert len(personal) == 4 and changed == {True, False} and title == {1, 2}


def test_recall_from_earlier_observations_without_another_command(context):
    places = set()
    for row in _examples(context):
        chat = row["chat"]
        outputs = [value for role, value in chat if role == "tool"]
        if not outputs:
            continue
        if len(outputs) == 2:
            assert outputs[0] != outputs[1]
            index = 0 if "first" in chat[-2][1] else 1
            assert ("first", "second")[index] in chat[-2][1]
            places.add(index)
        else:
            index = 0
        assert chat[-1] == ("assistant", outputs[index])
        if row["family"] == "ordinary_recall_calculation":
            left, right = map(int, re.findall(r"\d+", chat[1][1]))
            assert outputs == [str(left + right)]
    assert places == {0, 1}


def test_audit_guards_both_splits_and_prose(context, monkeypatch):
    from neural_vm import graft_chat_probes as checks

    def fixtures(split):
        return [SimpleNamespace(chat=(("user", f"Reserved {split} request"),))]

    monkeypatch.setattr(checks, "probes", fixtures)
    monkeypatch.setattr(checks, "passages", lambda split: [("genre", f"Prose {split}", "reply")])
    for split in ("dev", "test"):
        for prompt in (f"RESERVED {split} request!", f"Prose {split}"):
            chat = [("user", "A tag"), ("assistant", "OK."), ("user", prompt), ("assistant", "tag")]
            with pytest.raises(ValueError, match="held-out"):
                context.audit_memory([{"chat": chat}])


def test_expanded_cli_compatible_with_training(context, monkeypatch, tmp_path):
    from train_graft import load_corpus

    out = tmp_path / "memory"
    monkeypatch.setattr(
        sys,
        "argv",
        ["memory", "--memory2", "--count", "400", "--validation-count", "80", "--out", str(out)],
    )
    context.main()
    rows, valid, stats = load_corpus(out)
    assert (len(rows), len(valid)) == (400, 80)
    report = json.loads((out / "manifest.json").read_text())
    for split in ("train", "validation"):
        assert report[split]["sha256"] == stats[split]["sha256"]
        assert report[split]["audit"]["held_out_histories"] == 232
        assert report[split]["audit"]["overlap_hits"] == 0
    with pytest.raises(FileExistsError):
        context.main()
