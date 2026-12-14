"""Memory3 corpus and label checks. No learned model or guest runs."""

import importlib
import random
import re
from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture
def recall(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("generate_graft_recall_extra")


def test_balanced_reproducible_sampling(recall):
    state = random.getstate()
    rows = recall.mixed(1113, 1200)
    assert rows == recall.mixed(1113, 1200) and rows != recall.mixed(1114, 1200)
    assert random.getstate() == state
    counts = Counter(r["family"] for r in rows)
    assert len(counts) == 32
    assert Counter(counts.values()) == {30: 20, 50: 12}
    for row in rows:
        chat = row["chat"]
        role, value = chat[-1]
        assert role == "assistant" and value and not value.startswith("linux\n")
        assert any(value in text for _, text in chat[:-2])
    with pytest.raises(ValueError):
        recall.mixed(1113, 11)


def test_location_and_output_labels_use_requested_part(recall):
    answers = set()
    for row in recall.mixed(1113, 1200):
        chat = row["chat"]
        question, answer = chat[-2][1], chat[-1][1]
        kind = row["family"]
        if kind == "ordinary_extra_number_change":
            initial = re.findall(r"\b\w+ \d+\b", chat[0][1])
            revised = re.search(r"\b\w+ \d+\b", chat[2][1]).group()
            index = 0 if "originally" in question else 2 if "after the change" in question else 1
            expected = [*initial, revised][index]
        elif kind in ("ordinary_extra_tool_text", "ordinary_extra_tool_number"):
            first, second = [text for role, text in chat if role == "tool"]
            assert first != second and chat[1] == chat[5]
            expected = first if "earlier" in question else second
            if kind == "ordinary_extra_tool_text":
                assert expected == answer
                continue
        else:
            continue
        full = "Include" in question
        answers.add((kind, full))
        assert answer == (expected if full else expected.split()[1])
    assert len(answers) == 4


def test_selected_person_and_title(recall):
    formats = set()
    for row in recall.mixed(1113, 1200):
        chat = row["chat"]
        question, answer = chat[-2][1], chat[-1][1]
        if row["family"] == "ordinary_extra_who":
            people = re.findall(r"(\w+) (\w+) signed for the (\w+)", chat[0][1])
            (person,) = [p for p in people if f"the {p[2]}?" in question]
            field = question.split("Give the ")[1].removesuffix(" only.")
            formats.add(field)
            assert (
                answer
                == {
                    "first name": person[0],
                    "surname": person[1],
                    "full name": " ".join(person[:2]),
                }[field]
            )
        if row["family"] == "ordinary_extra_assistant_change":
            assert answer in chat[1 if "earlier" in question else 3][1]
        if row["family"] == "ordinary_extra_alias_change":
            assert answer in chat[0 if "original" in question else 2][1]
    assert formats == {"first name", "surname", "full name"}


def test_manifest_loader_and_exclusions(recall, tmp_path):
    from train_graft import load_corpus

    root = tmp_path / "memory3"
    report = recall.generate(root, count=400, validation_count=100)
    train, valid, metadata = load_corpus(root)
    assert (len(train), len(valid)) == (400, 100)
    for split in ("train", "validation"):
        assert report[split]["sha256"] == metadata[split]["sha256"]
        assert report[split]["audit"]["held_out_histories"] == 232
        assert report[split]["audit"]["overlap_hits"] == 0
    with pytest.raises(FileExistsError):
        recall.generate(root)
