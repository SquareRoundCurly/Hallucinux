"""Audit synthetic reasoning labels without a decoder, real shell or Linux workspace."""

import hashlib
import importlib
import random
import re
from collections import defaultdict
from pathlib import Path

import pytest

from neural_vm.graft_reasoning import _ORDINALS, _VOCAB, rows


@pytest.fixture(scope="module")
def sample():
    return list(rows(12012, 2400))


def _turns(row):
    turns = []
    for role, text in row["chat"]:
        if role == "user":
            turns.append([])
        turns[-1].append((role, text))
    for turn in turns:
        assert len(turn) in (2, 4, 8)
        assert turn[-1][0] == "assistant" and not turn[-1][1].startswith("linux\n")
        for i in range(1, len(turn) - 1, 2):
            assert turn[i][0] == "assistant" and turn[i][1].startswith("linux\n")
            assert turn[i + 1][0] == "tool"
            assert len(turn[i][1].removeprefix("linux\n").encode()) <= 160
    return [[text for _, text in turn] for turn in turns]


def test_deterministic_splits_and_exclusions(sample):
    state = random.getstate()
    assert list(rows(12012, 2400)) == sample != list(rows(12013, 2400))
    assert state == random.getstate()
    assert len(sample) == 2400
    assert {len(_turns(r)) for r in sample} >= {1, 3, 10, 11}
    names = {"mosaic", "harbor", "comet", "lantern"}
    words = {"milk", "bread", "eggs", "butter"}
    for titles, items, _, _ in _VOCAB.values():
        assert names.isdisjoint(titles.split())
        assert words.isdisjoint(items.split())
        names.update(titles.split())
        words.update(items.split())
    assert "shopping" in _VOCAB["train"][0].split()
    with pytest.raises(ValueError):
        list(rows(123, 0))
    with pytest.raises(ValueError):
        list(rows(123, 3, split="unknown"))


def test_observation_pairs_require_a_changed_immediate_answer(sample):
    pairs = defaultdict(list)
    for row in sample:
        if "pair" in row:
            pairs[row["pair"]].append(row["chat"])
    assert len(pairs) == 300
    for a, b in pairs.values():
        i = next(i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y)
        assert a[i][0] == b[i][0] == "tool"
        assert a[i + 1][0] == b[i + 1][0] == "assistant"
        assert a[i + 1] != b[i + 1]


def _position(prompt, visible):
    words = visible.split()
    if "item number " in prompt:
        return words[int(re.search(r"item number (\d+)", prompt)[1]) - 1]
    if prompt.startswith("What's last"):
        return words[-1]
    n = next(i for i, w in enumerate(_ORDINALS, 1) if w in prompt)
    reverse = any(key in prompt for key in ("end", "last", "backwards"))
    return words[-n] if reverse else words[n - 1]


def test_answers_use_the_current_observation(sample):
    for row in sample:
        turn = _turns(row)[-1]
        family = row["family"]
        if family in ("position", "reverse", "item_pair"):
            assert turn[-1] == _position(turn[0], turn[-2])
        elif family in ("challenge", "challenge_pair"):
            previous = _turns(row)[-2]
            assert turn[1] == previous[1]
            assert turn[-1] == _position(previous[0], turn[-2])
        elif family in ("count", "count_pair"):
            assert int(turn[-1]) == len(turn[-2].split())
        elif family == "line_count":
            assert int(turn[-1]) == len(turn[-2].splitlines())
        elif family == "contents":
            assert turn[-1] == turn[-2]
        elif family == "ordinary_chat":
            assert len(turn) == 2
        elif family == "missing":
            assert len(turn) == 4 and turn[-1] == "Missing."
            assert "No such file" in turn[-2]
        elif family == "contains":
            word = turn[0].removesuffix("?").split()[1 if turn[0].startswith("Is ") else -1]
            assert turn[-1] == ("Yes." if word in turn[-2].split() else "No.")


def test_edits_preserve_items_and_verify_before_success(sample):
    outcomes = set()
    for row in sample:
        for turn in _turns(row):
            if turn[-1] == "Already on one line.":
                assert len(turn) == 4 and "\n" not in turn[-2]
            if len(turn) != 8:
                continue
            request, read, old, write, ack, verify, actual, answer = turn
            assert read.startswith("linux\ncat /tmp/") and verify == read
            path = read.removeprefix("linux\ncat ")
            command, dest = write.split(" > ")
            assert dest == path and command.startswith("linux\necho ")
            assert ack == ""
            expected = old.split()
            if row["family"] == "replace":
                expected[expected.index(request.split()[1])] = request.split()[3]
            elif row["family"] == "remove":
                expected.remove(request.split()[1])
            else:
                assert "\n" in old
            assert command == "linux\necho " + " ".join(expected)
            assert answer == ("Saved." if " ".join(expected) == actual else "Verification failed.")
            outcomes.add(answer)
    assert outcomes == {"Saved.", "Verification failed."}


def test_dialogues_and_redundant_edits(sample):
    for row in sample:
        if row["family"] != "dialogue":
            continue
        turns = [turn for turn in _turns(row) if len(turn) > 2]
        create, read, append, position, challenge, notice, join, again = turns
        initial, path = create[1].removeprefix("linux\necho ").split(" > ")
        added, second = append[1].removeprefix("linux\necho ").split(" >> ")
        assert path == second and read[-1] == initial
        old = initial + "\n" + added
        for turn in (read, position, challenge, notice, join, again):
            assert turn[1] == f"linux\ncat {path}"
        assert position[2] == challenge[2] == notice[2] == join[2] == old
        assert position[-1] == challenge[-1] == _position(position[0], old)
        assert notice[-1] == f"There is a line break before {added}."
        assert join[-2] == again[-2] == initial + " " + added
        assert again[-1] == "Already on one line."


def test_manifest_and_reserved_user_turns(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    generator = importlib.import_module("generate_graft_reasoning")
    out = tmp_path / "corpus"
    report = generator.generate(out, count=512, validation_count=64)
    assert report["excluded_user_prompts"] == 11
    assert not (out / "test.jsonl").exists()
    for split, expected in (("train", 512), ("validation", 64)):
        payload = (out / f"{split}.jsonl").read_bytes()
        assert len(payload.splitlines()) == report[split]["chats"] == expected
        assert hashlib.sha256(payload).hexdigest() == report[split]["sha256"]
    with pytest.raises(FileExistsError):
        generator.generate(out, count=1)
    monkeypatch.setattr(
        generator, "rows", lambda *a, **k: [{"family": "x", "chat": [("user", "HELLO?")]}]
    )
    with pytest.raises(ValueError, match="regression"):
        generator.generate(tmp_path / "unused", count=1)
    assert not (tmp_path / "unused").exists()
