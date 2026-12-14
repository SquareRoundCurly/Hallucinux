"""Verify follow-up labels independently from the generated answer strings."""

import hashlib
import importlib
import json
import random
import re
from itertools import groupby
from pathlib import Path

import pytest

from neural_vm.graft_followups import rows
from neural_vm.graft_reasoning import _ORDINALS


@pytest.fixture(scope="module")
def sample():
    return list(rows(12013, 2400))


def test_supplement_is_deterministic_and_keeps_regular_chats(sample):
    state = random.getstate()
    assert list(rows(12013, 2400)) == sample != list(rows(12015, 2400))
    assert state == random.getstate()
    assert len(sample) == 2400
    assert sum(not r["family"].startswith("extra_") for r in sample) == 600
    for count in range(1, 21):
        assert len(list(rows(0, count))) == count
    with pytest.raises(ValueError):
        list(rows(123, 2, split="test"))
    with pytest.raises(ValueError):
        list(rows(123, 0))


def _ordinal(prompt):
    if "position " in prompt:
        return int(re.search(r"position (\d+)", prompt)[1])
    if prompt.startswith("What's last"):
        return 1
    return next(i for i, word in enumerate(_ORDINALS, 1) if word in prompt)


def test_paired_challenges_differ_only_in_last_observation_and_reply(sample):
    changes, sizes, distances = 0, set(), set()
    for pair, group in groupby(sample, key=lambda row: row.get("pair")):
        if pair is None:
            continue
        left, right = group
        if not pair.startswith("extra-"):
            continue
        changes += 1
        a, b = left["chat"], right["chat"]
        assert a[:-2] == b[:-2]
        assert len(a) == len(b) == 8
        assert a[1] == a[5] == b[5]
        assert a[1][1].startswith("linux\ncat /tmp/")
        assert a[2:4] == a[6:8] != b[6:8]
        assert b[6][1].rsplit("\n", 1)[0] == a[6][1]
        assert a[7] != b[7]
        for chat in (a, b):
            value, actual = chat[6][1], chat[7][1]
            sizes.add(len(value.split()))
            if left["family"] == "extra_reverse_pair":
                n = _ordinal(chat[0][1])
                distances.add(n)
                assert actual == value.split()[-n]
            elif left["family"] == "extra_lines_pair":
                assert int(actual) == len(value.splitlines())
            elif left["family"] == "extra_items_pair":
                assert int(actual) == len(value.split())
            else:
                assert left["family"] == "extra_contents_pair"
                assert actual == value
    assert changes == 400
    assert sizes == set(range(2, 8))
    assert distances == set(range(1, 7))


def _turns(row):
    turns = []
    for role, text in row["chat"]:
        if role == "user":
            turns.append([])
        turns[-1].append(text)
        if role == "assistant" and text.startswith("linux\n"):
            assert len(text.removeprefix("linux\n").encode()) <= 160
    return turns


def test_confirmed_edits_recheck_positions_across_interruptions(sample):
    affected, order = set(), set()
    for row in sample:
        if row["family"] != "extra_replace":
            continue
        turns = _turns(row)
        assert [len(turn) for turn in turns] in ([4, 2, 8, 4], [4, 8, 2, 4])
        order.add(len(turns[1]))
        start, edit, final = [turn for turn in turns if len(turn) != 2]
        prompt, read, old, write, ack, verify, actual, answer = edit
        assert read == verify == start[1] == final[1]
        assert old == start[2] and final[2] == actual
        assert ack == "" and answer == "Saved."
        assert write == "linux\necho " + actual + " > " + read.removeprefix("linux\ncat ")
        first, last = _ordinal(start[0]) - 1, _ordinal(final[0]) - 1
        assert start[3] == old.split()[first]
        assert final[3] == actual.split()[last]
        affected.add(first == last)
        changed = [
            i for i, (a, b) in enumerate(zip(old.split(), actual.split(), strict=True)) if a != b
        ]
        assert changed == [first]
        assert old.split()[first] in prompt and actual.split()[first] in prompt
    assert order == {2, 8}
    assert affected == {True, False}


def test_join_keeps_order_and_an_idempotent_follow_up(sample):
    for row in sample:
        if row["family"] != "extra_join":
            continue
        first, *middle, edit, final = _turns(row)
        old = first[2]
        assert "\n" in old and first[3] == old
        if middle:
            assert middle[0][-1] == str(len(old.split()))
        assert edit[2] == old and edit[-1] == "Saved."
        flat = " ".join(old.split())
        assert edit[6] == final[2] == flat
        assert first[1] == edit[1] == edit[5] == final[1]
        assert len(final) == 4 and final[3] in ("Already on one line.", flat)


def test_followup_manifest_and_exclusions(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    generator = importlib.import_module("generate_graft_followups")
    out = tmp_path / "corpus"
    report = generator.generate(out, count=512, validation_count=64)
    assert report["excluded_user_prompts"] == 11
    assert set(report["train"]["basenames"]).isdisjoint(report["validation"]["basenames"])
    for split, expected in (("train", 512), ("validation", 64)):
        payload = (out / f"{split}.jsonl").read_bytes()
        assert len(payload.splitlines()) == report[split]["chats"] == expected
        assert hashlib.sha256(payload).hexdigest() == report[split]["sha256"]
        assert not generator._EXCLUDED.search(payload.decode())
        assert all(json.loads(line)["family"] for line in payload.splitlines())
    with pytest.raises(FileExistsError):
        generator.generate(out, count=1)
    for prohibited in ("milk", "bread", "eggs", "butter", "/tmp/lanternabc"):
        with pytest.raises(ValueError, match="reserved"):
            list(generator._checked([{"chat": [("tool", prohibited)]}]))
