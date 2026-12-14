"""Audit synthetic Goal 013 supervision independently of guest execution."""

import importlib
import random
import re
from collections import defaultdict
from pathlib import Path

import pytest

from neural_vm.graft_computation import _RESERVED_OPERANDS, RESERVED_PATHS, rows


@pytest.fixture(scope="module")
def sample():
    return list(rows(13013, 2400))


def _calls(row):
    chat = row["chat"]
    assert chat[0][0] == "user" and chat[-1][0] == "assistant"
    assert not chat[-1][1].startswith("linux\n")
    calls = []
    for (role, text), (observer, result) in zip(chat[1:-1:2], chat[2:-1:2], strict=True):
        assert (role, observer) == ("assistant", "tool")
        assert text.startswith("linux\n") and len(text.encode()) <= 160
        calls.append((text.removeprefix("linux\n"), result))
    return calls


def test_reproducible_coverage_and_protected_splits(sample):
    state = random.getstate()
    assert list(rows(13013, 2400)) == sample != list(rows(13014, 2400))
    assert random.getstate() == state
    assert {len(_calls(row)) for row in sample} == set(range(1, 17))
    assert all(len(list(rows(0, n))) == n for n in range(1, 20))
    with pytest.raises(ValueError):
        list(rows(0, 0))
    with pytest.raises(ValueError):
        list(rows(0, 1, split="test"))

    def inputs(records):
        paths, operands, openings = set(), set(), set()
        for row in records:
            openings.add(row["chat"][0][1])
            for _, text in row["chat"]:
                paths.update(re.findall("/tmp/([a-z]+)", text))
            for line, _ in _calls(row):
                if line.startswith("expr ") and ">" not in line:
                    _, a, _, b = line.split()
                    operands.add(tuple(sorted((int(a), int(b)))))
        assert operands.isdisjoint(_RESERVED_OPERANDS | {(4, 11), (19, 23)})
        assert not any(name.startswith(tuple(RESERVED_PATHS)) for name in paths)
        return paths, operands, openings

    train, dev = inputs(sample), inputs(rows(13014, 512, split="dev"))
    assert all(a.isdisjoint(b) for a, b in zip(train, dev, strict=True))


def test_pairs_change_the_next_action_after_an_observation(sample):
    pairs = defaultdict(list)
    for row in sample:
        if "pair" in row:
            pairs[row["pair"]].append(row["chat"])
    assert len(pairs) == 400
    for a, b in pairs.values():
        i = next(i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y)
        assert a[i][0] == b[i][0] == "tool"
        assert a[i + 1][0] == b[i + 1][0] == "assistant"
        assert a[i + 1] != b[i + 1]


def test_expr_uses_current_operands_and_selects_the_right_file(sample):
    operators = set()
    for row in sample:
        prompt = row["chat"][0][1]
        calls = _calls(row)
        for i, (cmd, value) in enumerate(calls):
            if not cmd.startswith("expr "):
                continue
            _, left, op, right = cmd.split()
            a, b = int(left), int(right)
            results = {"+": a + b, "-": a - b, r"\*": a * b, r"\>": int(a > b)}
            assert value == str(results[op])
            operators.add(op)
            if row["family"] == "two_files":
                assert [left, right] == [out for _, out in calls[:2]]
            else:
                assert right in prompt
                if i:
                    assert left == calls[i - 1][1]
                else:
                    assert left in prompt
            if op == r"\>":
                src, yes, no = re.findall("/tmp/[a-z]+", prompt)
                assert calls[0][0] == "cat " + src
                assert calls[2][0] == "cat " + (yes if a > b else no)
    assert operators == {"+", "-", r"\*", r"\>"}


def test_paths_missing_files_and_composition_holdouts(sample):
    missing_counts = set()
    for row in sample:
        calls = _calls(row)
        prompt = row["chat"][0][1]
        if "pointer" in row["family"] or row["family"] == "stop_pair":
            assert calls[0][0][4:] in prompt
            for i, (_, result) in enumerate(calls):
                if result.startswith("/tmp/"):
                    assert result not in re.findall("/tmp/[a-z]+", prompt)
                    assert calls[i + 1][0] == "cat " + result
        elif row["family"].startswith("fallback"):
            choices = re.findall("/tmp/[a-z]+", prompt)
            for i, (cmd, out) in enumerate(calls):
                assert cmd == "cat " + choices[i]
                if not out.startswith("cat:"):
                    break
                assert out == f"cat: can't open '{choices[i]}': No such file or directory"
            missing_counts.add(sum("No such file" in out for _, out in calls))
        else:
            continue
        commands = {cmd.split()[0] for cmd, _ in calls}
        assert not {"expr", "echo"}.issubset(commands)
    assert missing_counts == {0, 1, 2, 3}


def test_verified_writes_and_complete_final_replies(sample):
    answers = set()
    for row in sample:
        calls = _calls(row)
        final = row["chat"][-1][1]
        if any(cmd.startswith("echo ") for cmd, _ in calls):
            if row["family"] == "conditional":
                (read, error), (write, ack) = calls
                assert "No such file" in error and ack == ""
                assert write.split(" > ")[1] == read.split()[1]
                assert final == "Saved."
                continue
            (_, result), (write, ack), (read, actual) = calls[-3:]
            assert write == f"echo {result} > {read.removeprefix('cat ')}" and ack == ""
            assert read.startswith("cat ") and read[4:] in row["chat"][0][1]
            assert final == (actual if actual == result else "Verification failed.")
            answers.add(actual == result)
        else:
            last = calls[-1][1]
            assert final == ("Missing." if "No such file" in last else last)
    assert answers == {True, False}


def test_manifest_loads_and_preserves_existing_corpora(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    generate = importlib.import_module("generate_graft_computation").generate
    out = tmp_path / "corpus"
    report = generate(out, count=512, validation_count=64)
    train, dev, _ = importlib.import_module("train_graft").load_corpus(out)
    assert (len(train), len(dev)) == (512, 64)
    assert report["excluded_user_prompts"] == 11
    assert report["train"]["pairs"] == 512 // 6
    assert not (out / "test.jsonl").exists()
    with pytest.raises(FileExistsError):
        generate(out, count=1)
