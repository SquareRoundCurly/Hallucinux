"""Check the Goal 014 synthetic teacher without running any generated shell commands."""

import ast
import importlib
import json
import random
import re
import shlex
from collections import defaultdict
from pathlib import Path

import pytest

from neural_vm.graft_python_data import RESERVED_NUMBERS, rows


@pytest.fixture(scope="module")
def sample():
    return list(rows(14014, 1600))


def test_reproducibility_and_exact_counts(sample):
    state = random.getstate()
    assert sample == list(rows(14014, 1600)) != list(rows(14015, 1600))
    assert state == random.getstate()
    assert all(len(list(rows(0, n))) == n for n in range(1, 34))
    with pytest.raises(ValueError):
        list(rows(0, 0))
    with pytest.raises(ValueError):
        list(rows(0, 1, split="test"))


def test_hold_out_operands_paths_and_user_prompts(sample):
    def assets(data):
        operands, paths, prompts = set(), set(), set()
        for row in data:
            for role, value in row["chat"]:
                if role == "user":
                    prompts.add(value)
                if role == "user" or value.startswith("linux\n"):
                    operands.update(int(n) for n in re.findall(r"\d+", value) if int(n) >= 10)
                    paths.update(re.findall(r"/tmp/[a-z]+", value))
        assert operands and paths and prompts
        assert operands.isdisjoint(RESERVED_NUMBERS | {10, 25, 50, 75, 100, 1000})
        return operands, paths, prompts

    train, dev = assets(sample), assets(rows(14015, 384, split="dev"))
    assert all(a.isdisjoint(b) for a, b in zip(train, dev, strict=True))


def test_python_commands_and_arithmetic_match_requests(sample):
    languages, families, ops = set(), set(), set()
    for row in sample:
        family, chat = row["family"].removeprefix("python_"), row["chat"]
        families.add(family)
        prompt = [text for role, text in chat if role == "user"][-1]
        langs = re.findall(r"(?:[Mm]icro)?[Pp]ython", prompt)
        languages.update(langs)
        executable = langs[0].lower() if langs else "python"
        code, result, reply = chat[-3:]
        assert code[0] == "assistant" and code[1].startswith("linux\n")
        command = code[1].removeprefix("linux\n")
        assert command.isprintable() and len(command.encode()) <= 160
        name, flag, source = shlex.split(command)
        assert (name, flag) == (executable, "-c")
        assert source.startswith("print(") and source.endswith(")")
        ast.parse(source, mode="eval")
        expr = source[6:-1]
        inputs = list(map(int, re.findall(r"\d+", prompt)))
        if family in ("range", "squares"):
            start, end = inputs
            assert start == 1
            if family == "range":
                assert expr == f"sum(range(1,{end}+1))"
                answer = sum(range(start, end + 1))
            else:
                assert "squares" in prompt
                assert expr == f"sum(i*i for i in range(1,{end}+1))"
                answer = sum(i**2 for i in range(start, end + 1))
        elif family == "chain":
            a, b, c = inputs
            assert expr == f"({a}+{b})*{c}"
            answer = a * c + b * c
        elif family == "remainder":
            a, b = inputs
            assert expr == f"{a}%{b}"
            answer = divmod(a, b)[1]
        elif family in ("square", "file_pair", "followup"):
            if family == "square":
                (value,) = inputs
            else:
                assert chat[-4][0] == "tool"
                value = int(chat[-4][1])
                path = re.search(r"/tmp/[a-z]+", prompt)[0]
                assert chat[-5] == ("assistant", "linux\ncat " + path)
            assert expr == f"{value}*{value}"
            answer = value**2
        else:
            assert family in ("code", "arithmetic")
            a, b = inputs
            op = re.search(r"[-+*]", prompt)[0]
            ops.add(op)
            assert expr == f"{a}{op}{b}"
            if family == "code":
                assert source in prompt
            answer = {"+": a + b, "-": a - b, "*": a * b}[op]
        assert result == ("tool", str(answer))
        assert reply == ("assistant", str(answer))
    assert languages == {"Python", "python", "MicroPython", "micropython"}
    assert len(families) == 9 and ops == {"+", "-", "*"}


def test_read_controls_follow_the_current_file(sample):
    pairs, changed = defaultdict(list), set()
    for row in sample:
        chat = row["chat"]
        if "pair" in row:
            pairs[row["pair"]].append(chat)
        elif row["family"] == "python_followup":
            _, value, _, path = chat[0][1].split()
            assert chat[1] == ("assistant", f"linux\necho {value} > {path}")
            assert chat[2:4] == [("tool", ""), ("assistant", "Saved.")]
            assert path in chat[4][1]
            changed.add(value != chat[-4][1])
    assert changed == {True, False} and len(pairs) == 100
    for first, second in pairs.values():
        assert first[:2] == second[:2]
        assert first[2][0] == second[2][0] == "tool"
        assert first[2] != second[2] and first[3] != second[3] and first[-1] != second[-1]


def test_atomic_new_directory_and_verified_splits(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    generate = importlib.import_module("generate_graft_python").generate
    load = importlib.import_module("train_graft").load_corpus
    out = tmp_path / "corpus"
    report = generate(out, count=256, validation_count=64)
    train, valid, data = load(out)
    assert (len(train), len(valid)) == (256, 64)
    assert report["train"]["pairs"] == 16 and report["excluded_user_prompts"] == 11
    assert "synthetic" in data["source"]
    assert not (out / "test.jsonl").exists()
    with pytest.raises(FileExistsError):
        generate(out, count=1)
    with pytest.raises(ValueError):
        generate(tmp_path / "broken", count=10, validation_count=0)
    assert not (tmp_path / "broken").exists()


def test_rehearsal_appends_both_verified_splits_and_tracks_overlap(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    teacher = importlib.import_module("generate_graft_python")
    load = importlib.import_module("train_graft").load_corpus
    parent, out = tmp_path / "parent", tmp_path / "mix"
    parent.mkdir()
    manifest = dict(format="neural-vm.graft-data.v1", source="synthetic fixture")
    for split in ("train", "validation"):
        chat = [
            ("user", f"Read /tmp/desk for {split}"),
            ("assistant", "linux\ncat /tmp/desk"),
            ("tool", split),
            ("assistant", split),
        ]
        manifest[split], _ = teacher._write(
            parent / f"{split}.jsonl", [dict(family="old", chat=chat)], set()
        )
    (parent / "manifest.json").write_text(json.dumps(manifest))
    old_train, old_valid, old_meta = load(parent)
    report = teacher.generate(out, count=256, validation_count=64, rehearse=parent)
    train, valid, data = load(out)
    assert (len(train), len(valid)) == (257, 65)
    assert train[256:] == old_train and valid[64:] == old_valid
    assert report["python_chats"] == {"train": 256, "validation": 64}
    assert report["parent"] == old_meta
    assert report["inherited_shared_basenames"] == ["desk"]
    assert data["train"]["sha256"] == report["train"]["sha256"]
    (parent / "validation.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        teacher.generate(tmp_path / "failed", count=128, rehearse=parent)
    assert not (tmp_path / "failed").exists()


def test_rehearsal_cannot_reuse_fresh_validation_prompts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    generate = importlib.import_module("generate_graft_python").generate
    train = importlib.import_module("train_graft")
    leak = list(rows(14015, 1, split="dev"))
    monkeypatch.setattr(train, "load_corpus", lambda path: (leak, [], {}))
    with pytest.raises(ValueError, match="overlapping split openings or paths"):
        generate(tmp_path / "failed", count=64, validation_count=1, rehearse=tmp_path)
    assert not (tmp_path / "failed").exists()
