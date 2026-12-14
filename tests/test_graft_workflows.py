"""Verify the synthetic training labels and file boundaries without running a VM."""

import hashlib
import importlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pytest

from neural_vm.graft_workflows import (
    _EXPANDED,
    _FILES,
    _LISTS,
    _PREFIX,
    _SUFFIX,
    HELD_ITEMS,
    RESERVED,
    rows,
)


@pytest.fixture
def generator(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("generate_graft_workflows")


@pytest.fixture(scope="module")
def examples():
    return list(rows(1101, 1200))


def _turns(row):
    turns = []
    for role, text in row["chat"]:
        if role == "user":
            turns.append([])
        turns[-1].append((role, text))
    for turn in turns:
        assert len(turn) in (2, 4, 6)
        assert turn[-1][0] == "assistant" and not turn[-1][1].startswith("linux\n")
        for i in range(1, len(turn) - 1, 2):
            assert turn[i][0] == "assistant" and turn[i][1].startswith("linux\n")
            assert turn[i + 1][0] == "tool"
    return [[text for _, text in turn] for turn in turns]


def test_deterministic_local_sampling_and_disjoint_vocabulary(examples):
    state = random.getstate()
    assert list(rows(1101, 1200)) == examples != list(rows(1102, 1200))
    assert random.getstate() == state
    assert len({r["family"] for r in examples}) == 29
    assert {len(_turns(r)) for r in examples} == set(range(1, 6))
    names, items = set(RESERVED), set(HELD_ITEMS)
    for i in (0, 1):
        labels = {a + b for a in _PREFIX[i] for b in _SUFFIX[i]} | set(_FILES[i])
        labels.update(name for titles, _ in _LISTS[i] for name in titles)
        vocabulary = {word for _, words in _LISTS[i] for word in words}
        assert labels.isdisjoint(names) and vocabulary.isdisjoint(items)
        names.update(labels)
        items.update(vocabulary)
    assert "shopping" in RESERVED and {"milk", "bread", "eggs", "butter"} <= HELD_ITEMS


def test_paired_examples_change_only_after_the_tool(examples):
    pairs = defaultdict(list)
    for row in examples:
        if "pair" in row:
            pairs[row["pair"]].append(row["chat"])
    assert len(pairs) == 150
    for a, b in pairs.values():
        start = next(i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y)
        assert a[start][0] == b[start][0] == "tool"
        assert a[start + 1][0] == b[start + 1][0] == "assistant"
        assert a[start + 1] != b[start + 1]


def test_list_edits_keep_lines_and_replacement_resets_them(examples):
    line_counts, names = set(), set()
    for row in examples:
        if row["family"] not in ("list_series", "list_replace"):
            continue
        start, *middle, read = _turns(row)
        words, path = start[1].removeprefix("linux\necho ").split(" > ")
        label = path.removeprefix("/tmp/")
        assert label in start[0]
        assert 2 <= len(words.split()) <= 3 and all(w in start[0] for w in words.split())
        lines = [words]
        for turn in middle:
            if len(turn) == 2:
                assert turn[-1] == re.search(r"\d+", turn[0]).group()
                continue
            assert turn[-2:] == ["", "Saved."]
            value, sep, dest = re.fullmatch(r"linux\necho ([a-z ]+) (>>?) (.+)", turn[1]).groups()
            assert dest == path and all(word in turn[0] for word in value.split())
            lines = [value] if sep == ">" else lines + [value]
        assert read[1] == "linux\ncat " + path
        assert read[2] == read[3] == "\n".join(lines)
        names.add(label in read[0])
        line_counts.add(len(lines))
    assert names == {False, True} and line_counts == {1, 2, 3}


def test_distinct_source_and_copy_after_edit(examples):
    outcomes = set()
    for row in examples:
        if row["family"] != "copy_edit":
            continue
        first, copy, edit, read, last = _turns(row)
        old, source = first[1].removeprefix("linux\necho ").split(" > ")
        op, src, dest = copy[1].split(" ")
        assert op == "linux\ncp" and src == source != dest
        value, sep, changed = re.fullmatch(r"linux\necho (.+) (>>?) (.+)", edit[1]).groups()
        assert changed in (src, dest)
        current = old + "\n" + value if sep == ">>" else value
        expected = {src: old, dest: old}
        expected[changed] = current
        actual = {t[1].removeprefix("linux\ncat "): t[2] for t in (read, last)}
        assert actual == expected and read[2] == read[3] and last[2] == last[3]
        outcomes.add((changed == src, sep))
    assert len(outcomes) == 4


def test_directory_sorting_numeric_copy_and_recovery(examples):
    errors = set()
    for row in examples:
        family = row["family"]
        turns = _turns(row)
        if family == "directory":
            make, *writes, listing, read = turns
            path = make[1].removeprefix("linux\nmkdir -p ")
            assert listing[1] == f"linux\nls -1 --color=never {path}"
            names = [t[1].split(" > ")[1].removeprefix(path + "/") for t in writes]
            assert listing[2] == listing[3] == "\n".join(sorted(names))
            assert read[1] == f"linux\ncat {path}/{names[0]}"
        elif family == "recovery":
            failed, save, retried = turns
            op, path, *_ = failed[1].removeprefix("linux\n").split()
            verb = {"cp": "stat", "mv": "rename", "rm": "remove"}[op]
            assert failed[2] == f"{op}: can't {verb} '{path}': No such file or directory"
            assert failed[3] == "Missing." and save[1].endswith(" > " + path)
            assert retried == [failed[0], failed[1], "", "Saved."]
            errors.add(op)
        elif family in ("number_copy", "number_copy_pair", "number_edit"):
            (turn,) = [t for t in turns if len(t) == 6]
            a, b = re.findall(r"/tmp/\w+", turn[0])
            assert turn[1] == f"linux\ncat {a}" and turn[2].isdigit()
            assert turn[3:] == [f"linux\necho {turn[2]} > {b}", "", "Saved."]
        elif family in ("number_add", "number_add_pair"):
            turn = turns[-1]
            delta = int(re.search(r"add (\d+)", turn[0]).group(1))
            assert turn[3] == f"linux\nexpr {turn[2]} + {delta}"
            assert turn[4] == turn[5] == str(int(turn[2]) + delta)
    assert errors == {"cp", "mv", "rm"}


def test_split_audits_hashes_and_training_compatibility(generator, tmp_path):
    from train_graft import load_corpus

    out = tmp_path / "workflows"
    report = generator.generate(out, count=1200, validation_count=256)
    train, valid, metadata = load_corpus(out)
    assert len(train) == 1200 and len(valid) == 256
    assert report["ordinary_prefix_guard"] == 200
    assert "diverse" not in report
    assert report["train"]["sha256"] == (
        "94c12ea8ef464e5df6631a8c18020d5e0fbe1f258e8682c4eb88037c9f283517"
    )
    assert report["validation"]["sha256"] == (
        "74516091acb986dc52ba1646e49168128f2f2ab30cc58d164395a0930eea7d7d"
    )
    for name in ("train", "validation"):
        split = report[name]
        sha = hashlib.sha256((out / (name + ".jsonl")).read_bytes()).hexdigest()
        assert sha == split["sha256"] == metadata[name]["sha256"]
        assert split["max_generation_bound"] <= 48 and split["max_context_bound"] <= 1024
        assert not RESERVED.intersection(split["basenames"])
    assert not set(report["train"]["basenames"]).intersection(report["validation"]["basenames"])
    assert json.loads((out / "manifest.json").read_text())["seed"] == 1101
    with pytest.raises(FileExistsError):
        generator.generate(out)


def test_extra_titles_and_items_are_new_bounded_and_disjoint():
    seen = set(RESERVED | HELD_ITEMS)
    for i in (0, 1):
        seen.update(_FILES[i])
        seen.update(a + b for a in _PREFIX[i] for b in _SUFFIX[i])
        for titles, items in _LISTS[i]:
            seen.update(titles)
            seen.update(items)
    for titles, items in _EXPANDED:
        for words, limit in ((titles, 11), (items, 7)):
            assert len(words) == len(set(words)) and seen.isdisjoint(words)
            assert all(re.fullmatch("[a-z]+", word) and len(word) <= limit for word in words)
            seen.update(words)
    assert sum(title.endswith("ing") for title in _EXPANDED[0][0]) >= 200


def test_expanded_titles_match_the_command_and_keep_every_family(generator, tmp_path):
    root = tmp_path / "diverse"
    report = generator.generate(root, seed=1112, count=1600, validation_count=384, diverse=True)
    assert report["diverse"] is True
    for i, split in enumerate(("train", "validation")):
        stats = report[split]
        assert len(stats["families"]) == 29
        assert stats["max_generation_bound"] <= 48 and stats["max_context_bound"] <= 1024
        assert stats["pairs"] == stats["chats"] // 8
        lists = sum(v for k, v in stats["families"].items() if k.startswith("list_"))
        assert 0.43 < lists / stats["chats"] < 0.49
        titles, other_paths = set(), set()
        for line in (root / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["family"].startswith("list_"):
                prompt, command = row["chat"][:2]
                title = re.search(r"([a-z]+) list\b", prompt[1]).group(1)
                assert command[1].endswith("/tmp/" + title)
                titles.add(title)
            else:
                other_paths.update(re.findall(r"/tmp/([a-z]+)", line))
        shared = titles & other_paths & set(_EXPANDED[i][0])
        assert len(shared) > (100 if i == 0 else 20)
        assert any(t.endswith("ing") for t in shared)


def test_audit_rejects_reserved_examples_and_out_of_budget_targets(generator, tmp_path):
    guard = generator._exclusions()
    for i, (prompt, target) in enumerate(
        (
            ("Read /tmp/shopping", "linux\ncat /tmp/shopping"),
            ("Make a list with butter.", "Saved."),
            (next(iter(guard[0])), "Saved."),
            ("Read my list.", "X" * 48),
        )
    ):
        record = {"family": "list_append", "chat": [("user", prompt), ("assistant", target)]}
        with pytest.raises(ValueError):
            generator._write(tmp_path / f"{i}.jsonl", [record], guard)
