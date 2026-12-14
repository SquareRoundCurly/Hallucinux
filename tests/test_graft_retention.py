"""Small synthetic fixtures for the optional language-retention curriculum."""

import importlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import pytest

from neural_vm.graft_retention import retention_rows


@pytest.fixture
def generator(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("generate_graft_retention")


def test_deterministic_exact_direct_fraction_and_unique_openings():
    state = random.getstate()
    rows = retention_rows(1014, 400)
    assert rows == retention_rows(1014, 400)
    assert rows != retention_rows(1015, 400)
    assert random.getstate() == state
    direct = [row for row in rows if row["family"].startswith("ordinary_")]
    assert len(direct) == len({row["chat"][0][1] for row in direct}) == 300
    assert len({row["family"] for row in direct}) == 9
    for row in direct:
        chat = row["chat"]
        assert [role for role, _ in chat] in [
            ["user", "assistant"],
            ["user", "assistant", "user", "assistant"],
        ]
        assert all(text and not text.startswith("linux\n") for _, text in chat)
    for fraction in (0, 0.53, 1):
        data = retention_rows(77, 103, ordinary=fraction)
        assert sum(r["family"].startswith("ordinary_") for r in data) == round(fraction * 103)


def test_arithmetic_answers_and_disjoint_numeric_pairs(generator):
    pairs = []
    for valid in (False, True):
        rows = retention_rows(33, 400, ordinary=1, validation=valid)
        seen = Counter()
        for row in rows:
            if "two_digit" not in row:
                continue
            seen[row["two_digit"]] += 1
            chat = row["chat"]
            a, b = sorted(map(int, re.findall(r"\d+", chat[0][1])))
            assert 10 <= a < b <= 99 and (a, b) != (19, 23)
            assert not a % 10 == b % 10 == 7
            adding = row["two_digit"].startswith("add")
            answer = str(a + b if adding else b - a)
            assert chat[-1] == ("assistant", answer)
            if row["family"] == "ordinary_strategy":
                prompt, reply = chat[0][1], chat[1][1]
                if "digit" in prompt:
                    assert reply == answer.zfill(2)[-1 if "ones" in prompt else -2]
                elif "expression" in prompt:
                    assert reply == f"{b} {'+' if adding else '-'} {a}"
                else:
                    assert reply == ("add" if adding else "subtract")
        assert sorted(seen.values()) == [40, 40, 40, 40]
        _, values = generator.audit(rows, generator.evaluation_guard())
        pairs.append(values)
    assert pairs[0].isdisjoint(pairs[1])


def test_numerical_copy_and_contextual_revisions_follow_the_prompt():
    rows = retention_rows(1014, 400, ordinary=1)
    revised = set()
    for row in rows:
        chat = row["chat"]
        prompt = chat[0][1]
        answer = chat[-1][1]
        if row["family"] == "ordinary_copy":
            codes = re.findall(r"([a-z]+)-(\d+)", prompt)
            if "reverse" in prompt:
                assert answer == codes[0][1][::-1]
            elif "comma" in prompt:
                assert answer == ", ".join(digits for _, digits in codes)
            elif "attach" in prompt:
                assert answer == prompt.split("attach it to ")[1].split()[0] + "-" + codes[0][1]
            else:
                assert answer.lower() == "-".join(codes[-1])
        elif row["family"] == "ordinary_revision":
            first, second = re.findall(r"chose the (\w+)", prompt)
            assert chat[1][1] == first
            revision = chat[2][1]
            same = "kept" in revision or (
                "traded" in revision and f"does {prompt.split()[0]} " not in revision
            )
            revised.add(same)
            assert answer == (first if same else second)
    assert revised == {True, False}


def test_paired_prompts_share_operands_and_answers(generator):
    from collections import Counter

    data = retention_rows(1014, 400, dialogues=0.1, route_pairs=0.2)
    generator.audit(data, generator.evaluation_guard())
    counts = {}
    for family in ("ordinary_paired", "shell_paired"):
        rows = [r["chat"] for r in data if r["family"] == family]
        assert len(rows) == 18
        pairs = Counter()
        for chat in rows:
            a, b = map(int, re.findall(r"\d+", chat[0][1]))
            pairs[a, b] += 1
            assert chat[-1] == ("assistant", str(a + b))
            if family == "ordinary_paired":
                assert len(chat) == 2
            else:
                assert chat[1] == ("assistant", f"linux\nexpr {a} + {b}")
                assert chat[2] == ("tool", str(a + b))
        counts[family] = pairs
    assert counts["ordinary_paired"] == counts["shell_paired"]
    with pytest.raises(ValueError, match="not enough"):
        retention_rows(1014, 400, ordinary=0.2, route_pairs=1)


def test_guard_rejects_reused_questions_answers_paths_and_pairs(generator):
    guard = generator.evaluation_guard()
    for family, prompt, answer in (
        ("read", "Read /tmp/cedar", "linux\ncat /tmp/cedar"),
        ("write", "Save 162 in /tmp/onyx", "linux\necho 162 > /tmp/onyx"),
        ("ordinary_language", "What is the capital of France?", "Paris"),
        ("ordinary_language", "Give a short example.", "Tokyo"),
        ("ordinary_language", "Name a continent.", "somewhere"),
        ("shell_add", "Use the shell.", "linux\nexpr 67 + 17"),
    ):
        with pytest.raises(ValueError):
            generator.audit(
                [dict(family=family, chat=[("user", prompt), ("assistant", answer)])], guard
            )
    duplicate = retention_rows(9, 1, ordinary=1)
    with pytest.raises(ValueError, match="duplicate"):
        generator.audit(duplicate * 2, guard)
    prefixes = {(("user", "A"), ("assistant", "B"), ("user", "C"))}
    chat = [("user", "A"), ("assistant", "B"), ("user", "C"), ("assistant", "D")]
    with pytest.raises(ValueError, match="evaluation prefix"):
        generator.audit([dict(family="ordinary_copy", chat=chat)], (prefixes, set()))
    with pytest.raises(ValueError, match="excluded interruption"):
        generator.audit([dict(family="dialogue_missing", chat=chat)], ({(("user", "C"),)}, set()))


def test_trainable_corpus_with_hashes_and_no_overwrite(generator, tmp_path):
    from train_graft import load_corpus

    out = tmp_path / "retention"
    report = generator.generate(out, 1014, 400, 80, 0.75)
    # Histogram keys are integers until serialized to JSON.
    assert json.loads(json.dumps(report)) == json.loads((out / "manifest.json").read_text())
    train, validation, details = load_corpus(out)
    assert (len(train), len(validation)) == (400, 80)
    assert "dialogues" not in report
    assert report["train"]["sha256"] == (
        "998d60417d8e99e94130b473506df7c3ea143b81938a77adca174e9e9e04e49b"
    )
    assert report["validation"]["sha256"] == (
        "4b04659bf837cae0f5db96b8d2293a48657a9f1a41460408d9db52c48893dea0"
    )
    assert not {r["chat"][0][1] for r in train}.intersection(r["chat"][0][1] for r in validation)
    guard = generator.evaluation_guard()
    for split, rows in (("train", train), ("validation", validation)):
        assert report[split]["sha256"] == details[split]["sha256"]
        assert generator.audit(rows, guard)[0] == report[split]["audit"]
        assert report[split]["audit"]["evaluation_prefixes"] == 371
        assert report[split]["audit"]["ordinary_openings"] == report[split]["ordinary_chats"]
    with pytest.raises(FileExistsError):
        generator.generate(out, 1014, 400, 80, 0.75)


def test_dialogue_fraction_replaces_only_workspace_rows(generator, tmp_path):
    plain = retention_rows(1014, 400)
    mixed = retention_rows(1014, 400, dialogues=0.1)
    changed = [(x, y) for x, y in zip(plain, mixed, strict=True) if x != y]
    assert len(changed) == 10
    for before, after in changed:
        assert not before["family"].startswith("ordinary_")
        assert after["family"].startswith("dialogue_")
    report = generator.generate(tmp_path / "mixed", 1014, 400, 80, 0.75, dialogues=0.1)
    assert report["dialogues"] == 0.1
    for split, expected in (("train", 10), ("validation", 2)):
        counts = report[split]["families"]
        assert counts["dialogue_missing"] + counts["dialogue_present"] == expected
        assert max(report[split]["calls_per_turn"]) == 2
    with pytest.raises(ValueError, match="dialogues"):
        retention_rows(1014, 5, dialogues=1.1)


def test_mixed_dialogues_use_current_observations_and_two_distinct_paths():
    lengths, stale, conditions = set(), set(), set()
    for row in retention_rows(1014, 100, ordinary=0, dialogues=1):
        turns = []
        for role, text in row["chat"]:
            if role == "user":
                turns.append([])
            turns[-1].append((role, text))
        lengths.add(len(turns))
        (direct,) = [turn for turn in turns if len(turn) == 2]
        assert turns.index(direct) not in (0, len(turns) - 1)
        assert direct[1] == ("assistant", re.search(r"\d+", direct[0][1]).group())
        assert all(len(turn) in (2, 4, 6) for turn in turns)
        paths = {name for _, text in row["chat"] for name in re.findall(r"/tmp/\w+", text)}
        assert len(paths) == 2
        (check,) = [turn for turn in turns if "If absent" in turn[0][1]]
        conditions.add(row["family"])
        if row["family"] == "dialogue_missing":
            dest, fallback = re.findall(r"/tmp/\w+|\d+", check[0][1])
            assert "No such file" in check[2][1]
            assert check[3] == ("assistant", f"linux\necho {fallback} > {dest}")
        else:
            assert check[2][1].isdigit() and check[3][1] == check[2][1]
        (copy,) = [turn for turn in turns if "copy that" in turn[0][1]]
        source, target = re.findall(r"/tmp/\w+", copy[0][1])
        assert {source, target} == paths
        assert copy[1] == ("assistant", f"linux\ncat {source}")
        assert copy[3] == ("assistant", f"linux\necho {copy[2][1]} > {target}")
        (add,) = [turn for turn in turns if " add " in turn[0][1]]
        value = add[2][1]
        stale.add(value != copy[2][1])
        delta = int(re.search(r"add (\d+)", add[0][1]).group(1))
        assert add[1] == ("assistant", f"linux\ncat {target}")
        assert add[3] == ("assistant", f"linux\nexpr {value} + {delta}")
        assert add[4][1] == add[5][1] == str(int(value) + delta)
        if turns[-1] != add:
            assert turns[-1][1] == ("assistant", f"linux\ncat {source}")
            assert turns[-1][-1][1] == copy[2][1]
    assert lengths == {5, 6, 7, 8}
    assert stale == {True, False}
    assert conditions == {"dialogue_missing", "dialogue_present"}
