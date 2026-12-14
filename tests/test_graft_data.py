"""Synthetic training data contracts. No language model or guest is loaded."""

import hashlib
import importlib.util
import json
import random
import re
from collections import Counter
from pathlib import Path

import pytest

from neural_vm.graft_data import HELD_OUT_NAMES, rows, training_chats

SPEC = importlib.util.spec_from_file_location(
    "generate_graft_data",
    Path(__file__).resolve().parents[1] / "scripts/generate_graft_data.py",
)
generator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generator)


@pytest.mark.parametrize("fraction", [0.0, 0.35, 0.5, 1.0])
def test_deterministic_exact_direct_mix(fraction):
    before = random.getstate()
    data = rows(17, 211, ordinary=fraction)
    assert data == rows(17, 211, ordinary=fraction)
    assert data != rows(18, 211, ordinary=fraction)
    assert len(data) == 211
    assert sum(r["family"].startswith("ordinary_") for r in data) == round(211 * fraction)
    assert [r["chat"] for r in data] == training_chats(17, 211, ordinary=fraction)
    assert rows(17, 0) == []
    assert random.getstate() == before


@pytest.mark.parametrize(
    "seed,count,fraction",
    [
        (True, 1, 0.2),
        (1, -1, 0.2),
        (1, True, 0.2),
        (1, 4, 1.1),
        (2, 1, False),
        (2, 1, float("nan")),
    ],
)
def test_invalid_arguments(seed, count, fraction):
    with pytest.raises(ValueError):
        rows(seed, count, ordinary=fraction)


def _turns(chat):
    """Split by user message and enforce the two-call conversation protocol."""
    i = 0
    while i < len(chat):
        role, prompt = chat[i]
        assert role == "user" and prompt.strip()
        i += 1
        calls = []
        while chat[i][1].startswith("linux\n"):
            (role, frame), (observed_role, text) = chat[i : i + 2]
            assert (role, observed_role) == ("assistant", "tool")
            command = frame.removeprefix("linux\n")
            assert command.isprintable() and len(command.encode()) <= 160
            calls.append((command, text))
            i += 2
        role, answer = chat[i]
        assert role == "assistant" and answer.strip()
        assert len(calls) <= 2
        yield prompt, calls, answer
        i += 1


def test_scripted_training_observations_drive_the_second_command_and_answer():
    cases = set()
    for row in rows(23, 2000, ordinary=0):
        family = row["family"]
        turns = list(_turns(row["chat"]))
        for prompt, calls, answer in turns:
            assert calls
            for command, result in calls:
                if command.startswith("cat "):
                    source = re.fullmatch(r"cat (/tmp/[a-z]+)", command)[1]
                    if not result.isdigit():
                        assert result == f"cat: can't open '{source}': No such file or directory"
                elif command.startswith("echo "):
                    value, target = re.fullmatch(
                        r"echo (\d{1,6}) > (/tmp/[a-z]+)", command
                    ).groups()
                    assert result == "" and answer == "Saved."
                    if family == "copy" and len(calls) == 2:
                        assert value == calls[0][1] and target != source
                        assert target in prompt and source in prompt
                        cases.add("copied")
                    else:
                        assert value in prompt
                elif command.startswith("expr "):
                    a, b = re.fullmatch(r"expr (\d+) \+ (\d+)", command).groups()
                    assert b in prompt and result == answer == str(int(a) + int(b))
                    if family == "read_add":
                        assert len(calls) == 2 and a == calls[0][1]
                        cases.add("computed")
                    else:
                        assert a in prompt and family == "shell_add"
                else:
                    assert result == answer == {"pwd": "/root", "uname -s": "Linux"}[command]
            if calls[-1][0].startswith("cat "):
                last = calls[-1][1]
                assert answer == (last if last.isdigit() else "Missing.")
            if len(calls) == 2:
                assert calls[0][0].startswith("cat ")
                assert family in {"copy", "read_add", "conditional"}
            if family == "conditional":
                if calls[0][1].isdigit():
                    assert len(calls) == 1
                    cases.add("existing")
                else:
                    assert len(calls) == 2 and target == source
                    cases.add("created")
        if family in {"changed", "follow", "overwrite"}:
            initial = turns[0][1][0][0].split()
            assert turns[-1][1][0][0] == "cat " + initial[-1]
            assert (turns[-1][-1] == initial[1]) == (family == "follow")
            if family == "overwrite":
                assert turns[1][1][0][0] == f"echo {turns[-1][-1]} > {initial[-1]}"
        if family == "copy" and turns[-1][1][0][0].startswith("cat ") and len(turns) > 1:
            if len(turns[-2][1]) == 2:
                copied = turns[-2][1][-1][0].split()
                assert turns[-1][1] == [("cat " + copied[-1], copied[1])]
                cases.add("verified")
        if family in {"read_add", "copy"} and turns[0][1][0][0].startswith("echo "):
            current = turns[1][1][0][1]
            if current.isdigit() and current != turns[0][1][0][0].split()[1]:
                cases.add(f"changed_{family}")
    assert cases == {
        "computed",
        "copied",
        "created",
        "existing",
        "verified",
        "changed_read_add",
        "changed_copy",
    }


def test_no_tool_prompts_and_held_out_questions():
    countries = {
        "Japan",
        "Germany",
        "France",
        "Austria",
        "Egypt",
        "Ireland",
        "Kenya",
        "Australia",
        "Brazil",
        "Norway",
        "China",
        "Finland",
        "Portugal",
        "Mexico",
        "Argentina",
        "Denmark",
        "Thailand",
        "India",
        "Greece",
    }
    for row in rows(17, 3000, ordinary=1):
        ((prompt, calls, answer),) = _turns(row["chat"])
        assert not calls and not countries.intersection(re.findall("[A-Za-z]+", prompt))
        assert not any(
            topic in prompt
            for topic in (
                "Red Planet",
                "opposite of up",
                "hours are in a day",
                "meow",
                "after June",
            )
        )
        if row["family"] in {"ordinary_math", "ordinary_story"}:
            a, b = map(int, re.findall(r"\d+", prompt))
            assert {a, b} not in ({4, 11}, {19, 23})
            assert not (min(a, b) >= 10 and a % 10 == b % 10 == 7)
            subtract = any(token in prompt for token in (" - ", "Subtract", "give"))
            assert answer == str(abs(a - b) if subtract else a + b)


def test_split_isolation_digests_and_safe_reruns(tmp_path):
    outputs = [tmp_path / name for name in ("first", "second")]
    for directory in outputs:
        generator.generate(directory, 10, 1000, 200, 0.3)
        report = json.loads((directory / "manifest.json").read_text())
        openings = []
        names = []
        for split, expected in (("train", 1000), ("validation", 200)):
            payload = (directory / f"{split}.jsonl").read_bytes()
            assert hashlib.sha256(payload).hexdigest() == report[split]["sha256"]
            chats = [json.loads(line)["chat"] for line in payload.splitlines()]
            assert len(chats) == report[split]["chats"] == expected
            assert report[split]["ordinary_chats"] == round(0.3 * expected)
            openings.append({chat[0][1] for chat in chats})
            names.append(set(re.findall(r"/tmp/([a-z]+)", payload.decode())))
            assert names[-1] == set(report[split]["basenames"])
            assert names[-1].isdisjoint(HELD_OUT_NAMES)
        assert openings[0].isdisjoint(openings[1]) and names[0].isdisjoint(names[1])
        with pytest.raises(FileExistsError):
            generator.generate(directory, 12, 100, 100, 0.5)
    for name in ("manifest.json", "train.jsonl", "validation.jsonl"):
        assert (outputs[0] / name).read_bytes() == (outputs[1] / name).read_bytes()


def test_default_recipe_retains_recorded_hashes(tmp_path):
    baseline = generator.generate(tmp_path / "default", 1010, 25_000, 256, 0.35)
    assert "two_digit" not in baseline
    assert baseline["train"]["sha256"] == (
        "72ce85df2e5f743fc4298632ff40784cd44767e6ba8720a94995a7c0dcb44d8f"
    )
    assert baseline["validation"]["sha256"] == (
        "a457477a715a5457889a2569252d883f9612b8224a83d2624f5449610cfc6588"
    )


def test_two_digit_mix_affects_only_matching_families():
    original = rows(83, 1000)
    changed = rows(83, 1000, two_digit=0.79)
    assert original == rows(83, 1000, two_digit=0)
    assert changed == rows(83, 1000, two_digit=0.79)
    for before, after in zip(original, changed, strict=True):
        assert before["family"] == after["family"]
        if before["family"] not in ("ordinary_math", "ordinary_story"):
            assert before == after
            continue
        a, b = map(int, re.findall(r"\d+", after["chat"][0][1]))
        assert (min(a, b) >= 10) == ("two_digit" in after)
    for bad in (-0.1, 1.1, True, float("nan")):
        with pytest.raises(ValueError, match="two_digit"):
            rows(83, 10, two_digit=bad)


def test_balanced_arithmetic_preserves_pair_holdouts_and_answers(tmp_path):
    out = tmp_path / "math"
    report = generator.generate(out, 42, 16_000, 400, 0.72, 0.9)
    assert report["two_digit"] == 0.9
    split_pairs = []
    for split in ("train", "validation"):
        counts = report[split]["two_digit"]
        assert counts["chats"] == counts["distinct_prompts"]
        pairs = set()
        visits = Counter()
        with (out / f"{split}.jsonl").open() as source:
            for record in map(json.loads, source):
                if "two_digit" not in record:
                    continue
                category = record["two_digit"]
                (user, prompt), (role, answer) = record["chat"]
                assert (user, role) == ("user", "assistant")
                a, b = sorted(map(int, re.findall(r"\d+", prompt)), reverse=True)
                assert 10 <= b < a <= 99 and {a, b} != {19, 23}
                assert not a % 10 == b % 10 == 7
                if category.startswith("add"):
                    assert answer == str(a + b)
                    carry = (a % 10 + b % 10 >= 10) or (a + b >= 100)
                    assert category == ("add_carry" if carry else "add_plain")
                else:
                    assert answer == str(a - b)
                    assert category == ("sub_borrow" if a % 10 < b % 10 else "sub_plain")
                pairs.add((a, b))
                visits[record["family"], category, a, b] += 1
        for family in ("ordinary_math", "ordinary_story"):
            assert counts["families"][family] == round(report[split]["families"][family] * 0.9)
            totals = []
            for category in ("add_carry", "add_plain", "sub_plain", "sub_borrow"):
                samples = [
                    n
                    for (name, group, _, _), n in visits.items()
                    if name == family and group == category
                ]
                assert max(samples) - min(samples) <= 1
                totals.append(sum(samples))
            assert max(totals) - min(totals) <= 1
        split_pairs.append(pairs)
    assert split_pairs[0].isdisjoint(split_pairs[1])
