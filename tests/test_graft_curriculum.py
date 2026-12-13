"""Contracts for synthetic transcript supervision, with no executable tools."""

import random
import re

import pytest

from neural_vm.graft_curriculum import RESERVED_NAMES, training_chats


def test_reproducibility_and_exact_mix_without_global_randomness():
    state = random.getstate()
    for count in (0, 1, 4, 5, 13, 20, 411):
        chats = training_chats(11, count)
        assert len(chats) == count
        assert chats == training_chats(11, count)
        assert sum(len(chat) == 2 for chat in chats) == count // 5
    assert training_chats(11, 40) != training_chats(12, 40)
    assert random.getstate() == state


@pytest.mark.parametrize("seed,count", [(True, 1), (12, -1), (3, 5.2), (0, False)])
def test_bad_arguments(seed, count):
    with pytest.raises(ValueError):
        training_chats(seed, count)


def test_roles_commands_and_exact_answers():
    seen, lengths = set(), set()
    for chat in training_chats(9, 400):
        if len(chat) == 2:
            assert [role for role, _ in chat] == ["user", "assistant"]
            assert not chat[1][1].startswith("linux\n")
            continue
        assert len(chat) in (4, 8, 12)
        for start in range(0, len(chat), 4):
            turn = chat[start : start + 4]
            assert [role for role, _ in turn] == ["user", "assistant", "tool", "assistant"]
            prompt, action, result, answer = (text for _, text in turn)
            tag, command = action.split("\n")
            assert tag == "linux" and command == command.strip()
            op = command.split()[0]
            seen.add(op)
            if op == "echo":
                value, _path = re.fullmatch(r"echo (\d{3,6}) > (/tmp/[a-z]+)", command).groups()
                assert value in prompt
                assert (result, answer) == ("", "Saved.")
                lengths.add(len(value))
            elif op == "cat":
                path = re.fullmatch(r"cat (/tmp/[a-z]+)", command)[1]
                if answer == "Missing.":
                    assert result == f"cat: can't open '{path}': No such file or directory"
                    seen.add("missing")
                else:
                    assert re.fullmatch(r"\d{3,6}", result) and answer == result
            elif op == "expr":
                a, b = re.fullmatch(r"expr (\d+) \+ (\d+)", command).groups()
                assert "shell" in prompt
                assert result == answer == str(int(a) + int(b))
            else:
                assert result == answer == {"pwd": "/root", "uname -s": "Linux"}[command]
    assert lengths == {3, 4, 5, 6}
    assert seen == {"echo", "cat", "missing", "expr", "uname", "pwd"}


def test_read_back_overwrite_and_external_changes_follow_observation():
    changed = unchanged = pronoun = overwrites = 0
    for chat in training_chats(19, 400):
        if len(chat) < 8:
            continue
        initial = chat[1][1].split()
        path = initial[-1]
        assert chat[-3][1] == "linux\ncat " + path
        assert chat[-1][1] == chat[-2][1]
        if chat[-4][1] == "Read it back.":
            pronoun += 1
        if len(chat) == 12:
            overwrites += 1
            assert chat[5][1] == f"linux\necho {chat[-1][1]} > {path}"
            assert chat[-1][1] != initial[2]
        elif chat[-1][1] != initial[2]:
            changed += 1
        else:
            unchanged += 1
    assert changed and unchanged and pronoun and overwrites


def test_held_out_basenames_and_paraphrases_stay_unseen():
    reserved = {"cedar", "raven", "orbit", "lotus", "iris", "amber"}
    assert RESERVED_NAMES == reserved
    samples = training_chats(21, 1000)
    names = set()
    for chat in samples:
        for role, content in chat:
            names.update(re.findall(r"/tmp/([a-z]+)", content))
            if role == "user":
                assert not content.startswith(("Tell me the contents of", "Can you read"))
                assert content != "What did that file say?"
                assert not re.match(r"Store \d+ at /tmp/", content)
    assert not names & reserved
    assert len(names) >= 30
