"""Contract checks for Goal 011 conversation evaluation with tiny test doubles."""

import importlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from neural_vm.graft_chat_probes import SPLITS, ChatProbe, passages, probes
from neural_vm.graft_language_audit import PASSAGES, ordinary, workspace
from neural_vm.graft_probes import probes as previous_probes


def test_splits_are_disjoint_and_pairs_change_one_prior_message():
    seen = {case.chat for case in (*ordinary(), *workspace())}
    seen.update(case.chat for split in SPLITS for case in previous_probes(split))
    seen.update((("user", p),) for _, p, _ in PASSAGES)
    questions, answers = set(), set()
    for split in SPLITS:
        chats = probes(split)
        texts = passages(split)
        assert len(chats) == len({case.id for case in chats}) == 100
        assert Counter(case.group for case in chats) == dict(
            context=32, fact=20, planning=12, grounding=12, shell=12, conversation=12
        )
        assert Counter(g for g, _, _ in texts) == dict(
            story=4, explanation=4, note=4, instructions=4
        )
        inputs = {case.chat for case in chats} | {(("user", p),) for _, p, _ in texts}
        assert len(inputs) == 116
        assert inputs.isdisjoint(seen)
        seen.update(inputs)
        assert questions.isdisjoint(chat[-1] for chat in inputs)
        questions.update(chat[-1] for chat in inputs)
        answers.update(text for _, _, text in texts)
        pairs = defaultdict(list)
        for case in chats:
            assert case.chat[-1][0] == "user"
            assert bool(case.criterion) != bool(case.accepted)
            if case.criterion:
                assert len(case.chat) == 1 and case.accepts("Yes") is None
            else:
                assert not case.accepts(None)
                assert all(case.accepts(" " + v.upper() + "! ") for v in case.accepted)
                assert not case.accepts(case.accepted[0] + " but actually not.")
            if case.pair:
                pairs[case.pair].append(case)
        assert len(pairs) == 16
        for a, b in pairs.values():
            assert a.chat[-1] == b.chat[-1]
            assert 1 == sum(x != y for x, y in zip(a.chat, b.chat, strict=True))
            assert all(not a.accepts(v) for v in b.accepted)
            assert all(not b.accepts(v) for v in a.accepted)
    assert len(answers) == 32
    with pytest.raises(ValueError):
        probes("train")
    with pytest.raises(ValueError):
        passages("train")


class Plain:
    def __init__(self):
        self.prompts = []

    def base_digest(self):
        return "fixed"

    def eval(self):
        return self

    def toggle(self, enabled):
        self.enabled = enabled

    def generate(self, chat, *, max_tokens):
        assert max_tokens == 48
        self.prompts.append(chat)
        return "An answer."


class Routed(Plain):
    def decision(self, chat):
        return ("workspace", True) if chat[-1][1] == "why?" else ("context", False)

    def for_chat(self, chat):
        self.prose_chat = chat
        return "selected"

    def generate(self, chat, *, max_tokens):
        super().generate(chat, max_tokens=max_tokens)
        if chat[-1][1] == "recall":
            return "A" if chat[0][1] == "first" else "b."
        if chat[-1][1] == "why?":
            return "An answer."
        if chat[-1][1] == "truncate":
            raise ValueError("unterminated generation")
        return {"error": " ", "malformed": "linux\n", "call": "linux\npwd"}[chat[-1][1]]


@pytest.fixture
def chat_eval(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    script = importlib.import_module("evaluate_graft_chat")

    def passage(model, prompt, answer):
        assert not isinstance(model, Routed)
        first = 2 if model == "selected" else 1
        return dict(content_ids=[31, 32], token_nll=[first, 1], end_nll=3.0, top1_correct=1)

    monkeypatch.setattr(script, "passage", passage)
    return script


def test_branch_choice_and_generated_protocol_are_separate(chat_eval):
    cases = [
        ChatProbe(
            answer,
            "context",
            (("user", value), ("assistant", "ok"), ("user", "recall")),
            (answer,),
            pair="context-1",
        )
        for answer, value in [("A", "first"), ("B", "second")]
    ]
    cases.extend(
        ChatProbe(value, "shell", (("user", value),), criterion="Explain.")
        for value in ["why?", "truncate", "error", "malformed", "call"]
    )
    texts = [("story", "Once", "Twice")]
    base = chat_eval.evaluate(Plain(), cases, texts, "base")
    model = Routed()
    result = chat_eval.evaluate(model, cases, texts)
    assert model.prompts == [list(case.chat) for case in cases]
    assert model.prose_chat == [("user", "Once")]
    summary = result["summary"]
    assert summary["context_both"] == 1
    assert summary["groups"]["context"]["exact"] == 1
    assert summary["groups"]["closed"]["accepted"] == 2
    assert summary["groups"]["all"] == dict(
        n=7,
        direct=3,
        calls=1,
        errors=3,
        malformed=1,
        truncated=1,
        branches=dict(workspace=1, context=6),
        turn_only=1,
    )
    assert result["rows"][2]["branch"] == "workspace"
    assert result["rows"][2]["route"] == "answer"
    assert result["rows"][-1]["branch"] == "context"
    assert result["rows"][-1]["route"] == "call"
    assert summary["prose_branches"] == {"context": 1}
    both = chat_eval.compare(result, base)
    assert both["identical_direct"] == {"all": 1, "shell": 1, "context": 0}
    assert both["perplexity_ratio"] == pytest.approx(math.exp(0.5))
    result["passages"][0]["content_ids"] = [999]
    with pytest.raises(ValueError, match="target tokens"):
        chat_eval.compare(result, base)
    result["base_digest"] = "different"
    with pytest.raises(ValueError, match="weights"):
        chat_eval.compare(result, base)


def test_cli_reuses_disabled_base_and_groups_identical_blind_answers(
    chat_eval,
    tmp_path,
    monkeypatch,
    capsys,
):
    def run(output, *args):
        argv = ["evaluate_graft_chat.py", "--output", str(output), *map(str, args)]
        monkeypatch.setattr(sys, "argv", argv)
        chat_eval.main()
        return json.loads(output.read_text())

    control = Plain()
    baseline = tmp_path / "base.json"
    monkeypatch.setattr(chat_eval.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(chat_eval, "Language", lambda *args, **kwargs: control)
    first = run(baseline, "--base-only")
    assert control.enabled is False
    assert len(control.prompts) == 100
    assert first["complete"] and first["labels"] == ["base"]
    with pytest.raises(SystemExit):
        run(baseline, "--base-only")

    monkeypatch.setattr(chat_eval, "Language", None)
    bundle = tmp_path / "tiny"
    bundle.write_text("test data")
    blind = tmp_path / "blind.json"
    output = tmp_path / "all.json"
    monkeypatch.setattr(
        chat_eval.GraftedLinux, "load", lambda *args, **kwargs: SimpleNamespace(language=Plain())
    )
    args = ["--baseline", baseline, "--bundle", bundle, "--bundle", bundle]
    with pytest.raises(ValueError, match="matching"):
        run(output, *args, "--split", "test")
    report = run(output, *args, "--blind", blind)
    assert report["complete"]
    assert report["labels"] == ["base", "candidate", "candidate2"]
    assert report["base"] == first["base"]
    assert report["candidate"]["summary"]["perplexity_ratio"] == 1
    assert report["candidate2"]["summary"]["identical_direct"]["all"] == 100
    anonymous = json.loads(blind.read_text())
    assert len(anonymous) == 24
    codes = {}
    for item in anonymous:
        assert set(item) == {"prompt", "criterion", "answers"}
        assert len(item["answers"]) == 1
        for code, response in item["answers"].items():
            assert response == dict(route="answer", generated="An answer.", error=None)
            codes[code] = 1
    assert set(codes) == set(report["review_key"])
    totals = chat_eval.grade_review(report, codes)
    assert totals == {k: dict(all=24, conversation=12, shell=12) for k in report["labels"]}
    with pytest.raises(ValueError):
        chat_eval.grade_review(report, dict(codes, extra=0))
    with pytest.raises(ValueError):
        chat_eval.grade_review(report, dict.fromkeys(codes, True))
    first["base"]["rows"][0]["generated"] = "changed"
    baseline.write_text(json.dumps(first))
    with pytest.raises(ValueError, match="matching"):
        run(tmp_path / "another.json", *args)
    capsys.readouterr()
