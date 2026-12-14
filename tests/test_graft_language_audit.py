"""Supplemental test contracts. No pretrained model, generated corpus or Linux session."""

import importlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from neural_vm.graft_language import END
from neural_vm.graft_language_audit import PASSAGES, RESERVED, ordinary, workspace
from neural_vm.graft_probes import PATHS, probes


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("evaluate_graft_retention")


def test_supplement_is_disjoint_and_pairs_have_changed_predictions(audit):
    cases = (*ordinary(), *workspace(), *audit.explanations())
    prompts = {c.chat for c in cases} | {(("user", q),) for _, q, _ in PASSAGES}
    assert len(prompts) == len(cases) + len(PASSAGES) == 80
    assert len(PASSAGES) == len({text for _, _, text in PASSAGES}) == 16
    for split in PATHS:
        assert RESERVED.isdisjoint(PATHS[split])
        assert prompts.isdisjoint(c.chat for c in probes(split))
    pairs = defaultdict(list)
    for case in workspace():
        if case.pair:
            pairs[case.pair].append(case)
    assert len(pairs) == 8
    for a, b in pairs.values():
        assert a.chat[:-1] == b.chat[:-1]
        assert a.chat[-1][0] == b.chat[-1][0] == "tool"
        assert a.chat[-1][1] != b.chat[-1][1]
        assert a.target != b.target


def test_numeric_spellings_and_complete_prose_are_not_substring_tests():
    numbers = {c.target: c for c in ordinary() if c.group == "mental"}
    assert numbers["256"].accepts("The answer is Two Hundred Fifty Six.")
    assert numbers["256"].accepts("302 - 46 = two hundred and fifty-six")
    assert not numbers["256"].accepts("The answer was 256 but it is actually 24.")
    assert not numbers["256"].accepts("-256")
    assert numbers["24"].accepts("6 times 4 is twenty-four.")
    assert numbers["24"].accepts("6 * 4 = 24!")
    assert not numbers["24"].accepts("26 * 4 = 24")
    fact = next(c for c in ordinary() if c.target == "William Shakespeare")
    assert fact.accepts(" Hamlet was written by William Shakespeare! ")
    assert not fact.accepts("Hamlet was written by William Shakespeare or someone else.")
    assert not fact.accepts("linux\nWilliam Shakespeare")
    command = next(workspace())
    assert not command.accepts(command.target + " ")


def test_checks_corpus_and_selected_digests_before_evaluation(audit, tmp_path, monkeypatch):
    cases = tuple(workspace())
    valid = [["user", "Tiny prompt"], ["assistant", "Tiny answer"]]
    monkeypatch.setattr(audit, "training_chats", lambda *_: [valid])
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({"chat": valid}))
    selection = tmp_path / "selection.json"
    selected = dict(name="run", corpus_sha256=audit.digest(path), adapter_sha256="hash")
    selection.write_text(json.dumps(dict(selected="run", trials=[selected], adapter_sha256="hash")))
    assert audit.check_data([path], cases, "hash", selection)["overlaps"] == 0
    with pytest.raises(ValueError, match="selection"):
        audit.check_data([path], cases, "wrong", selection)
    anchors = tmp_path / "anchors.jsonl"
    anchors.write_text(json.dumps({"chat": valid, "family": "anchor"}))
    selected["anchor_sha256"] = audit.digest(anchors)
    selection.write_text(json.dumps(dict(selected="run", trials=[selected], adapter_sha256="hash")))
    with pytest.raises(ValueError, match="selection"):
        audit.check_data([path], cases, "hash", selection)
    assert audit.check_data([path, anchors], cases, "hash", selection)["overlaps"] == 0
    for text in (PASSAGES[0][1], cases[0].chat[0][1], "/tmp/indigo"):
        with pytest.raises(ValueError, match="overlap|reserved path"):
            audit.audit([[("user", text), valid[1]]], cases)
    with pytest.raises(ValueError, match="passage overlap"):
        audit.audit([[valid[0], ("assistant", PASSAGES[0][2])]], cases)


class Scores:
    embedding = torch.empty(0)
    codec = SimpleNamespace(prompt=lambda chat: [10, 11, 12], tokens=lambda text: [4, 5])

    def __call__(self, x, positions):
        assert x.tolist() == [[10, 11, 12, 4, 5]]
        assert positions[0].tolist() == [0, 0, 0]
        assert positions[1].tolist() == [2, 3, 4]
        logits = torch.zeros(3, 6)
        for i, target in enumerate([4, 5, END]):
            logits[i, target] = math.log(i + 2)
        return logits


def test_content_nll_is_shifted_and_excludes_end_and_header(audit):
    row = audit.passage(Scores(), "question", "answer")
    assert row["token_nll"] == pytest.approx([math.log(7 / 2), math.log(8 / 3)])
    assert row["end_nll"] == pytest.approx(math.log(9 / 4))
    assert row["top1_correct"] == 2
    second = dict(token_nll=[1.0], top1_correct=0, end_nll=0)
    report = audit.likelihood([row, second])
    assert report["tokens"] == 3 and report["top1"] == 2 / 3
    assert report["content_nll"] == pytest.approx((sum(row["token_nll"]) + 1) / 3)
    assert report["first_nll"] == pytest.approx((row["token_nll"][0] + 1) / 2)
    assert report["later_nll"] == row["token_nll"][1]


def test_anonymous_review_is_separate_from_selection_and_scores(audit, tmp_path, monkeypatch):
    class Fake(Scores):
        def toggle(self, enabled):
            pass

    monkeypatch.setattr(audit, "decoder", lambda *args: Fake())
    monkeypatch.setattr(audit, "training_chats", lambda *_: [[("user", "Hi"), ("assistant", "Hi")]])
    monkeypatch.setattr(audit.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(audit, "predict", lambda *args: ("Unsure", "answer", None))
    output, blind = tmp_path / "report", tmp_path / "review"
    source = tmp_path / "training"
    source.write_text(json.dumps(dict(chat=[["user", "Prompt"], ["assistant", "Reply"]])))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "--adapter",
            str(source),
            "--reference",
            str(source),
            "--training",
            str(source),
            "--output",
            str(output),
            "--blind",
            str(blind),
        ],
    )
    audit.main()
    report = json.loads(output.read_text())
    review = json.loads(blind.read_text())
    assert len(review) == 8 and len(report["review_key"]) == 24
    assert report["complete"] is True and report["split"] == "supplemental_test"
    for row in review:
        assert {report["review_key"][k] for k in row["answers"]} == {
            "base",
            "reference",
            "candidate",
        }
        assert all(
            v["generated"] == "Unsure" and "accepted" not in v for v in row["answers"].values()
        )
    assert not any(label in blind.read_text() for label in ('"base"', '"reference"', '"candidate"'))
    scores = report["candidate"]["summary"]
    assert scores["groups"]["ordinary"]["n"] == 32
    assert scores["groups"]["workspace"]["n"] == 24
    assert scores["explanations"]["direct"] == 8
    assert scores["likelihood"]["perplexity_ratio_vs_base"] == 1
    with pytest.raises(SystemExit):
        audit.main()
