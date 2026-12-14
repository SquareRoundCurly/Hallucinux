"""Decoder ablations must never get a file, an observation or a hidden expected answer."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from neural_vm.graft_computation_eval import trials
from neural_vm.graft_language import QWEN_SYSTEM


@pytest.fixture
def comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("compare_graft_computation")


class Decoder:
    def __init__(self):
        self.seen = []
        self.codec = SimpleNamespace(system=QWEN_SYSTEM)
        self.base = SimpleNamespace(codec=self.codec, generate=self.frozen)

    def frozen(self, chat, *, max_tokens):
        assert self.codec.system != QWEN_SYSTEM
        self.seen.append(chat)
        return "unknown"

    def generate(self, chat, *, max_tokens):
        self.seen.append(chat)
        assert max_tokens == 48
        if self.codec.system == QWEN_SYSTEM:
            return "linux\nexpr 246 + 593"
        return "839"


def test_no_vm_keeps_exact_request_and_never_resumes_a_call(comparison):
    cases = trials("dev")
    decoder = Decoder()
    rows = comparison.evaluate(decoder, cases)
    assert rows[0]["direct"]["correct"]
    assert rows[0]["disabled"]["status"] == "unavailable"
    assert not rows[0]["disabled"]["correct"] and not rows[0]["pretrained"]["correct"]
    assert decoder.seen == [[("user", c.turns[0].prompt)] for c in cases for _ in range(3)]
    assert decoder.codec.system == QWEN_SYSTEM


def test_matched_scores_split_out_hidden_inputs_and_reject_mismatch(comparison, monkeypatch):
    # The live validator is independently exercised on full scored traces.
    suite = importlib.import_module("evaluate_graft_computation")
    cases = trials("dev")
    monkeypatch.setattr(suite, "validate", lambda report: cases)
    config = dict(split="dev", adapter_sha256="b" * 64, torch="test", device="cpu")
    controls = dict(
        **config,
        base_sha256="a" * 64,
        format=comparison.FORMAT,
        systems=comparison.SYSTEMS,
        cases_sha256=comparison.cases_digest(cases),
        rows=comparison.evaluate(Decoder(), cases),
    )
    live = dict(config=dict(**config, mode="live"), base_sha256="a" * 64, scenarios=[])
    for case in cases:
        step = case.turns[0]
        turn = dict(emitted=[step.calls[0][0]], answer=step.answer if case.index else "unknown")
        live["scenarios"].append(dict(index=case.index, passed=bool(case.index), turns=[turn]))
    result = comparison.compare(live, controls)["summary"]
    assert result["arithmetic"]["live"] == 11
    assert result["arithmetic"]["direct"] == dict(
        correct=1,
        live_wins=11,
        live_losses=1,
        delta_percentage_points=83.33,
        errors=0,
        unavailable=0,
    )
    assert result["hidden_files"]["live"] == 8
    for field in ("base_sha256", "adapter_sha256", "device", "cases_sha256", "split"):
        with pytest.raises(ValueError, match="unmatched"):
            comparison.compare(live, dict(controls, **{field: "different"}))
    controls["rows"][0]["direct"]["correct"] = False
    with pytest.raises(ValueError, match="incorrect control score"):
        comparison.compare(live, controls)
    controls["rows"][0]["direct"]["correct"] = True
    controls["rows"][0]["disabled"]["status"] = "answer"
    with pytest.raises(ValueError, match="incorrect control status"):
        comparison.compare(live, controls)


def test_rehearsal_excludes_reserved_expression_operands(comparison, monkeypatch):
    mixer = importlib.import_module("mix_graft_computation")
    keep = {"chat": [["assistant", "linux\nexpr 40 + 60"]]}
    skip = {"chat": [["assistant", "linux\nexpr 593 + 246"]]}
    monkeypatch.setattr(mixer, "rows", lambda *args, **kwargs: [keep, skip])
    assert list(mixer.replay(1, 2, False)) == [keep]


@pytest.mark.parametrize(
    ("response", "correct"),
    [
        ("547 + 398 = 945", True),
        (r"\[\boxed{945}\]", True),
        (r"\[\boxed{944}\]", False),
        ("The final integer result of 547 + 398 is 945.", True),
        ("First add 500 + 300.\nThe answer is 945!", True),
        ("945", True),
        ("-945", False),
        ("1945", False),
        ("0.945", False),
        ("945 or 952", False),
        ("linux\nexpr 20 + 945", False),
        (None, False),
    ],
)
def test_numeric_score_counts_the_final_integer_only(comparison, response, correct):
    step = trials("test")[0].turns[0]
    assert comparison.numeric_answer(step, response) is correct


def test_long_control_does_not_change_disabled_message_budget(comparison):
    sizes = []

    def answer(chat, *, max_tokens):
        sizes.append(max_tokens)
        return "945"

    decoder = Decoder()
    decoder.generate = decoder.base.generate = answer
    comparison.evaluate(decoder, trials("test")[:1], direct_tokens=192)
    assert sizes == [48, 192, 192]


def test_archived_matched_results_recompute_from_guest_and_control_records(comparison):
    root = Path(__file__).resolve().parents[1]
    evidence = json.loads((root / "examples/graft/goal-013.json").read_bytes())
    live = evidence["live"]
    sha = comparison.digest(root / "models/goal-013/selected/adapter.pt")
    assert (
        evidence["selection"]["package"]["adapter_sha256"]
        == live["config"]["adapter_sha256"]
        == sha
    )
    assert evidence["selection"]["test_cases_sha256"] == live["config"]["cases_sha256"]
    for prefix in ("", "extended_"):
        result = comparison.compare(live, evidence[prefix + "controls"])
        assert result == evidence[prefix + "comparison"]
        score = result["numeric_summary"]["arithmetic"]
        assert score["live"] == 12 and score["pretrained"]["correct"] == 7
        assert score["direct"]["correct"] == 3 and score["disabled"]["unavailable"] == 12
    assert live["summary"]["deepest_pass"] == 16
