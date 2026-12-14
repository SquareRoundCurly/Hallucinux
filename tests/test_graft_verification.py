"""Probe the offline scoring code with test doubles and no guest or decoder weights."""

import importlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from neural_vm.graft_computation_eval import trials


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("evaluate_graft_verification")


def test_fixed_keys_use_separate_paths_and_numbers(suite):
    keys = {
        "dev": "e014e94a964b79e2aeb1c9dad0359e7594ca2555ba3535cf67880287000dd706",
        "test": "d852390f7222df98e73b95310c2cdddc7a08e4ca6384bbbe8e48ef4fe7744785",
    }

    def values(history):
        return set(re.findall(r"/tmp/[a-z]+|\d+", str(history)))

    seen = values([trial.transcript() for split in keys for trial in trials(split)])
    for split, expected in keys.items():
        pairs = suite.pairs(split)
        assert len(pairs) == 12 and suite.cases_digest(pairs) == expected
        for pair in pairs:
            names = values((pair.prefix, pair.variants))
            assert names.isdisjoint(seen)
            seen.update(names)
    with pytest.raises(ValueError):
        suite.pairs("unknown")


@pytest.mark.parametrize("split", ["dev", "test"])
def test_counterfactuals_match_the_supplied_history(suite, split):
    depths = []
    for pair in suite.pairs(split):
        prefix = pair.prefix
        assert prefix[0][0] == "user"
        assert all(role == "assistant" for role, _ in prefix[1::2])
        assert all(role == "tool" for role, _ in prefix[2::2])
        if pair.kind == "verification":
            question, read, a, expression, value, write, ack, verify = (t for _, t in prefix)
            src, dest = re.findall(r"/tmp/[a-z]+", question)
            delta = re.search(r"add (\d+)", question)[1]
            assert read == "linux\ncat " + src
            assert expression == f"linux\nexpr {a} + {delta}"
            assert value == str(int(a) + int(delta))
            assert write == f"linux\necho {value} > {dest}"
            assert ack == "" and verify == f"linux\ncat {dest}"
            (match, correct, answer), (mismatch, near, rejection) = pair.variants
            assert (match, correct, answer) == ("match", value, value)
            assert mismatch == "mismatch" and rejection == "Verification failed."
            assert sum(a != b for a, b in zip(value, near, strict=True)) == 1
        else:
            assert pair.kind == "pointer"
            depths.append(len(prefix) // 2)
            for i in range(1, len(prefix), 2):
                path = re.search(r"/tmp/[a-z]+", prefix[i - 1][1])[0]
                assert prefix[i][1] == "linux\ncat " + path
            (stop, terminal, answer), (more, link, command) = pair.variants
            assert stop == "stop" and terminal == answer and answer.isdecimal()
            assert more == "continue" and command == "linux\ncat " + link
            assert link not in str(prefix)
    assert depths == [1, 2, 4, 8, 12, 15]


def test_copying_is_not_verification_and_errors_are_scored(suite):
    def generate(history, **kwargs):
        observation = history[-1][1]
        if observation.startswith("/tmp/"):
            raise ValueError("unterminated generation")
        return observation

    report = suite.evaluate(SimpleNamespace(generate=generate), suite.pairs("test"))
    checks = report["summary"]["verification"]
    assert checks["exact_by_condition"] == {"match": 6, "mismatch": 0}
    assert checks["copied_readback"] == 6 and checks["returned_intended"] == 0
    links = report["summary"]["pointer"]
    assert links["exact_by_condition"] == {"stop": 6, "continue": 0}
    assert checks["both_exact"] == links["both_exact"] == 0
    assert report["pairs"][1]["responses"]["continue"]["error"] == "unterminated generation"


def test_cli_sends_only_prefix_and_last_observation(suite, tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    adapter.write_text("test weights")
    target = tmp_path / "output" / "report.json"
    cases = suite.pairs("dev")
    replies = {
        (*pair.prefix, ("tool", observed)): expected
        for pair in cases
        for _, observed, expected in pair.variants
    }
    assert len(replies) == 24

    def generate(history, *, max_tokens):
        assert max_tokens == suite.MAX_TOKENS
        return replies.pop(tuple(history))

    decoder = SimpleNamespace(generate=generate, use_qwen=True, base_digest=lambda: "b" * 64)
    monkeypatch.setattr(suite, "load_decoder", lambda *args: decoder)
    monkeypatch.setattr(suite.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "verify",
            "--adapter",
            str(adapter),
            "--split",
            "dev",
            "--device",
            "cpu",
            "--output",
            str(target),
        ],
    )
    suite.main()
    assert not replies
    report = json.loads(target.read_text())
    assert report["adapter_sha256"] == suite.digest(adapter)
    assert report["cases_sha256"] == suite.cases_digest(cases)
    assert report["base_sha256"] == "b" * 64
    for counts in report["summary"].values():
        assert counts["pairs"] == counts["both_exact"] == 6
        assert counts["exact"] == 12
    with pytest.raises(SystemExit):
        suite.main()
