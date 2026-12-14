"""Cross-check report integrity on synthetic fixture files, without model or guest inference."""

import hashlib
import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from neural_vm.graft_workspace import PROMPT, WorkspaceResult


@pytest.fixture
def merge(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("merge_graft_scenarios")


def observation(suite, command, text):
    payload = (text.replace("\n", "\r\n") + "\r\n").encode() if text else b""
    raw = command.encode() + b"\r\n" + payload + PROMPT
    return suite._observed(command, WorkspaceResult(raw, text, "console", 222, 0.1, 3))


def fixture_row(suite, case, failure):
    row = dict(index=case.index, name=case.name, turns=[], blind=[], seconds=12.4)
    previous = 0
    for i, step in enumerate(case.turns):
        if i and failure == "abort":
            row["turns"].append(
                dict(expected=asdict(step), skipped="previous turn aborted", passed=False)
            )
            continue
        commands = step.calls
        if not i and failure == "wrong_target":
            commands = (("echo 12345 > /tmp/other", ""),)
        turn = dict(
            expected=asdict(step),
            calls=[observation(suite, command, text) for command, text in commands],
            emitted=[cmd for cmd, _ in commands],
            prior_messages=previous,
            seconds=1.2,
        )
        if failure == "abort":
            turn["error"] = "unterminated generation"
        else:
            turn["answer"] = step.answer
        row["turns"].append(suite.score_live_turn(step, turn))
        previous += 2 + len(commands) * 2
    if failure == "abort":
        row["snapshot_error"] = "workspace was discarded"
        row["blind"] = [
            dict(expected=check, passed=False, skipped="no usable snapshot")
            for check in case.checks
        ]
    else:
        row["snapshot_sha256"] = "4" * 64
        for command, expected in case.checks:
            seen = "wrong" if failure == "wrong_target" else expected
            check = observation(suite, command, seen)
            row["blind"].append(
                dict(expected=[command, expected], passed=seen == expected, **check)
            )
    row["autonomous_passed"] = all(turn["passed"] for turn in row["turns"])
    row["blind_passed"] = all(check["passed"] for check in row["blind"])
    row["passed"] = row["autonomous_passed"] and row["blind_passed"]
    return row


def shard(merge, path, start, count, failures=None, *, split="dev"):
    suite = merge.suite
    cases = list(merge.scenarios(split, 11011))[start : start + count]
    rows = [fixture_row(suite, case, (failures or {}).get(case.index)) for case in cases]
    config = dict(
        format="neural-vm.graft-scenarios.v1",
        mode="live",
        split=split,
        seed=11011,
        start=start,
        count=count,
        device="cpu",
        torch="example",
        model=merge.MODEL_ID,
        revision=merge.REVISION,
        system=merge.SYSTEM,
        max_tokens=suite.MAX_TOKENS,
        max_calls=2,
        base_only=False,
        cases_sha256=suite.cases_digest(cases),
        adapter_sha256="1" * 64,
        bundle_sha256="2" * 64,
        ready_sha256="3" * 64,
    )
    report = dict(
        complete=True,
        current=None,
        vm_before=merge.VM,
        vm_after=merge.VM,
        interrupted=[dict(index=start, turns=[])],
        scope=suite.MODES["live"],
        config=config,
        base_unchanged=True,
        scenarios=rows,
        summary=suite.summary(rows, "live"),
        load_seconds=4.5,
    )
    path.write_text(json.dumps(report))
    return path


def test_reorders_full_coverage_without_losing_failed_workflows_or_aborts(merge, tmp_path):
    a = shard(merge, tmp_path / "a", 0, 3, {0: "wrong_target"})
    b = shard(merge, tmp_path / "b", 3, 5, {4: "abort"})
    c = shard(merge, tmp_path / "c", 8, 2)
    result = merge.merge([c, a, b])
    assert result["complete"] and result["config"]["count"] == 10
    assert result["config"]["cases_sha256"] == merge.suite.cases_digest(merge.scenarios("dev"))
    assert [s["index"] for s in result["scenarios"]] == list(range(10))
    assert [i["index"] for i in result["interrupted"]] == [0, 3, 8]
    assert [i["sha256"] for i in result["shards"]] == [
        hashlib.sha256(path.read_bytes()).hexdigest() for path in (a, b, c)
    ]
    assert result["load_seconds"] == 13.5
    totals = result["summary"]
    assert totals["passed"] == 8 and totals["turns"] == 85
    assert totals["false_confirmations"] == 1 and totals["wrong_file_mutations"] == 1
    assert totals["skipped_turns"] == 7 and totals["skipped_blind_checks"] == 3
    assert totals["blind_checks"] == 22
    merge.validate(result)


@pytest.mark.parametrize(
    "bounds", [[(0, 10)], [(0, 2), (3, 7)], [(0, 4), (3, 7)], [(0, 5), (0, 5)]]
)
def test_rejects_too_few_inputs_gaps_and_overlap(merge, tmp_path, bounds):
    files = [shard(merge, tmp_path / str(i), a, b) for i, (a, b) in enumerate(bounds)]
    with pytest.raises(ValueError, match="two live reports|missing or overlapping"):
        merge.merge(files)


@pytest.mark.parametrize(
    ("keys", "value"),
    [
        (("complete",), False),
        (("current",), {"index": 8}),
        (("base_unchanged",), False),
        (("vm_before",), "0" * 64),
        (("vm_after",), "0" * 64),
        (("config", "adapter_sha256"), "6" * 64),
        (("config", "bundle_sha256"), "4" * 64),
        (("config", "ready_sha256"), "3" * 63),
        (("config", "cases_sha256"), "3" * 64),
        (("config", "mode"), "greedy"),
        (("config", "split"), "test"),
        (("config", "seed"), 912),
        (("config", "max_calls"), 3),
        (("config", "device"), "cuda"),
        (("config", "count"), 3),
        (("scenarios", 0, "snapshot_sha256"), "bad"),
        (("scenarios", 0, "index"), 0),
        (("scenarios", 0, "name"), "wrong"),
        (("scenarios", 0, "turns", 0, "expected", "prompt"), "unknown request"),
        (("scenarios", 0, "turns", 0, "calls", 0, "stdout_hex"), "00"),
        (("scenarios", 0, "turns", 0, "calls", 0, "steps"), 0),
        (("scenarios", 0, "turns", 0, "answer"), "fabricated"),
        (("scenarios", 0, "turns", 0, "false_confirmation"), True),
        (("scenarios", 0, "turns", 0, "passed"), False),
        (("scenarios", 0, "blind", 0, "expected"), ["cat /tmp/wrong", ""]),
        (("scenarios", 0, "blind", 0, "passed"), False),
        (("scenarios", 0, "passed"), False),
        (("summary", "passed"), 8),
    ],
)
def test_rejects_shard_tampering(merge, tmp_path, keys, value):
    a = shard(merge, tmp_path / "a", 0, 6)
    b = shard(merge, tmp_path / "b", 6, 4)
    data = json.loads(b.read_text())
    target = data
    for k in keys[:-1]:
        target = target[k]
    target[keys[-1]] = value
    b.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=str(b)):
        merge.merge([a, b])


def test_cli_validates_before_writing_and_protects_existing_output(merge, tmp_path, monkeypatch):
    a = shard(merge, tmp_path / "a", 0, 6)
    b = shard(merge, tmp_path / "b", 6, 4)
    out = tmp_path / "reports" / "final.json"
    argv = ["merge", "--output", str(out), str(a)]
    monkeypatch.setattr(sys, "argv", [*argv, str(a)])
    with pytest.raises(SystemExit):
        merge.main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", [*argv, str(b)])
    merge.main()
    assert json.loads(out.read_text())["summary"]["passed"] == 10
    out.write_text("unchanged")
    with pytest.raises(SystemExit):
        merge.main()
    assert out.read_text() == "unchanged"


@pytest.mark.parametrize("split", ("test", "transfer"))
def test_merger_compatible_with_old_reports_and_explicit_split(merge, tmp_path, monkeypatch, split):
    files = [shard(merge, tmp_path / str(i), i, 2, split=split) for i in reversed(range(0, 10, 2))]
    assert merge.merge(files)["config"]["split"] == split
    out = tmp_path / "combined.json"
    args = ["merge", "--output", str(out), *map(str, files), "--split"]
    monkeypatch.setattr(sys, "argv", [*args, "dev"])
    with pytest.raises(SystemExit):
        merge.main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", [*args, split])
    merge.main()
    result = json.loads(out.read_text())
    assert result["config"]["cases_sha256"] == merge.suite.cases_digest(merge.scenarios(split))
    assert result["config"]["split"] == split
    merge.validate(result)
