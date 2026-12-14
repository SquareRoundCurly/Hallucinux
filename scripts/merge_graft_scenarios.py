"""Combine complete, disjoint live reports after verifying their inputs and scores."""

import argparse
import hashlib
import json
import math
import re
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import evaluate_graft_scenarios as suite

from neural_vm.graft import VM
from neural_vm.graft_language import SYSTEM
from neural_vm.graft_pins import MODEL_ID, REVISION
from neural_vm.graft_scenarios import NAMES, scenarios
from neural_vm.graft_workspace import WorkspaceResult

BOUNDS = {"start", "count", "cases_sha256"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def sha(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid SHA-256")


def duration(seconds):
    require(
        type(seconds) in (float, int) and math.isfinite(seconds) and seconds >= 0, "invalid time"
    )


def check_call(call):
    """Check the recorded console status and bytes without executing any commands."""
    duration(call["seconds"])
    for key in ("host_calls", "steps"):
        require(type(call[key]) is int and call[key] >= 0, f"invalid {key}")
    result = WorkspaceResult(
        bytes.fromhex(call["stdout_hex"]),
        call["text"],
        call["status"],
        call["steps"],
        call["seconds"],
        call["host_calls"],
    )
    fields = suite._observed(call["command"], result)
    require(
        canonical(fields) == canonical({k: call[k] for k in fields}), "console evidence mismatch"
    )


def check_turns(case, rows, limit):
    require(len(rows) == len(case.turns), "incomplete workflow")
    history = 0
    stopped = False
    for step, row in zip(case.turns, rows, strict=True):
        require(canonical(row["expected"]) == canonical(asdict(step)), "turn key mismatch")
        if stopped:
            require(
                set(row) == {"expected", "passed", "skipped"} and row["passed"] is False,
                "invalid dependent turn after abort",
            )
            continue
        require("skipped" not in row and row["prior_messages"] == history, "history mismatch")
        stopped = "error" in row
        require(stopped != ("answer" in row), "missing or ambiguous answer")
        duration(row["seconds"])
        calls, emitted = row["calls"], row["emitted"]
        for call in calls:
            check_call(call)
        # One emitted command can fail before the transport returns any bytes.
        require(
            len(calls) <= len(emitted) <= min(limit, len(calls) + int(stopped))
            and emitted[: len(calls)] == [c["command"] for c in calls],
            "command history mismatch",
        )
        scored = suite.score_live_turn(step, deepcopy(row))
        require(canonical(row) == canonical(scored), "turn score mismatch")
        history += 2 + 2 * len(calls)


def check_files(case, row):
    """Validate blind read evidence from independent snapshot restores."""
    saved = "snapshot_sha256" in row
    require(saved != ("snapshot_error" in row), "missing or ambiguous snapshot evidence")
    if saved:
        sha(row["snapshot_sha256"])
    require(len(row["blind"]) == len(case.checks), "incomplete verification")
    for expected, check in zip(case.checks, row["blind"], strict=True):
        require(check["expected"] == list(expected), "verification key mismatch")
        require(("skipped" in check) != saved, "snapshot and verification disagree")
        passed = False
        if not saved:
            require(set(check) == {"expected", "passed", "skipped"}, "invalid skipped check")
        elif "error" in check:
            for call in check.get("failed_calls", []):
                check_call(call)
                require(call["command"] == expected[0], "unexpected verification command")
        else:
            check_call(check)
            require(check["command"] == expected[0], "unexpected verification command")
            passed = check["text"] == expected[1] and check["valid_console"]
        require(check["passed"] is passed, "verification score mismatch")


def check_scenario(case, row, limit):
    require(
        type(row["index"]) is int and (row["index"], row["name"]) == (case.index, case.name),
        "workflow identity mismatch",
    )
    duration(row["seconds"])
    check_turns(case, row["turns"], limit)
    check_files(case, row)
    auto = all(t["passed"] for t in row["turns"])
    blind = all(c["passed"] for c in row["blind"])
    require(
        row["autonomous_passed"] is auto
        and row["blind_passed"] is blind
        and row["passed"] is (auto and blind),
        "workflow score mismatch",
    )


def validate(report):
    require(report["complete"] is True and report["current"] is None, "unfinished report")
    require(isinstance(report["interrupted"], list), "invalid interruption log")
    require(report["base_unchanged"] is True, "base decoder changed")
    require(report["vm_before"] == report["vm_after"] == VM, "kernel fingerprint mismatch")
    cfg = report["config"]
    require(
        cfg["format"] == "neural-vm.graft-scenarios.v1"
        and cfg["mode"] == "live"
        and report["scope"] == suite.MODES["live"]
        and cfg["base_only"] is False,
        "expected a live scenario report",
    )
    require(
        cfg["model"] == MODEL_ID
        and cfg["revision"] == REVISION
        and cfg["system"] == SYSTEM
        and cfg["device"] in ("cpu", "cuda")
        and cfg["torch"]
        and cfg["max_tokens"] == suite.MAX_TOKENS
        and type(cfg["max_calls"]) is int
        and 1 <= cfg["max_calls"] <= 8,
        "invalid runtime configuration",
    )
    for name in ("adapter_sha256", "bundle_sha256", "ready_sha256"):
        sha(cfg[name])
    if "training" in cfg:
        sha(cfg["training"]["sha256"])
    require(cfg["split"] in NAMES and type(cfg["seed"]) is int, "invalid split or seed")
    cases = list(scenarios(cfg["split"], cfg["seed"]))
    require(len(cases) == 10, "unexpected workflow count")
    start, count = cfg["start"], cfg["count"]
    require(
        type(start) is int and type(count) is int and 0 <= start < start + count <= len(cases),
        "invalid shard bounds",
    )
    subset = cases[start : start + count]
    require(cfg["cases_sha256"] == suite.cases_digest(subset), "case digest mismatch")
    duration(report["load_seconds"])
    rows = report["scenarios"]
    require(len(rows) == count, "shard row count mismatch")
    for case, row in zip(subset, rows, strict=True):
        check_scenario(case, row, cfg["max_calls"])
    require(
        canonical(report["summary"]) == canonical(suite.summary(rows, "live")),
        "shard summary mismatch",
    )
    return cases


def merge(paths, *, split=None):
    require(len(paths) >= 2, "provide at least two live reports")
    shards, identity = [], None
    for path in paths:
        raw = path.read_bytes()
        try:
            report = json.loads(raw)
            cfg = report["config"]
            require(split is None or cfg["split"] == split, "unexpected report split")
            cases = validate(report)
            common = {k: v for k, v in cfg.items() if k not in BOUNDS}
            if identity is None:
                identity = common
            require(canonical(common) == canonical(identity), "different report configurations")
            source = dict(
                path=str(path),
                sha256=hashlib.sha256(raw).hexdigest(),
                start=cfg["start"],
                count=cfg["count"],
                cases_sha256=cfg["cases_sha256"],
                load_seconds=report["load_seconds"],
            )
            shards.append((source, report))
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    shards.sort(key=lambda pair: pair[0]["start"])
    rows = [row for _, report in shards for row in report["scenarios"]]
    require([r["index"] for r in rows] == list(range(10)), "missing or overlapping workflows")
    return dict(
        config=dict(identity, start=0, count=len(cases), cases_sha256=suite.cases_digest(cases)),
        scope=suite.MODES["live"],
        complete=True,
        current=None,
        vm_before=VM,
        vm_after=VM,
        base_unchanged=True,
        scenarios=rows,
        summary=suite.summary(rows, "live"),
        load_seconds=sum(source["load_seconds"] for source, _ in shards),
        interrupted=[item for _, report in shards for item in report["interrupted"]],
        shards=[source for source, _ in shards],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new merged JSON report")
    parser.add_argument("--split", choices=tuple(NAMES), help="require this split in every shard")
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        combined = merge(args.reports, split=args.split)
        text = json.dumps(combined, indent=2, allow_nan=False) + "\n"
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf-8") as file:
            file.write(text)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(combined["summary"]))


if __name__ == "__main__":
    main()
