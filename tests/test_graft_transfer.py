"""Verify the frozen scenario inputs independently of model runs and scores."""

import importlib
import json
import os
import re
from itertools import product
from pathlib import Path

from neural_vm import (
    graft_curriculum,
    graft_data,
    graft_language_audit,
    graft_probes,
    graft_transfer,
    graft_workflows,
)
from neural_vm.graft_scenarios import scenarios

WORDS = set(graft_transfer.NAMES) | set(" ".join(graft_transfer.ITEMS).split())
NUMBERS = set(graft_transfer.VALUES) | {
    value for a, b in graft_transfer.ADDITIONS for value in (a, b, a + b)
}
RESERVED = WORDS | set(map(str, NUMBERS))
ATOMS = re.compile(r"[a-z]+|[0-9]+")


def test_transfer_keys_and_distinct_nested_rename_targets():
    assert len(WORDS) == 18 + 17
    assert len(NUMBERS) == 40 + 4 * 3
    assert all(10000 <= n < 100000 and n % 11 == 0 for n in NUMBERS)
    paths = set()
    seen = set()
    folders = set()
    for case in scenarios("transfer"):
        checks = dict(case.checks)
        for _, text in case.transcript():
            seen.update(ATOMS.findall(text.lower()))
            for path in re.findall(r"/tmp/([a-z/]+)", text):
                paths.update(path.split("/"))
        for turn in case.turns:
            if turn.kind == "add":
                _, first, op, second = turn.calls[-1][0].split()
                assert op == "+" and (int(first), int(second)) in graft_transfer.ADDITIONS
                assert str(int(first) + int(second)) == turn.answer
            if turn.kind != "rename":
                continue
            _, src, dst = turn.calls[0][0].split()
            parent = Path(src).parent
            if parent == Path("/tmp"):
                continue
            assert parent == Path(dst).parent and src != dst
            assert "No such file" in checks["cat " + src]
            assert "No such file" not in checks["cat " + dst]
            folders.add(parent)
    assert len(folders) == 2
    assert paths == set(graft_transfer.NAMES)
    assert min(map(len, paths)) >= 6 and len(set(map(len, paths))) >= 3
    assert WORDS <= seen
    assert {int(word) for word in seen if word.isdigit() and len(word) >= 5} <= NUMBERS


def test_transfer_vocabulary_disjoint_from_generators_and_prior_controls():
    previous = set(graft_curriculum.RESERVED_NAMES) | set(graft_curriculum._NAMES)
    previous.update(graft_data._TRAIN_NAMES, graft_data._VALID_NAMES)
    previous.update(graft_language_audit.RESERVED, *graft_probes.PATHS.values())
    previous.update(graft_workflows.RESERVED, graft_workflows.HELD_ITEMS, *graft_workflows._FILES)
    for heads, tails in zip(graft_workflows._PREFIX, graft_workflows._SUFFIX, strict=True):
        previous.update(a + b for a, b in product(heads, tails))
    for split in graft_workflows._LISTS:
        for titles, items in split:
            previous.update(titles, items)
    for titles, items in graft_workflows._EXPANDED:
        previous.update(titles, items)
    for historical in ("dev", "test"):
        for case in scenarios(historical):
            for _, text in case.transcript():
                previous.update(ATOMS.findall(text.lower()))
    for chat in graft_curriculum.training_chats(9009, 4800):
        for _, text in chat:
            previous.update(ATOMS.findall(text.lower()))
    assert RESERVED.isdisjoint(previous)


def test_transfer_slots_excluded_from_all_earlier_control_inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    audit = importlib.import_module("audit_graft_training")
    sources = set()
    for source, chat in audit.queries(11011):
        if source == "scenario.transfer":
            continue
        sources.add(source)
        for _, text in chat:
            assert RESERVED.isdisjoint(ATOMS.findall(text.lower()))
    assert {"scenario.dev", "scenario.test", "supplement", "legacy"} <= sources


def test_transfer_disjoint_from_materialized_corpora():
    """Scan tool4 when available. Opt in to a full scan on the experiment machine."""
    root = Path(__file__).resolve().parents[1] / "artifacts"
    tool4 = {root / "goal011" / "tool4" / f"{v}.jsonl" for v in ("train", "validation")}
    if os.environ.get("NEURAL_VM_AUDIT_TRANSFER") == "1":
        paths = {
            path
            for path in root.glob("goal01[01]/*/*.jsonl")
            if path.name in {"train.jsonl", "validation.jsonl", "calls.jsonl", "anchors.jsonl"}
        }
        assert tool4 <= paths
    else:
        paths = {path for path in tool4 if path.exists()}
    total = 0
    for path in sorted(paths):
        count = 0
        with path.open(encoding="utf-8") as rows:
            for count, line in enumerate(rows, 1):
                row = json.loads(line)
                if "chat" in row:
                    text = " ".join(text for _, text in row["chat"])
                else:
                    text = row["command"] + " " + row["text"]
                if not RESERVED.isdisjoint(ATOMS.findall(text.lower())):
                    raise AssertionError(f"Transfer input overlap in {path} line {count}")
        assert count
        total += count
    print(f"Transfer overlap scan covered {len(paths)} files and {total} rows")
