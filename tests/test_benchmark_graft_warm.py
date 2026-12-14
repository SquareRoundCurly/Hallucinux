"""Warm-deployment scoring and timing checks without loading Linux or decoder weights."""

import importlib
import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from neural_vm.graft import Invocation, Turn
from neural_vm.graft_workspace import WorkspaceResult


@pytest.fixture
def warm(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("benchmark_graft_warm")


def test_generation_boundaries_token_counts_and_natural_prelude(warm, monkeypatch, tmp_path):
    clock = itertools.count()
    monkeypatch.setattr(warm, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    monkeypatch.setattr(warm.bench, "state_digest", lambda driver: driver.state)
    events = []

    def boundary_hash(captured, count, path):
        assert len(captured) == count == 1
        events.extend(captured)
        return "event digest"

    monkeypatch.setattr(warm.bench, "boundary_hash", boundary_hash)
    driver = SimpleNamespace(
        state="before",
        guest_transitions=20,
        runtime=SimpleNamespace(host=SimpleNamespace(stdout=b"raw")),
    )

    def run(*, observer):
        driver.state = "after"
        observer("after_host", driver, "request", "reply")

    driver.run = run
    session = SimpleNamespace(
        workspace=SimpleNamespace(_driver=driver, save=lambda p: p.write_bytes(b"fixture")),
        chat=[],
    )
    prior = "The capital of France is Paris."
    prompt, command, _, answer = warm.bench.case("arithmetic", 0)
    codec = SimpleNamespace(render=lambda tokens: next(replies))
    replies = iter(["linux\n" + command, answer])
    lengths = iter([8, 2])

    def generate(history):
        assert history[1] == ("assistant", prior)
        return codec.render([17] * next(lengths))

    language = SimpleNamespace(generate=generate, codec=codec)

    def turn(context, question):
        context.chat.append(("user", question))
        if question == warm.bench.PRELUDE:
            context.chat.append(("assistant", prior))
            return Turn(prior, (), 99)
        request = language.generate(context.chat)
        context.chat.append(("assistant", request))
        driver.run()
        context.chat.append(("tool", answer))
        response = language.generate(context.chat)
        context.chat.append(("assistant", response))
        result = WorkspaceResult(b"raw", answer, "console", 10, 0.1, 1)
        return Turn(response, (Invocation(command, result),), 0.3)

    model = SimpleNamespace(language=language, open=lambda _: session, turn=turn)
    row = warm.measure(model, prompt, None, tmp_path / "out.pt", warm.bench.PRELUDE)
    assert row["turn_s"] == 5 and row["prelude_s"] == 99 and row["guest_s"] == 0.1
    assert row["save_s"] == row["restore_s"] == 1
    assert row["decoder_s"] == 2 and row["generated_tokens"] == 12
    assert [g["tokens"] for g in row["generations"]] == [9, 3]
    assert row["decoder_ms_per_token"] == pytest.approx(2000 / 12)
    assert row["prelude"]["answer"] == prior == row["transcript"][1][1]
    assert row["initial"] == "before" and row["final"] == "after"
    assert row["boundaries"] == "event digest" and events == [(20, "request", "reply", b"raw")]
    assert language.generate is generate and driver.run is run
    with pytest.raises(RuntimeError, match="empty transcript"):
        warm.measure(model, prompt, None, tmp_path / "stale.pt")


def record(warm, kind, i):
    prompt, cmd, text, answer = warm.bench.case(kind, i)
    return dict(
        prompt=prompt,
        kind=kind,
        matched=dict(
            initial="written" if kind == "read" else "clean",
            final="written" if kind == "write" else "changed",
            boundaries="events",
            answer=answer,
            command=cmd,
            text=text,
            status="console",
            steps=20,
            host_calls=1,
            stdout_hex="6162",
        ),
    )


def candidate(old):
    fields = old["matched"].copy()
    call = {
        k: fields.pop(k) for k in ("command", "text", "status", "steps", "host_calls", "stdout_hex")
    }
    return dict(
        prompt=old["prompt"],
        kind=old["kind"],
        calls=[call],
        **fields,
        turn_s={"write": 11, "read": 20, "arithmetic": 26}[old["kind"]],
        guest_s=21 if old["kind"] == "arithmetic" else 7,
        decoder_s=2,
        decoder_ms_per_token=150,
        restore_s=1,
        save_s=1,
        prelude=dict(calls=[], answer="Paris"),
    )


def test_shards_use_their_own_snapshot_and_only_full_rounds_qualify(warm, monkeypatch, tmp_path):
    prior = {(i, k): record(warm, k, i) for i in range(5) for k in warm.bench.WORK}
    measured = []

    def measure(model, prompt, start, save, prelude=None):
        save.write_bytes(b"fixture")
        if save.stem == "warm":
            assert start is None and prompt == warm.WARMUP
            row = candidate(prior[0, "write"])
            row["calls"][0]["command"] = "echo 12345 > /tmp/orbit"
            return row
        index, kind = save.stem.split("-")
        measured.append(kind)
        assert prompt == prior[int(index), kind]["prompt"]
        assert start == (tmp_path / f"{index}-write.pt" if kind == "read" else None)
        assert prelude == (warm.bench.PRELUDE if kind == "arithmetic" else None)
        return candidate(prior[int(index), kind])

    monkeypatch.setattr(warm, "measure", measure)
    report = {}
    warm.trials(None, tmp_path, 5, prior, report, lambda: None)
    assert measured == list(warm.bench.WORK) * 5
    assert all(v["target_met"] for v in report["summary"].values())
    assert report["summary"]["arithmetic"]["metric"] == "guest_s"
    one = warm.summarize(report["turns"][:3], True)
    assert all(v["measured_within_target"] and v["target_met"] is None for v in one.values())
    output = report["turns"][0]
    output["turn_s"] = 11.1
    assert warm.summarize([output], True)["write"]["measured_within_target"] is False


@pytest.mark.parametrize(
    "field", ["initial", "final", "boundaries", "command", "steps", "stdout_hex"]
)
def test_failed_workloads_do_not_contribute_fast_times(warm, field):
    old = record(warm, "read", 0)
    row = candidate(old)
    (row if field in row else row["calls"][0])[field] = "incorrect"
    warm.compare(row, old)
    assert row["differences"] == [field]
    assert not row["protocol_exact"] and not row["guest_exact"]
    stats = warm.summarize([row], True)["read"]
    assert stats["measured_within_target"] is None and not stats["measurements"]


def test_alternate_answer_or_prelude_is_retained_and_labeled(warm):
    old = record(warm, "arithmetic", 0)
    row = candidate(old)
    row["prelude"]["answer"] = "Paris, France"
    row["answer"] = "42."
    warm.compare(row, old)
    assert row["guest_exact"] and not row["protocol_exact"]
    assert row["differences"] == ["answer", "prelude"]
    stats = warm.summarize([row] * 5, True)["arithmetic"]
    assert stats["matched_protocol"] == 0 and stats["matched_guest"] == 5
    assert stats["measured_within_target"] and stats["target_met"] is None


def test_all_routing_tensors_affect_identity(warm):
    model = torch.nn.Module()
    model.register_buffer("test", torch.zeros(3))
    model.router = torch.nn.Linear(1, 1)
    original = warm.language_digest(model)
    with torch.no_grad():
        model.router.weight.fill_(100)
    assert warm.language_digest(model) != original
