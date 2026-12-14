"""Latency harness contracts with tiny doubles, no model files or Linux boots."""

import importlib.util
import itertools
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from neural_vm.graft import Invocation, Turn
from neural_vm.graft_workspace import WorkspaceResult
from neural_vm.kernel_execution import KernelHostRequest
from neural_vm.kernel_ir import Value
from neural_vm.kernel_unkernel_host import HostReply

SPEC = importlib.util.spec_from_file_location(
    "benchmark_graft_latency",
    Path(__file__).resolve().parents[1] / "scripts/benchmark_graft_latency.py",
)
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


def test_logical_hash_covers_pending_input_parked_tensors_and_arbitrary_host_state():
    payload = {
        "tasks": {"parked": {1: torch.zeros(1, 2, dtype=torch.float64)}, "state": ()},
        "host": {"pending": [1, b"bytes"]},
    }
    driver = SimpleNamespace(
        runtime=SimpleNamespace(payload=lambda: payload),
        pending_input=b"",
        summary=lambda: {"counter": 4},
    )
    before = bench.state_digest(driver)
    payload = dict(reversed(list(payload.items())))
    assert bench.state_digest(driver) == before
    driver.pending_input = b"x"
    assert bench.state_digest(driver) != before
    driver.pending_input = b""
    payload["host"]["pending"][0] += 1
    assert bench.state_digest(driver) != before
    payload["host"]["pending"][0] -= 1
    payload["tasks"]["parked"][1][0, 0] = -0.0
    assert bench.state_digest(driver) != before
    payload["tasks"]["parked"][1] = torch.zeros(2, 1, dtype=torch.float64)
    assert bench.state_digest(driver) != before


def test_run_turn_keeps_history_and_observations_and_excludes_snapshot_time(tmp_path, monkeypatch):
    prior = bench.PRELUDE
    prompt = bench.case("arithmetic", 0)[0]
    now = itertools.count()
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: next(now)))
    host = SimpleNamespace(stdout=b"raw")
    driver = SimpleNamespace(
        runtime=SimpleNamespace(payload=lambda: dict(stdout=host.stdout), host=host),
        pending_input=b"",
        guest_transitions=20,
        summary=lambda: dict(transitions=driver.guest_transitions),
    )
    request = KernelHostRequest(9, "test", "write", (Value("i64", 0xFFFF_FFFF_FFFF_FFFE),))
    reply = HostReply("return", Value("i32", 1), ((12, b"\x00\x01"),))

    def observe(*, observer):
        observer("before_host", driver, request, None)
        driver.guest_transitions += 10
        observer("after_host", driver, request, reply)
        host.stdout = b""

    driver.run = observe
    session = SimpleNamespace(
        chat=[],
        workspace=SimpleNamespace(_driver=driver, save=lambda p: p.write_bytes(b"saved")),
    )
    replies = iter(["linux\nexpr 19 + 23", "42"])
    model = SimpleNamespace(
        open=lambda start: session, language=SimpleNamespace(generate=lambda: next(replies))
    )

    def turn(s, text):
        s.chat.append(("user", text))
        if text == prior:
            s.chat.append(("assistant", "Paris"))
            return Turn("Paris", (), 50)
        line = model.language.generate()
        s.chat.append(("assistant", line))
        driver.run()
        obs = WorkspaceResult(b"raw", "42", "console", 10, 0.1, 1)
        s.chat.append(("tool", obs.text))
        answer = model.language.generate()
        s.chat.append(("assistant", answer))
        return Turn(answer, (Invocation(line.splitlines()[1], obs),), 0.2)

    model.turn = turn
    row = bench.run_turn(model, prompt=prompt, start=None, save=tmp_path / "out.pt", prelude=prior)
    assert row["turn_s"] == 5
    assert row["prelude_s"] == 50
    assert row["save_s"] == row["restore_s"] == 1
    assert row["generation_s"] == [1, 1] and row["decoder_s"] == 2
    assert row["guest_s"] == 0.1
    exact = row["exact"]
    assert exact["transcript"] == session.chat
    assert exact["initial"] != exact["final"]
    path = tmp_path / "out.jsonl"
    assert exact["boundaries"] == bench.digest(path)
    event = json.loads(path.read_text())
    assert event["request"]["parameters"][0]["bits"] == 0xFFFF_FFFF_FFFF_FFFE
    assert event["step"] == 30 and event["writes"] == [[12, "0001"]]
    assert event["stdout"] == b"raw".hex()
    assert driver.run is observe
    with pytest.raises(RuntimeError, match="captured"):
        bench.boundary_hash([], 1, path)


def item(kind, index=0, factor=1):
    _, command, obs, answer = bench.case(kind, index)
    return dict(
        exact=dict(
            answer=answer,
            calls=[
                dict(
                    command=command,
                    text=obs,
                    status="console",
                    steps=2,
                    host_calls=1,
                    stdout_hex="ff",
                )
            ],
            initial="written" if kind == "read" else "clean",
            final="written" if kind == "write" else "changed",
            boundaries="hash",
        ),
        turn_s=30 * factor,
        guest_s=20 * factor,
        decoder_s=9,
        restore_s=1,
        save_s=2,
    )


def test_order_alternates_and_reads_only_own_snapshots(tmp_path):
    order = []
    report = {"pairs": []}

    def send(name):
        def ask(*, prompt, prelude, start, save):
            idx, kind, build = Path(save).stem.split("-")
            assert name == build
            assert prompt == bench.case(kind, int(idx))[0]
            assert prelude == (bench.PRELUDE if kind == "arithmetic" else None)
            assert start == (str(tmp_path / f"{idx}-write-{name}.pt") if kind == "read" else None)
            order.append(name)
            return item(kind, int(idx), 2 if name == "reference" else 1)

        return ask

    bench.paired({b: send(b) for b in bench.BUILDS}, tmp_path, 5, report, lambda: None)
    assert order == (list(bench.BUILDS + bench.BUILDS[::-1]) * 8)[:30]
    summary = report["summary"]
    assert all(s["pairs"] == 5 for s in summary.values())
    assert summary["write"]["measurements"]["turn_s"]["paired_speedup"]["median"] == 2
    assert summary["arithmetic"]["target_met"]
    assert not summary["read"]["target_met"]


def test_measure_paired_ratios_instead_of_dividing_medians():
    pairs = [
        {"kind": kind, "reference": item(kind, factor=a), "candidate": item(kind, factor=b)}
        for kind in bench.WORK
        for a, b in [(1, 3), (2, 1), (12, 4)]
    ]
    summary = bench.summarize(pairs)
    assert summary["write"]["measurements"]["turn_s"]["paired_speedup"]["median"] == 2


@pytest.mark.parametrize("field", ["initial", "final", "boundaries", "answer", "calls"])
def test_any_execution_difference_fails_even_on_faster_run(field):
    ref = item("write")
    candidate = deepcopy(ref)
    candidate["exact"][field] = "changed"
    candidate["turn_s"] /= 10
    with pytest.raises(RuntimeError, match=field):
        bench.verify({"reference": ref, "candidate": candidate}, bench.case("write", 0)[1:])


def test_equal_incorrect_results_and_stale_restores_fail(tmp_path):
    row = item("write")
    with pytest.raises(RuntimeError, match="answer"):
        bench.verify(dict.fromkeys(bench.BUILDS, row), bench.case("read", 0)[1:])

    def wrong_restore(**job):
        r = item("read" if job["start"] else "write")
        r["exact"]["initial"] = "clean"
        return r

    with pytest.raises(RuntimeError, match="restored"):
        bench.paired(
            dict.fromkeys(bench.BUILDS, wrong_restore), tmp_path, 1, {"pairs": []}, lambda: None
        )


def test_worker_imports_requested_tree_and_reuses_one_instance(tmp_path):
    src = tmp_path / "src"
    pkg = src / "neural_vm"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "graft.py").write_text(
        """from types import SimpleNamespace
class GraftedLinux:
    @classmethod
    def load(cls, bundle, ready, device):
        m = cls()
        m.language = SimpleNamespace(
            embedding=SimpleNamespace(dtype='test'), base_digest=lambda:'base', adapter=lambda:{}
        )
        m.calls = 0
        return m

    def check_vm(self):
        self.calls += 1
        return str(self.calls)
"""
    )
    with bench.worker(src, SimpleNamespace(bundle="none", ready="none")) as (meta, ask):
        assert meta["kernel"] == "1"
        assert meta["dtype"] == "test"
        assert ask(verify=True)[0] == "2"
        assert ask(verify=True)[0] == "3"
