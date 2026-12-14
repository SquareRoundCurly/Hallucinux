"""Small uninstrumented-interval harness tests, no model files or Linux boots."""

import importlib.util
import os
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from neural_vm.kernel_execution import KernelRun
from neural_vm.kernel_neural import NeuralState

SPEC = importlib.util.spec_from_file_location(
    "benchmark_fused_interval",
    Path(__file__).resolve().parents[1] / "scripts/benchmark_fused_interval.py",
)
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


def state():
    return NeuralState(*(torch.zeros(1, n, dtype=torch.float64) for n in range(1, 7)))


def test_comparison_checks_every_raw_bit_and_shape(tmp_path):
    initial = state()
    reference, check = tmp_path / "ref", tmp_path / "actual"
    expected = bench.store(initial, reference)
    assert list(expected) == list(bench.NAMES)
    assert reference.stat().st_size == 8 * sum(range(1, 7))
    observed = initial.clone()
    actual = bench.store(observed, check)
    bench.compare(actual, expected, check, reference)
    observed.memory[0, 0] = -0.0
    assert torch.equal(observed.memory, initial.memory)
    with pytest.raises(RuntimeError, match="memory"):
        bench.same(observed, bench.raw(initial))
    changed = tmp_path / "changed"
    info = bench.store(observed, changed)
    with pytest.raises(RuntimeError, match="memory"):
        bench.compare(info, expected, changed, reference)
    with pytest.raises(RuntimeError, match="bytes"):
        bench.compare(expected, expected, changed, reference)
    observed.memory = observed.memory.float()
    with pytest.raises(ValueError, match="FP64"):
        bench.raw(observed)


@pytest.mark.parametrize(
    ("key", "changed"),
    [
        ("steps", 99),
        ("status", "returned"),
        ("error", "trap"),
        ("stdout", b"a"),
        ("host_request", object()),
        ("return_values", (1,)),
    ],
)
def test_reject_short_intervals_faults_and_imports(key, changed):
    result = KernelRun("step_limit", None, 100, b"", (), state())
    runner = Mock(return_value=result)
    model = object()
    source = state()
    actual, _ = bench.measure(runner, model, source, 100)
    assert actual is result.state
    runner.assert_called_once_with(model, source, 100)
    setattr(result, key, changed)
    with pytest.raises(RuntimeError, match="uninterrupted"):
        bench.measure(runner, model, source, 100)


def test_switches_are_independent_and_trials_alternate_order():
    assert bench.OPTIONS == {
        "default": {},
        "no-cache": {"cache": False},
        "no-specialize": {"specialize": False},
        "no-fused-checks": {"fused_checks": False},
        "no-buffers": {"buffers": False},
        "no-prune": {"prune": False},
    }
    durations = {"reference": iter((1, 2, 12)), "default": iter((3, 1, 4))}
    order = []

    def ask(label):
        order.append(label)
        return {"seconds": next(durations[label])}

    result = bench.trials(dict.fromkeys(durations, ask), 3, 300)
    assert order == ["reference", "default", "default", "reference", "reference", "default"]
    assert result["default"]["steps_per_second"] == 100
    assert result["default"]["median_paired_speedup"] == 2


def test_isolated_worker_restarts_from_the_same_live_input(tmp_path):
    # A fixture package keeps the worker subprocess independent of local kernels.
    src = tmp_path / "src"
    pkg = src / "neural_vm"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        """import torch
from contextlib import nullcontext
from types import SimpleNamespace
class State:
    def __init__(self, value):
        self.control = torch.zeros(1, 4, dtype=torch.float64)
        self.control[0, 0] = value
        self.operands = self.frames = self.locals = self.globals = self.memory = self.control

    def tensors(self):
        return (self.control,) * 6

class FusedRunner:
    model_sha256 = 'frozen'
    def __init__(self, model, *, cache=True):
        self.cache = cache
    def verified_run(self, session):
        return nullcontext()
    def __call__(self, model, state, steps):
        return SimpleNamespace(
            status='step_limit', steps=steps, stdout=b'', host_request=None,
            error=None, return_values=(), state=State(state.control[0, 0].item() + steps)
        )

class KernelDriver:
    @classmethod
    def load(cls, model, workspace, *, runner):
        return SimpleNamespace(phase='entry', summary=lambda:{'test': True},
              runtime=SimpleNamespace(tasks=SimpleNamespace(state=State(71))))

def load_kernel_model(path):
    return object()

def validate_state(model, result):
    assert result.control[0, 0].item() == 121
"""
    )
    for mod, name in [
        ("driver", "KernelDriver"),
        ("execution", "validate_state"),
        ("checkpoint", "load_kernel_model"),
        ("fused", "FusedRunner"),
    ]:
        (pkg / f"kernel_{mod}.py").write_text(f"from . import {name}\n")
    job = dict(
        steps=50,
        variants={k: bench.OPTIONS[k] for k in ("default", "no-cache")},
        kernel=None,
        workspace=None,
        temp=str(tmp_path),
    )
    env = dict(os.environ, PYTHONPATH=str(src))
    with bench.worker(src, env, job) as (info, ask):
        assert info["model"] == "frozen"
        first, second = ask("default"), ask("no-cache")
        assert first["final"] == second["final"] != info["initial"]
        assert (tmp_path / "default").read_bytes() == (tmp_path / "no-cache").read_bytes()
        assert "final" not in ask("default")
