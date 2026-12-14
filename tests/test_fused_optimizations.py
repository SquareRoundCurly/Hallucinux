"""Exact acceleration contracts for the resident fused model."""

import copy
import gc
import math
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch
import wasmtime

from neural_vm.circuit import Circuit
from neural_vm.compact_circuit import CompactCircuit
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_execution import KernelSession, run_kernel_state, validate_state
from neural_vm.kernel_fused import FusedRunner
from neural_vm.kernel_ir import Function, Instruction, Limits, Module
from neural_vm.kernel_neural import compile_kernel_model
from neural_vm.kernel_packed_table import PackedFrozenTable
from neural_vm.kernel_tasks import KernelTasks


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def build_memory():
    module = compile_kernel_wasm(
        bytes(
            wasmtime.wat2wasm("""(module
      (memory 2 2)
      (func (export "main") (param i32 i32) (result i32)
        i32.const 1 memory.grow drop
        local.get 0 local.get 1 i32.store offset=1
        local.get 0 i32.const 1 i32.add local.get 0 i32.const 7 memory.copy
        local.get 0 i32.load offset=2))""")
        )
    )
    return compile_kernel_model(
        module,
        limits=Limits(4, 16, 6),
        table_storage="packed",
        circuit_backend="compact",
        memory_backend="packed",
    )


@pytest.fixture(scope="module")
def resident():
    model = build_memory()
    return model, FusedRunner(model)


def same_raw(a, b):
    assert (a.status, a.error, a.steps, a.stdout, a.return_values) == (
        b.status,
        b.error,
        b.steps,
        b.stdout,
        b.return_values,
    )
    for x, y in zip(a.state.tensors(), b.state.tensors(), strict=True):
        assert torch.equal(x.view(torch.int64), y.view(torch.int64))


@pytest.mark.parametrize(
    "value",
    [
        0.0,
        -0.0,
        1.0,
        0.5,
        -1.0,
        2**32 - 1.0,
        2**40 + 0.25,
        2.0**100,
        math.inf,
        -math.inf,
        math.nan,
        math.nextafter(1.0, 0.0),
        math.nextafter(0.0, 1.0),
    ],
)
def test_integral_predicate_vector_lanes_and_tail(resident, value):
    _, runner = resident
    for i in range(13):
        data = torch.zeros(13, dtype=torch.float64)
        data[i] = value
        expected = bool(
            torch.isfinite(data).all() and (data == data.round()).all() and (data >= 0).all()
        )
        assert runner._integral(data) == expected


def test_integral_predicate_leaves_special_views_to_torch(resident):
    model, runner = resident
    a = torch.arange(24, dtype=torch.float64)
    assert not runner._integral(a[::2])
    unaligned = torch.frombuffer(bytearray(33), dtype=torch.float64, offset=1)
    assert not runner._integral(unaligned)
    initial = model.initial_state("main", [4, 1])
    initial.memory = initial.memory.transpose(1, 2).contiguous().transpose(1, 2)
    validate_state(model, initial, _integral=runner._integral)
    initial.memory[0, 0, 0] = 0.5
    with pytest.raises(ValueError, match="invalid raw"):
        validate_state(model, initial, _integral=runner._integral)


def test_internal_checks_never_skip_state_invariants(resident):
    model, runner = resident
    session = KernelSession(model, runner=runner)
    session.state = model.initial_state("main", [4, 1])
    original = session._validate_state
    with runner.verified_run(session):
        with pytest.raises(RuntimeError, match="exclusively"):
            with runner.verified_run(session):
                pytest.fail("overlapping lease")
        state = session.state
        for tensor, index, bad in [
            (state.memory, (0, 0, 0), 2**32),
            (state.memory, (0, 0, 0), math.inf),
            (state.memory, (0, 0, 0), 0.125),
            (state.memory, (0, -1, 1), 1),
            (state.memory, (0, -1, 0), 1),
            (state.locals, (0, 0, 0, 0), 2),
            (state.operands, (0, 0, 0), 1),
            (state.frames, (0, 0, 0), 12345),
        ]:
            old = float(tensor[index])
            tensor[index] = bad
            with pytest.raises(ValueError):
                session._validate_state(model, state)
            tensor[index] = old
    assert session._validate_state is original


@pytest.mark.parametrize("options", [{}, {"cache": False}, {"specialize": False}, {"prune": False}])
def test_every_optimization_combination_preserves_requests_and_faults(resident, options):
    model, _ = resident
    runner = FusedRunner(model, **options)
    for args in [(3, 123), (65535, -7), (131067, 7), (131071, 123), (0, -1)]:
        initial = model.initial_state("main", args)
        expected = run_kernel_state(model, initial, 50)
        actual = runner(model, initial, 50)
        same_raw(expected, actual)
        assert not initial.memory[0, :-1].any()


def test_no_session_alias_after_copy_or_concurrent_calls():
    model = build_memory()
    original = FusedRunner(model)
    runner = copy.copy(original)
    del original
    gc.collect()
    initial = [model.initial_state("main", [i, 3 * i + 11]) for i in range(8)]
    expected = [run_kernel_state(model, s, 50) for s in initial]
    with ThreadPoolExecutor(2) as pool:
        for i, actual in enumerate(pool.map(lambda s: runner(model, s, 50), initial)):
            same_raw(expected[i], actual)
    assert all(not x.memory[0, :-1].any() for x in initial)


@pytest.mark.parametrize("delay_call", [1, 2])
def test_lease_is_exclusive_through_final_validation(resident, monkeypatch, delay_call):
    from neural_vm import kernel_fused

    model, runner = resident
    session = KernelSession(model, runner=runner)
    original = kernel_fused.model_fingerprint
    started, resume = Event(), Event()
    calls = 0

    def delayed(current):
        nonlocal calls
        calls += 1
        if calls == delay_call:
            started.set()
            assert resume.wait(10)
        return original(current)

    def claim():
        with runner.verified_run(session):
            pass

    monkeypatch.setattr(kernel_fused, "model_fingerprint", delayed)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(claim)
        try:
            assert started.wait(10)
            with pytest.raises(RuntimeError, match="exclusively"):
                claim()
            with pytest.raises(RuntimeError, match="another thread"):
                session.reset()
        finally:
            resume.set()
        first.result()
        invalid = model.initial_state("main", [0, 0])
        invalid.memory[0, 0, 0] = 0.5
        with runner.verified_run(session):
            with pytest.raises(ValueError, match="invalid raw"):
                pool.submit(runner, model, invalid, 0).result()
            with pytest.raises(RuntimeError, match="another thread"):
                pool.submit(session.call, "main", [0, 0]).result()
    assert session._validate_state is validate_state
    claim()


def test_run_cannot_interrupt_a_reset_or_a_task_operation(resident):
    model, runner = resident
    session = KernelSession(model, runner=runner)
    original = session._identity
    started, resume = Event(), Event()

    def delayed(current):
        started.set()
        assert resume.wait(10)
        return original(current)

    def claim(workspace):
        with runner.verified_run(workspace):
            pass

    session._identity = delayed
    with ThreadPoolExecutor(1) as pool:
        reset = pool.submit(session.reset)
        try:
            assert started.wait(10)
            with pytest.raises(RuntimeError, match="another thread"):
                claim(session)
        finally:
            resume.set()
        reset.result()
        claim(session)
        tasks = KernelTasks(model, runner=runner)
        with tasks._task_idle():
            with pytest.raises(RuntimeError, match="another thread"):
                pool.submit(claim, tasks).result()
        pool.submit(claim, tasks).result()


def test_private_buffers_recycle_only_dead_allocations(resident):
    model, runner = resident
    session = KernelSession(model, runner=runner)
    original = session._clone_state
    first = model.initial_state("main", [1, 2])
    assert first.memory.numel() >= 32768
    with runner.verified_run(session):
        view = session._clone_state(first).memory[0, 0].detach()
        address = view.data_ptr()
        array = view.numpy()
        del view
        first.memory[0, 0, 0] = 123
        for _ in range(5):
            cloned = session._clone_state(first)
            assert address != cloned.memory.data_ptr()
            assert torch.equal(cloned.memory, first.memory)
            assert array[0] == 0
        del array
        gc.collect()
        recycled = session._clone_state(first)
        assert recycled.memory.data_ptr() == address
        assert torch.equal(recycled.memory, first.memory)
    assert session._clone_state is original
    with runner.verified_run(session):
        other = session._clone_state(first)
        assert other.memory.data_ptr() != address
    assert torch.equal(recycled.memory, first.memory)


def test_many_embedding_values_and_cache_collisions_are_exact():
    # A synthetic tensor graph advances its feature address and exposes a bit.
    # 300 distinct keys exceed the region limit. 16385 addresses also exceed
    # the program row cache, forcing collisions and re-evaluation on replay.
    module = Module((Function((), (), (), (Instruction("return"),)),), exports={"main": 0})
    model = compile_kernel_model(module, limits=Limits(2, 2, 1), circuit_backend="compact")
    rows = torch.zeros(32768, 68, dtype=torch.float64)
    rows[:, 0] = torch.arange(len(rows)) % 300 + 1
    rows[:, 1] = torch.arange(len(rows)) % 2
    model.program = PackedFrozenTable(rows, 1, 64)
    graph = Circuit(model.transition.input_width)
    result = [graph.zero] * model.transition.output_width
    result[:14] = range(14)
    result[0] = graph.linear((0, 1), bias=1)
    result[7] = graph.linear((15, 1), (14, 1), bias=-9)
    model.transition = CompactCircuit(graph.compile(result))
    runner = FusedRunner(model)
    full = FusedRunner(model, prune=False)
    initial = model.initial_state()
    initial.control[0, 6] = -0.0
    for count in (12, 255, 256, 257, 16385, 43, 16385):
        same_raw(runner(model, initial, count), full(model, initial, count))
