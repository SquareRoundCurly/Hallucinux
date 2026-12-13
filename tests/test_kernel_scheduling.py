"""Dense/conditional neural memory schedules, bulk semantics and packed storage."""

import pytest
import torch
import wasmtime
from test_kernel_neural_review import assert_state
from torch import nn

from neural_vm import kernel_neural
from neural_vm.kernel_checkpoint import load_kernel_model, model_fingerprint, save_kernel_model
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_execution import (
    KernelSession,
    load_kernel_session,
    save_kernel_session,
    validate_state,
)
from neural_vm.kernel_ir import Limits
from neural_vm.kernel_memory import KernelMemory
from neural_vm.kernel_neural import NeuralState, compile_kernel_model
from neural_vm.kernel_packed_memory import PackedKernelMemory
from neural_vm.kernel_reference import PersistentState, initial_state, step
from neural_vm.kernel_scheduling import ConditionalKernelMemory, KernelMemorySchedule

LIMITS = Limits(call_depth=4, operand_values=12, locals_per_frame=4)
SOURCE = """(module (memory (export "memory") 1 1)
  (data (i32.const 0) "abcdefghijklmnopqrstuvwxyz")
  (func (export "fill") (param i32 i32 i32)
    local.get 0 local.get 1 local.get 2 memory.fill)
  (func (export "copy") (param i32 i32 i32)
    local.get 0 local.get 1 local.get 2 memory.copy)
  (func (export "scalar") (param i32 i64) (result i64)
    local.get 0 local.get 1 i64.store local.get 0 i64.load)
  (func (export "grow") (param i32) (result i32) local.get 0 memory.grow)
  (func (export "size") (result i32) memory.size))"""


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def build(mode, backend, source=SOURCE):
    binary = bytes(wasmtime.wat2wasm(source))
    module = compile_kernel_wasm(binary)
    model = compile_kernel_model(
        module, limits=LIMITS, memory_schedule=mode, memory_backend=backend
    )
    store = wasmtime.Store()
    native = wasmtime.Instance(store, wasmtime.Module(store.engine, binary), []).exports(store)
    return module, model, store, native


@pytest.fixture(
    scope="module", params=[(m, b) for m in ("dense", "conditional") for b in ("byte", "packed")]
)
def compiled(request):
    return build(*request.param)


def checked_call(module, model, entry, arguments, state=None):
    persistent = None
    if state is not None:
        persistent = PersistentState((), model.memory_module.decode(state.memory)[0])
    actual = model.initial_state(entry, arguments, memory=None if state is None else state.memory)
    expected = initial_state(module, entry, arguments, limits=LIMITS, persistent=persistent)
    with torch.inference_mode():
        for _ in range(30):
            actual = model(actual)
            expected = step(module, expected, LIMITS)
            assert_state(model, module, actual, expected)
            assert model.memory_module.decode(actual.memory)[0] == expected.memory
            if expected.status != "running":
                validate_state(model, actual)
                return actual, expected
    raise AssertionError("memory fixture exceeded step bound")


def test_full_page_bulk_overlap_bounds_and_scalar_paths_match_oracles(compiled):
    module, model, store, native = compiled
    state = None
    for entry, arguments in (
        ("copy", [1, 0, 20]),
        ("copy", [0, 1, 20]),
        ("fill", [65530, 0x141, 6]),
        ("copy", [65530, 0, 6]),
        ("fill", [0, 0x140, 65536]),
        ("scalar", [3, 2**53 + 1]),
        ("copy", [17, 3, 8]),
        ("copy", [65536, 65536, 0]),
        ("fill", [65536, -1, 0]),
        ("copy", [65530, 0, 10]),
        ("copy", [0, 65530, 10]),
        ("copy", [0, 65537, 0]),
        ("fill", [65537, 0, 0]),
        ("fill", [0, 7, -1]),
        ("grow", [0]),
        ("grow", [1]),
        ("size", []),
    ):
        state, expected = checked_call(module, model, entry, arguments, state)
        try:
            wanted = native[entry](store, *arguments)
        except wasmtime.Trap as error:
            assert expected.status == "trap"
            assert error.trap_code == wasmtime.TrapCode.MEMORY_OUT_OF_BOUNDS
        else:
            assert expected.status == "returned"
            assert [v.signed for v in expected.results] == ([] if wanted is None else [wanted])
        assert model.memory_module.decode(state.memory)[0] == bytes(native["memory"].read(store))


@pytest.mark.parametrize("backend", ["byte", "packed"])
def test_conditional_mixed_batch_scalar_fill_copy_and_faults(backend):
    module, model, _, _ = build("conditional", backend)
    calls = [
        ("copy", [1, 0, 20]),
        ("fill", [10, 321, 7]),
        ("scalar", [20, 2**53 + 1]),
        ("copy", [65530, 0, 10]),
        ("size", []),
    ]
    states = [model.initial_state(entry, args) for entry, args in calls]
    actual = NeuralState(
        *(torch.cat(rows) for rows in zip(*(s.tensors() for s in states), strict=True))
    )
    expected = [initial_state(module, entry, args, limits=LIMITS) for entry, args in calls]
    with torch.inference_mode():
        for _ in range(20):
            actual = model(actual)
            expected = [step(module, state, LIMITS) for state in expected]
            for index, oracle in enumerate(expected):
                lane = NeuralState(*(tensor[index : index + 1] for tensor in actual.tensors()))
                assert_state(model, module, lane, oracle)
                assert model.memory_module.decode(lane.memory)[0] == oracle.memory
            if all(state.status != "running" for state in expected):
                break
        else:
            raise AssertionError("mixed memory batch exceeded bound")


@pytest.mark.parametrize("backend", ["byte", "packed"])
def test_conditional_bulk_model_and_suspended_memory_restore_without_builders(
    backend, tmp_path, monkeypatch
):
    _, model, _, _ = build("conditional", backend)
    continuous = KernelSession(model).call("copy", [1, 0, 20])
    session = KernelSession(model)
    first = session.call("copy", [1, 0, 20], max_steps=3)
    assert first.status == "step_limit"
    model_path, session_path = tmp_path / "model.pt", tmp_path / "session.pt"
    save_kernel_model(model, model_path)
    save_kernel_session(session, session_path)
    identity = model_fingerprint(model)

    def forbidden(*args, **kwargs):
        raise AssertionError("semantic construction during restore/inference")

    monkeypatch.setattr(kernel_neural, "_controller", forbidden)
    monkeypatch.setattr(kernel_neural, "_memory_request", forbidden)
    monkeypatch.setattr(kernel_neural, "compile_kernel_model", forbidden)
    monkeypatch.setattr(KernelMemory, "__init__", forbidden)
    monkeypatch.setattr(PackedKernelMemory, "__init__", forbidden)
    restored = load_kernel_model(model_path)
    assert model_fingerprint(restored) == identity
    assert restored.memory_schedule == "conditional" and restored.memory_backend == backend
    resumed = load_kernel_session(restored, session_path).resume()
    assert resumed.status == continuous.status == "returned"
    assert first.steps + resumed.steps == continuous.steps
    assert all(
        torch.equal(a, b)
        for a, b in zip(resumed.state.tensors(), continuous.state.tensors(), strict=True)
    )


class ScheduledMemoryGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory = ConditionalKernelMemory(1)
        self.schedule = KernelMemorySchedule("conditional", scalar=True, bulk=True, grow=False)

    def forward(self, memory, request):
        return self.schedule(self.memory, memory, request)


def request_bits(request, start, value):
    request[:, start : start + 32] = torch.tensor(
        [(value >> bit) & 1 for bit in range(32)], dtype=torch.float64
    )


def test_export_retains_conditional_nodes_and_executes_both_bulk_branches():
    model = ScheduledMemoryGraph()
    memory = model.memory.encode(b"abcdefghijklmnopqrstuvwxyz")
    request = torch.zeros((1, 237), dtype=torch.float64)
    exported = torch.export.export(model, (memory, request))
    graphs = [
        str(module.graph) for module in exported.graph_module.modules() if hasattr(module, "graph")
    ]
    assert any("higher_order.cond" in graph for graph in graphs)
    assert any("aten.roll" in graph for graph in graphs)
    assert any("expand_as" in graph and "aten.roll" not in graph for graph in graphs)
    restored_graph = exported.module()
    with torch.inference_mode():
        # Inactive, fill, copy: the same exported neural graph selects branches.
        for mode in ("inactive", "fill", "copy"):
            request.zero_()
            if mode != "inactive":
                request_bits(request, 139, 1)
                request_bits(request, 171, 321 if mode == "fill" else 0)
                request_bits(request, 203, 20)
                request[0, 235:237] = torch.tensor([mode == "copy", True])
            actual = restored_graph(memory, request)
            expected = model(memory, request)
            assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


def test_unused_growth_is_absent_and_schedule_configuration_is_validated(monkeypatch):
    source = '(module (memory 1 1) (func (export "main") (result i32) memory.size))'
    module, model, _, _ = build("dense", "byte", source)

    def forbidden(*args, **kwargs):
        raise AssertionError("an absent grow operation executed")

    monkeypatch.setattr(model.memory_module, "grow", forbidden)
    assert KernelSession(model).call().return_values[0].bits == 1
    with pytest.raises(ValueError, match="memory_schedule"):
        compile_kernel_model(module, limits=LIMITS, memory_schedule="host")
    with pytest.raises(ValueError, match="memory_backend"):
        compile_kernel_model(module, limits=LIMITS, memory_backend="unknown")
