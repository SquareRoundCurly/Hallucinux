"""Raw device-boundary transport preserves sessions and model identity."""

import pytest
import torch
import wasmtime

from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_device import DeviceRunner
from neural_vm.kernel_execution import KernelSession, load_kernel_session, save_kernel_session
from neural_vm.kernel_ir import Limits, Value
from neural_vm.kernel_neural import compile_kernel_model


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_model():
    module = compile_kernel_wasm(
        bytes(
            wasmtime.wat2wasm("""(module
      (import "env" "external" (func $external (param i64) (result i64)))
      (memory 1 1)
      (func (export "main") (param i64) (result i64)
        i32.const 5 local.get 0 call $external i64.store
        i32.const 5 i64.load))""")
        ),
        allow_function_imports=True,
    )
    return compile_kernel_model(
        module, limits=Limits(4, 8, 4), memory_backend="packed", circuit_backend="compact"
    )


def test_runner_matches_every_raw_state_and_suspended_snapshot(tmp_path):
    model = make_model()
    ordinary = KernelSession(model)
    transported = KernelSession(model, runner=DeviceRunner(model))
    for session in (ordinary, transported):
        run = session.call(parameters=[2**53 + 1], max_steps=2)
        assert run.status == "step_limit"
    for left, right in zip(ordinary.state.tensors(), transported.state.tensors(), strict=True):
        assert torch.equal(left, right)
    for session in (ordinary, transported):
        request = session.resume().host_request
        assert request.parameters == (Value("i64", 2**53 + 1),)
    snapshot = tmp_path / "paused.pt"
    save_kernel_session(transported, snapshot)
    restored = load_kernel_session(model, snapshot)
    restored.runner = DeviceRunner(model)
    for session in (ordinary, restored):
        run = session.resume_host(Value("i64", 2**53 + 7), memory_inputs=((3, b"AB"),))
        assert run.return_values == (Value("i64", 2**53 + 7),)
    for left, right in zip(ordinary.state.tensors(), restored.state.tensors(), strict=True):
        assert torch.equal(left, right)


def test_runner_rejects_mutated_execution_weights():
    model = make_model()
    runner = DeviceRunner(model)
    runner.model.transition.coefficients[0] += 1
    with pytest.raises(ValueError, match="model weights or metadata changed"):
        KernelSession(model, runner=runner).call(parameters=[3])


def test_runner_rejects_unavailable_device_without_fallback(monkeypatch):
    model = make_model()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no fallback"):
        DeviceRunner(model, "cuda")
