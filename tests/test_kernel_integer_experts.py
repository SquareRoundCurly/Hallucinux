"""CPU integration of tensor-scheduled integer experts and source-free restore."""

import pytest
import torch
import wasmtime
from test_kernel_neural_review import compare

from neural_vm import integer_experts, kernel_neural
from neural_vm.kernel_checkpoint import load_kernel_model, save_kernel_model
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_execution import KernelSession
from neural_vm.kernel_ir import Limits, Value
from neural_vm.kernel_neural import compile_kernel_model

LIMITS = Limits(call_depth=4, operand_values=8, locals_per_frame=4)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("schedule", ["dense", "conditional"])
@pytest.mark.parametrize(
    "kind,operation",
    [
        ("i32", "mul"),
        ("i64", "mul"),
        ("i32", "div_u"),
        ("i64", "div_s"),
        ("i32", "rem_s"),
        ("i64", "rem_u"),
    ],
)
def test_integer_experts_preserve_exact_states_faults_and_checkpoint(
    kind, operation, schedule, tmp_path, monkeypatch
):
    module = compile_kernel_wasm(
        bytes(
            wasmtime.wat2wasm(
                f'(module (func (export "main") (param {kind} {kind}) (result {kind}) '
                f"local.get 0 local.get 1 {kind}.{operation}))"
            )
        )
    )
    model = compile_kernel_model(module, limits=LIMITS, integer_schedule=schedule)
    width = int(kind[1:])
    for arguments in ([19, 3], [2 ** (width - 1), -1], [2**width - 1, 0]):
        compare(model, module, arguments)
    path = tmp_path / "model.pt"
    save_kernel_model(model, path)

    def forbidden(*args, **kwargs):
        raise AssertionError("semantic construction during restore")

    monkeypatch.setattr(integer_experts, "build_word_circuit", forbidden)
    monkeypatch.setattr(kernel_neural, "_controller", forbidden)
    restored = load_kernel_model(path)
    result = KernelSession(restored).call(parameters=[19, 3])
    expected = 57 if operation == "mul" else 6 if operation.startswith("div") else 1
    assert result.return_values == (Value(kind, expected),)
    assert result.status == "returned"


def test_integer_schedule_with_no_selected_operations():
    module = compile_kernel_wasm(
        bytes(wasmtime.wat2wasm('(module (func (export "main") (result i32) i32.const 42))'))
    )
    model = compile_kernel_model(module, limits=LIMITS, integer_schedule="conditional")
    assert model.integer_experts is None
    assert KernelSession(model).call().return_values == (Value("i32", 42),)
