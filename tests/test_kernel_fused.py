"""Cross-check raw neural tensor evolution across CPU kernels."""

import pytest
import torch
import wasmtime

from neural_vm.kernel_checkpoint import load_kernel_model, save_kernel_model
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_execution import KernelSession, run_kernel_state
from neural_vm.kernel_fused import FusedRunner
from neural_vm.kernel_ir import Function, Instruction, Limits, Module, Value
from neural_vm.kernel_neural import compile_kernel_model

LIMITS = Limits(5, 12, 4)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def build(source, **options):
    module = compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)), allow_function_imports=True)
    return compile_kernel_model(
        module, limits=LIMITS, circuit_backend="compact", memory_backend="packed", **options
    )


def same(left, right):
    assert (
        left.status,
        left.error,
        left.steps,
        left.return_values,
        left.stdout,
        left.host_request,
    ) == (
        right.status,
        right.error,
        right.steps,
        right.return_values,
        right.stdout,
        right.host_request,
    )
    for a, b in zip(left.state.tensors(), right.state.tensors(), strict=True):
        assert torch.equal(a, b)


def compare_steps(model, runner, args=(), entry="main"):
    torch_state = model.initial_state(entry, args)
    fused_state = torch_state.clone()
    for _ in range(150):
        expected = run_kernel_state(model, torch_state, 1)
        prior = fused_state.clone()
        actual = runner(model, fused_state, 1)
        same(expected, actual)
        for t, u in zip(fused_state.tensors(), prior.tensors(), strict=True):
            assert torch.equal(t, u)
        if expected.status != "step_limit":
            return actual
        torch_state, fused_state = expected.state, actual.state
    pytest.fail("no terminal or suspended state")


@pytest.mark.parametrize("storage", ["packed", "dense"])
def test_direct_indirect_recursion_branch_table_and_traps(storage):
    model = build(
        """(module
      (type $sig (func (param i32) (result i64)))
      (table 3 funcref)
      (global $t (mut i64) (i64.const -1))
      (func $rec (type $sig) (local i64)
         local.get 0 i32.eqz if (result i64) i64.const 9007199254740993
         else local.get 0 i32.const 1 i32.sub call $rec
         local.get 0 i64.extend_i32_u i64.add local.tee 1 global.set $t global.get $t end)
      (func $bad (result i64) i64.const 0)
      (elem (i32.const 0) $rec $bad)
      (func (export "main") (param i32 i32) (result i64)
         block $out (result i64)
          i32.const 123 local.get 0 local.get 1 call_indirect (type $sig)
          local.get 1 br_table $out $out
         end))""",
        table_storage=storage,
    )
    runner = FusedRunner(model)
    for args, status in [
        ([0, 0], "returned"),
        ([2, 0], "returned"),
        ([5, 0], "resource_limit"),
        ([0, 1], "trap"),
        ([0, 2], "trap"),
        ([0, 3], "trap"),
        ([0, -1], "trap"),
    ]:
        assert compare_steps(model, runner, args).status == status


def test_full_width_experts_invalid_arithmetic_and_builder_free_restore(tmp_path, monkeypatch):
    model = build(
        """(module
       (func (export "main") (param i64 i64) (result i64)
         local.get 0 local.get 1 i64.div_s i64.const 7 i64.mul)
       (func (export "fp") (param f32 f32) (result i32)
         local.get 0 local.get 1 f32.div i32.reinterpret_f32))""",
        float_schedule="dense",
        integer_schedule="dense",
        table_storage="packed",
    )
    path = tmp_path / "model.pt"
    save_kernel_model(model, path)

    def forbidden(*args, **kwargs):
        raise AssertionError("semantic builder invoked")

    monkeypatch.setattr("neural_vm.kernel_neural._controller", forbidden)
    monkeypatch.setattr("neural_vm.kernel_reference.step", forbidden)
    model = load_kernel_model(path)
    runner = FusedRunner(model)
    for args in ([2**60 + 17, 3], [-25, 0], [-(2**63), -1]):
        compare_steps(model, runner, args)
    for args in ([0x40000000, 0x3F800000], [0, 0]):
        compare_steps(model, runner, args, "fp")


def test_memory_host_resume_and_faults():
    model = build(
        """(module (import "foo" "host" (func $host (param i64) (result i32)))
      (memory 1 1)
      (func (export "main") (param i32) (result i32)
        i32.const 3 i64.const -9223372036854775807 i64.store
        i32.const 5 i32.const 3 i32.const 8 memory.copy
        local.get 0 i64.load offset=1 call $host))""",
        table_storage="packed",
        memory_schedule="conditional-grouped",
    )
    runner = FusedRunner(model)
    assert compare_steps(model, runner, [65528]).error == "memory_out_of_bounds"
    sessions = (KernelSession(model), KernelSession(model, runner=runner))
    with runner.verified_run(sessions[1]):
        runs = [s.call(parameters=[4]) for s in sessions]
        same(*runs)
        assert runs[0].host_request.parameters == (Value("i64", 2**63 + 1),)
        same(*(s.resume_host(-2, memory_inputs=((2, b"test"),)) for s in sessions))


def test_stdout_budget_and_guarded_run_rejects_rewiring():
    program = Module(
        (
            Function(
                (),
                (),
                (),
                (Instruction("i32.const", 65), Instruction("out"), Instruction("return")),
            ),
        ),
        exports={"main": 0},
    )
    model = compile_kernel_model(program, limits=LIMITS, circuit_backend="compact")
    runner = FusedRunner(model)
    session = KernelSession(model, runner=runner)
    with runner.verified_run(session):
        assert session.call(max_steps=2).stdout == b"A"
        assert session.resume().stdout == b""
    with pytest.raises(ValueError, match="changed"):
        with runner.verified_run(session):
            model.transition.coefficients[0] += 1
            session.call()
    with pytest.raises(ValueError, match="changed"):
        runner(model, session.state, 1)


def test_noncanonical_static_selector_rejected():
    model = build('(module (func (export "main") nop))')
    model.program.decoder.high_bias[0] += 1
    with pytest.raises(ValueError, match="selector"):
        FusedRunner(model)


def test_repeated_frozen_rows_and_conditional_graph_match_unpruned_execution():
    model = build(
        """(module
        (memory 1 1)
        (global $acc (mut i64) (i64.const -1))
        (func $mix (param i64 i64) (result i64)
          local.get 0 local.get 1 i64.add
          local.get 0 local.get 1 i64.xor i64.rotl
          local.get 1 i64.sub
          local.get 0 i64.popcnt i64.or)
        (func (export "main") (param i32 i64) (result i64)
          loop $again
            global.get $acc local.get 1 call $mix global.set $acc
            local.get 0 global.get $acc i64.store offset=7
            local.get 0 i64.load offset=7
            local.get 1 local.get 0 i32.const 1 i32.and select local.set 1
            local.get 0 i32.const 1 i32.sub local.tee 0 br_if $again
          end
          global.get $acc))""",
        table_storage="packed",
    )
    pruned = FusedRunner(model)
    full = FusedRunner(model, prune=False)
    initial = model.initial_state("main", [2, -(2**63) + 77])
    same(run_kernel_state(model, initial, 100), pruned(model, initial, 100))
    for value in (0, 2**64 - 1, 0x23456789ABCDEF01):
        state = model.initial_state("main", [512, value])
        for steps in (23, 205, 3100, 20000):
            expected = full(model, state, steps)
            actual = pruned(model, state, steps)
            same(expected, actual)
            state = actual.state
        assert actual.status == "returned"
