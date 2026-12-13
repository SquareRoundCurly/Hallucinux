"""Dynamic profiling observes reference state without changing its execution."""

import wasmtime

from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_host_profile import ReferenceHotProfile
from neural_vm.kernel_reference import PersistentState, initial_state, step


def test_reference_profile_separates_start_bulk_overlap_and_call_costs():
    module = compile_kernel_wasm(
        bytes(
            wasmtime.wat2wasm("""(module
      (import "external" "tick" (func $tick))
      (memory 1 1)
      (func $init i32.const 32 i32.const 0 i32.const 4 memory.fill)
      (func $work
        i32.const 8 i32.const 0 i32.const 4 memory.copy
        i32.const 10 i32.const 8 i32.const 4 memory.copy call $tick)
      (func (export "main") call $work)
      (start $init))""")
        ),
        allow_function_imports=True,
    )
    observer = ReferenceHotProfile()

    def advance(state):
        while state.status == "running":
            frame = state.frames[-1]
            code = module.functions[frame.function_index].instructions
            operation = code[frame.pc].op if frame.pc < len(code) else "return"
            before = state.copy()
            observer(module, state, operation)
            assert state == before
            state = step(module, state)
        return state

    state = advance(initial_state(module, module.start))
    state = advance(
        initial_state(
            module, "main", persistent=PersistentState(tuple(state.globals), state.memory)
        )
    )
    assert state.status == "host_request" and observer.pending_host_call == 1
    report = observer.report()
    assert report["bulk"]["memory.fill"]["calls"] == 1
    assert report["bulk"]["memory.copy"]["calls"] == 2
    assert report["bulk"]["memory.copy"]["overlapping_calls"] == 1
    assert report["bulk"]["memory.copy"]["total_requested_bytes"] == 8
    assert [phase["before_host_call"] for phase in report["phases"]] == [-1, 0]
    assert report["bulk_events"][0]["before_host_call"] == -1
    assert report["transitions"] == sum(p["guest_transitions"] for p in report["phases"])
    functions = {item["function_index"]: item for item in report["hot_functions"]}
    assert (
        functions[module.exports["main"]]["inclusive_transitions"]
        > functions[module.exports["main"]]["exclusive_transitions"]
    )
    assert report["executed_functions"] == 4
