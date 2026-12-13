"""Verification-only comparisons of complete neural states to independent typed IR.

No oracle values flow into a model or its host. The IR executor receives external
patches from the recording. The neural session receives live host replies.
"""

from dataclasses import astuple

import numpy as np
import torch

from neural_vm import kernel_reference as reference
from neural_vm.kernel_fused import FusedRunner
from neural_vm.kernel_host_replay import (
    ExecutionCounts,
    apply_reference_patches,
    check_globals,
    check_host_request,
    checked_patches,
    recorded_value,
    sha256,
)
from neural_vm.kernel_ir import KINDS
from neural_vm.kernel_neural import ERROR, STATUS
from neural_vm.kernel_tasks import KernelTasks
from neural_vm.kernel_unkernel_host import UnkernelRuntime


def _equal(name, actual, expected):
    if actual != expected:
        raise ValueError(f"{name}: observed {actual!r}, expected {expected!r}")


def _array(name, tensor, shape):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.dtype != torch.float64
        or tensor.device.type != "cpu"
        or tensor.layout != torch.strided
        or tensor.shape != (1, *shape)
    ):
        raise ValueError(f"{name}: expected a CPU FP64 tensor of shape {(1, *shape)}")
    return tensor.detach().numpy()[0]


def _compare(name, observed, expected):
    # All expected numbers fit in 32 bits. Never cast observed floats to integers.
    if not np.array_equal(observed, expected):
        index = tuple(map(int, np.unravel_index((observed != expected).argmax(), observed.shape)))
        _equal(f"{name}{index}", observed[index].item(), expected[index].item())


def _words(target, values):
    for row, value in zip(target[: len(values)], values, strict=True):
        row[:64] = np.unpackbits(
            np.frombuffer(value.bits.to_bytes(8, "little"), "u1"), bitorder="little"
        )
        kind = KINDS.index(value.kind)
        row[64:] = (kind & 1, kind >> 1)


class StateAudit:
    """Reconstruct expected fields from the IR state, including all unused slots."""

    def __init__(self, module, model):
        self.limits = model.limits
        self.layout = None if model.memory_module is None else model.memory_module.layout
        self.global_count = len(module.globals)
        self.entries = []
        # The flattened address space starts at one, with a final implicit
        # return per function. Do not copy PCs from the neural metadata.
        entry = 1
        for function in module.functions:
            self.entries.append(entry)
            entry += len(function.instructions) + 1

    def check(self, state, expected):
        limits = self.limits
        stack = np.zeros((limits.operand_values, 66), dtype="u1")
        frames = np.zeros((limits.call_depth, 3), dtype="u4")
        locals_ = np.zeros((limits.call_depth, limits.locals_per_frame, 66), dtype="u1")
        globals_ = np.zeros((max(1, self.global_count), 66), dtype="u1")
        _equal("global count", len(expected.globals), self.global_count)
        _words(stack, expected.operands)
        _words(globals_, expected.globals)
        pc = 0
        for index, frame in enumerate(expected.frames):
            # A suspended caller's continuation is stored in its child's row.
            frames[index] = frame.function_index + 1, pc, frame.operand_base
            _words(locals_[index], frame.locals)
            pc = self.entries[frame.function_index] + frame.pc
        control = np.array(
            [
                pc,
                len(expected.operands),
                len(expected.frames),
                STATUS.index(expected.status),
                ERROR.index(expected.error),
                int(bool(expected.output)),
                *((int.from_bytes(expected.output, "little") >> bit) & 1 for bit in range(8)),
            ]
        )
        for name, wanted in (
            ("control", control),
            ("operands", stack),
            ("frames", frames),
            ("locals", locals_),
            ("globals", globals_),
        ):
            _compare(name, _array(name, getattr(state, name), wanted.shape), wanted)
        layout = self.layout
        _equal("model memory presence", layout is not None, expected.memory is not None)
        _equal("state memory presence", state.memory is not None, expected.memory is not None)
        if layout is None:
            return
        memory = _array("memory", state.memory, layout.state_shape)
        header = np.zeros(layout.columns, dtype="u4")
        header[0] = len(expected.memory) // 65536
        _compare("memory header", memory[-1], header)
        cells = memory[:-1].reshape(-1)
        data = np.frombuffer(expected.memory, dtype={1: "u1", 4: "<u4"}[layout.cell_bytes])
        if len(data) > len(cells):
            raise ValueError("reference memory exceeds model backing")
        _compare("memory cell", cells[: len(data)], data)
        if np.any(cells[len(data) :]):
            raise ValueError("nonzero inaccessible memory padding")

    def check_run(self, actual, expected):
        self.check(actual.state, expected.final_state)
        for key in ("steps", "status", "return_values", "stdout"):
            _equal(key, getattr(actual, key), getattr(expected, key))
        _equal("error", actual.error, expected.final_state.error)
        a, b = actual.host_request, expected.final_state.host_request
        _equal("host request", astuple(a) if a else None, astuple(b) if b else None)


def _reference_response(module, state, record, mutable, limits):
    request = state.host_request
    function = module.functions[request.function_index]
    check_host_request(
        record, request, function.parameters, function.results, state.memory, state.globals, mutable
    )
    patches, _ = checked_patches(state.memory, record["external_memory_writes"], request.name)
    state.memory = apply_reference_patches(state.memory, patches)
    _equal("post-response RAM hash", sha256(state.memory), record["post_ram_sha256"])
    check_globals(state.globals, mutable, record["post_globals"], request.name)
    value = recorded_value(function.results[0], record["result"]) if function.results else None
    if not function.results:
        _equal("void result", record["result"], None)
    return reference.resume_host(module, state, value, limits=limits)


def audit_prefix(module, model, recording, *, max_steps=16_000, dense_steps=256, interval=512):
    """Check all initializer steps, a dense entry prefix and periodic full states.

    Forced stops on imports are checked on both sides. A transition budget
    ending exactly on an import includes its separate external response.
    """
    if max_steps < 1 or dense_steps < 0 or interval < 1:
        raise ValueError("invalid state audit sampling bounds")
    if module.start is None or module.memory_image is None:
        raise ValueError("state audit requires a module initializer and linear memory")
    initialization = recording["initialization"]
    _equal("initializer", module.start, initialization["module_start_function"])
    _equal(
        "entry",
        recording["entry"],
        {
            "export": "_start",
            "function_index": module.exports["_start"],
            "arguments": [],
        },
    )
    mutable = tuple(i for i, g in enumerate(module.globals) if g.mutable)
    audit = StateAudit(module, model)
    runner = FusedRunner(model)
    tasks = KernelTasks(model, runner=runner)
    runtime = UnkernelRuntime(tasks)
    counts = ExecutionCounts()
    samples = 0
    guest_samples = 0
    imports = []

    def compare(result, state, budget=0):
        nonlocal samples, guest_samples
        expected = reference.run(module, state, budget, limits=model.limits, trace=False)
        try:
            audit.check_run(result, expected)
        except ValueError as exc:
            raise ValueError(
                f"guest step {counts.guest_transitions + result.steps}: {exc}"
            ) from exc
        counts.guest_transitions += result.steps
        guest_samples += int(result.steps > 0)
        counts.observe(expected.final_state)
        samples += 1
        return expected.final_state

    with runner.verified_run(tasks):
        state = compare(
            tasks.initialize(max_steps=0),
            reference.initial_state(module, module.start, limits=model.limits),
        )
        while state.status == "running" and counts.guest_transitions < max_steps:
            state = compare(tasks.resume(1), state, 1)
        _equal("initializer status", state.status, "returned")
        init_steps = counts.guest_transitions
        _equal("initializer RAM hash", sha256(state.memory), initialization["image_sha256"])
        check_globals(state.globals, mutable, initialization["mutable_globals"], "initializer")
        external = recording["external_initialization"]
        runtime.send_input(bytes.fromhex(external["stdin_hex"]))
        runtime.flush_external_inputs()
        patches, _ = checked_patches(state.memory, external["memory_writes"], "IRQ")
        state.memory = apply_reference_patches(state.memory, patches)
        audit.check(tasks.state, state)
        samples += 1

        state = compare(
            tasks.call("_start", max_steps=0),
            reference.initial_state(
                module,
                "_start",
                limits=model.limits,
                persistent=reference.PersistentState(tuple(state.globals), state.memory),
            ),
        )
        while counts.guest_transitions < max_steps:
            size = 1 if counts.guest_transitions - init_steps < dense_steps else interval
            budget = min(size, max_steps - counts.guest_transitions)
            state = compare(tasks.resume(budget), state, budget)
            if state.status == "host_request":
                if len(imports) >= len(recording["calls"]):
                    raise ValueError("host request beyond recorded prefix")
                record = recording["calls"][len(imports)]
                _equal("host call ID", record["call_id"], len(imports))
                live = runtime.handle(max_steps=0)
                _equal("live host action", live.action, "return")
                state = _reference_response(module, state, record, mutable, model.limits)
                state = compare(live.execution, state)
                counts.host_response_transitions += 1
                imports.append({"guest_step": counts.guest_transitions, "name": record["name"]})
            _equal("entry status", state.status, "running")

    report = {
        "status": "bounded_states_verified",
        "model_sha256": tasks.model_sha256,
        "guest_transitions": counts.guest_transitions,
        "initializer_transitions": init_steps,
        "dense_entry_transitions": min(dense_steps, max_steps - init_steps),
        "sample_interval": interval,
        "guest_steps_checked": guest_samples,
        "full_state_comparisons": samples,
        "imports": imports,
        "sampled_max_depth": counts.max_call_depth,
        "sampled_max_operands": counts.max_operand_values,
        "sampled_max_live_locals": counts.max_live_locals,
        "ram_bytes_per_comparison": len(state.memory),
        "final_ram_sha256": sha256(state.memory),
        "final_control": tasks.state.control[0].tolist(),
    }
    return report, state
