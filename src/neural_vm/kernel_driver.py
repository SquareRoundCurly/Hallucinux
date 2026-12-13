"""Bounded execution of a neural unkernel workspace with live host providers.

Guest budgets count model transitions, including the module initializer. A
request reached on the last transition may complete its external transport, but
no next guest instruction runs until the next budget. Poll waits and snapshot
holds retain their original continuations.
"""

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from neural_vm.kernel_execution import _decode_word, read_host_request
from neural_vm.kernel_neural import ERROR, STATUS
from neural_vm.kernel_tasks import KernelTasks
from neural_vm.kernel_unkernel_host import HostMemory, UnkernelRuntime

_FORMAT = "neural-vm.unkernel-driver.v1"
_FAULTS = ("trap", "resource_limit", "invalid")


@dataclass(frozen=True)
class DriverRun:
    status: str
    steps: int
    host_calls: int
    stdout: bytes
    seconds: float


def _count(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


class KernelDriver:
    """Own boot phase, counters and the model-bound task and host workspace."""

    def __init__(self, model, *, runner=None, host=None):
        self.runtime = UnkernelRuntime(KernelTasks(model, runner=runner), host)
        self._check_entry()
        self.guest_transitions = self.host_calls = self.initialization_steps = 0
        self.phase = "initialization" if model.start is not None else "entry_ready"
        self.pending_input = b""

    def _check_entry(self):
        model = self.runtime.tasks.model
        index = model.exports.get("_start")
        if (
            index is None
            or index in model.host_imports
            or model.function_metadata[index]["parameters"]
        ):
            raise ValueError("the module must define a parameterless _start export")

    @property
    def terminal_status(self):
        tasks = self.runtime.tasks
        if tasks.state is not None:
            status = STATUS[int(tasks.state.control[0, 3])]
            if status in _FAULTS or (status == "returned" and self.phase == "entry"):
                return status
        return "terminate" if tasks.terminated is not None else None

    def summary(self):
        tasks = self.runtime.tasks
        control = None if tasks.state is None else tasks.state.control[0]
        return {
            "model_sha256": tasks.model_sha256,
            "phase": self.phase,
            "guest_transitions": self.guest_transitions,
            "initialization_steps": self.initialization_steps,
            "host_calls": self.host_calls,
            "parked_tasks": len(tasks.parked_tasks),
            "global_pc": None if control is None else int(control[0]),
            "guest_status": None if control is None else STATUS[int(control[3])],
            "error": None if control is None else ERROR[int(control[4])],
            "termination": tasks.terminated,
            "exit_result": self.runtime.host.exit_result,
        }

    def run(
        self,
        max_steps,
        *,
        stdin=b"",
        chunk_size=10_000,
        stop_after_console=False,
        stop_on_suffix=None,
        progress=None,
        observer=None,
        on_stdout=None,
    ):
        """Run at most max_steps more guest transitions.

        The optional read-only observer receives (stage, driver, request, reply)
        at initialization, input and import boundaries. Host providers determine
        responses independently of observations. stdout contains only bytes
        delivered in this invocation. on_stdout receives these bytes as produced.
        stop_on_suffix checks the cumulative bytes of this invocation at each
        nonempty write boundary. It can span writes and never splits a write.
        """
        remaining = _count(max_steps, "max_steps")
        _count(chunk_size, "chunk_size", 1)
        if not isinstance(stdin, bytes):
            raise TypeError("stdin must be bytes")
        if stop_on_suffix is not None:
            if not isinstance(stop_on_suffix, bytes) or not stop_on_suffix:
                raise ValueError("stop_on_suffix must be nonempty bytes")
            if stop_after_console:
                raise ValueError("choose a single console stop condition")
        runtime, tasks = self.runtime, self.runtime.tasks
        if stdin and self.terminal_status:
            raise RuntimeError("cannot deliver input to a finished guest")
        if self.phase == "entry":
            runtime.send_input(stdin)
        else:
            self.pending_input += stdin
        initial_steps, initial_calls = self.guest_transitions, self.host_calls
        started = time.perf_counter()
        output = bytearray()

        def observe(stage, request=None, reply=None):
            if observer is not None:
                observer(stage, self, request, reply)

        def emit(event, **details):
            if progress is not None:
                progress(
                    {
                        "event": event,
                        **self.summary(),
                        "elapsed_seconds": time.perf_counter() - started,
                        **details,
                    }
                )

        def finish(status):
            return DriverRun(
                status,
                self.guest_transitions - initial_steps,
                self.host_calls - initial_calls,
                bytes(output),
                time.perf_counter() - started,
            )

        pending = False
        while remaining or pending:
            if self.terminal_status:
                return finish(self.terminal_status)
            if tasks.state is not None and tasks.state.control[0, 3].item() == 5:
                request = read_host_request(tasks.model, tasks.state)
                observe("before_host", request)
                event = runtime.handle(max_steps=0)
                if event.action in ("hold", "wait"):
                    emit(event.action, name=request.name)
                    return finish(event.action)
                self.host_calls += 1
                observe("after_host", request, event.reply)
                data = runtime.take_stdout()
                if data:
                    output.extend(data)
                    if on_stdout is not None:
                        on_stdout(data)
                emit("host", name=request.name, action=event.action, stdout_bytes=len(data))
                if data and (
                    stop_after_console or (stop_on_suffix and output.endswith(stop_on_suffix))
                ):
                    return finish("console")
                pending = False
                continue

            budget = min(chunk_size, remaining)
            if self.phase == "initialization" and tasks.state is None:
                run = tasks.initialize(max_steps=budget)
            elif self.phase == "entry_ready":
                runtime.send_input(self.pending_input)
                self.pending_input = b""
                if tasks.state is not None and runtime.host.queued_irqs:
                    runtime.flush_external_inputs()
                observe("entry_ready")
                self.phase = "entry"
                run = tasks.call("_start", max_steps=budget)
            else:
                run = runtime.resume(max_steps=budget).execution
            if run.steps <= 0 or run.steps > budget:
                raise RuntimeError("runner failed to respect its guest step budget")
            self.guest_transitions += run.steps
            remaining -= run.steps
            if self.phase == "initialization":
                self.initialization_steps += run.steps
                if run.status == "returned":
                    self.phase = "entry_ready"
                    observe("initialized")
            pending = run.status == "host_request"
            emit("guest", steps=run.steps)
        return finish(self.terminal_status or "step_limit")

    def save(self, path):
        """Atomically replace a checkpoint after the full workspace serializes."""
        payload = {
            "format": _FORMAT,
            "runtime": self.runtime.payload(),
            "phase": self.phase,
            "guest_transitions": self.guest_transitions,
            "host_calls": self.host_calls,
            "initialization_steps": self.initialization_steps,
            "pending_input_hex": self.pending_input.hex(),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                torch.save(payload, handle)
                handle.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, model, path, *, runner=None):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            not isinstance(payload, dict)
            or set(payload)
            != {
                "format",
                "runtime",
                "phase",
                "guest_transitions",
                "host_calls",
                "initialization_steps",
                "pending_input_hex",
            }
            or payload["format"] != _FORMAT
            or payload["phase"] not in ("initialization", "entry_ready", "entry")
            or not isinstance(payload["pending_input_hex"], str)
        ):
            raise ValueError("invalid driver workspace")
        obj = cls.__new__(cls)
        obj.runtime = UnkernelRuntime.from_payload(model, payload["runtime"], runner=runner)
        obj._check_entry()
        obj.phase = payload["phase"]
        obj.pending_input = bytes.fromhex(payload["pending_input_hex"])
        for name in ("guest_transitions", "host_calls", "initialization_steps"):
            setattr(obj, name, _count(payload[name], name))
        state = obj.runtime.tasks.state
        status = None if state is None else STATUS[int(state.control[0, 3])]
        if (
            max(obj.host_calls, obj.initialization_steps) > obj.guest_transitions
            or (obj.guest_transitions == 0) != (state is None)
            or (model.start is None and (obj.initialization_steps or obj.phase == "initialization"))
            or (
                model.start is not None
                and obj.phase != "initialization"
                and not obj.initialization_steps
            )
            or (obj.phase != "entry" and obj.initialization_steps != obj.guest_transitions)
            or (obj.phase == "entry" and (obj.pending_input or state is None))
            or (
                obj.phase == "entry_ready"
                and status != (None if model.start is None else "returned")
            )
            or (obj.phase == "initialization" and status == "returned")
        ):
            raise ValueError("driver counters or phase disagree with the workspace")
        return obj


def trace_boundary(stage, driver, request, reply):
    """Observe actual ABI state for offline comparisons. No trace input is needed."""
    tasks = driver.runtime.tasks
    state = tasks.state
    event = {"stage": stage, **driver.summary()}
    if state is not None:
        memory = HostMemory(tasks)
        event["ram_sha256"] = hashlib.sha256(memory.read(0, memory.size)).hexdigest()
        event["mutable_globals"] = [
            {"index": i, "kind": word.kind, "bits": str(word.bits)}
            for i, mutable in enumerate(tasks.model.global_mutable)
            if mutable
            for word in [_decode_word(state.globals[0, i])]
        ]
    if request is not None:
        signature = tasks.model.function_metadata[request.function_index]
        event.update(
            call_id=driver.host_calls - int(stage == "after_host"),
            function_index=request.function_index,
            module=request.module,
            name=request.name,
            signature={key: signature[key] for key in ("parameters", "results")},
            arguments=[
                {"kind": value.kind, "bits": str(value.bits)} for value in request.parameters
            ],
        )
    if reply is not None:
        event.update(
            action=reply.action,
            result=None
            if reply.result is None
            else {"kind": reply.result.kind, "bits": str(reply.result.bits)},
            external_memory_writes=[
                {"address": offset, "length": len(data), "hex": data.hex()}
                for offset, data in reply.writes
            ],
            stdout_hex=driver.runtime.host.stdout.hex(),
        )
    return event
