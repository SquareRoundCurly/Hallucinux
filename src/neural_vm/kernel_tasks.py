"""Explicit unkernel task ABI over frozen neural continuations.

Only the wasm_switch_to import is interpreted here. Guest task setup, scheduling
decisions, stack-pointer restoration and Linux instructions execute in weights.
Parked contexts hold private Wasm execution state, never old RAM/global copies.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import torch

from neural_vm.kernel_execution import (
    KernelSession,
    read_host_request,
    validate_state,
)
from neural_vm.kernel_neural import NeuralState, _word

SWITCH_IMPORT = ("unkernel", "wasm_switch_to")
FORMAT = "neural-vm-kernel-tasks-v1"


class TaskProtocolError(ValueError):
    """An invalid task ABI transition; no guest instruction has been executed."""


def _identity(value):
    if type(value) is not int or not 0 < value < 1 << 64:
        raise TaskProtocolError("task identity must be a nonzero unsigned i64 value")
    return value


def _budget(value):
    if type(value) is not int or value < 0:
        raise ValueError("max_steps must be a nonnegative integer")


@dataclass(frozen=True)
class _Continuation:
    control: torch.Tensor
    operands: torch.Tensor
    frames: torch.Tensor
    locals: torch.Tensor
    fresh_entry: bool

    @classmethod
    def capture(cls, state, fresh_entry):
        return cls(*(tensor.clone() for tensor in state.tensors()[:4]), fresh_entry)

    def activate(self, globals_, memory):
        return NeuralState(
            self.control.clone(),
            self.operands.clone(),
            self.frames.clone(),
            self.locals.clone(),
            globals_,
            memory,
        )

    def tensors(self):
        return self.control, self.operands, self.frames, self.locals


class KernelTasks(KernelSession):
    """One active neural call and bounded parked task continuations.

    A completed initializer may be followed by the entry call. Alternatively,
    pass an already suspended KernelSession.state to adopt it without executing
    anything. The first switch binds an unspecified bootstrap task identity.
    Other imports retain KernelSession's explicit resume_host transport.
    """

    def __init__(
        self,
        model,
        *,
        state=None,
        active_task=None,
        fresh_entry=False,
        max_parked_tasks=128,
        runner=None,
    ):
        super().__init__(model, runner=runner)
        if type(max_parked_tasks) is not int or not 1 <= max_parked_tasks <= 4096:
            raise ValueError("max_parked_tasks must be an integer from 1 to 4096")
        if type(fresh_entry) is not bool:
            raise ValueError("fresh_entry must be Boolean")
        if active_task is not None:
            _identity(active_task)
        if state is None and (active_task is not None or fresh_entry):
            raise ValueError("task identity requires an active neural state")
        self.max_parked_tasks = max_parked_tasks
        self.active_task = active_task
        self._fresh_entry = fresh_entry
        self._parked = {}
        self._task_lock = Lock()
        self.terminated = None
        if state is not None:
            validate_state(model, state)
            self.state = state.clone()
            self._globals, self._memory = self.state.globals, self.state.memory
            self._validate_active()

    @property
    def parked_tasks(self):
        return tuple(sorted(self._parked))

    @contextmanager
    def _task_idle(self, *, allow_terminated=False):
        if not self._task_lock.acquire(blocking=False):
            raise RuntimeError("task workspace is already executing an operation")
        try:
            if self.terminated is not None and not allow_terminated:
                raise RuntimeError(f"task workspace terminated: {self.terminated}")
            yield
        finally:
            self._task_lock.release()

    def _ret_from_fork(self):
        index = self.model.exports.get("ret_from_fork")
        if index is None or index in self.model.host_imports:
            raise TaskProtocolError("new task requires a defined ret_from_fork export")
        metadata = self.model.function_metadata[index]
        if tuple(metadata["parameters"]) != ("i64", "i64") or metadata["results"]:
            raise TaskProtocolError("ret_from_fork must have signature (i64,i64)->()")
        return index

    def _switch_request(self, state):
        if state is None:
            raise TaskProtocolError("workspace has no suspended task switch")
        request = read_host_request(self.model, state)
        if (request.module, request.name) != SWITCH_IMPORT:
            raise TaskProtocolError("active host request is not unkernel.wasm_switch_to")
        metadata = self.model.function_metadata[request.function_index]
        if tuple(value.kind for value in request.parameters) != (
            "i64",
            "i64",
            "i32",
            "i32",
        ) or tuple(metadata["results"]) != ("i64",):
            raise TaskProtocolError("wasm_switch_to must have signature (i64,i64,i32,i32)->i64")
        prev, next_, is_new, prev_dead = (value.bits for value in request.parameters)
        _identity(prev)
        _identity(next_)
        if prev == next_:
            raise TaskProtocolError("a task cannot switch to itself")
        return prev, next_, bool(is_new), bool(prev_dead)

    def _validate_active(self):
        if self.state is None:
            if self.active_task is not None or self._fresh_entry or self._parked:
                raise TaskProtocolError("idle workspace contains task contexts")
            return
        validate_state(self.model, self.state)
        if self.active_task is not None:
            _identity(self.active_task)
            if self.active_task in self._parked:
                raise TaskProtocolError("active task is also parked")
        if self._fresh_entry:
            if self.active_task is None:
                raise TaskProtocolError("fresh task has no identity")
            if not int(self.state.control[0, 2]) and self.terminated is None:
                raise TaskProtocolError("returned fresh task must be terminated")
        self._validate_origin(self.state, self._fresh_entry)
        if not torch.equal(self.state.globals, self._globals) or (
            (self.state.memory is None) != (self._memory is None)
            or (self._memory is not None and not torch.equal(self.state.memory, self._memory))
        ):
            raise TaskProtocolError("active state disagrees with shared state")

    def _validate_origin(self, state, fresh_entry):
        if int(state.control[0, 2]):
            index = self.model.exports.get("ret_from_fork")
            is_fresh = index is not None and int(state.frames[0, 0, 0]) == index + 1
            if is_fresh != fresh_entry:
                raise TaskProtocolError("fresh task marker disagrees with its root frame")
            if is_fresh:
                self._ret_from_fork()

    def _after_run(self, result):
        if result.status == "returned" and self._fresh_entry:
            self.terminated = "task returned from ret_from_fork"
            self._parked.clear()
            raise RuntimeError(self.terminated)
        return result

    def call(self, entry="_start", parameters=(), max_steps=10_000):
        with self._task_idle():
            if self._parked:
                raise RuntimeError("cannot replace a workspace with parked tasks")
            index = self.model.exports.get(entry) if isinstance(entry, str) else entry
            if index is not None and index == self.model.exports.get("ret_from_fork"):
                raise TaskProtocolError("fresh tasks must start through switch()")
            result = super().call(entry, parameters, max_steps)
            self.active_task, self._fresh_entry = None, False
            return result

    def resume(self, max_steps=10_000):
        with self._task_idle():
            return self._after_run(super().resume(max_steps))

    def resume_host(self, response=None, *, memory_inputs=(), max_steps=10_000):
        with self._task_idle():
            if self.state is not None and self.state.control[0, 3].item() == 5:
                request = read_host_request(self.model, self.state)
                if (request.module, request.name) == SWITCH_IMPORT:
                    raise TaskProtocolError(
                        "task switch requests must use switch(), not resume_host()"
                    )
            return self._after_run(
                super().resume_host(response, memory_inputs=memory_inputs, max_steps=max_steps)
            )

    def apply_external_inputs(self, memory_inputs=()):
        with self._task_idle():
            return super().apply_external_inputs(memory_inputs)

    @torch.inference_mode()
    def switch(self, *, memory_inputs=(), max_steps=10_000):
        """Handle only the pending switch ABI, then run the selected guest task.

        Invalid identities, missing contexts and capacity failures are rejected
        before mutation. Nonzero i32 flags follow the upstream truth-value ABI.
        """
        with self._task_idle(), self._idle():
            _budget(max_steps)
            self._validate_active()
            prev, next_, is_new, prev_dead = self._switch_request(self.state)
            if self.active_task is not None and self.active_task != prev:
                raise TaskProtocolError("switch prev differs from the active task identity")
            if prev in self._parked:
                raise TaskProtocolError("previous task already has a parked continuation")
            shared = self.state.clone() if memory_inputs else self.state
            self._apply_memory_inputs(shared, memory_inputs)
            parked = dict(self._parked)
            if not prev_dead:
                parked[prev] = _Continuation.capture(self.state, self._fresh_entry)
            if is_new:
                entry = self._ret_from_fork()
                parked.pop(next_, None)
                candidate = self.model.initial_state(
                    entry, (prev, next_), globals_=shared.globals, memory=shared.memory
                )
                fresh = True
            else:
                if next_ not in parked:
                    raise TaskProtocolError("switch to unknown task")
                continuation = parked.pop(next_)
                candidate = continuation.activate(shared.globals, shared.memory)
                validate_state(self.model, candidate)
                if self._switch_request(candidate)[0] != next_:
                    raise TaskProtocolError("parked request has the wrong task identity")
                response = torch.tensor([_word(prev, "i64")], dtype=torch.float64)
                candidate = self.model.resume_host(candidate, response)
                fresh = continuation.fresh_entry
            if len(parked) > self.max_parked_tasks:
                raise TaskProtocolError("parked task capacity exceeded")
            result = self._run(candidate, max_steps)
            self._parked, self.active_task, self._fresh_entry = parked, next_, fresh
            self.state, self._globals, self._memory = (
                result.state,
                result.state.globals,
                result.state.memory,
            )
            return self._after_run(result)

    def apply_boundary_inputs(self, memory_inputs=()):
        """Apply queued external IRQ bytes at a host request or completed call."""
        with self._task_idle(), self._idle():
            if self.state is None or self.state.control[0, 3].item() == 0:
                raise RuntimeError("external input requires a stopped guest boundary")
            self._validate_active()
            state = self.state.clone()
            self._apply_memory_inputs(state, memory_inputs)
            self.state, self._globals, self._memory = state, state.globals, state.memory

    def stop(self, reason="stopped by the host"):
        """Discard every continuation without running guest cleanup instructions."""
        if not isinstance(reason, str) or not reason:
            raise ValueError("stop reason must be nonempty text")
        with self._task_idle(allow_terminated=True), self._idle():
            self.terminated = reason
            self._parked.clear()

    def reset(self):
        with self._task_idle(allow_terminated=True):
            super().reset()
            self.active_task, self._fresh_entry, self.terminated = None, False, None
            self._parked.clear()


def task_workspace_payload(workspace):
    """Produce a model-bound payload for composition with host transport state."""
    with workspace._task_idle(allow_terminated=True), workspace._idle():
        workspace._validate_active()
        _validate_parked(workspace)
        return {
            "format": FORMAT,
            "model": workspace.model_sha256,
            "capacity": workspace.max_parked_tasks,
            "active_task": workspace.active_task,
            "fresh_entry": workspace._fresh_entry,
            "terminated": workspace.terminated,
            "globals": workspace._globals,
            "memory": workspace._memory,
            "state": None if workspace.state is None else workspace.state.tensors()[:4],
            "parked": {
                task: {"tensors": context.tensors(), "fresh_entry": context.fresh_entry}
                for task, context in workspace._parked.items()
            },
        }


def save_task_workspace(workspace, path):
    """Save one shared memory/global image and all private continuation tensors."""
    payload = task_workspace_payload(workspace)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _validate_parked(workspace):
    if len(workspace._parked) > workspace.max_parked_tasks:
        raise TaskProtocolError("snapshot exceeds parked task capacity")
    for task, context in workspace._parked.items():
        _identity(task)
        state = context.activate(workspace._globals, workspace._memory)
        validate_state(workspace.model, state)
        if workspace._switch_request(state)[0] != task:
            raise TaskProtocolError("snapshot parked identity differs from its request")
        workspace._validate_origin(state, context.fresh_entry)


def load_task_workspace(model, path, *, runner=None):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return task_workspace_from_payload(model, payload, runner=runner)


def task_workspace_from_payload(model, payload, *, runner=None):
    """Restore the same validated format, including from a larger host snapshot."""
    if (
        not isinstance(payload, dict)
        or set(payload)
        != {
            "format",
            "model",
            "capacity",
            "active_task",
            "fresh_entry",
            "terminated",
            "globals",
            "memory",
            "state",
            "parked",
        }
        or payload["format"] != FORMAT
    ):
        raise ValueError("invalid task workspace snapshot")
    workspace = KernelTasks(model, max_parked_tasks=payload["capacity"], runner=runner)
    if payload["model"] != workspace.model_sha256:
        raise ValueError("task workspace belongs to a different model")
    if type(payload["fresh_entry"]) is not bool or not (
        payload["terminated"] is None
        or isinstance(payload["terminated"], str)
        and payload["terminated"]
    ):
        raise ValueError("invalid task workspace lifecycle metadata")
    workspace.active_task = payload["active_task"]
    workspace._fresh_entry = payload["fresh_entry"]
    workspace.terminated = payload["terminated"]
    if payload["state"] is None:
        if (
            not isinstance(payload["globals"], torch.Tensor)
            or not torch.equal(payload["globals"], workspace._globals)
            or (
                (payload["memory"] is None) != (workspace._memory is None)
                or workspace._memory is not None
                and (
                    not isinstance(payload["memory"], torch.Tensor)
                    or not torch.equal(payload["memory"], workspace._memory)
                )
            )
        ):
            raise ValueError("idle workspace shared state differs from initialization")
    else:
        if not isinstance(payload["state"], (tuple, list)) or len(payload["state"]) != 4:
            raise ValueError("invalid active continuation tensors")
        workspace.state = NeuralState(*payload["state"], payload["globals"], payload["memory"])
        workspace._globals, workspace._memory = workspace.state.globals, workspace.state.memory
    if not isinstance(payload["parked"], dict):
        raise ValueError("invalid parked continuation map")
    for task, item in payload["parked"].items():
        if not isinstance(item, dict) or set(item) != {"tensors", "fresh_entry"}:
            raise ValueError("invalid parked continuation fields")
        if (
            not isinstance(item["tensors"], (tuple, list))
            or len(item["tensors"]) != 4
            or any(not isinstance(value, torch.Tensor) for value in item["tensors"])
            or type(item["fresh_entry"]) is not bool
        ):
            raise ValueError("invalid parked continuation tensors")
        workspace._parked[task] = _Continuation(*item["tensors"], item["fresh_entry"])
    workspace._validate_active()
    _validate_parked(workspace)
    if workspace.terminated is not None and workspace._parked:
        raise ValueError("terminated workspace retains parked continuations")
    return workspace
