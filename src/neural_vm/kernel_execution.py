"""Boundary transport and resumable sessions for the typed frozen CPU.

Only call arguments, status, result values and stdout are decoded by this host
layer. No decoded state is fed back to execute guest instructions. A step budget
suspends the raw state, including all frames; resume continues that same call.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, RLock

import torch

from neural_vm.kernel_checkpoint import model_fingerprint
from neural_vm.kernel_ir import KINDS, Value, width
from neural_vm.kernel_neural import (
    CONTROL_WIDTH,
    ERROR,
    FRAME_WIDTH,
    STATUS,
    VALUE_WIDTH,
    NeuralState,
    _word,
)


def _decode_word(row):
    # Boundary readout only. Validate before integer conversion to avoid hiding
    # numerical drift behind rounding or a cast.
    if not bool(torch.all((row == 0) | (row == 1))):
        raise ValueError("nonbinary neural word at the output boundary")
    kind_index = sum(int(bit) << i for i, bit in enumerate(row[64:].tolist()))
    if kind_index >= len(KINDS):
        raise ValueError("invalid neural value kind")
    kind = KINDS[kind_index]
    if width(kind) == 32 and bool(torch.any(row[32:64])):
        raise ValueError("32-bit neural value has nonzero upper bits")
    return Value(kind, sum(int(bit) << i for i, bit in enumerate(row[:64].tolist())))


@dataclass
class KernelHostRequest:
    function_index: int
    module: str
    name: str
    parameters: tuple[Value, ...]


def read_host_request(model, state):
    """Decode the explicit host-call interface, never a guest instruction."""
    if state.control[0, 3].item() != 5:
        raise ValueError("state has no suspended host request")
    depth = int(state.control[0, 2])
    if not 1 <= depth <= model.limits.call_depth:
        raise ValueError("invalid suspended host frame depth")
    index = int(state.frames[0, depth - 1, 0]) - 1
    if index not in model.host_imports:
        raise ValueError("suspended frame is not an imported function")
    metadata = model.function_metadata[index]
    parameters = tuple(
        _decode_word(row) for row in state.locals[0, depth - 1, : len(metadata["parameters"])]
    )
    if tuple(value.kind for value in parameters) != tuple(metadata["parameters"]):
        raise ValueError("host request parameter kinds differ from its signature")
    return KernelHostRequest(index, *model.host_imports[index], parameters)


@dataclass
class KernelRun:
    status: str
    error: str | None
    steps: int
    stdout: bytes
    return_values: tuple[Value, ...]
    state: NeuralState
    host_request: KernelHostRequest | None = None


@torch.inference_mode()
def run_kernel_state(model, state, max_steps=10_000, *, step_model=None):
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    stdout = bytearray()
    steps = 0
    advance = model if step_model is None else step_model
    for _ in range(max_steps):
        if state.control[0, 3].item() != 0:
            break
        state = advance(state)
        steps += 1
        if state.control[0, 5].item():
            byte = state.control[0, 6:14]
            if not bool(torch.all((byte == 0) | (byte == 1))):
                raise ValueError("nonbinary neural stdout at the output boundary")
            stdout.append(sum(int(bit) << i for i, bit in enumerate(byte.tolist())))
    status_code, error_code = state.control[0, 3:5].tolist()
    if status_code != int(status_code) or not 0 <= status_code < len(STATUS):
        raise ValueError("invalid neural status")
    if error_code != int(error_code) or not 0 <= error_code < len(ERROR):
        raise ValueError("invalid neural error code")
    status = STATUS[int(status_code)] if status_code else "step_limit"
    results = (
        tuple(_decode_word(row) for row in state.operands[0, : int(state.control[0, 1])])
        if status == "returned"
        else ()
    )
    request = read_host_request(model, state) if status == "host_request" else None
    return KernelRun(status, ERROR[int(error_code)], steps, bytes(stdout), results, state, request)


def validate_state(model, state, *, _integral=None):
    """Check externally restored raw state, without executing any instruction."""
    limits = model.limits
    shapes = [
        (1, CONTROL_WIDTH),
        (1, limits.operand_values, VALUE_WIDTH),
        (1, limits.call_depth, FRAME_WIDTH),
        (1, limits.call_depth, limits.locals_per_frame, VALUE_WIDTH),
        (1, *model.initial_globals.shape),
    ]
    if model.memory_module is not None:
        shapes.append((1, *model.memory_module.layout.state_shape))
    if not isinstance(state, NeuralState):
        raise ValueError("snapshot requires a neural state")
    if len(state.tensors()) != len(shapes):
        raise ValueError("snapshot memory presence differs from the model")
    # A fused scan can additionally certify binary lanes or the upper
    # bound on every packed cell. External restores use the PyTorch path.
    memory_checked = False
    word_fields = (state.operands, state.locals, state.globals)
    for tensor, shape in zip(state.tensors(), shapes, strict=True):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.shape != shape
            or tensor.dtype != torch.float64
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
        ):
            raise ValueError("invalid raw neural state tensor")
        is_word = any(tensor is field for field in word_fields)
        if _integral is not None:
            if tensor is state.memory:
                max_cell = (1 << (8 * model.memory_module.layout.cell_bytes)) - 1
                memory_checked = _integral(tensor, max_cell)
                if memory_checked:
                    continue
            elif is_word and _integral(tensor, 1):
                continue
        if (
            not bool(torch.isfinite(tensor).all())
            or not bool(torch.all(tensor == tensor.round()))
            or bool(torch.any(tensor < 0))
        ):
            raise ValueError("invalid raw neural state tensor")
        if is_word and not bool(torch.all((tensor == 0) | (tensor == 1))):
            raise ValueError("snapshot word and event fields must be binary")
    events = state.control[:, 5:]
    if not bool(torch.all((events == 0) | (events == 1))):
        raise ValueError("snapshot word and event fields must be binary")
    pc, sp, depth, status, error = (int(value) for value in state.control[0, :5])
    if (
        not 0 <= sp <= limits.operand_values
        or not 0 <= depth <= limits.call_depth
        or not 0 <= status < len(STATUS)
        or not 0 <= error < len(ERROR)
        or (status in (0, 5) and depth == 0)
        or (status == 1 and depth != 0)
    ):
        raise ValueError("snapshot control bounds are invalid")
    if (
        bool(torch.any(state.operands[0, sp:]))
        or bool(torch.any(state.frames[0, depth:]))
        or bool(torch.any(state.locals[0, depth:]))
    ):
        raise ValueError("snapshot inactive slots are not canonical zeros")
    for index in range(depth):
        function_id, return_pc, base = (int(value) for value in state.frames[0, index])
        if not 1 <= function_id <= len(model.function_metadata) or not 0 <= base <= sp:
            raise ValueError("invalid snapshot frame")
        metadata = model.function_metadata[function_id - 1]
        frame_pc = pc if index == depth - 1 else int(state.frames[0, index + 1, 1])
        if not metadata["entry"] <= frame_pc <= metadata["entry"] + metadata["instruction_count"]:
            raise ValueError("snapshot PC is outside its function")
        if index == 0 and (return_pc or base):
            raise ValueError("snapshot root frame has an invalid return boundary")
        kinds = metadata["parameters"] + metadata["locals"]
        for i, kind in enumerate(kinds):
            if _decode_word(state.locals[0, index, i]).kind != kind:
                raise ValueError("snapshot local kind mismatch")
        if bool(torch.any(state.locals[0, index, len(kinds) :])):
            raise ValueError("snapshot unused locals are not zero")
    if status == 5:
        request = read_host_request(model, state)
        if pc != model.function_metadata[request.function_index]["entry"] + 1:
            raise ValueError("snapshot host continuation is not at its return boundary")
    for row in state.operands[0, :sp]:
        _decode_word(row)
    for row, initial, mutable in zip(
        state.globals[0], model.initial_globals, model.global_mutable, strict=True
    ):
        if _decode_word(row).kind != _decode_word(initial).kind:
            raise ValueError("snapshot global kind mismatch")
        if not mutable and not torch.equal(row, initial):
            raise ValueError("snapshot changed an immutable global")
    if state.memory is not None:
        layout = model.memory_module.layout
        table, header = state.memory[:, : layout.rows], state.memory[:, layout.rows]
        if (
            not memory_checked and bool(torch.any(table > (1 << (8 * layout.cell_bytes)) - 1))
        ) or bool(torch.any(header[:, 1:])):
            raise ValueError("snapshot memory bytes/header are invalid")
        pages = int(header[0, 0])
        if not layout.initial_pages <= pages <= layout.maximum_pages:
            raise ValueError("snapshot memory page count is invalid")
        if bool(torch.any(table.reshape(-1)[pages * 65536 // layout.cell_bytes :])):
            raise ValueError("snapshot inaccessible memory must remain zero")


class KernelSession:
    """Persistent globals and resumable calls; state never passes through an oracle."""

    def __init__(self, model, *, runner=None):
        self.model = model
        self.model_sha256 = model_fingerprint(model)
        self._identity = model_fingerprint
        self._validate_state = validate_state
        self._clone_state = NeuralState.clone
        self.runner = runner
        self._driver_lock = RLock()
        self._lock = Lock()
        self.state = None
        self._globals = model.initial_globals.unsqueeze(0).clone()
        self._memory = (
            None
            if model.memory_initializer is None
            else model.memory_initializer.unsqueeze(0).clone()
        )

    @contextmanager
    def _driver_access(self):
        # A driver may perform many task and session operations on its own
        # thread. Exclude operations already in flight before it installs
        # temporary callbacks, and keep exclusivity through its final checks.
        if not self._driver_lock.acquire(blocking=False):
            raise RuntimeError("session is executing on another thread")
        try:
            yield
        finally:
            self._driver_lock.release()

    @contextmanager
    def _operation(self, lock, name):
        with self._driver_access():
            if not lock.acquire(blocking=False):
                raise RuntimeError(f"{name} is already executing an operation")
            try:
                yield
            finally:
                lock.release()

    @contextmanager
    def _idle(self):
        with self._operation(self._lock, "session"):
            if self._identity(self.model) != self.model_sha256:
                raise ValueError("session model weights or metadata changed")
            yield

    @torch.inference_mode()
    def call(self, entry="main", parameters=(), max_steps=10_000):
        with self._idle():
            if self.state is not None and self.state.control[0, 3].item() in (0, 5):
                raise RuntimeError("a call is suspended; resume it or reset the session")
            state = self.model.initial_state(
                entry, parameters, globals_=self._globals, memory=self._memory
            )
            result = self._run(state, max_steps)
            self.state, self._globals = result.state, result.state.globals
            self._memory = result.state.memory
            return result

    @torch.inference_mode()
    def resume(self, max_steps=10_000):
        with self._idle():
            if self.state is None:
                raise RuntimeError("there is no suspended call")
            result = self._run(self.state, max_steps)
            self.state, self._globals = result.state, result.state.globals
            self._memory = result.state.memory
            return result

    @torch.inference_mode()
    def resume_host(self, response=None, *, memory_inputs=(), max_steps=10_000):
        """Supply only external ABI results/bytes, then continue neural execution.

        This method does not choose an import implementation. A caller must bind
        the explicit request to its documented host transport contract.
        """
        with self._idle():
            if self.state is None:
                raise ValueError("session has no suspended host request")
            request = read_host_request(self.model, self.state)
            metadata = self.model.function_metadata[request.function_index]
            if type(max_steps) is not int or max_steps < 0:
                raise ValueError("max_steps must be a nonnegative integer")
            bits = torch.zeros((1, VALUE_WIDTH), dtype=torch.float64)
            if metadata["results"]:
                kind = metadata["results"][0]
                if isinstance(response, Value):
                    if response.kind != kind:
                        raise ValueError("host response kind mismatch")
                    value = response.bits
                else:
                    minimum = 0 if kind.startswith("f") else -(1 << (width(kind) - 1))
                    if type(response) is not int or not minimum <= response < 1 << width(kind):
                        raise ValueError(
                            "host response requires a matching typed value or bit pattern"
                        )
                    value = response
                bits[0] = torch.tensor(_word(value, kind), dtype=torch.float64)
            elif response is not None:
                raise ValueError("void host import cannot return a value")
            self._validate_state(self.model, self.state)
            state = self._clone_state(self.state)
            self._apply_memory_inputs(state, memory_inputs)
            state = self.model.resume_host(state, bits)
            result = self._run(state, max_steps)
            self.state, self._globals, self._memory = (
                result.state,
                result.state.globals,
                result.state.memory,
            )
            return result

    def _run(self, state, max_steps):
        if self.runner is None:
            return run_kernel_state(self.model, state, max_steps)
        return self.runner(self.model, state, max_steps)

    def _apply_memory_inputs(self, state, memory_inputs):
        """Validated external transport only; never used by guest instructions."""
        patches = list(memory_inputs)
        if patches and state.memory is None:
            raise ValueError("host memory input requires declared memory")
        layout = None if self.model.memory_module is None else self.model.memory_module.layout
        memory_bytes = 0 if layout is None else int(state.memory[0, layout.rows, 0]) * 65536
        for patch in patches:
            if (
                not isinstance(patch, (tuple, list))
                or len(patch) != 2
                or type(patch[0]) is not int
                or not isinstance(patch[1], bytes)
                or not 0 <= patch[0] <= patch[0] + len(patch[1]) <= memory_bytes
            ):
                raise ValueError("host memory input exceeds the declared memory")
        for offset, data in patches:
            if not data:
                continue
            cells = state.memory[0, : layout.rows].reshape(-1)
            if layout.cell_bytes == 1:
                cells[offset : offset + len(data)] = torch.tensor(list(data), dtype=torch.float64)
            else:
                begin, end = offset // 4, (offset + len(data) + 3) // 4
                boundary = bytearray(
                    b"".join(
                        int(value).to_bytes(4, "little") for value in cells[begin:end].tolist()
                    )
                )
                relative = offset - begin * 4
                boundary[relative : relative + len(data)] = data
                packed = (
                    torch.frombuffer(boundary, dtype=torch.uint8).reshape(-1, 4).to(torch.float64)
                )
                cells[begin:end] = packed @ torch.tensor(
                    [1, 256, 65536, 16777216], dtype=torch.float64
                )

    @torch.inference_mode()
    def apply_external_inputs(self, memory_inputs=()):
        """Supply external bytes between completed guest calls.

        Complete module initialization first. Running calls and host requests
        retain their own explicit continuation boundary.
        """
        with self._idle():
            if self.state is None or self.state.control[0, 3].item() in (0, 5):
                raise RuntimeError("external input requires a completed guest call")
            self._validate_state(self.model, self.state)
            state = self.state.clone()
            self._apply_memory_inputs(state, memory_inputs)
            self.state, self._memory = state, state.memory

    def global_value(self, name):
        """Inspect an exported global at the embedding boundary."""
        with self._idle():
            if name not in self.model.global_exports:
                raise ValueError(f"unknown exported global: {name}")
            return _decode_word(self._globals[0, self.model.global_exports[name]])

    @torch.inference_mode()
    def reset(self):
        with self._idle():
            self.state = None
            self._globals = self.model.initial_globals.unsqueeze(0).clone()
            self._memory = (
                None
                if self.model.memory_initializer is None
                else self.model.memory_initializer.unsqueeze(0).clone()
            )

    def initialize(self, max_steps=10_000):
        """Explicitly execute the module start function through neural weights."""
        if self.model.start is None:
            return None
        return self.call(self.model.start, max_steps=max_steps)

    def memory_bytes(self):
        with self._idle():
            if self._memory is None:
                raise ValueError("module has no memory")
            if self.state is not None:
                validate_state(self.model, self.state)
            return self.model.memory_module.decode(self._memory)[0]


def save_kernel_session(session, path):
    with session._idle():
        if session.state is not None:
            validate_state(session.model, session.state)
        payload = {
            "format": "neural-vm-typed-session-v2",
            "model": session.model_sha256,
            "globals": session._globals,
            "memory": session._memory,
            "state": None if session.state is None else session.state.tensors(),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)


def load_kernel_session(model, path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict)
        or set(payload) != {"format", "model", "globals", "memory", "state"}
        or payload["format"] != "neural-vm-typed-session-v2"
    ):
        raise ValueError("invalid typed session snapshot")
    session = KernelSession(model)
    if payload["model"] != session.model_sha256:
        raise ValueError("snapshot belongs to a different model")
    if payload["state"] is None:
        if not torch.equal(payload["globals"], session._globals):
            raise ValueError("idle snapshot globals differ from initialization")
        if (payload["memory"] is None) != (session._memory is None) or (
            session._memory is not None and not torch.equal(payload["memory"], session._memory)
        ):
            raise ValueError("idle snapshot memory differs from initialization")
    else:
        if not isinstance(payload["state"], (tuple, list)) or len(payload["state"]) != (
            5 if model.memory_module is None else 6
        ):
            raise ValueError("invalid snapshot state fields")
        state = NeuralState(*payload["state"])
        validate_state(model, state)
        if not torch.equal(state.globals, payload["globals"]):
            raise ValueError("snapshot globals disagree with its raw state")
        if (state.memory is None) != (payload["memory"] is None) or (
            state.memory is not None and not torch.equal(state.memory, payload["memory"])
        ):
            raise ValueError("snapshot memory disagrees with its raw state")
        session.state, session._globals = state.clone(), state.globals.clone()
        session._memory = None if state.memory is None else state.memory.clone()
    return session
