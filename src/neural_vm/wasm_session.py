"""Persistent invocations of a frozen Wasm model with boundary-only transport.

A session retains the raw memory tensor returned by the neural model. Each call
starts a fresh core (arguments, locals, stack, PC, flags and stdout). Traps and
host step limits end that invocation and retain completed writes; there is no
suspended instruction state to resume. Snapshots therefore contain only memory
plus a binding to the separately stored frozen model.
"""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

import torch

from neural_vm.circuit import CompiledCircuit
from neural_vm.wasm_execution import _run_state
from neural_vm.wasm_neural import WasmCPU, decode_memory, encode_memory, encode_state
from neural_vm.wasm_types import MEMORY_BYTES, initial_state

SNAPSHOT_MAGIC = b"neural-vm-wasm-session-v1\n"
SNAPSHOT_BYTES = len(SNAPSHOT_MAGIC) + 65 + 65 + MEMORY_BYTES


def model_fingerprint(model: WasmCPU) -> str:
    """Hash canonical frozen tensors and execution metadata, not ZIP filenames.

    Sparse coefficients and their coordinates are hashed without allocating
    dense matrices. Saving/reloading a model preserves this identity. The
    version marker binds snapshots to this runner's architecture contract.
    """
    if not isinstance(model, WasmCPU) or model.memory_module is None:
        raise ValueError("sessions require a Wasm model with declared memory")
    metadata = {
        "format": "neural-vm-wasm-session-model-v1",
        "parameter_count": model.parameter_count,
        "result_count": model.result_count,
        "local_count": model.local_count,
        "export_name": model.export_name,
        "modules": [
            [name, type(module).__module__, type(module).__qualname__]
            for name, module in model.named_modules(remove_duplicate=False)
        ],
        "circuits": [
            [name, module.input_width, module.residual_width]
            for name, module in model.named_modules(remove_duplicate=False)
            if isinstance(module, CompiledCircuit)
        ],
    }
    digest = hashlib.sha256()

    def field(value: bytes):
        digest.update(len(value).to_bytes(8, "little"))
        digest.update(value)

    field(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())
    for name, parameter in sorted(model.named_parameters(remove_duplicate=False)):
        if (
            parameter.requires_grad
            or parameter.dtype != torch.float64
            or parameter.device.type != "cpu"
        ):
            raise ValueError("sessions require frozen CPU FP64 model weights")
        field(name.encode())
        field(json.dumps(list(parameter.shape)).encode())
        value = parameter.detach()
        if value.layout == torch.sparse_coo:
            value = value.coalesce()
            field(b"sparse_coo")
            field(value.indices().numpy().astype("<i8", copy=False).tobytes())
            value = value.values()
        elif value.layout == torch.strided:
            field(b"strided")
        else:
            raise ValueError("unsupported session model tensor layout")
        field(value.numpy().astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


class WasmSession:
    """An isolated persistent memory page for sequential calls to one export.

    Model weights may be shared by independent instances, but must remain
    frozen. Operations on the same instance cannot overlap. Host input patches
    are applied in order only after all arguments and patches pass validation.
    """

    def __init__(self, model: WasmCPU):
        self.model = model
        self.model_sha256 = model_fingerprint(model)
        self._lock = Lock()
        self._memory = model.initializer.detach().unsqueeze(0).clone()

    @contextmanager
    def _idle(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("session is already executing an operation")
        try:
            yield
        finally:
            self._lock.release()

    def _check_model(self):
        if model_fingerprint(self.model) != self.model_sha256:
            raise ValueError("session model weights or metadata changed")

    @torch.inference_mode()
    def call(
        self,
        parameters: list[int] | tuple[int, ...] = (),
        max_steps: int = 10_000,
        *,
        memory_inputs=(),
        return_memory: bool = False,
    ) -> dict[str, object]:
        with self._idle():
            self._check_model()
            if type(max_steps) is not int or max_steps < 0:
                raise ValueError("max_steps must be a nonnegative integer")
            core = encode_state(initial_state(parameters, self.model.parameter_count))
            patches = list(memory_inputs)
            for item in patches:
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise ValueError("runtime memory input must be an offset/bytes pair")
                offset, data = item
                if (
                    type(offset) is not int
                    or not isinstance(data, bytes)
                    or not 0 <= offset <= offset + len(data) <= MEMORY_BYTES
                ):
                    raise ValueError("runtime memory input exceeds the declared page")
            for offset, data in patches:
                # Only externally supplied bytes are encoded. The rest of the
                # live memory tensor is neither decoded nor reconstructed.
                values = torch.tensor(list(data), dtype=torch.int64)
                bits = ((values[:, None] >> torch.arange(8)) & 1).to(torch.float64)
                self._memory[0, offset : offset + len(data)] = bits
            report, state = _run_state(
                self.model,
                (core, self._memory),
                parameters,
                max_steps,
                return_memory=return_memory,
            )
            self._memory = state[1]
            return report

    @torch.inference_mode()
    def reset(self) -> None:
        """Restore the model's initializer, discarding all previous writes."""
        with self._idle():
            self._check_model()
            self._memory = self.model.initializer.detach().unsqueeze(0).clone()

    def memory_bytes(self) -> bytes:
        """Inspect an idle session; this readout is never fed back to execution."""
        with self._idle():
            return decode_memory(self._memory)


def save_session(session: WasmSession, path: str | os.PathLike[str]) -> None:
    """Atomically save an idle session's page, checksums and model binding."""
    with session._idle():
        session._check_model()
        memory = decode_memory(session._memory)
        payload = (
            SNAPSHOT_MAGIC
            + session.model_sha256.encode("ascii")
            + b"\n"
            + hashlib.sha256(memory).hexdigest().encode("ascii")
            + b"\n"
            + memory
        )
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def load_session(model: WasmCPU, path: str | os.PathLike[str]) -> WasmSession:
    """Restore a complete page for this exact model; never restore code or core."""
    with Path(path).open("rb") as handle:
        payload = handle.read(SNAPSHOT_BYTES + 1)
    if len(payload) != SNAPSHOT_BYTES or not payload.startswith(SNAPSHOT_MAGIC):
        raise ValueError("invalid or unsupported session snapshot format/length")
    start = len(SNAPSHOT_MAGIC)
    model_digest = payload[start : start + 64]
    memory_digest = payload[start + 65 : start + 129]
    if (
        payload[start + 64] != 10
        or payload[start + 129] != 10
        or any(value not in b"0123456789abcdef" for value in model_digest + memory_digest)
    ):
        raise ValueError("invalid session snapshot digest fields")
    memory = payload[start + 130 :]
    if hashlib.sha256(memory).hexdigest().encode("ascii") != memory_digest:
        raise ValueError("session snapshot memory checksum mismatch")
    session = WasmSession(model)
    if session.model_sha256.encode("ascii") != model_digest:
        raise ValueError("session snapshot belongs to a different model")
    session._memory = encode_memory(memory)
    return session
