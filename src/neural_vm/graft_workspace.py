"""One resident neural Linux kernel and independent, model-bound shell sessions.

The parent nn.Module owns the frozen KernelCPU. The engine is only its execution
plan and console transport. All command parsing and computation run in the guest.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from neural_vm.kernel_driver import KernelDriver
from neural_vm.kernel_execution import _decode_word
from neural_vm.kernel_fused import FusedRunner
from neural_vm.kernel_unkernel_host import WASI, HostMemory

PROMPT = b"neural-linux# "
_CURSOR_QUERY = b"\x1b[6n"


@dataclass(frozen=True)
class WorkspaceResult:
    stdout: bytes
    text: str
    status: str
    steps: int
    seconds: float
    host_calls: int


def _at_prompt(driver):
    """Check the completed stdout import of this specific BusyBox profile.

    The pinned console writes its prompt as one iovec. Its host frame, ABI
    buffer and return code are still live immediately after the acknowledgement.
    The driver has drained any externally visible bytes at this point.
    """
    tasks, host = driver.runtime.tasks, driver.runtime.host
    if (
        driver.phase != "entry"
        or driver.terminal_status
        or driver.pending_input
        or host.stdout
        or host.stdin
        or host.queued_irqs
        or host.pending_poll is not None
        or host.snapshot_point is not None
        or host.exit_result is not None
    ):
        return False

    state, model = tasks.state, tasks.model
    pc, sp, depth, status = (int(value) for value in state.control[0, :4])
    if status or depth < 1:
        return False
    frame = state.frames[0, depth - 1]
    index = int(frame[0]) - 1
    if (
        model.host_imports.get(index) != (WASI, "fd_write")
        or pc != model.function_metadata[index]["entry"] + 1
        or sp != int(frame[2]) + 1
        or _decode_word(state.operands[0, sp - 1]).bits != 0
    ):
        return False
    fd, iov, count, written = (_decode_word(row).bits for row in state.locals[0, depth - 1, :4])
    memory = HostMemory(tasks)
    return (
        fd == count == 1
        and memory.integer(iov + 4, 4) == memory.integer(written, 4) == len(PROMPT)
        and memory.read(memory.integer(iov, 4), len(PROMPT)) == PROMPT
    )


def _response(stdout, command):
    """Remove only the expected terminal framing from a completed turn."""
    data = stdout.removeprefix(_CURSOR_QUERY)
    echo = command + b"\r\n"
    if not data.startswith(echo) or not data.endswith(PROMPT):
        raise ValueError("unrecognized console framing")
    result = data[len(echo) : -len(PROMPT)]
    return result.replace(b"\r\n", b"\n").removesuffix(b"\n").decode("utf-8", errors="replace")


class Workspace:
    """One mutable guest, with no mutable tensors shared across conversations."""

    def __init__(self, engine, driver):
        self._engine = engine
        self._driver = driver
        self._ready = True

    def _check(self):
        if not self._ready or not _at_prompt(self._driver):
            raise RuntimeError("no completed shell prompt; restore an earlier workspace")

    def discard(self):
        """Invalidate a guest that may have advanced during an unfinished turn."""
        with self._engine._lock:
            self._ready = False

    def save(self, path):
        """Atomically persist this shell with the native driver checkpoint format."""
        with self._engine._lock:
            self._check()
            if Path(path).resolve() == self._engine.ready_path:
                raise ValueError("cannot overwrite the shared starting workspace")
            self._driver.save(path)


class WorkspaceEngine:
    """Serialize access to one FusedRunner across independent shell sessions."""

    def __init__(self, kernel, ready_path):
        self.kernel = kernel
        self.ready_path = Path(ready_path).resolve()
        self._lock = Lock()
        self._runner = FusedRunner(kernel)
        self.model_sha256 = self._runner.model_sha256

    def open(self, path=None):
        """Restore a trusted, input-free shell snapshot from the same model."""
        with self._lock:
            driver = KernelDriver.load(
                self.kernel, self.ready_path if path is None else path, runner=self._runner
            )
            if driver.runtime.tasks.model_sha256 != self.model_sha256:
                raise ValueError("workspace and runner have different kernel fingerprints")
            if not _at_prompt(driver):
                raise ValueError("expected an idle shell prompt without queued input")
            return Workspace(self, driver)

    def execute(self, workspace, command: str, *, max_steps=30_000_000) -> WorkspaceResult:
        """Send a single command and return only bytes emitted by this invocation.

        The status 'console' means a prompt was observed. It does not imply
        shell success. An interrupted or unframed turn yields diagnostic bytes
        only. Restore a saved prompt before issuing another command.
        """
        if not isinstance(workspace, Workspace) or workspace._engine is not self:
            raise ValueError("workspace belongs to a different engine")
        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        if not isinstance(command, str) or not command.strip() or not command.isprintable():
            raise ValueError("expected one nonempty printable line")
        line = command.encode("utf-8")
        if PROMPT in line:
            raise ValueError("command contains the reserved prompt")
        with self._lock:
            workspace._check()
            driver = workspace._driver
            started = time.perf_counter()
            workspace._ready = False
            with self._runner.verified_run(driver.runtime.tasks):
                result = driver.run(
                    max_steps, stdin=line + b"\n", chunk_size=500_000, stop_on_suffix=PROMPT
                )
            status, text = result.status, ""
            if status == "console":
                try:
                    if not _at_prompt(driver):
                        raise ValueError("unexpected console boundary")
                    text = _response(result.stdout, line)
                except ValueError:
                    status = "framing_error"
                else:
                    workspace._ready = True
            return WorkspaceResult(
                result.stdout,
                text,
                status,
                result.steps,
                time.perf_counter() - started,
                result.host_calls,
            )
