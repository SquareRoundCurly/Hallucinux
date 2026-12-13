"""Independent execution through a pinned external-host replay prefix.

The reference and neural paths share only observational checks and external
transport. Recorded RAM images never become execution state. Each backend must
produce the initial hash from the module's own data and start function. Neural
continuations restore their saved tensors and a matching host-call cursor.
"""

import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from neural_vm.kernel_ir import KINDS, Limits, Value, width

DEFAULT_LIMITS = Limits(call_depth=128, operand_values=512, locals_per_frame=128)


class ReplayMismatch(ValueError):
    """The observed guest/host boundary differs from the independent recording."""

    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report


def _require(condition, message):
    if not condition:
        raise ReplayMismatch(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def code_section_sha256(binary):
    from neural_vm.wasm_audit import AuditReader

    reader = AuditReader(binary)
    reader.take(8)
    while reader.position < len(binary):
        section_id, size = reader.byte(), reader.integer()
        payload = reader.take(size)
        if section_id == 10:
            return sha256(payload)
    raise ReplayMismatch("kernel has no code section")


def recorded_value(kind, encoded):
    """Decode trace integers as raw typed bits; never coerce a host float."""
    _require(kind in KINDS, "recorded value has an unsupported kind")
    if isinstance(encoded, dict):
        _require(set(encoded) == {kind}, "recorded value kind does not match signature")
        literal = encoded[kind]
        _require(isinstance(literal, str), "wide recorded bits require a decimal string")
        try:
            encoded = int(literal, 10)
        except ValueError as error:
            raise ReplayMismatch("recorded bits are not a decimal integer") from error
    count = width(kind)
    lower = 0 if kind.startswith("f") else -(1 << (count - 1))
    _require(
        type(encoded) is int and lower <= encoded < 1 << count,
        f"recorded value is outside the {kind} bit range",
    )
    return Value(kind, encoded)


def typed_bits(value):
    return {"kind": value.kind, "bits": str(value.bits)}


def read_region(memory, address, length, context):
    _require(isinstance(memory, bytes), f"{context}: memory observation must be bytes")
    _require(
        type(address) is int and type(length) is int and address >= 0 and length >= 0,
        f"{context}: invalid byte range",
    )
    _require(address + length <= len(memory), f"{context}: byte range is out of bounds")
    return memory[address : address + length]


def checked_patches(memory, records, context):
    """Validate external patches and return only explicit (address, bytes) pairs."""
    _require(isinstance(records, list), f"{context}: patches must be a list")
    patches, observations = [], []
    for index, record in enumerate(records):
        _require(
            isinstance(record, dict) and set(record) == {"address", "length", "hex"},
            f"{context}: malformed patch",
        )
        try:
            payload = bytes.fromhex(record["hex"])
        except (TypeError, ValueError) as error:
            raise ReplayMismatch(f"{context}: malformed patch bytes") from error
        _require(len(payload) == record["length"], f"{context}: patch length mismatch")
        before = read_region(memory, record["address"], record["length"], context)
        patches.append((record["address"], payload))
        observations.append(
            {
                "patch": index,
                "address": record["address"],
                "length": len(payload),
                "before_sha256": sha256(before),
                "external_bytes_sha256": sha256(payload),
            }
        )
    return tuple(patches), observations


def apply_reference_patches(memory, patches):
    """Reference transport only; a neural adapter must apply these patches itself."""
    result = bytearray(memory)
    for address, payload in patches:
        result[address : address + len(payload)] = payload
    return bytes(result)


def check_globals(globals_, mutable_indices, records, context):
    _require(isinstance(records, list), f"{context}: missing mutable-global observations")
    indices = [record.get("index") for record in records]
    _require(indices == list(mutable_indices), f"{context}: mutable-global coverage mismatch")
    checked = []
    for record in records:
        index = record["index"]
        actual = globals_[index]
        expected = recorded_value(actual.kind, record["value"])
        _require(actual == expected, f"{context}: global {index} differs")
        checked.append({"index": index, **typed_bits(actual)})
    return checked


def check_host_request(record, request, parameters, results, memory, globals_, mutable_indices):
    """Compare a host request without advancing either reference or neural state."""
    context = f"host call {record['call_id']} ({record['module']}.{record['name']})"
    _require(
        (request.function_index, request.module, request.name)
        == (record["function_index"], record["module"], record["name"]),
        f"{context}: import identity mismatch",
    )
    _require(
        record["signature"] == {"parameters": list(parameters), "results": list(results)},
        f"{context}: signature mismatch",
    )
    _require(len(record["arguments"]) == len(parameters), f"{context}: argument count mismatch")
    wanted = tuple(
        recorded_value(kind, value)
        for kind, value in zip(parameters, record["arguments"], strict=True)
    )
    _require(tuple(request.parameters) == wanted, f"{context}: ABI argument bits differ")
    observed_hash = sha256(memory)
    _require(observed_hash == record["pre_ram_sha256"], f"{context}: pre-response RAM hash differs")
    observed_globals = check_globals(globals_, mutable_indices, record["pre_globals"], context)
    reads = []
    for region in record["request_reads"]:
        actual = read_region(memory, region["address"], region["length"], context)
        _require(actual.hex() == region["hex"], f"{context}: requested input bytes differ")
        reads.append(
            {"address": region["address"], "length": len(actual), "sha256": sha256(actual)}
        )
    return {
        "ram_sha256": observed_hash,
        "mutable_globals": observed_globals,
        "arguments": [typed_bits(value) for value in request.parameters],
        "request_reads": reads,
    }


def fd_write_payload(request, memory):
    """Decode only the documented WASI output ABI at its external boundary."""
    if (request.module, request.name) != ("wasi_snapshot_preview1", "fd_write"):
        return None
    _require(
        len(request.parameters) == 4 and all(v.kind == "i32" for v in request.parameters),
        "fd_write has an unexpected signature",
    )
    fd, iov_pointer, iov_count, written_pointer = (value.bits for value in request.parameters)
    vectors = read_region(memory, iov_pointer, iov_count * 8, "fd_write iovecs")
    pieces = []
    for position in range(0, len(vectors), 8):
        address = int.from_bytes(vectors[position : position + 4], "little")
        length = int.from_bytes(vectors[position + 4 : position + 8], "little")
        pieces.append(read_region(memory, address, length, "fd_write payload"))
    read_region(memory, written_pointer, 4, "fd_write nwritten")
    return fd, written_pointer, b"".join(pieces)


@dataclass
class ExecutionCounts:
    guest_transitions: int = 0
    host_response_transitions: int = 0
    max_call_depth: int = 0
    max_operand_values: int = 0
    max_locals_per_frame: int = 0
    max_live_locals: int = 0
    opcodes: Counter = field(default_factory=Counter)
    implicit_returns: int = 0

    def observe(self, state):
        self.max_call_depth = max(self.max_call_depth, len(state.frames))
        self.max_operand_values = max(self.max_operand_values, len(state.operands))
        self.max_locals_per_frame = max(
            self.max_locals_per_frame, max((len(f.locals) for f in state.frames), default=0)
        )
        self.max_live_locals = max(self.max_live_locals, sum(len(f.locals) for f in state.frames))

    def report(self):
        result = asdict(self)
        result["opcodes"] = dict(sorted(self.opcodes.items()))
        result["total_transitions"] = self.guest_transitions + self.host_response_transitions
        return result


def _state_boundary(state):
    return {
        "status": state.status,
        "frames": [
            {
                "function_index": frame.function_index,
                "pc": frame.pc,
                "operand_base": frame.operand_base,
                "locals": len(frame.locals),
            }
            for frame in state.frames
        ],
        "operands": [typed_bits(value) for value in state.operands],
    }


def replay_reference_bytes(
    binary,
    recording,
    *,
    limits=DEFAULT_LIMITS,
    max_steps=2_000_000,
    progress=None,
    transition_observer=None,
):
    """Execute the complete retained module to the recording's first console call.

    Counts are lowered IR instructions (including imported host.call and implicit
    returns); external response transitions are counted separately. No recorded
    RAM image or guest transition is injected. Floating outputs remain raw bits.
    """
    from neural_vm.kernel_compiler import compile_kernel_wasm
    from neural_vm.kernel_reference import PersistentState, initial_state, resume_host, step

    started = time.perf_counter()
    _require(type(max_steps) is int and max_steps >= 0, "max_steps must be a nonnegative integer")
    _require(
        recording.get("schema") == "neural-vm.host-replay.v1", "unsupported host replay schema"
    )
    _require(sha256(binary) == recording["kernel_sha256"], "kernel SHA-256 does not match replay")
    code_hash = code_section_sha256(binary)
    _require(
        code_hash == recording["instrumentation"]["code_section_sha256"],
        "kernel code-section pin differs",
    )
    mib = recording["memory_mib"]
    _require(type(mib) is int and 0 < mib <= 256, "replay memory size must be 1..256 MiB")
    pages = mib * 16
    module = compile_kernel_wasm(binary, imported_memory_pages=pages, allow_function_imports=True)
    counts = ExecutionCounts()
    mutable = tuple(index for index, item in enumerate(module.globals) if item.mutable)
    report = {
        "schema": "neural-vm.reference-host-replay-report.v1",
        "status": "running",
        "scope": "independent exact reference through first console; not neural kernel execution",
        "kernel_sha256": recording["kernel_sha256"],
        "code_section_sha256": code_hash,
        "function_count": len(module.functions),
        "retained_ir_instructions": sum(len(f.instructions) for f in module.functions),
        "limits": asdict(limits),
        "memory_pages": pages,
        "boundaries": [],
        "compile_seconds": time.perf_counter() - started,
        "oracle_ram_images_loaded": False,
    }
    execution_started = time.perf_counter()

    def advance(state):
        counts.observe(state)
        while state.status == "running":
            _require(counts.guest_transitions < max_steps, "guest transition budget exhausted")
            frame = state.frames[-1]
            function = module.functions[frame.function_index]
            implicit = frame.pc == len(function.instructions)
            operation = "return" if implicit else function.instructions[frame.pc].op
            counts.opcodes[operation] += 1
            counts.implicit_returns += int(implicit)
            if transition_observer is not None:
                # Verification-only observations. This hook is never present on
                # the neural execution path and must not modify reference state.
                transition_observer(module, state, operation)
            state = step(module, state, limits)
            counts.guest_transitions += 1
            counts.observe(state)
            if progress is not None and counts.guest_transitions % 100_000 == 0:
                progress({"event": "guest_progress", "guest_transitions": counts.guest_transitions})
        return state

    try:
        initialization = recording["initialization"]
        _require(
            module.start is not None and module.start == initialization["module_start_function"],
            "module start function does not match recording",
        )
        _require(
            initialization["module_start_already_executed_in_image"] is True,
            "recorded initialization hash must describe completed module start",
        )
        state = advance(initial_state(module, module.start, limits=limits))
        _require(
            state.status == "returned", f"module start did not return: {state.status}/{state.error}"
        )
        _require(
            sha256(state.memory) == initialization["image_sha256"], "module start RAM hash differs"
        )
        globals_checked = check_globals(
            state.globals, mutable, initialization["mutable_globals"], "module start"
        )
        report["initialization"] = {
            "guest_transitions": counts.guest_transitions,
            "ram_sha256": sha256(state.memory),
            "mutable_globals": globals_checked,
            "module_start_executed": True,
        }
        patches, observed = checked_patches(
            state.memory,
            recording["external_initialization"]["memory_writes"],
            "external initialization",
        )
        state.memory = apply_reference_patches(state.memory, patches)
        report["external_initialization"] = {
            "patches": observed,
            "ram_sha256": sha256(state.memory),
        }
        entry = recording["entry"]
        _require(
            module.exports.get(entry["export"]) == entry["function_index"],
            "entry export/index differs",
        )
        signature = module.functions[entry["function_index"]]
        _require(
            len(entry["arguments"]) == len(signature.parameters), "entry argument count differs"
        )
        arguments = [
            recorded_value(kind, value)
            for kind, value in zip(signature.parameters, entry["arguments"], strict=True)
        ]
        state = initial_state(
            module,
            entry["export"],
            arguments,
            limits=limits,
            persistent=PersistentState(tuple(state.globals), state.memory),
        )
        calls = recording["calls"]
        first_console = recording["first_console"]
        _require(
            calls and [item["call_id"] for item in calls] == list(range(len(calls))),
            "host call IDs must be contiguous",
        )
        _require(
            calls[-1]["call_id"] == first_console["call_id"],
            "recording must end at its first console call",
        )
        stdout, stderr = bytearray(), bytearray()
        for record in calls:
            before_steps = counts.guest_transitions
            state = advance(state)
            _require(
                state.status == "host_request" and state.host_request is not None,
                f"expected host call {record['call_id']}, got {state.status}/{state.error}",
            )
            function = module.functions[state.host_request.function_index]
            observed = check_host_request(
                record,
                state.host_request,
                function.parameters,
                function.results,
                state.memory,
                state.globals,
                mutable,
            )
            boundary = {
                "call_id": record["call_id"],
                "module": record["module"],
                "name": record["name"],
                "function_index": record["function_index"],
                "guest_transitions_since_previous": counts.guest_transitions - before_steps,
                "guest_transitions_total": counts.guest_transitions,
                "pre": {**observed, **_state_boundary(state)},
            }
            payload = fd_write_payload(state.host_request, state.memory)
            patches, writes = checked_patches(
                state.memory, record["external_memory_writes"], f"host call {record['call_id']}"
            )
            state.memory = apply_reference_patches(state.memory, patches)
            _require(
                sha256(state.memory) == record["post_ram_sha256"],
                f"host call {record['call_id']}: post-response RAM hash differs",
            )
            post_globals = check_globals(
                state.globals, mutable, record["post_globals"], f"host call {record['call_id']}"
            )
            response = (
                recorded_value(function.results[0], record["result"]) if function.results else None
            )
            _require(
                bool(function.results) or record["result"] is None, "void host result must be null"
            )
            output = b""
            if payload is not None and response is not None and response.bits == 0:
                fd, written_pointer, available = payload
                written = int.from_bytes(
                    read_region(state.memory, written_pointer, 4, "fd_write result"), "little"
                )
                _require(
                    written <= len(available), "fd_write reports more bytes than its guest payload"
                )
                output = available[:written]
                if fd == 1:
                    stdout.extend(output)
                elif fd == 2:
                    stderr.extend(output)
            state = resume_host(module, state, response, limits=limits)
            counts.host_response_transitions += 1
            counts.observe(state)
            _require(
                state.status == "running", f"host response failed: {state.status}/{state.error}"
            )
            boundary["post"] = {
                "ram_sha256": sha256(state.memory),
                "mutable_globals": post_globals,
                "external_writes": writes,
                "result": None if response is None else typed_bits(response),
                **_state_boundary(state),
            }
            boundary["fd_write_output_hex"] = output.hex()
            report["boundaries"].append(boundary)
            if progress is not None:
                progress(
                    {
                        "event": "host_boundary_verified",
                        "call_id": record["call_id"],
                        "name": record["name"],
                        "guest_transitions": counts.guest_transitions,
                    }
                )
            if record["call_id"] == first_console["call_id"]:
                _require(
                    payload is not None and payload[0] in (1, 2),
                    "first console is not stdout/stderr fd_write",
                )
                _require(
                    output.hex() == first_console["bytes_hex"],
                    "actual console bytes differ from recording",
                )
        report.update(
            status="first_console_verified",
            counts=counts.report(),
            stdout_hex=bytes(stdout).hex(),
            stderr_hex=bytes(stderr).hex(),
            first_console={
                "call_id": first_console["call_id"],
                "bytes_hex": output.hex(),
                "utf8": output.decode("utf-8", errors="replace"),
            },
            final_state=_state_boundary(state),
            execution_seconds=time.perf_counter() - execution_started,
        )
        return report
    except ReplayMismatch as error:
        report.update(
            status="failed",
            counts=counts.report(),
            error=str(error),
            execution_seconds=time.perf_counter() - execution_started,
        )
        error.report = report
        raise


def replay_reference(kernel_path, replay_path, *, manifest_path=None, **options):
    kernel_path, replay_path = Path(kernel_path), Path(replay_path)
    binary, recording_bytes = kernel_path.read_bytes(), replay_path.read_bytes()
    recording = json.loads(recording_bytes)
    report = replay_reference_bytes(binary, recording, **options)
    report.update(
        kernel_path=str(kernel_path),
        recording_path=str(replay_path),
        recording_sha256=sha256(recording_bytes),
    )
    if manifest_path is not None:
        manifest_bytes = Path(manifest_path).read_bytes()
        manifest = json.loads(manifest_bytes)
        _require(
            any(
                item.get("sha256") == report["kernel_sha256"]
                for item in manifest["artifacts"].values()
            ),
            "source manifest does not pin the replayed kernel",
        )
        report["source_manifest"] = {
            "path": str(manifest_path),
            "sha256": sha256(manifest_bytes),
            "unkernel_source": manifest["unkernel_source"],
            "linux_base": manifest["linux_base"],
            "llvm_base": manifest["llvm_base"],
            "configuration": manifest["configuration"],
        }
    return report


def compile_replay_model(binary, recording, checkpoint_path, *, limits=DEFAULT_LIMITS, **options):
    """Construction only: pin the source and save weights plus a provenance binding.

    The execution adapter below accepts the checkpoint and this binding without
    opening source Wasm, compiling IR, or loading recorded memory images.
    """
    from neural_vm.kernel_checkpoint import model_fingerprint, save_kernel_model
    from neural_vm.kernel_compiler import compile_kernel_wasm
    from neural_vm.kernel_neural import compile_kernel_model

    _require(sha256(binary) == recording["kernel_sha256"], "kernel SHA-256 does not match replay")
    code_hash = code_section_sha256(binary)
    _require(
        code_hash == recording["instrumentation"]["code_section_sha256"],
        "kernel code-section pin differs",
    )
    pages = recording["memory_mib"] * 16
    module = compile_kernel_wasm(binary, imported_memory_pages=pages, allow_function_imports=True)
    model = compile_kernel_model(module, limits=limits, **options)
    path = Path(checkpoint_path)
    save_kernel_model(model, path)
    provenance = {
        "schema": "neural-vm.host-replay-model.v1",
        "kernel_sha256": recording["kernel_sha256"],
        "code_section_sha256": code_hash,
        "model_sha256": model_fingerprint(model),
        "checkpoint_sha256": sha256(path.read_bytes()),
        "memory_pages": pages,
        "function_count": len(module.functions),
        "retained_ir_instructions": sum(
            len(function.instructions) for function in module.functions
        ),
        "limits": asdict(limits),
        "model_options": {
            key: getattr(model, key)
            for key in (
                "memory_backend",
                "memory_schedule",
                "table_storage",
                "float_schedule",
                "integer_schedule",
                "circuit_backend",
            )
        },
    }
    Path(str(path) + ".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def _neural_boundary(state):
    """Observational boundary readout; never fed back to a guest transition."""
    from neural_vm.kernel_execution import _decode_word
    from neural_vm.kernel_neural import STATUS

    control = state.control[0].tolist()
    depth, stack_height = int(control[2]), int(control[1])
    return {
        "status": STATUS[int(control[3])],
        "global_pc": int(control[0]),
        "frames": [
            {
                "function_index": int(row[0]) - 1,
                "return_global_pc": int(row[1]),
                "operand_base": int(row[2]),
            }
            for row in state.frames[0, :depth].tolist()
        ],
        "operands": [typed_bits(_decode_word(row)) for row in state.operands[0, :stack_height]],
    }


def _json_digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def _cursor_digest(report):
    # Paths and the wrapper's byte-level recording hash are informational.
    # The canonical recording, checkpoint and raw snapshot digests travel with
    # the counters and all observations, even when artifacts are relocated.
    excluded = {
        "cursor_sha256",
        "checkpoint_path",
        "recording_path",
        "recording_sha256",
        "raw_session_snapshot",
    }
    return _json_digest({key: value for key, value in report.items() if key not in excluded})


def _file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _resume_replay(model, recording, provenance, report_path, snapshot_path):
    """Validate a paired replay report and raw model-bound session before any forward."""
    from neural_vm.kernel_execution import load_kernel_session

    raw = Path(report_path).read_bytes()
    previous = json.loads(raw)
    _require(
        isinstance(previous, dict)
        and previous.get("schema") == "neural-vm.neural-host-replay-report.v1"
        and previous.get("status") == "step_limit",
        "resume requires a budget-suspended neural replay report",
    )
    trace_hash = _json_digest(recording)
    snapshot_hash = _file_digest(snapshot_path)
    if "cursor_sha256" in previous:
        _require(previous["cursor_sha256"] == _cursor_digest(previous), "replay cursor differs")
        _require(previous.get("trace_sha256") == trace_hash, "replay recording differs")
        _require(previous.get("snapshot_sha256") == snapshot_hash, "replay snapshot differs")
    else:
        # The first GPU run predates linked cursors. Accept only the observed
        # report, session and canonical recording triple for that migration.
        _require(
            (sha256(raw), snapshot_hash, trace_hash)
            == (
                "c78a798d1b4ab0394376e696a6838fe90a4c2319b14c14ad7b45b74d43aeccc3",
                "e741aadafb60b2bbd68ec29abdd7073ebe10ea2f2e4e17920e76eb5785f4a6f0",
                "1c9ee49c4f0fc94bae7491ec6f7ab62a5161964ee8deb9666d08a5a5fc9a73a8",
            ),
            "unlinked replay report or unknown legacy snapshot",
        )
    _require(
        previous["provenance"] == provenance
        and previous["model_sha256"] == provenance["model_sha256"]
        and previous["kernel_sha256"] == recording["kernel_sha256"],
        "replay model provenance differs",
    )
    counts = previous["counts"]
    steps = counts["guest_transitions"]
    cursor = counts["host_response_transitions"]
    _require(
        type(steps) is int
        and steps >= 0
        and type(cursor) is int
        and 0 <= cursor < len(recording["calls"])
        and counts["total_transitions"] == steps + cursor
        and len(previous["boundaries"]) == cursor,
        "invalid replay counters",
    )
    if previous["phase"] == "module_start":
        _require(cursor == 0 and "initialization" not in previous, "invalid initializer cursor")
        root = model.start
    else:
        _require(
            previous["phase"] == "entry"
            and previous["next_call_id"] == cursor
            and previous["initialization"]["module_start_executed"] is True
            and previous["initialization"]["ram_sha256"]
            == recording["initialization"]["image_sha256"]
            and "external_initialization" in previous,
            "invalid entry cursor",
        )
        root = recording["entry"]["function_index"]
        last = previous["initialization"]["guest_transitions"]
        _require(0 < last <= steps, "invalid initialization count")
        for index, observed in enumerate(previous["boundaries"]):
            expected = recording["calls"][index]
            _require(
                last < observed["guest_transitions_total"] <= steps
                and all(
                    observed[key] == expected[key]
                    for key in ("call_id", "function_index", "module", "name")
                )
                and observed["pre"]["ram_sha256"] == expected["pre_ram_sha256"]
                and observed["post"]["ram_sha256"] == expected["post_ram_sha256"],
                f"prior host call {index} differs from recording",
            )
            last = observed["guest_transitions_total"]
    session = load_kernel_session(model, snapshot_path)
    _require(
        session.state is not None
        and previous["final_state"] == _neural_boundary(session.state)
        and previous["final_state"]["status"] == "running"
        and previous["final_state"]["frames"][0]["function_index"] == root,
        "snapshot continuation differs from replay cursor",
    )
    return (
        session,
        previous,
        {
            "report_sha256": sha256(raw),
            "snapshot_sha256": snapshot_hash,
            "counts": counts,
        },
    )


def replay_neural_model(
    model,
    recording,
    provenance,
    *,
    max_steps=100,
    progress=None,
    progress_interval=1000,
    snapshot_path=None,
    device="cpu",
    compiled=False,
    runner=None,
    resume_report_path=None,
    resume_snapshot_path=None,
):
    """Execute only frozen weights; observe recorded boundaries without state injection.

    Each invocation budgets additional guest model transitions. Counters and
    checked boundaries accumulate across resumes. Timings cover this invocation.
    Supply both resume paths to continue a suspended call from the saved PC.
    """
    from neural_vm.kernel_checkpoint import model_fingerprint
    from neural_vm.kernel_execution import KernelSession, _decode_word, save_kernel_session

    started = time.perf_counter()
    _require(type(max_steps) is int and max_steps >= 0, "max_steps must be a nonnegative integer")
    _require(
        type(progress_interval) is int and progress_interval > 0,
        "progress_interval must be a positive integer",
    )
    _require(
        recording.get("schema") == "neural-vm.host-replay.v1", "unsupported host replay schema"
    )
    _require(
        provenance.get("schema") == "neural-vm.host-replay-model.v1",
        "unsupported replay model provenance",
    )
    _require(
        provenance["kernel_sha256"] == recording["kernel_sha256"],
        "model source kernel pin differs from recording",
    )
    _require(
        provenance["code_section_sha256"] == recording["instrumentation"]["code_section_sha256"],
        "model source code-section pin differs from recording",
    )
    _require(model_fingerprint(model) == provenance["model_sha256"], "model fingerprint differs")
    _require(
        len(model.function_metadata) == provenance["function_count"], "model function count differs"
    )
    _require(
        (resume_report_path is None) == (resume_snapshot_path is None),
        "resume requires both a report and a snapshot",
    )
    _require(
        runner is None or (device == "cpu" and not compiled),
        "an injected runner replaces device and compiler selection",
    )
    _require(not (device == "fused" and compiled), "fused and compiled inference are exclusive")
    runner_name = None if runner is None else type(runner).__qualname__
    if device == "fused":
        from neural_vm.kernel_fused import FusedRunner

        runner = FusedRunner(model)
    elif device != "cpu" or compiled:
        from neural_vm.kernel_device import DeviceRunner

        runner = DeviceRunner(model, device, compiled=compiled)
    mutable = tuple(index for index, value in enumerate(model.global_mutable) if value)
    guest_steps, host_responses = 0, 0
    entry_started = None
    report = {
        "schema": "neural-vm.neural-host-replay-report.v1",
        "status": "running",
        "scope": "frozen neural model with recorded external host transport only",
        "kernel_sha256": provenance["kernel_sha256"],
        "model_sha256": provenance["model_sha256"],
        "provenance": provenance,
        "source_wasm_opened": False,
        "oracle_ram_images_loaded": False,
        "reference_execution_used": False,
        "trace_sha256": _json_digest(recording),
        "device": device,
        "injected_runner": runner_name,
        "compiled_inference": compiled,
        "boundaries": [],
        "phase": "module_start",
    }
    if resume_report_path is None:
        session = KernelSession(model, runner=runner)
    else:
        if snapshot_path is not None:
            _require(
                Path(snapshot_path).resolve() != Path(resume_snapshot_path).resolve(),
                "saving a new replay requires a distinct snapshot path",
            )
        session, previous, report["resumed_from"] = _resume_replay(
            model, recording, provenance, resume_report_path, resume_snapshot_path
        )
        session.runner = runner
        guest_steps = previous["counts"]["guest_transitions"]
        host_responses = previous["counts"]["host_response_transitions"]
        for key in (
            "phase",
            "boundaries",
            "initialization",
            "external_initialization",
            "stdout_hex",
            "stderr_hex",
        ):
            if key in previous:
                report[key] = previous[key]
        if progress is not None:
            progress(
                {
                    "event": "neural_replay_resumed",
                    "guest_transitions": guest_steps,
                    "host_response_transitions": host_responses,
                    "phase": report["phase"],
                }
            )
    step_limit = guest_steps + max_steps

    def observations():
        memory = session.memory_bytes()
        globals_ = [
            _decode_word(row) for row in session.state.globals[0, : len(model.global_mutable)]
        ]
        return memory, globals_

    def finish(status, **fields):
        report.update(
            status=status,
            counts={
                "guest_transitions": guest_steps,
                "host_response_transitions": host_responses,
                "total_transitions": guest_steps + host_responses,
            },
            execution_seconds=time.perf_counter() - started,
            **fields,
        )
        if session.state is not None:
            report["final_state"] = _neural_boundary(session.state)
            if snapshot_path is not None:
                save_kernel_session(session, snapshot_path)
                report["raw_session_snapshot"] = str(snapshot_path)
                report["snapshot_sha256"] = _file_digest(snapshot_path)
        if entry_started is not None:
            report["entry_seconds"] = time.perf_counter() - entry_started
        if snapshot_path is not None and status == "step_limit":
            report["cursor_sha256"] = _cursor_digest(report)
        return report

    def check_run(run, wanted, context):
        if run.status == "step_limit":
            return False
        _require(
            run.status == wanted, f"{context}: expected {wanted}, got {run.status}/{run.error}"
        )
        return True

    def advance_entry(entry=None, arguments=()):
        nonlocal guest_steps
        while True:
            chunk_started = time.perf_counter()
            chunk = min(progress_interval, step_limit - guest_steps)
            run = (
                session.call(entry, arguments, max_steps=chunk)
                if entry is not None
                else session.resume(max_steps=chunk)
            )
            entry = None
            _require(
                0 <= run.steps <= chunk and (run.status != "step_limit" or run.steps == chunk),
                "runner returned an invalid transition count",
            )
            guest_steps += run.steps
            if progress is not None and run.steps:
                elapsed = time.perf_counter() - entry_started
                count = guest_steps - entry_base
                progress(
                    {
                        "event": "neural_guest_progress",
                        "guest_transitions": guest_steps,
                        "entry_guest_transitions": count,
                        "entry_seconds": elapsed,
                        "entry_transitions_per_second": count / elapsed,
                        "chunk_transitions": run.steps,
                        "chunk_seconds": time.perf_counter() - chunk_started,
                        "status": run.status,
                    }
                )
            if run.status != "step_limit" or guest_steps >= step_limit:
                return run

    try:
        initialization = recording["initialization"]
        _require(
            model.start is not None and model.start == initialization["module_start_function"],
            "module start function does not match recording",
        )
        _require(
            initialization["module_start_already_executed_in_image"] is True,
            "recorded initialization hash must describe completed module start",
        )
        resume_entry = report["phase"] == "entry"
        if not resume_entry:
            initialization_started = time.perf_counter()
            if progress is not None:
                progress({"event": "neural_initialization_started", "max_steps": max_steps})
            run = (
                session.initialize(max_steps=max_steps)
                if resume_report_path is None
                else session.resume(max_steps=max_steps)
            )
            guest_steps += run.steps
            if not check_run(run, "returned", "module start"):
                return finish("step_limit")
            memory, globals_ = observations()
            _require(
                sha256(memory) == initialization["image_sha256"], "module start RAM hash differs"
            )
            report["initialization"] = {
                "guest_transitions": guest_steps,
                "ram_sha256": sha256(memory),
                "module_start_executed": True,
                "mutable_globals": check_globals(
                    globals_, mutable, initialization["mutable_globals"], "module start"
                ),
                "seconds": time.perf_counter() - initialization_started,
            }
            if progress is not None:
                progress(
                    {
                        "event": "neural_initialization_verified",
                        "guest_transitions": guest_steps,
                        "seconds": report["initialization"]["seconds"],
                    }
                )
            patches, observed = checked_patches(
                memory,
                recording["external_initialization"]["memory_writes"],
                "external initialization",
            )
            session.apply_external_inputs(memory_inputs=patches)
            report["external_initialization"] = {
                "patches": observed,
                "ram_sha256": sha256(session.memory_bytes()),
            }
        entry = recording["entry"]
        _require(
            model.exports.get(entry["export"]) == entry["function_index"],
            "entry export/index differs",
        )
        signature = model.function_metadata[entry["function_index"]]
        _require(
            len(entry["arguments"]) == len(signature["parameters"]), "entry argument count differs"
        )
        arguments = [
            recorded_value(kind, value)
            for kind, value in zip(signature["parameters"], entry["arguments"], strict=True)
        ]
        report["phase"] = "entry"
        entry_started = time.perf_counter()
        entry_base = guest_steps
        run = advance_entry() if resume_entry else advance_entry(entry["export"], arguments)
        calls, first_console = recording["calls"], recording["first_console"]
        _require(
            calls and [item["call_id"] for item in calls] == list(range(len(calls))),
            "host call IDs must be contiguous",
        )
        _require(
            calls[-1]["call_id"] == first_console["call_id"],
            "recording must end at its first console call",
        )
        stdout = bytearray.fromhex(report.get("stdout_hex", ""))
        stderr = bytearray.fromhex(report.get("stderr_hex", ""))
        for record in calls[host_responses:]:
            report["next_call_id"] = record["call_id"]
            if not check_run(run, "host_request", f"host call {record['call_id']}"):
                return finish("step_limit", stdout_hex=stdout.hex(), stderr_hex=stderr.hex())
            memory, globals_ = observations()
            request = run.host_request
            signature = model.function_metadata[request.function_index]
            checked = check_host_request(
                record,
                request,
                signature["parameters"],
                signature["results"],
                memory,
                globals_,
                mutable,
            )
            payload = fd_write_payload(request, memory)
            patches, writes = checked_patches(
                memory, record["external_memory_writes"], f"host call {record['call_id']}"
            )
            response = (
                recorded_value(signature["results"][0], record["result"])
                if signature["results"]
                else None
            )
            _require(
                bool(signature["results"]) or record["result"] is None,
                "void host result must be null",
            )
            boundary = {
                "call_id": record["call_id"],
                "module": record["module"],
                "name": record["name"],
                "function_index": request.function_index,
                "guest_transitions_total": guest_steps,
                "pre": {**checked, **_neural_boundary(session.state)},
            }
            # Zero guest steps here lets us independently check the whole host
            # response boundary before any subsequent guest instruction executes.
            run = session.resume_host(response, memory_inputs=patches, max_steps=0)
            host_responses += 1
            _require(run.status == "step_limit", f"host response failed: {run.status}/{run.error}")
            memory, globals_ = observations()
            _require(
                sha256(memory) == record["post_ram_sha256"],
                f"host call {record['call_id']}: post-response RAM hash differs",
            )
            post_globals = check_globals(
                globals_, mutable, record["post_globals"], f"host call {record['call_id']}"
            )
            output = b""
            if payload is not None and response is not None and response.bits == 0:
                fd, written_pointer, available = payload
                written = int.from_bytes(
                    read_region(memory, written_pointer, 4, "fd_write result"), "little"
                )
                _require(
                    written <= len(available), "fd_write reports more bytes than its guest payload"
                )
                output = available[:written]
                if fd == 1:
                    stdout.extend(output)
                elif fd == 2:
                    stderr.extend(output)
            boundary["post"] = {
                "ram_sha256": sha256(memory),
                "mutable_globals": post_globals,
                "external_writes": writes,
                "result": None if response is None else typed_bits(response),
                **_neural_boundary(session.state),
            }
            boundary["fd_write_output_hex"] = output.hex()
            report["boundaries"].append(boundary)
            if progress is not None:
                progress(
                    {
                        "event": "neural_host_boundary_verified",
                        "call_id": record["call_id"],
                        "name": record["name"],
                        "guest_transitions": guest_steps,
                    }
                )
            if record["call_id"] == first_console["call_id"]:
                _require(
                    payload is not None and payload[0] in (1, 2),
                    "first console is not stdout/stderr fd_write",
                )
                _require(
                    output.hex() == first_console["bytes_hex"],
                    "actual console bytes differ from recording",
                )
                report["phase"] = "finished"
                return finish(
                    "first_console_verified",
                    stdout_hex=stdout.hex(),
                    stderr_hex=stderr.hex(),
                    first_console={
                        "call_id": record["call_id"],
                        "bytes_hex": output.hex(),
                        "utf8": output.decode("utf-8", errors="replace"),
                    },
                )
            run = advance_entry()
    except ReplayMismatch as error:
        error.report = finish("failed", error=str(error))
        raise


def replay_neural(checkpoint_path, replay_path, *, provenance_path=None, **options):
    """Source-free execution entry point: only model/trace/provenance are opened."""
    from neural_vm.kernel_checkpoint import load_kernel_model

    checkpoint_path, replay_path = Path(checkpoint_path), Path(replay_path)
    provenance_path = Path(provenance_path or str(checkpoint_path) + ".provenance.json")
    provenance = json.loads(provenance_path.read_text())
    _require(
        sha256(checkpoint_path.read_bytes()) == provenance["checkpoint_sha256"],
        "checkpoint file SHA-256 differs from provenance",
    )
    recording_bytes = replay_path.read_bytes()
    model = load_kernel_model(checkpoint_path)
    report = replay_neural_model(model, json.loads(recording_bytes), provenance, **options)
    report.update(
        checkpoint_path=str(checkpoint_path),
        recording_path=str(replay_path),
        recording_sha256=sha256(recording_bytes),
    )
    return report
