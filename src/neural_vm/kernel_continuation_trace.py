"""Offline evidence checks for a continued run of the pinned minimal kernel.

The driver never consumes this module or the conventional journal. A synchronous
host boundary in the driver may correspond to several JSPI events, including
the asynchronous return of a *different*, previously suspended import.
"""

import json
import re
from pathlib import Path

from neural_vm.kernel_driver_trace import _expect, _globals
from neural_vm.kernel_host_replay import recorded_value, sha256, typed_bits

PINS = Path(__file__).resolve().parents[2] / "examples/unkernel/minimal"
ORACLE_FILES = ("events.jsonl", "stdout.log", "initial-memory.bin", "final-memory.bin")
PIN_FILES = ("host-trace-summary.json", "verified-target.json", "neural-evidence.json")
# Only the measured boundaries are stable across profiling runs with and without
# a reference report. File-level hashes also include the reference timings.
BOUNDARIES_SHA256 = "3e9fbaef1fa35b80f4b10dc9e0037ecd61cc007d8b9a0b115e3398216fb95964"


def _fields(event, label, **expected):
    for key, value in expected.items():
        _expect(event[key], value, f"{label} {key}")


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key in evidence JSON")
    return obj


def _records(data, source):
    records = []
    for line_no, line in enumerate(data.splitlines(), start=1):
        try:
            records.append(json.loads(line, object_pairs_hook=_unique))
        except ValueError as exc:
            raise ValueError(f"{source} line {line_no} is not valid trace JSON: {exc}") from exc
    if not records or any(not isinstance(item, dict) for item in records):
        raise ValueError(f"{source} must contain JSON lines of boundary events")
    return records


def _entry_ram(initial, event, pin):
    _fields(event, "initial input", kind="external_input", bytes_hex=pin["input_hex"])
    before, after = event["irq_before"], event["irq_after"]
    start = before["address"]
    _fields(after, "input IRQ", address=start, length=before["length"])
    end = start + before["length"]
    _expect(initial[start:end].hex(), before["hex"], "initial IRQ bytes")
    image = bytearray(initial)
    image[start:end] = bytes.fromhex(after["hex"])
    _expect(len(image), len(initial), "input IRQ size")
    return sha256(image)


def _timeline(journal):
    """Translate pinned Node events into one observable effect per import."""
    for sequence, event in enumerate(journal):
        _expect(event["sequence"], sequence, "journal sequence")
    _fields(journal[1], "boot", kind="export_entry", name="_start", task="boot", arguments=[])
    parked = {}
    active = "boot"
    cursor = 2
    call_id = 0
    action = None
    while cursor < len(journal):
        call = journal[cursor]
        label = f"oracle call {call_id}"
        _fields(call, label, kind="call", call_id=call_id)
        name, args = call["name"], call["arguments"]
        response = journal[cursor + 1]
        cursor += 2
        _fields(response, label, call_id=call_id, task=call["task"])
        dropped = {}
        if name == "wasm_switch_to":
            prev, dest = (arg["i64"] for arg in args[:2])
            fresh, dead = args[2:]
            _fields(call, label, task=prev, parked_tasks=sorted(parked))
            if active != "boot":
                _expect(prev, active, f"{label} active task")
            if prev in parked:
                raise ValueError(f"{label} running task already parked")
            (dropped if dead else parked)[prev] = call_id
            transfer = journal[cursor]
            cursor += 1
            if fresh:
                if dest in parked:
                    dropped[dest] = parked.pop(dest)
                _fields(
                    transfer,
                    label,
                    kind="export_entry",
                    name="ret_from_fork",
                    task=dest,
                    arguments=args[:2],
                )
            else:
                _fields(
                    transfer,
                    label,
                    kind="return",
                    task=dest,
                    call_id=parked.pop(dest),
                    result=args[0],
                    writes=[],
                    **{"async": True},
                )
            active = dest
            action = "switch"
        else:
            _expect(call["task"], active, f"{label} active task")
            if name == "proc_exit":
                dropped = {active: call_id, **parked}
                parked.clear()
                action = "terminate"
            else:
                _fields(response, label, kind="return", **{"async": False})
                action = "return"
        if action != "return":
            _fields(response, label, kind="suspend", parked_tasks=sorted(parked))
            for _ in range(len(dropped)):
                reject = journal[cursor]
                cursor += 1
                _fields(
                    reject,
                    label,
                    kind="reject",
                    error="unkernel stack dropped",
                    call_id=dropped.pop(reject["task"]),
                    **{"async": True},
                )
        yield call, response, action, len(parked), active
        call_id += 1
    if parked or action != "terminate":
        raise ValueError("the oracle must end with proc_exit and no parked contexts")


def _boundary(
    event, label, model, initial_steps, stage, status, steps, calls, parked, pc, exit_result=None
):
    _fields(
        event,
        label,
        stage=stage,
        model_sha256=model,
        initialization_steps=initial_steps,
        phase="entry_ready" if stage in ("initialized", "entry_ready") else "entry",
        guest_status=status,
        guest_transitions=steps,
        host_calls=calls,
        parked_tasks=parked,
        global_pc=pc,
        error=None,
        termination=exit_result["reason"] if exit_result else None,
        exit_result=exit_result,
    )
    if not re.fullmatch("[0-9a-f]{64}", event["ram_sha256"]):
        raise ValueError(f"{label} malformed RAM digest")
    if stage != "after_host" and any(
        field in event for field in ("action", "result", "external_memory_writes", "stdout_hex")
    ):
        raise ValueError(f"{label} unexpected response before host transport")


def _check_globals(before, after, active, label):
    values = before["mutable_globals"]
    _expect(after["mutable_globals"], values, f"{label} globals changed by host")
    _expect(len(values), 2, f"{label} mutable global count")
    for index, value in enumerate(values):
        bits = int(value["bits"])
        if not 0 <= bits < 2**64:
            raise ValueError(f"{label} invalid global bits")
        _expect(value, {"index": index, "kind": "i64", "bits": str(bits)}, f"{label} globals")
    # Linux sets 'current' to the destination *before* entering wasm_switch_to.
    _expect(values[1]["bits"], active, f"{label} current task")


def _effects(call, response, action, signature, before, after, label):
    writes = response.get("writes", [])
    output = b""
    result = None
    if action == "return":
        result = typed_bits(recorded_value(signature["results"][0], response["result"]))
        if call["name"] == "fd_write" and call["arguments"][0] == 1:
            output = b"".join(bytes.fromhex(item["hex"]) for item in call["reads"][1:])
        if call["name"] == "fd_read":
            # Node observes the byte count first. The live provider writes data
            # first, then the disjoint count. Compare the exact provider order.
            writes = [*writes[1:], writes[0]]
    _fields(
        after,
        label,
        action=action,
        result=result,
        external_memory_writes=writes,
        stdout_hex=output.hex(),
    )
    original = {item["address"]: item["hex"] for item in call["writes"]}
    changed = any(not original[w["address"]].startswith(w["hex"]) for w in writes)
    _expect(before["ram_sha256"] != after["ram_sha256"], changed, f"{label} RAM change")
    return output


def _profile(profile, pin, provenance):
    _fields(
        profile,
        "transition counts",
        schema="neural-vm.unkernel-transitions.v1",
        status="passed",
        code_section_sha256=provenance["code_section_sha256"],
        retained_ir_instructions=provenance["retained_ir_instructions"],
    )
    for key in (
        "kernel_sha256",
        "events_sha256",
        "memory_mib",
        "event_count",
        "import_calls",
        "input_hex",
        "stdout_sha256",
        "initial_memory_sha256",
        "final_memory_sha256",
    ):
        _expect(profile[key], pin[key], f"transition counts {key}")
    _expect(len(profile["boundaries"]), pin["import_calls"], "transition boundaries")
    canonical = json.dumps(profile["boundaries"], sort_keys=True, separators=(",", ":"))
    _expect(sha256(canonical.encode()), BOUNDARIES_SHA256, "pinned transition boundaries")


def _compare(events, journal, stdout, entry_ram, pin, target, evidence, provenance, profile):
    model = provenance["model_sha256"]
    initial_steps = evidence["cpu"]["initialization"]["steps"]
    imports = {f["function_index"]: f for f in target["imports"] if f["kind"] == "function"}
    if profile is not None:
        _profile(profile, pin, provenance)
        _expect(profile["initialization_steps"], initial_steps, "transition initialization")
    if len(events) < 4 or len(events) % 2:
        raise ValueError("expected initialization and complete before_host/after_host pairs")
    for event, stage, digest in (
        (events[0], "initialized", pin["initial_memory_sha256"]),
        (events[1], "entry_ready", entry_ram),
    ):
        _boundary(event, stage, model, initial_steps, stage, "returned", initial_steps, 0, 0, 0)
        _expect(event["ram_sha256"], digest, f"{stage} RAM")
        _expect(
            event["mutable_globals"],
            [{"index": i, "kind": "i64", "bits": "0"} for i in range(2)],
            f"{stage} globals",
        )

    calls = list(_timeline(journal))
    _expect(len(calls), pin["import_calls"], "oracle length")
    count = (len(events) - 2) // 2
    if count > len(calls):
        raise ValueError("extra events after shutdown")
    steps = initial_steps
    output, consumed = bytearray(), bytearray()
    parked = switches = fresh = peak = 0
    memory_checks = globals_checks = 2
    fork_pc = profile["export_pcs"]["ret_from_fork"] if profile is not None else None
    boot_task = journal[2]["globals"][1]["value"]["i64"]
    for i, (call, response, action, next_parked, active) in enumerate(calls[:count]):
        label = f"call {i} ({call['name']})"
        before, after = events[2 + 2 * i : 4 + 2 * i]
        current = before["guest_transitions"]
        if type(current) is not int or current <= steps:
            raise ValueError(f"{label} non-increasing guest transitions")
        if profile is not None:
            _fields(
                profile["boundaries"][i],
                label,
                guest_transitions_total=current,
                guest_transitions_since_previous=current - steps,
                **{k: call[k] for k in ("call_id", "sequence", "name", "module", "function_index")},
            )
        steps = current
        index = call["function_index"]
        imported = imports[index]
        signature = imported["signature"]
        _fields(call, label, name=imported["name"], module=imported["module"])
        arguments = [
            typed_bits(recorded_value(kind, arg))
            for kind, arg in zip(signature["parameters"], call["arguments"], strict=True)
        ]
        # Every imported function has a two-instruction wrapper. A new task
        # instead starts at the fixed entry address of ret_from_fork.
        pc = 2 * (index + 1)
        post_pc = pc
        if action == "switch":
            switches += 1
            if call["arguments"][2]:
                fresh += 1
                if fork_pc is None:
                    fork_pc = after["global_pc"]
                    if type(fork_pc) is not int or not (
                        2 * len(imports) < fork_pc <= provenance["retained_ir_instructions"]
                    ):
                        raise ValueError(f"{label} invalid ret_from_fork entry PC")
                post_pc = fork_pc
        terminating = action == "terminate"
        _boundary(
            before, label, model, initial_steps, "before_host", "host_request", steps, i, parked, pc
        )
        _boundary(
            after,
            label,
            model,
            initial_steps,
            "after_host",
            "host_request" if terminating else "running",
            steps,
            i + 1,
            next_parked,
            post_pc,
            pin["result"] if terminating else None,
        )
        _check_globals(before, after, boot_task if active == "boot" else active, label)
        for event, source, side in ((before, call, "pre"), (after, response, "post")):
            _fields(
                event,
                label,
                call_id=i,
                function_index=index,
                module=call["module"],
                name=call["name"],
                signature=signature,
                arguments=arguments,
            )
            if "ram_sha256" in source:
                _expect(event["ram_sha256"], source["ram_sha256"], f"{label} RAM")
            if "globals" in source:
                _globals(event["mutable_globals"], source["globals"], f"{label} globals")
            if profile is not None:
                oracle = profile["boundaries"][i][side]
                _expect(event["ram_sha256"], oracle["ram_sha256"], f"{label} {side} RAM")
                _globals(event["mutable_globals"], oracle["globals"], f"{label} {side} globals")
            memory_checks += int(profile is not None or "ram_sha256" in source)
            globals_checks += int(profile is not None or "globals" in source)
        output.extend(_effects(call, response, action, signature, before, after, label))
        if call["name"] == "fd_read" and call["arguments"][0] == 0:
            for patch in after["external_memory_writes"][:-1]:
                consumed.extend(bytes.fromhex(patch["hex"]))
        parked = next_parked
        peak = max(parked, peak)
    complete = count == len(calls)
    _expect(output.hex(), (stdout if complete else stdout[: len(output)]).hex(), "stdout")
    _expect(
        consumed.hex(),
        pin["input_hex"] if complete else pin["input_hex"][: 2 * len(consumed)],
        "stdin consumed by fd_read",
    )
    if complete:
        _expect(events[-1]["ram_sha256"], pin["final_memory_sha256"], "final RAM")
        memory_checks += int(profile is None and "ram_sha256" not in calls[-1][1])
    return {
        "status": "shutdown_verified" if complete else "prefix_verified",
        "kernel_sha256": pin["kernel_sha256"],
        "model_sha256": model,
        "host_calls": count,
        "oracle_host_calls": len(calls),
        "guest_transitions_at_last_import": steps,
        "transition_counts_checked": count if profile is not None else 0,
        "switches": switches,
        "fresh_entries": fresh,
        "resumed_calls": switches - fresh,
        "maximum_parked_contexts": peak,
        "parked_tasks": parked,
        "stdin_bytes_read": len(consumed),
        "stdin_read_sha256": sha256(consumed),
        "stdout_bytes": len(output),
        "stdout_sha256": sha256(output),
        "memory_hashes_checked": memory_checks,
        "full_global_sets_checked": globals_checks,
        "last_ram_sha256": events[-1]["ram_sha256"],
        "exit_result": events[-1]["exit_result"],
    }


def verify_continuation(
    traces, oracle_dir, provenance, *, transitions=None, require_complete=False
):
    """Verify ordered live trace segments from initialization through the last response."""
    pin, target, evidence = [json.loads((PINS / name).read_bytes()) for name in PIN_FILES]
    data = Path(provenance).read_bytes()
    model = json.loads(data, object_pairs_hook=_unique)
    _expect(pin["status"], "passed", "oracle")
    _expect(
        target["build"]["artifacts"]["output/kernel/vmlinux32.wasm"]["sha256"],
        pin["kernel_sha256"],
        "pinned kernel",
    )
    _fields(
        model,
        "model",
        schema="neural-vm.host-replay-model.v1",
        kernel_sha256=pin["kernel_sha256"],
        code_section_sha256=pin["instrumentation"]["code_section_sha256"],
        model_sha256=evidence["compilation"]["model_sha256"],
        memory_pages=pin["memory_mib"] * 16,
        retained_ir_instructions=evidence["compilation"]["lowered_instructions"],
        function_count=evidence["compilation"]["functions"],
    )
    root = Path(oracle_dir)
    raw_journal = (root / "events.jsonl").read_bytes()
    _expect(sha256(raw_journal), pin["events_sha256"], "pinned journal")
    journal = _records(raw_journal, "oracle")
    _expect(len(journal), pin["event_count"], "oracle event count")
    stdout = (root / "stdout.log").read_bytes()
    _expect(sha256(stdout), pin["stdout_sha256"], "pinned stdout")
    initial = (root / "initial-memory.bin").read_bytes()
    _expect(sha256(initial), pin["initial_memory_sha256"], "pinned initial RAM")
    entry_ram = _entry_ram(initial, journal[0], pin)
    final = root / "final-memory.bin"
    if final.exists():
        _expect(sha256(final.read_bytes()), pin["final_memory_sha256"], "pinned final RAM")

    events, segments = [], []
    for path in traces:
        raw = Path(path).read_bytes()
        segment = _records(raw, path)
        if any("stage" not in event for event in segment):
            raise ValueError(f"{path} lacks boundary records, use the driver's --trace output")
        events.extend(segment)
        segments.append({"sha256": sha256(raw), "events": len(segment)})
    counts = Path(transitions).read_bytes() if transitions is not None else None
    profile = None
    if counts is not None:
        profile = json.loads(counts, object_pairs_hook=_unique)
        if not isinstance(profile, dict):
            raise ValueError("expected a transition counts object")
    report = _compare(
        events,
        journal,
        stdout,
        entry_ram,
        pin,
        target,
        evidence,
        model,
        profile,
    )
    if require_complete and report["status"] != "shutdown_verified":
        raise ValueError("verified prefix ends before shutdown")
    return {
        **report,
        "segments": segments,
        "events_sha256": pin["events_sha256"],
        "provenance_sha256": sha256(data),
        "final_memory_image_present": final.exists(),
        "transitions_sha256": None if counts is None else sha256(counts),
        "boundaries_sha256": None if counts is None else BOUNDARIES_SHA256,
    }
