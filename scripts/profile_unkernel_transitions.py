"""Count lowered guest transitions at imports in a conventional V8 run of minimal Linux.

Development only. All instrumentation, temporary traces and execution stay outside
the neural VM. The only persisted output is a new, offline comparison report.
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from neural_vm.wasm_audit import AuditReader, decode_instructions, parse_audit_module

ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / "examples/unkernel/minimal/host-trace-summary.json"
TRACE = ROOT / "scripts/trace_unkernel_host.mjs"
COUNTER = "__guest_count"
BLOCK_TYPES = {"i32": 0x7F, "i64": 0x7E, "f32": 0x7D, "f64": 0x7C}
FREE = {"block", "loop", "end"}
SPLIT = FREE | {
    "if",
    "else",
    "br",
    "br_if",
    "br_table",
    "return",
    "unreachable",
    "call",
    "call_indirect",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def leb(value, *, signed=False):
    """Encode a nonnegative vector length/index or signed i64.const operand."""
    if value < (64 if signed else 128):
        return bytes([value])
    return bytes([value & 127 | 128]) + leb(value >> 7, signed=signed)


def vector(payload):
    return leb(len(payload)) + payload


def counted_body(function, results, index):
    if len(results) > 1:
        raise ValueError("the transition counter requires at most one result")

    def bump(n):
        if n:
            # global.get counter, i64.const n, i64.add, global.set counter
            body.extend(b"\x23" + index + b"\x42" + leb(n, signed=True) + b"\x7c\x24" + index)

    code = function.code_bytes
    body = bytearray(function.body_bytes[: -len(code)])  # preserve local declarations
    # A branch to the implicit function label lands on its lowered final return.
    # Give that branch a same-typed target before the final increment. Existing
    # depths still work, while an explicit return bypasses the increment.
    body.extend([0x02, BLOCK_TYPES[results[0]] if results else 0x40])
    ops = decode_instructions(code)
    if ops[-1].name != "end":
        raise ValueError("expected final function end")
    pending = 0
    for i, op in enumerate(ops[:-1]):
        pending += op.name not in FREE
        # Charge before control transfer, including imports that never return.
        # For else, only the taken true arm executes its lowered jump.
        if op.name in SPLIT:
            bump(pending)
            pending = 0
        body.extend(code[op.offset : ops[i + 1].offset])
    bump(pending)
    body.append(0x0B)
    bump(1)
    body.append(0x0B)
    return vector(body)


def instrument(binary):
    """Rewrite a copy of the pinned, single-result module without shifting function indices."""
    module = parse_audit_module(binary)
    if not {6, 7, 10} <= {section["id"] for section in module.sections}:
        raise ValueError("expected existing global, export and code sections")
    if any(item["kind"] == "global" for item in module.imports):
        raise ValueError("unexpected imported global")
    if any(item["name"] == COUNTER for item in module.exports):
        raise ValueError("duplicate counter export")
    index = leb(len(module.globals))
    additions = {
        6: b"\x7e\x01\x42\x00\x0b",  # (global (mut i64) (i64.const 0))
        7: vector(COUNTER.encode()) + b"\x03" + index,
    }
    reader = AuditReader(binary)
    output = bytearray(reader.take(8))
    while reader.position < len(binary):
        section = reader.byte()
        data = reader.take(reader.integer())
        if section in additions:
            header = AuditReader(data)
            size = header.integer()
            data = leb(size + 1) + data[header.position :] + additions[section]
        elif section == 10:
            code_sha256 = sha(data)
            data = leb(len(module.functions)) + b"".join(
                counted_body(f, module.types[f.type_index]["results"], index)
                for f in module.functions
            )
        output.append(section)
        output.extend(vector(data))
    # One final return per defined function and one host.call per imported function.
    sizes = [1 for item in module.imports if item["kind"] == "function"]
    for f in module.functions:
        sizes.append(1 + sum(n for op, n in f.opcode_counts.items() if op not in FREE))
    # PC zero is reserved. The model stores a sentinel after every function.
    export_pcs = {
        row["name"]: 1 + row["index"] + sum(sizes[: row["index"]])
        for row in module.exports
        if row["kind"] == 0
    }
    return bytes(output), code_sha256, sum(sizes), export_pcs


def profiling_script(source, expected_sha256):
    """Adapt only the pinned trace script in a private directory, preserving its journal."""
    if sha(source) != expected_sha256:
        raise ValueError("the host trace script differs from the pinned oracle")
    script = source.decode()
    changes = {
        'resolve(dirname(fileURLToPath(import.meta.url)), "..")': "process.cwd()",
        "debugExports(bytes)": "debugExports(readFileSync(`${output}/counted.wasm`))",
        "function append(event) {": "const counters = [], states = [];\nfunction append(event) {\n"
        f"  counters.push(k.exports.{COUNTER}.value.toString());\n"
        '  if (event.kind === "call" || events.at(-1)?.kind === "call")\n'
        "    states[sequence] = { globals: globals(k), "
        "ram_sha256: sha(Buffer.from(k.memory.buffer)) };",
        "const report = {": "const report = { counters, states,",
        # 3,088 full memory digests can take longer than the ordinary host timeout.
        'reason: "trace timeout" }), 15000)': 'reason: "trace timeout" }), 180000)',
        "two added mutable-global exports; all other sections unchanged": (
            "instrumented guest transition counter and debug exports"
        ),
    }
    for original, replacement in changes.items():
        if script.count(original) != 1:
            raise ValueError(f"expected a unique oracle hook for {original!r}")
        script = script.replace(original, replacement)
    return script


def boundaries(events, counters):
    """Map independent guest counters and completion events to live driver request totals."""
    if not events or events[0]["kind"] != "external_input":
        raise ValueError("expected the post-initialization input event")
    previous = raw = counters[0]
    extra = 0
    calls = []
    for i, (event, count) in enumerate(zip(events, counters, strict=True)):
        if event["sequence"] != i or type(count) is not int or count < raw or count < 0:
            raise ValueError(f"invalid journal order or counter at event {i}")
        raw = count
        if event["kind"] == "return":
            # The next guest step pops the import frame. Suspended imports pay
            # this only on actual resumption. Discarded contexts never pay it.
            extra += 1
        elif event["kind"] == "call":
            if event["call_id"] != len(calls):
                raise ValueError(f"invalid host call order at event {i}")
            extra += 1  # host.call in the import stub, after the caller's call
            total = raw + extra
            calls.append(
                {
                    **{
                        k: event[k]
                        for k in ("sequence", "call_id", "function_index", "module", "name")
                    },
                    "defined_transitions": raw,
                    "host_stub_transitions": extra,
                    "guest_transitions_total": total,
                    "guest_transitions_since_previous": total - previous,
                }
            )
            previous = total
    return calls


def attach_states(events, calls, states):
    """Keep the request and its immediate host action together across task switches."""
    for call in calls:
        i = call["sequence"]
        response = events[i + 1]
        if response["kind"] not in ("return", "suspend") or response["call_id"] != call["call_id"]:
            raise ValueError(f"unpaired response at event {i + 1}")
        for key, j in (("pre", i), ("post", i + 1)):
            state = states[j]
            if not state or len(state["globals"]) != 2 or len(state["ram_sha256"]) != 64:
                raise ValueError(f"missing state at event {j}")
            if "globals" in events[j] and any(events[j][k] != state[k] for k in state):
                raise ValueError(f"state differs from first-console recording at event {j}")
            call[key] = state


def milestones(events, calls, stdout):
    # Complete lines distinguish guest results from command echoes. An output
    # line or token can span multiple fd_write requests.
    targets = {
        "rootfs": b"VFS: Finished mounting rootfs on nullfs",
        "init_request": b"Run /init as init process",
        "init_marker": b"\r\nNEURAL_LINUX_INIT",
        "first_prompt": b"\r\nneural-linux# ",
        "uname": b"\r\nLinux neural-linux ",
        "workspace_read": b"\r\nWORKSPACE_PERSIST_OK\r\n",
        "arithmetic": b"\r\n42\r\n",
        "child_shell": b"\r\nCHILD_EXEC_OK\r\n",
        "power_down": b"reboot: Power down",
    }
    seen = {}
    output = bytearray()
    for call in calls:
        event = events[call["sequence"]]
        marker = {k: call[k] for k in ("call_id", "guest_transitions_total")}
        if call["name"] == "wasm_switch_to":
            seen.setdefault("first_switch", marker)
        elif call["name"] == "proc_exit":
            seen["proc_exit"] = marker
        elif call["name"] == "fd_write" and event["arguments"][0] == 1:
            for item in event["reads"][1:]:
                output.extend(bytes.fromhex(item["hex"]))
            if output:
                seen.setdefault("first_console", marker)
            for name, token in targets.items():
                if token in output:
                    seen.setdefault(name, marker)
    if output != stdout or not (targets.keys() | {"first_switch", "proc_exit"}) <= seen.keys():
        raise ValueError("journal stdout or expected milestones differ")
    return seen


def verify_reference(report, reference):
    if reference["status"] != "first_console_verified":
        raise ValueError("reference did not verify first console")
    for field in ("kernel_sha256", "code_section_sha256", "retained_ir_instructions"):
        if reference[field] != report[field]:
            raise ValueError(f"reference differs in {field}")
    expected = report["milestones"]["first_console"]["call_id"] + 1
    if (
        len(reference["boundaries"]) != expected
        or reference["initialization"]["guest_transitions"] != report["initialization_steps"]
    ):
        raise ValueError("reference prefix extent or initialization differs")
    for i, row in enumerate(reference["boundaries"]):
        for field in (
            "call_id",
            "name",
            "module",
            "function_index",
            "guest_transitions_total",
            "guest_transitions_since_previous",
        ):
            if row[field] != report["boundaries"][i][field]:
                raise ValueError(f"reference call {i} differs in {field}")
    return expected


def profile(build, directory):
    pin = json.loads(PIN.read_bytes())
    binary = (build / "output/kernel/vmlinux32.wasm").read_bytes()
    if sha(binary) != pin["kernel_sha256"]:
        raise ValueError("unexpected kernel SHA-256")
    counted, code_sha256, retained, export_pcs = instrument(binary)
    if code_sha256 != pin["instrumentation"]["code_section_sha256"] or retained != 805379:
        raise ValueError("unexpected original code section or static instruction count")
    (directory / "counted.wasm").write_bytes(counted)
    script = directory / "profile.mjs"
    script.write_text(profiling_script(TRACE.read_bytes(), pin["trace_script_sha256"]))
    subprocess.run(
        ["node", script, "--build-root", build, "--output", directory],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    run = json.loads((directory / "report.json").read_bytes())
    # Bind the original unmodified ABI observations, including the complete
    # journal hash (independent of the separate counter samples).
    for field in (
        "status",
        "kernel_sha256",
        "host_source_commit",
        "host_source_manifest_sha256",
        "memory_mib",
        "input_hex",
        "providers",
        "task_lifecycle",
        "result",
        "first_console",
        "event_count",
        "import_calls",
        "events_sha256",
        "stdout_sha256",
        "initial_memory_sha256",
        "final_memory_sha256",
    ):
        if run[field] != pin[field]:
            raise ValueError(f"instrumentation changed the pinned host observation {field}")
    journal = (directory / "events.jsonl").read_bytes()
    if sha(journal) != pin["events_sha256"]:
        raise ValueError("unexpected event journal")
    events = [json.loads(line) for line in journal.splitlines()]
    counters = [int(value) for value in run["counters"]]
    calls = boundaries(events, counters)
    attach_states(events, calls, run["states"])
    if len(calls) != pin["import_calls"] or calls[-1]["name"] != "proc_exit":
        raise ValueError("incomplete host calls")
    return {
        "schema": "neural-vm.unkernel-transitions.v1",
        "status": "passed",
        "execution": "Conventional V8 instrumentation only. Estimated guest steps at imports.",
        **{
            key: pin[key]
            for key in (
                "kernel_sha256",
                "host_source_commit",
                "trace_script_sha256",
                "memory_mib",
                "input_hex",
                "events_sha256",
                "event_count",
                "stdout_sha256",
                "initial_memory_sha256",
                "final_memory_sha256",
                "import_calls",
            )
        },
        "node": run["node"],
        "code_section_sha256": code_sha256,
        "retained_ir_instructions": retained,
        "export_pcs": export_pcs,
        "profiling_script_sha256": run["trace_script_sha256"],
        "instrumented_sha256": run["instrumentation"]["instrumented_sha256"],
        "initialization_steps": counters[0],
        "milestones": milestones(events, calls, (directory / "stdout.log").read_bytes()),
        "boundaries": calls,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-root", type=Path, default=ROOT / "artifacts/unkernel/minimal-build"
    )
    parser.add_argument("--reference", type=Path, help="check the first-console IR replay report")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/unkernel/transition-counts.json"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file to preserve existing evidence")
    with tempfile.TemporaryDirectory(prefix="unkernel-counter-") as directory:
        report = profile(args.build_root.resolve(), Path(directory))
    if args.reference:
        data = args.reference.read_bytes()
        report["reference_calls_checked"] = verify_reference(report, json.loads(data))
        report["reference_sha256"] = sha(data)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "boundaries"}, indent=2))


if __name__ == "__main__":
    main()
