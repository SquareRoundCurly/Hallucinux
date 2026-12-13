"""Offline cross-checks for the first live console write. No model is executed here."""

import hashlib
import json
from pathlib import Path

from neural_vm.kernel_host_replay import recorded_value, typed_bits


def _expect(actual, expected, field):
    # JSON's booleans and floating-point representations must not pass as integers.
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"{field} differs from the independent recording")


def _globals(items, recorded, field):
    _expect(len(items), len(recorded), field)
    for observed, source in zip(items, recorded, strict=True):
        value = recorded_value(observed["kind"], source["value"])
        _expect(observed, {"index": source["index"], **typed_bits(value)}, field)


def compare_events(events, recording, reference, provenance):
    """Match the conventional ABI recording plus an independent IR step profile."""
    _expect(recording["schema"], "neural-vm.host-replay.v1", "recording schema")
    _expect(reference["schema"], "neural-vm.reference-host-replay-report.v1", "reference schema")
    _expect(reference["status"], "first_console_verified", "reference execution")
    _expect(provenance["schema"], "neural-vm.host-replay-model.v1", "model provenance")
    for item in (reference, provenance):
        _expect(item["kernel_sha256"], recording["kernel_sha256"], "kernel identity")
        _expect(
            item["code_section_sha256"],
            recording["instrumentation"]["code_section_sha256"],
            "code identity",
        )
        _expect(item["memory_pages"], recording["memory_mib"] * 16, "guest pages")
    for key in ("function_count", "retained_ir_instructions"):
        _expect(provenance[key], reference[key], key)
    calls = recording["calls"]
    console = recording["first_console"]
    if not calls or not bytes.fromhex(console["bytes_hex"]):
        raise ValueError("the recording must contain a first console write")
    _expect(len(reference["boundaries"]), len(calls), "reference call count")
    _expect(console["call_id"], len(calls) - 1, "first console index")
    _expect(len(events), 2 + 2 * len(calls), "live event count")
    _expect(reference["stdout_hex"], console["bytes_hex"], "reference console")
    initial_steps = reference["initialization"]["guest_transitions"]
    for i, event in enumerate(events):
        _expect(event["model_sha256"], provenance["model_sha256"], f"event {i} model")
        _expect(event["initialization_steps"], initial_steps, f"event {i} initialization steps")
        _expect(event["host_calls"], max(0, (i - 1) // 2), f"event {i} host call count")
        for key in ("error", "termination", "exit_result"):
            _expect(event[key], None, f"event {i} {key}")
    for event, stage, digest in (
        (events[0], "initialized", recording["initialization"]["image_sha256"]),
        (events[1], "entry_ready", reference["external_initialization"]["ram_sha256"]),
    ):
        _expect(event["stage"], stage, "initialization stage")
        _expect(event["guest_status"], "returned", f"{stage} status")
        _expect(event["phase"], "entry_ready", f"{stage} phase")
        _expect(event["guest_transitions"], initial_steps, f"{stage} transitions")
        _expect(event["ram_sha256"], digest, f"{stage} RAM")
        _expect(
            event["mutable_globals"],
            reference["initialization"]["mutable_globals"],
            f"{stage} globals",
        )
        _globals(event["mutable_globals"], recording["initialization"]["mutable_globals"], stage)
    for i, (record, boundary) in enumerate(zip(calls, reference["boundaries"], strict=True)):
        before, after = events[2 + 2 * i : 4 + 2 * i]
        _expect(record["call_id"], i, "recording order")
        _expect(boundary["call_id"], i, "reference order")
        args = [
            typed_bits(recorded_value(kind, value))
            for kind, value in zip(
                record["signature"]["parameters"], record["arguments"], strict=True
            )
        ]
        _expect(boundary["pre"]["arguments"], args, f"call {i} reference arguments")
        results = record["signature"]["results"]
        response = typed_bits(recorded_value(results[0], record["result"])) if results else None
        _expect(boundary["post"]["result"], response, f"call {i} reference result")
        for event, side, stage, status in (
            (before, "pre", "before_host", "host_request"),
            (after, "post", "after_host", "running"),
        ):
            label = f"call {i} {side}"
            _expect(event["stage"], stage, f"{label} stage")
            _expect(event["phase"], "entry", f"{label} phase")
            _expect(event["guest_status"], status, f"{label} status")
            _expect(
                event["guest_transitions"],
                boundary["guest_transitions_total"],
                f"{label} guest transitions",
            )
            for key in ("call_id", "module", "name", "function_index", "signature"):
                _expect(event[key], record[key], f"{label} {key}")
            _expect(event["arguments"], boundary["pre"]["arguments"], f"{label} arguments")
            _expect(event["ram_sha256"], record[f"{side}_ram_sha256"], f"{label} RAM")
            _expect(event["mutable_globals"], boundary[side]["mutable_globals"], f"{label} globals")
            _globals(event["mutable_globals"], record[f"{side}_globals"], f"{label} globals")
        _expect(after["action"], "return", f"call {i} action")
        _expect(after["result"], boundary["post"]["result"], f"call {i} result")
        _expect(
            after["external_memory_writes"],
            record["external_memory_writes"],
            f"call {i} external patches",
        )
        _expect(
            after["stdout_hex"],
            console["bytes_hex"] if i == console["call_id"] else "",
            f"call {i} stdout",
        )
    _expect(calls[-1]["name"], "fd_write", "console import")
    _expect(
        events[-1]["guest_transitions"],
        reference["counts"]["guest_transitions"],
        "guest step total",
    )
    return {
        "status": "first_console_verified",
        "kernel_sha256": provenance["kernel_sha256"],
        "model_sha256": provenance["model_sha256"],
        "guest_transitions": events[-1]["guest_transitions"],
        "host_calls": len(calls),
        "memory_hashes_checked": len(events),
        "stdout_hex": events[-1]["stdout_hex"],
        "post_ram_sha256": events[-1]["ram_sha256"],
    }


def verify_trace(trace, recording, reference, provenance):
    data = {
        label: Path(path).read_bytes()
        for label, path in (
            ("trace", trace),
            ("recording", recording),
            ("reference", reference),
            ("provenance", provenance),
        )
    }
    hashes = {key + "_sha256": hashlib.sha256(value).hexdigest() for key, value in data.items()}
    oracle = json.loads(data["reference"])
    _expect(oracle["recording_sha256"], hashes["recording_sha256"], "recording identity")
    report = compare_events(
        [json.loads(line) for line in data["trace"].splitlines()],
        json.loads(data["recording"]),
        oracle,
        json.loads(data["provenance"]),
    )
    return {**report, **hashes}
