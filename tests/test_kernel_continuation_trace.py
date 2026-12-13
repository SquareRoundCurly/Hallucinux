"""Synthetic evidence only. No Wasm engine, driver or model is needed."""

import hashlib
import json

import pytest

from neural_vm import kernel_continuation_trace as verifier


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _lines(rows):
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


def _patch(address, data):
    return {"address": address, "length": len(data), "hex": data.hex()}


def _wide(value):
    return {"i64": str(value)}


def _word(kind, value):
    return {"kind": kind, "bits": str(value)}


def _globals(stack, task):
    return [{"index": n, **_word("i64", v)} for n, v in enumerate([stack, task])]


@pytest.fixture
def sample(tmp_path, monkeypatch):
    """A boot task creates a child, resumes, reads one byte, forks and exits."""
    target = json.loads((verifier.PINS / "verified-target.json").read_bytes())
    imports = {f["name"]: f for f in target["imports"] if f["kind"] == "function"}
    evidence = json.loads((verifier.PINS / "neural-evidence.json").read_bytes())
    compilation = evidence["compilation"]
    steps = evidence["cpu"]["initialization"]["steps"]
    model = compilation["model_sha256"]
    provenance = {
        "schema": "neural-vm.host-replay-model.v1",
        "kernel_sha256": compilation["kernel_sha256"],
        "code_section_sha256": compilation["code_section_sha256"],
        "memory_pages": 16,
        "model_sha256": model,
        "retained_ir_instructions": compilation["lowered_instructions"],
        "function_count": compilation["functions"],
    }
    initial = bytes(128)
    entry = b"\x02" + initial[1:]
    first = entry[:4] + b"\x01" + entry[5:]
    final = first[:8] + b"Q" + first[9:]
    halt = {"code": 0, "kind": "halt", "reason": "halt"}
    journal = [
        dict(
            kind="external_input",
            bytes_hex="51",
            irq_before=_patch(0, initial[:4]),
            irq_after=_patch(0, entry[:4]),
        ),
        dict(kind="export_entry", name="_start", task="boot", arguments=[]),
    ]
    events = [
        dict(
            stage=stage,
            model_sha256=model,
            phase="entry_ready",
            guest_transitions=steps,
            initialization_steps=steps,
            host_calls=0,
            parked_tasks=0,
            global_pc=0,
            guest_status="returned",
            error=None,
            termination=None,
            exit_result=None,
            ram_sha256=_sha(ram),
            mutable_globals=_globals(0, 0),
        )
        for stage, ram in (("initialized", initial), ("entry_ready", entry))
    ]
    boundaries = []
    parked = []
    count = _patch(4, first[4:8])
    data = _patch(8, b"Q")
    for i, (name, args, current, action, next_parked, pre, post) in enumerate(
        [
            ("fd_write", [1, 16, 1, 4], 1, "return", [], entry, first),
            ("wasm_switch_to", [1, 2, 1, 0], 2, "switch", ["1"], first, first),
            ("wasm_switch_to", [2, 1, 0, 1], 1, "switch", [], first, first),
            ("fd_read", [0, 16, 1, 4], 1, "return", [], first, final),
            ("wasm_switch_to", [1, 3, 1, 0], 3, "switch", ["1"], final, final),
            ("proc_exit", [0], 3, "terminate", [], final, final),
        ]
    ):
        steps += 19
        imported = imports[name]
        signature = imported["signature"]
        kinds = signature["parameters"]
        task = ["boot", "1", "2", "1", "1", "3"][i]
        identity = {k: imported[k] for k in ("name", "module", "function_index")}
        identity["call_id"] = i
        pc = 2 * (imported["function_index"] + 1)
        values = [{"index": 0, "value": _wide(32)}, {"index": 1, "value": _wide(current)}]
        boundary = dict(
            **identity,
            sequence=len(journal),
            guest_transitions_total=steps,
            guest_transitions_since_previous=19,
            pre=dict(globals=values, ram_sha256=_sha(pre)),
            post=dict(globals=values, ram_sha256=_sha(post)),
        )
        boundaries.append(boundary)
        call = dict(
            **identity,
            kind="call",
            task=task,
            writes=[],
            arguments=[_wide(v) if k == "i64" else v for k, v in zip(kinds, args, strict=True)],
        )
        journal.append(call)
        writes = []
        if action == "return":
            if name == "fd_write":
                call.update(
                    reads=[_patch(16, bytes(8)), _patch(32, b"A")],
                    writes=[_patch(4, bytes(4))],
                    **boundary["pre"],
                )
                writes = [count]
            else:
                call.update(writes=[count, _patch(8, b"\0")])
                writes = [data, count]
            journal.append(
                {
                    "kind": "return",
                    "call_id": i,
                    "task": task,
                    "async": False,
                    "result": 0,
                    "writes": list(reversed(writes)),
                }
            )
        else:
            journal.append(dict(kind="suspend", call_id=i, task=task, parked_tasks=next_parked))
            if action == "switch":
                call["parked_tasks"] = parked
                if args[2]:
                    journal.append(
                        dict(
                            kind="export_entry",
                            task=str(current),
                            name="ret_from_fork",
                            arguments=call["arguments"][:2],
                        )
                    )
                else:
                    journal.append(
                        {
                            "kind": "return",
                            "task": "1",
                            "call_id": 1,
                            "async": True,
                            "result": _wide(2),
                            "writes": [],
                        }
                    )
            for dropped, owner in {2: [(2, "2")], 5: [(5, "3"), (4, "1")]}.get(i, []):
                journal.append(
                    {
                        "kind": "reject",
                        "task": owner,
                        "call_id": dropped,
                        "async": True,
                        "error": "unkernel stack dropped",
                    }
                )
        before = dict(
            **identity,
            model_sha256=model,
            phase="entry",
            guest_transitions=steps,
            initialization_steps=events[0]["initialization_steps"],
            stage="before_host",
            signature=signature,
            host_calls=i,
            parked_tasks=len(parked),
            global_pc=pc,
            guest_status="host_request",
            error=None,
            termination=None,
            exit_result=None,
            ram_sha256=_sha(pre),
            mutable_globals=_globals(32, current),
            arguments=[_word(k, v) for k, v in zip(kinds, args, strict=True)],
        )
        after = dict(
            before,
            stage="after_host",
            host_calls=i + 1,
            parked_tasks=len(next_parked),
            global_pc=8093 if i in (1, 4) else pc,
            guest_status="running",
            action=action,
            result=_word("i32", 0) if action == "return" else None,
            external_memory_writes=writes,
            stdout_hex="41" if i == 0 else "",
            ram_sha256=_sha(post),
        )
        if action == "terminate":
            after.update(termination="halt", exit_result=halt, guest_status="host_request")
        events.extend([before, after])
        parked = next_parked
    for seq, row in enumerate(journal):
        row["sequence"] = seq
    pin = dict(
        status="passed",
        kernel_sha256=compilation["kernel_sha256"],
        memory_mib=1,
        instrumentation=dict(code_section_sha256=compilation["code_section_sha256"]),
        input_hex="51",
        initial_memory_sha256=_sha(initial),
        final_memory_sha256=_sha(final),
        events_sha256=_sha(_lines(journal)),
        stdout_sha256=_sha(b"A"),
        import_calls=6,
        event_count=len(journal),
        result=halt,
    )
    profile = dict(
        pin,
        schema="neural-vm.unkernel-transitions.v1",
        boundaries=boundaries,
        initialization_steps=events[0]["initialization_steps"],
        code_section_sha256=compilation["code_section_sha256"],
        retained_ir_instructions=compilation["lowered_instructions"],
        export_pcs={"ret_from_fork": 8093},
    )
    for key, value in [
        ("host-trace-summary", pin),
        ("neural-evidence", evidence),
        ("verified-target", target),
        ("model", provenance),
        ("steps", profile),
    ]:
        (tmp_path / f"{key}.json").write_text(json.dumps(value))
    for key, value in [
        ("events.jsonl", _lines(journal)),
        ("stdout.log", b"A"),
        ("initial-memory.bin", initial),
        ("final-memory.bin", final),
    ]:
        (tmp_path / key).write_bytes(value)
    monkeypatch.setattr(verifier, "PINS", tmp_path)
    canonical = json.dumps(boundaries, sort_keys=True, separators=(",", ":")).encode()
    monkeypatch.setattr(verifier, "BOUNDARIES_SHA256", _sha(canonical))
    return events


def _verify(root, *segments, profile=True, complete=False):
    paths = []
    for i, rows in enumerate(segments):
        path = root / f"part{i}.jsonl"
        path.write_bytes(_lines(rows))
        paths.append(path)
    return verifier.verify_continuation(
        paths,
        root,
        root / "model.json",
        transitions=root / "steps.json" if profile else None,
        require_complete=complete,
    )


def test_ordered_slices_verify_real_suspension_order(sample, tmp_path):
    report = _verify(tmp_path, sample[:4], sample[4:6], sample[6:], complete=True)
    assert report["status"] == "shutdown_verified"
    assert report["switches"] == 3 and report["resumed_calls"] == 1
    assert report["fresh_entries"] == 2 and report["parked_tasks"] == 0
    assert report["memory_hashes_checked"] == report["full_global_sets_checked"] == len(sample)
    assert report["stdout_sha256"] == _sha(b"A")
    assert report["stdin_read_sha256"] == _sha(b"Q")
    assert report["exit_result"]["code"] == 0
    assert report["transition_counts_checked"] == 6
    assert [s["events"] for s in report["segments"]] == [4, 2, 8]


def test_abi_only_prefix_never_claims_full_coverage(sample, tmp_path):
    report = _verify(tmp_path, sample[:6], profile=False)
    assert report["status"] == "prefix_verified"
    assert report["exit_result"] is None and report["parked_tasks"] == 1
    assert report["memory_hashes_checked"] == report["full_global_sets_checked"] == 3
    assert report["transition_counts_checked"] == 0
    with pytest.raises(ValueError, match="before shutdown"):
        _verify(tmp_path, sample[:6], complete=True)


def test_gaps_duplicates_incomplete_responses_and_progress_are_rejected(sample, tmp_path):
    for parts in (
        (sample[:4], sample[6:]),
        (sample[:6], sample[4:]),
        (sample[:-1],),
        (sample, sample[-2:]),
        (sample[:4], [{"kind": "host"}]),
        ([],),
    ):
        with pytest.raises(ValueError):
            _verify(tmp_path, *parts)


@pytest.mark.parametrize(
    ("i", "key", "value"),
    [
        (0, "model_sha256", "0" * 64),
        (1, "ram_sha256", "0" * 64),
        (2, "host_calls", False),
        (2, "stdout_hex", "41"),
        (3, "stdout_hex", "00"),
        (3, "result", None),
        (4, "arguments", []),
        (5, "global_pc", 2),
        (5, "parked_tasks", 0),
        (6, "signature", {}),
        (7, "action", "return"),
        (7, "result", _word("i64", 2)),
        (9, "external_memory_writes", []),
        (10, "guest_transitions", 99),
        (11, "mutable_globals", _globals(32, 2)),
        (12, "error", "bad"),
        (13, "exit_result", None),
    ],
)
def test_tampered_boundary_fails(sample, tmp_path, i, key, value):
    sample[i][key] = value
    with pytest.raises(ValueError):
        _verify(tmp_path, sample)


def test_independent_late_ram_and_globals_checked(sample, tmp_path):
    for row in sample[6:8]:
        row["ram_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="pre RAM"):
        _verify(tmp_path, sample)
    for row in sample[4:6]:
        row["mutable_globals"] = _globals(123, 2)
    with pytest.raises(ValueError, match="pre globals"):
        _verify(tmp_path, sample)


def test_final_digest_required_without_optional_file(sample, tmp_path):
    (tmp_path / "final-memory.bin").unlink()
    report = _verify(tmp_path, sample, profile=False)
    assert report["final_memory_image_present"] is False
    for row in sample[-2:]:
        row["ram_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="final RAM"):
        _verify(tmp_path, sample, profile=False)


@pytest.mark.parametrize("filename", verifier.ORACLE_FILES)
def test_pinned_oracle_bytes_required(sample, tmp_path, filename):
    with (tmp_path / filename).open("ab") as stream:
        stream.write(b"!")
    with pytest.raises(ValueError, match="pinned"):
        _verify(tmp_path, sample)


def test_suspended_import_returns_later_switching_task_identity(sample, tmp_path):
    journal = list(map(json.loads, (tmp_path / "events.jsonl").read_bytes().splitlines()))
    resumed = next(e for e in journal if e["kind"] == "return" and e["async"])
    resumed["result"] = _wide(1)
    with pytest.raises(ValueError, match="result"):
        list(verifier._timeline(journal))


def test_corrupt_or_null_profile_cannot_weaken_checks(sample, tmp_path):
    profile = tmp_path / "steps.json"
    tampered = json.loads(profile.read_bytes())
    tampered["boundaries"][-1]["post"]["ram_sha256"] = "0" * 64
    profile.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="pinned transition boundaries"):
        _verify(tmp_path, sample[:4])
    profile.write_text("null")
    with pytest.raises(ValueError, match="transition counts object"):
        _verify(tmp_path, sample)


def test_duplicate_json_keys_rejected(sample, tmp_path):
    segment = tmp_path / "duplicate.jsonl"
    segment.write_bytes(_lines(sample).replace(b'{"stage":', b'{"stage":"bad","stage":', 1))
    with pytest.raises(ValueError, match="duplicate key"):
        verifier.verify_continuation([segment], tmp_path, tmp_path / "model.json")
