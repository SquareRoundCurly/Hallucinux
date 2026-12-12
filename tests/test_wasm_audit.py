"""Audit counts decoded instructions and rejects unknown/truncated encodings."""

import hashlib
from collections import Counter

import pytest
import wasmtime

from neural_vm.wasm_audit import (
    NAMES,
    AuditError,
    AuditReader,
    decode_instructions,
    parse_audit_module,
)


def module(source):
    data = bytes(wasmtime.wat2wasm(source))
    wasmtime.Module.validate(wasmtime.Engine(), data)
    return parse_audit_module(data)


def test_names_types_bodies_and_instruction_counts():
    audit = module("""(module
      (import "env" "putchar" (func $putchar (param i32)))
      (func $predicate (export "predicate") (param i32 i32) (result i32)
        local.get 0 i32.const 6 i32.eq local.get 1 i32.const 35 i32.eq i32.and))""")
    assert audit.types == [
        {"parameters": ["i32"], "results": []},
        {"parameters": ["i32", "i32"], "results": ["i32"]},
    ]
    function = audit.functions[0]
    assert function.index == 1 and function.name == "predicate"
    assert function.body_bytes == bytes.fromhex("0020004106462001412346710b")
    assert function.code_bytes == function.body_bytes[1:]
    assert function.locals == []
    assert function.opcode_counts == {
        "local.get": 2,
        "i32.const": 2,
        "i32.eq": 2,
        "i32.and": 1,
        "end": 1,
    }
    report = audit.report()
    assert report["sha256"] == hashlib.sha256(audit.binary).hexdigest()
    assert report["function_count"] == 2 and report["instruction_count"] == 8
    assert report["unsupported_opcode_counts"] == {}


def test_immediate_bytes_do_not_count_as_opcodes():
    # 0x41 (i32.const), 0x0b (end), 0xfc (prefix) occur inside immediates.
    decoded = decode_instructions(bytes.fromhex("41c1001a43fc0b41411a0b"))
    assert [row.name for row in decoded] == ["i32.const", "drop", "f32.const", "drop", "end"]
    assert decoded[0].immediates == (65,)
    assert decoded[2].immediates == ("fc0b4141",)
    assert [row.offset for row in decoded] == [0, 3, 4, 9, 10]


def test_bulk_memory_and_nontrapping_prefix_counts():
    audit = module("""(module (memory 1)
      (data $data "abc")
      (func (param i32)
        i32.const 0 i32.const 0 i32.const 3 memory.init $data data.drop $data
        i32.const 5 i32.const 0 i32.const 3 memory.copy
        i32.const 8 i32.const 42 i32.const 2 memory.fill
        f64.const 1 i32.trunc_sat_f64_u drop))""")
    counts = audit.functions[0].opcode_counts
    assert counts["memory.init"] == counts["data.drop"] == counts["memory.copy"] == 1
    assert counts["memory.fill"] == counts["i32.trunc_sat_f64_u"] == 1
    assert audit.data[0]["flags"] == 1
    decoded = decode_instructions(audit.functions[0].code_bytes)
    assert next(row for row in decoded if row.name == "memory.init").immediates == (0, 0)
    assert next(row for row in decoded if row.name == "memory.copy").opcode == 0xFC0A


def test_imported_memory_tables_globals_and_indirect_calls():
    audit = module("""(module
      (type $signature (func (param i64) (result i64)))
      (import "host" "memory" (memory 2 4))
      (global $counter (mut i64) (i64.const -1))
      (table 2 funcref)
      (func $f (type $signature) local.get 0)
      (elem (i32.const 1) $f)
      (func (export "main") (param i64) (result i64) (local i64)
        global.get $counter local.set 1
        local.get 0 i32.const 1 call_indirect (type $signature)))""")
    assert audit.imports == [
        {
            "module": "host",
            "name": "memory",
            "kind": "memory",
            "minimum": 2,
            "maximum": 4,
            "shared": False,
            "address_bits": 32,
        }
    ]
    assert audit.memories == []
    assert audit.tables[0]["minimum"] == 2
    assert audit.globals[0]["initializer"][0] == {"name": "i64.const", "immediates": (-1,)}
    assert audit.elements[0]["function_indices"] == [0]
    report = audit.report()
    assert report["unsupported_opcode_counts"]["call_indirect"] == 1
    assert "non-i32 function signatures" in report["compatibility_gaps"]
    assert "non-i32 locals" in report["compatibility_gaps"]
    assert (
        "memory outside the fixed unshared 64 KiB defined-memory profile"
        in report["compatibility_gaps"]
    )


def test_memory64_limits_and_memory_instruction_offsets():
    audit = module("""(module (memory i64 1 4)
      (func (param i64) (result i64) local.get 0 i64.load offset=4294967296))""")
    assert audit.memories == [{"minimum": 1, "maximum": 4, "shared": False, "address_bits": 64}]
    load = decode_instructions(audit.functions[0].code_bytes)[1]
    assert load.immediates == (3, 4294967296, 0)


def test_multimemory_memarg_index_consumed_before_offset():
    audit = module("""(module (memory 1) (memory 1)
      (func (result i32) i32.const 0 i32.load 1 offset=13 align=2))""")
    load = decode_instructions(audit.functions[0].code_bytes)[1]
    assert load.immediates == (1, 13, 1)


def test_br_table_and_structured_control_are_consumed():
    audit = module("""(module (func (param i32)
      block block local.get 0 br_table 0 1 1 end end))""")
    decoded = decode_instructions(audit.functions[0].code_bytes)
    branch = next(row for row in decoded if row.name == "br_table")
    assert branch.immediates == ((0, 1), 1)
    assert Counter(row.name for row in decoded)["end"] == 3


def test_global_data_initializer_instructions_are_separate_from_function_counts():
    audit = module(r"""(module (memory 1 1) (global i32 (i32.const 4))
      (data (i32.const 7) "\41\0b\fc") (func))""")
    assert audit.report()["opcode_counts"] == {"end": 1}
    assert audit.data[0]["bytes"] == 3
    assert audit.data[0]["offset"][0]["immediates"] == (7,)


def test_numeric_opcode_table_boundaries():
    assert NAMES[0x67] == "i32.clz"
    assert NAMES[0x7C] == "i64.add"
    assert NAMES[0xA6] == "f64.copysign"
    assert NAMES[0xA7] == "i32.wrap_i64"
    assert NAMES[0xC4] == "i64.extend32_s"
    assert 0xC5 not in NAMES


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\x41",
        b"\x42\x80",
        b"\xfc",
        b"\xfc\x0a\x00",
        b"\x02\x40\x0b",
        b"\x43\x00\x00",
        b"\x0b\x00",
    ],
)
def test_truncated_or_trailing_instruction_data_is_rejected(data):
    with pytest.raises(AuditError):
        decode_instructions(data)


@pytest.mark.parametrize("data", [b"\xfd\x00", b"\xfe\x00", b"\xfb\x00", b"\xfc\x12", b"\xff"])
def test_unknown_encodings_fail_instead_of_skipping(data):
    with pytest.raises(AuditError, match="unsupported"):
        decode_instructions(data)


@pytest.mark.parametrize(
    "data,bits,signed",
    [
        (b"\xff\xff\xff\xff\x10", 32, False),
        (b"\xff\xff\xff\xff\x0f", 32, True),
        (b"\x80\x80\x80\x80\x80", 32, False),
    ],
)
def test_invalid_leb_values_rejected(data, bits, signed):
    with pytest.raises(AuditError, match="LEB128"):
        AuditReader(data).integer(bits, signed=signed)


def test_missing_code_and_duplicate_sections_rejected():
    with pytest.raises(AuditError, match="function and code"):
        parse_audit_module(bytes.fromhex("0061736d0100000001040160000003020100"))
    with pytest.raises(AuditError, match="duplicate"):
        parse_audit_module(bytes.fromhex("0061736d01000000010100010100"))


def test_invalid_function_type_index_rejected():
    with pytest.raises(AuditError, match="type index"):
        parse_audit_module(bytes.fromhex("0061736d01000000030201000a040102000b"))
