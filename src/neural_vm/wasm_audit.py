"""Read-only instruction and module inventory, separate from the neural frontend.

This decoder counts instructions by consuming their immediates, never by scanning
raw opcode bytes. It covers the scalar core, bulk memory, basic references and
tail calls used by this experiment. Unknown encodings fail closed; this is not a
general Wasm validator. Validate audited artifacts with an independent engine.
Encoding reference: https://webassembly.github.io/spec/core/binary/instructions.html
"""

import hashlib
from collections import Counter
from dataclasses import dataclass

from neural_vm.wasm_binary import (
    INDEX_IMMEDIATE,
    MAX_ITEMS,
    MEMORY_ACCESS_ALIGNMENT,
    MEMORY_QUERIES,
    NO_IMMEDIATE,
)


class AuditError(ValueError):
    """Malformed input or an encoding this audit cannot safely consume."""


class AuditReader:
    def __init__(self, data: bytes):
        self.data = data
        self.position = 0

    def take(self, size):
        if size < 0 or self.position + size > len(self.data):
            raise AuditError("truncated Wasm data")
        start = self.position
        self.position += size
        return self.data[start : self.position]

    def byte(self):
        return self.take(1)[0]

    def integer(self, bits=32, *, signed=False):
        result = 0
        for index in range((bits + 6) // 7):
            byte = self.byte()
            result |= (byte & 127) << (index * 7)
            if not byte & 128:
                if signed and byte & 64:
                    result -= 1 << ((index + 1) * 7)
                lower, upper = (-(1 << (bits - 1)), 1 << (bits - 1)) if signed else (0, 1 << bits)
                if not lower <= result < upper:
                    raise AuditError(
                        f"LEB128 value exceeds {'signed' if signed else 'unsigned'} {bits}"
                    )
                return result
        raise AuditError("LEB128 value is too long")

    def count(self):
        count = self.integer()
        if count > len(self.data):
            raise AuditError("vector count exceeds enclosing data length")
        return count

    def name(self):
        try:
            return self.take(self.integer()).decode("utf-8")
        except UnicodeDecodeError as error:
            raise AuditError("invalid UTF-8 name") from error

    def end(self, context="section"):
        if self.position != len(self.data):
            raise AuditError(f"trailing bytes in {context}")


VALUE_TYPES = {
    0x7F: "i32",
    0x7E: "i64",
    0x7D: "f32",
    0x7C: "f64",
    0x7B: "v128",
    0x70: "funcref",
    0x6F: "externref",
}


def _value_type(reader):
    code = reader.byte()
    if code not in VALUE_TYPES:
        raise AuditError(f"unsupported value type 0x{code:02x}")
    return VALUE_TYPES[code]


NAMES = {
    0x00: "unreachable",
    0x01: "nop",
    0x02: "block",
    0x03: "loop",
    0x04: "if",
    0x05: "else",
    0x06: "try",
    0x07: "catch",
    0x08: "throw",
    0x09: "rethrow",
    0x0B: "end",
    0x0C: "br",
    0x0D: "br_if",
    0x0E: "br_table",
    0x0F: "return",
    0x10: "call",
    0x11: "call_indirect",
    0x12: "return_call",
    0x13: "return_call_indirect",
    0x14: "call_ref",
    0x15: "return_call_ref",
    0x18: "delegate",
    0x19: "catch_all",
    0x1A: "drop",
    0x1B: "select",
    0x1C: "select_typed",
    0x20: "local.get",
    0x21: "local.set",
    0x22: "local.tee",
    0x23: "global.get",
    0x24: "global.set",
    0x25: "table.get",
    0x26: "table.set",
    0x3F: "memory.size",
    0x40: "memory.grow",
    0x41: "i32.const",
    0x42: "i64.const",
    0x43: "f32.const",
    0x44: "f64.const",
    0xD0: "ref.null",
    0xD1: "ref.is_null",
    0xD2: "ref.func",
    0xD3: "ref.eq",
    0xD4: "ref.as_non_null",
    0xD5: "br_on_null",
    0xD6: "br_on_non_null",
}
for _opcode, _name in enumerate(
    "i32.load i64.load f32.load f64.load i32.load8_s i32.load8_u i32.load16_s "
    "i32.load16_u i64.load8_s i64.load8_u i64.load16_s i64.load16_u i64.load32_s "
    "i64.load32_u i32.store i64.store f32.store f64.store i32.store8 i32.store16 "
    "i64.store8 i64.store16 i64.store32".split(),
    0x28,
):
    NAMES[_opcode] = _name
for _opcode, _name in enumerate(
    "i32.eqz i32.eq i32.ne i32.lt_s i32.lt_u i32.gt_s i32.gt_u i32.le_s i32.le_u "
    "i32.ge_s i32.ge_u i64.eqz i64.eq i64.ne i64.lt_s i64.lt_u i64.gt_s i64.gt_u "
    "i64.le_s i64.le_u i64.ge_s i64.ge_u f32.eq f32.ne f32.lt f32.gt f32.le f32.ge "
    "f64.eq f64.ne f64.lt f64.gt f64.le f64.ge i32.clz i32.ctz i32.popcnt i32.add "
    "i32.sub i32.mul i32.div_s i32.div_u i32.rem_s i32.rem_u i32.and i32.or i32.xor "
    "i32.shl i32.shr_s i32.shr_u i32.rotl i32.rotr i64.clz i64.ctz i64.popcnt "
    "i64.add i64.sub i64.mul i64.div_s i64.div_u i64.rem_s i64.rem_u i64.and i64.or "
    "i64.xor i64.shl i64.shr_s i64.shr_u i64.rotl i64.rotr f32.abs f32.neg f32.ceil "
    "f32.floor f32.trunc f32.nearest f32.sqrt f32.add f32.sub f32.mul f32.div f32.min "
    "f32.max f32.copysign f64.abs f64.neg f64.ceil f64.floor f64.trunc f64.nearest "
    "f64.sqrt f64.add f64.sub f64.mul f64.div f64.min f64.max f64.copysign "
    "i32.wrap_i64 i32.trunc_f32_s i32.trunc_f32_u i32.trunc_f64_s i32.trunc_f64_u "
    "i64.extend_i32_s i64.extend_i32_u i64.trunc_f32_s i64.trunc_f32_u "
    "i64.trunc_f64_s i64.trunc_f64_u f32.convert_i32_s f32.convert_i32_u "
    "f32.convert_i64_s f32.convert_i64_u f32.demote_f64 f64.convert_i32_s "
    "f64.convert_i32_u f64.convert_i64_s f64.convert_i64_u f64.promote_f32 "
    "i32.reinterpret_f32 i64.reinterpret_f64 f32.reinterpret_i32 f64.reinterpret_i64 "
    "i32.extend8_s i32.extend16_s i64.extend8_s i64.extend16_s i64.extend32_s".split(),
    0x45,
):
    NAMES[_opcode] = _name
FC_NAMES = (
    "i32.trunc_sat_f32_s i32.trunc_sat_f32_u i32.trunc_sat_f64_s i32.trunc_sat_f64_u "
    "i64.trunc_sat_f32_s i64.trunc_sat_f32_u i64.trunc_sat_f64_s i64.trunc_sat_f64_u "
    "memory.init data.drop memory.copy memory.fill table.init elem.drop table.copy "
    "table.grow table.size table.fill"
).split()


@dataclass(frozen=True, slots=True)
class DecodedInstruction:
    opcode: int
    name: str
    immediates: tuple
    offset: int


def _instruction(reader):
    offset = reader.position
    opcode = reader.byte()
    immediate = ()
    if opcode == 0xFC:
        subcode = reader.integer()
        if subcode >= len(FC_NAMES):
            raise AuditError(f"unsupported 0xfc instruction {subcode} at {offset}")
        count = 2 if subcode in (8, 10, 12, 14) else 1 if subcode >= 9 else 0
        immediate = tuple(reader.integer() for _ in range(count))
        return DecodedInstruction((opcode << 8) | subcode, FC_NAMES[subcode], immediate, offset)
    if opcode not in NAMES:
        raise AuditError(f"unsupported instruction 0x{opcode:02x} at {offset}")
    if opcode in (0x02, 0x03, 0x04, 0x06, 0xD0):
        immediate = (reader.integer(33, signed=True),)
    elif opcode in (
        0x07,
        0x08,
        0x09,
        0x0C,
        0x0D,
        0x10,
        0x12,
        0x14,
        0x15,
        0x18,
        0x20,
        0x21,
        0x22,
        0x23,
        0x24,
        0x25,
        0x26,
        0x3F,
        0x40,
        0xD2,
        0xD5,
        0xD6,
    ):
        immediate = (reader.integer(),)
    elif opcode in (0x11, 0x13):
        immediate = (reader.integer(), reader.integer())
    elif opcode == 0x0E:
        immediate = (tuple(reader.integer() for _ in range(reader.count())), reader.integer())
    elif opcode == 0x1C:
        immediate = (tuple(_value_type(reader) for _ in range(reader.count())),)
    elif 0x28 <= opcode <= 0x3E:
        alignment = reader.integer()
        memory_index = reader.integer() if alignment & 64 else 0
        immediate = (alignment & ~64, reader.integer(64), memory_index)
    elif opcode in (0x41, 0x42):
        immediate = (reader.integer(32 if opcode == 0x41 else 64, signed=True),)
    elif opcode in (0x43, 0x44):
        immediate = (reader.take(4 if opcode == 0x43 else 8).hex(),)
    return DecodedInstruction(opcode, NAMES[opcode], immediate, offset)


def _expression(reader):
    instructions = []
    depth = 1
    while depth:
        instruction = _instruction(reader)
        instructions.append(instruction)
        if instruction.opcode in (0x02, 0x03, 0x04, 0x06):
            depth += 1
        elif instruction.opcode in (0x0B, 0x18):
            depth -= 1
    return instructions


def decode_instructions(code_bytes: bytes) -> list[DecodedInstruction]:
    reader = AuditReader(code_bytes)
    result = _expression(reader)
    reader.end("instruction expression")
    return result


def _limits(reader):
    flags = reader.integer()
    if flags & ~7:
        raise AuditError(f"unsupported limits flags {flags}")
    bits = 64 if flags & 4 else 32
    return {
        "minimum": reader.integer(bits),
        "maximum": reader.integer(bits) if flags & 1 else None,
        "shared": bool(flags & 2),
        "address_bits": bits,
    }


def _table(reader):
    return {"element_type": _value_type(reader), **_limits(reader)}


def _global_type(reader):
    value_type, mutable = _value_type(reader), reader.byte()
    if mutable not in (0, 1):
        raise AuditError("invalid global mutability")
    return {"value_type": value_type, "mutable": bool(mutable)}


def _expr_report(reader):
    return [{"name": item.name, "immediates": item.immediates} for item in _expression(reader)]


@dataclass(slots=True)
class AuditFunction:
    index: int
    type_index: int
    body_bytes: bytes
    code_bytes: bytes
    locals: list[tuple[int, str]]
    name: str | None
    opcode_counts: dict[str, int]


@dataclass(slots=True)
class AuditModule:
    binary: bytes
    types: list[dict]
    imports: list[dict]
    exports: list[dict]
    functions: list[AuditFunction]
    memories: list[dict]
    tables: list[dict]
    globals: list[dict]
    elements: list[dict]
    data: list[dict]
    custom_sections: list[dict]
    sections: list[dict]
    start: int | None

    def report(self):
        counts = Counter()
        for function in self.functions:
            counts.update(function.opcode_counts)
        supported = NO_IMMEDIATE | INDEX_IMMEDIATE | set(MEMORY_ACCESS_ALIGNMENT) | MEMORY_QUERIES
        supported |= {0x02, 0x03, 0x04, 0x05, 0x0B, 0x41}
        supported_names = {NAMES[code] for code in supported}
        function_imports = [row for row in self.imports if row["kind"] == "function"]
        gaps = []
        if len(self.binary) > 1 << 20:
            gaps.append("artifact exceeds the frontend's 1 MiB module limit")
        if len(self.functions) > MAX_ITEMS:
            gaps.append(f"defined function vector exceeds the frontend's {MAX_ITEMS}-item limit")
        if any(
            value != "i32" for row in self.types for value in row["parameters"] + row["results"]
        ):
            gaps.append("non-i32 function signatures")
        if any(len(row["results"]) > 1 for row in self.types):
            gaps.append("multiple function results")
        if any(value != "i32" for row in self.functions for _, value in row.locals):
            gaps.append("non-i32 locals")
        if any(
            sum(n for n, _ in row.locals) + len(self.types[row.type_index]["parameters"]) > 32
            for row in self.functions
        ):
            gaps.append("functions exceeding the 32-local backend capacity")
        if any(sum(row.opcode_counts.values()) > 1024 for row in self.functions):
            gaps.append("individual function bodies exceeding 1024 static Wasm instructions")
        if self.globals or any(row["kind"] == "global" for row in self.imports):
            gaps.append("globals")
        if self.tables or any(row["kind"] == "table" for row in self.imports):
            gaps.append("tables")
        if self.elements:
            gaps.append("element segments")
        if self.start is not None:
            gaps.append("start function")
        if (
            any(
                row["kind"] != "function" or (row["module"], row["name"]) != ("env", "putchar")
                for row in self.imports
            )
            or len(function_imports) > 1
        ):
            gaps.append("imports outside the single env.putchar ABI")
        imported_memories = [row for row in self.imports if row["kind"] == "memory"]
        if (
            imported_memories
            or len(self.memories) > 1
            or any(
                row["minimum"] != 1
                or row["maximum"] != 1
                or row["shared"]
                or row["address_bits"] != 32
                for row in self.memories
            )
        ):
            gaps.append("memory outside the fixed unshared 64 KiB defined-memory profile")
        return {
            "status": "decoded",
            "sha256": hashlib.sha256(self.binary).hexdigest(),
            "module_bytes": len(self.binary),
            "types": self.types,
            "type_count": len(self.types),
            "imports": self.imports,
            "exports": self.exports,
            "defined_functions": len(self.functions),
            "imported_functions": len(function_imports),
            "function_count": len(self.functions) + len(function_imports),
            "instruction_count": sum(counts.values()),
            "distinct_opcodes": len(counts),
            "opcode_counts": dict(sorted(counts.items())),
            "unsupported_opcode_counts": {
                key: counts[key] for key in sorted(counts) if key not in supported_names
            },
            "compatibility_gaps": gaps,
            "memories": self.memories,
            "memory_requirements": [{"origin": "imported", **row} for row in imported_memories]
            + [{"origin": "defined", **row} for row in self.memories],
            "tables": self.tables,
            "globals": self.globals,
            "elements": self.elements,
            "data": self.data,
            "custom_sections": self.custom_sections,
            "sections": self.sections,
            "start": self.start,
            "largest_body_bytes": max((len(row.body_bytes) for row in self.functions), default=0),
            "largest_instruction_count": max(
                (sum(row.opcode_counts.values()) for row in self.functions), default=0
            ),
            "largest_local_count": max(
                (sum(n for n, _ in row.locals) for row in self.functions), default=0
            ),
            "largest_locals_including_parameters": max(
                (
                    sum(n for n, _ in row.locals) + len(self.types[row.type_index]["parameters"])
                    for row in self.functions
                ),
                default=0,
            ),
            "functions": [
                {
                    "index": row.index,
                    "name": row.name,
                    "type_index": row.type_index,
                    "body_bytes": len(row.body_bytes),
                    "code_bytes": len(row.code_bytes),
                    "locals": row.locals,
                    "local_count": sum(n for n, _ in row.locals),
                    "instruction_count": sum(row.opcode_counts.values()),
                    "opcode_counts": row.opcode_counts,
                }
                for row in self.functions
            ],
            "inventory_note": (
                "Static decoded function-body instruction counts include structural end/else. "
                "Initializer expressions are listed separately. This audit is not type validation, "
                "a dynamic boot trace or a claim that listed features all execute during boot."
            ),
            "compatibility_note": (
                "The gap list is a structural/opcode inventory, not a proof of frontend "
                "acceptance or an estimate of lowered instruction count. Direct calls would "
                "currently be inlined, and recursion is unsupported. Imported memory limits "
                "are listed in imports; memories contains only defined memories."
            ),
        }


def parse_audit_module(data: bytes) -> AuditModule:
    if not isinstance(data, bytes):
        raise TypeError("Wasm input must be bytes")
    reader = AuditReader(data)
    if reader.take(8) != b"\x00asm\x01\x00\x00\x00":
        raise AuditError("invalid Wasm magic/version")
    result = AuditModule(data, [], [], [], [], [], [], [], [], [], [], [], None)
    function_types, bodies, names = [], [], {}
    seen = set()
    while reader.position < len(data):
        section_id, size = reader.byte(), reader.integer()
        section = AuditReader(reader.take(size))
        result.sections.append({"id": section_id, "bytes": size})
        if section_id:
            if section_id in seen:
                raise AuditError("duplicate standard section")
            seen.add(section_id)
        if section_id == 0:
            name = section.name()
            result.custom_sections.append({"name": name, "bytes": size})
            if name == "name":
                while section.position < len(section.data):
                    subsection_id = section.byte()
                    sub = AuditReader(section.take(section.integer()))
                    if subsection_id == 1:
                        for _ in range(sub.count()):
                            index, function_name = sub.integer(), sub.name()
                            if index in names:
                                raise AuditError("duplicate function name index")
                            names[index] = function_name
                        sub.end("function names")
            continue
        if section_id == 1:
            for _ in range(section.count()):
                if section.byte() != 0x60:
                    raise AuditError("unsupported non-function/recursive type")
                result.types.append(
                    {
                        "parameters": [_value_type(section) for _ in range(section.count())],
                        "results": [_value_type(section) for _ in range(section.count())],
                    }
                )
        elif section_id == 2:
            for _ in range(section.count()):
                module, name, kind = section.name(), section.name(), section.byte()
                kinds = {0: "function", 1: "table", 2: "memory", 3: "global", 4: "tag"}
                if kind not in kinds:
                    raise AuditError("invalid import kind")
                row = {"module": module, "name": name, "kind": kinds[kind]}
                if kind == 0:
                    row["type_index"] = section.integer()
                elif kind == 1:
                    row.update(_table(section))
                elif kind == 2:
                    row.update(_limits(section))
                elif kind == 3:
                    row.update(_global_type(section))
                else:
                    row.update(attribute=section.byte(), type_index=section.integer())
                result.imports.append(row)
        elif section_id == 3:
            function_types = [section.integer() for _ in range(section.count())]
        elif section_id == 4:
            result.tables = [_table(section) for _ in range(section.count())]
        elif section_id == 5:
            result.memories = [_limits(section) for _ in range(section.count())]
        elif section_id == 6:
            for _ in range(section.count()):
                result.globals.append(
                    {**_global_type(section), "initializer": _expr_report(section)}
                )
        elif section_id == 7:
            for _ in range(section.count()):
                result.exports.append(
                    {"name": section.name(), "kind": section.byte(), "index": section.integer()}
                )
        elif section_id == 8:
            result.start = section.integer()
        elif section_id == 9:
            for _ in range(section.count()):
                flags = section.integer()
                if flags > 7:
                    raise AuditError("unsupported element segment flags")
                row = {"flags": flags, "table_index": section.integer() if flags in (2, 6) else 0}
                if flags in (0, 2, 4, 6):
                    row["offset"] = _expr_report(section)
                if flags in (1, 2, 3):
                    if section.byte() != 0:
                        raise AuditError("invalid element kind")
                elif flags in (5, 6, 7):
                    row["element_type"] = _value_type(section)
                count = section.count()
                row["count"] = count
                if flags < 4:
                    row["function_indices"] = [section.integer() for _ in range(count)]
                else:
                    row["expressions"] = [_expr_report(section) for _ in range(count)]
                result.elements.append(row)
        elif section_id == 10:
            for _ in range(section.count()):
                body_bytes = section.take(section.integer())
                body = AuditReader(body_bytes)
                locals_ = [(body.integer(), _value_type(body)) for _ in range(body.count())]
                code = body.data[body.position :]
                counts = dict(Counter(item.name for item in decode_instructions(code)))
                bodies.append((body_bytes, code, locals_, counts))
        elif section_id == 11:
            for _ in range(section.count()):
                flags = section.integer()
                if flags not in (0, 1, 2):
                    raise AuditError("unsupported data segment flags")
                row = {"flags": flags, "memory_index": section.integer() if flags == 2 else 0}
                if flags != 1:
                    row["offset"] = _expr_report(section)
                payload = section.take(section.integer())
                row.update(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
                result.data.append(row)
        elif section_id == 12:
            expected_data_count = section.integer()
        elif section_id == 13:
            raise AuditError("tag section audit is not implemented")
        else:
            raise AuditError(f"unsupported section {section_id}")
        section.end(f"section {section_id}")
    if 12 in seen and expected_data_count != len(result.data):
        raise AuditError("data count differs from data section")
    if len(function_types) != len(bodies):
        raise AuditError("function and code counts differ")
    imported = sum(row["kind"] == "function" for row in result.imports)
    for offset, (type_index, body) in enumerate(zip(function_types, bodies, strict=True)):
        if type_index >= len(result.types):
            raise AuditError("invalid function type index")
        binary, code, locals_, counts = body
        index = imported + offset
        result.functions.append(
            AuditFunction(index, type_index, binary, code, locals_, names.get(index), counts)
        )
    return result
