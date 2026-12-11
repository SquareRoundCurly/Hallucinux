"""A bounded reader for the documented i32 WebAssembly binary profile.

This module parses bytes itself. Wasmtime is used only by tests and experiments
as an independent runtime and WAT assembler, never by the production frontend.
"""

from dataclasses import dataclass, field


class WasmError(ValueError):
    """Malformed, unsupported, or resource-exceeding WebAssembly input."""


class WasmInstantiationError(ValueError):
    """A valid supported module cannot initialize its declared linear memory."""


MEMORY_BYTES = 65_536
MAX_MODULE_BYTES = 1 << 20
MAX_ITEMS = 1024
MAX_NESTING = 64
MAX_NODES = 10_000


class Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.position = 0

    def take(self, count: int) -> bytes:
        end = self.position + count
        if end > len(self.data):
            raise WasmError("Truncated Wasm binary")
        result = self.data[self.position : end]
        self.position = end
        return result

    def byte(self) -> int:
        return self.take(1)[0]

    def u32(self) -> int:
        result = 0
        for index in range(5):
            value = self.byte()
            payload = value & 0x7F
            if index == 4 and payload > 0x0F:
                raise WasmError("Unsigned LEB128 integer exceeds 32 bits")
            result |= payload << (7 * index)
            if not value & 0x80:
                return result
        raise WasmError("Unsigned LEB128 integer is too long")

    def i32(self) -> int:
        result = 0
        for index in range(5):
            value = self.byte()
            payload = value & 0x7F
            if index == 4 and not (payload <= 7 or payload >= 0x78):
                raise WasmError("Signed LEB128 integer exceeds 32 bits")
            result |= payload << (7 * index)
            if not value & 0x80:
                if value & 0x40:
                    result -= 1 << (7 * (index + 1))
                return result
        raise WasmError("Signed LEB128 integer is too long")

    def count(self) -> int:
        count = self.u32()
        if count > MAX_ITEMS:
            raise WasmError(f"Wasm vector exceeds the {MAX_ITEMS}-item frontend limit")
        return count

    def name(self) -> str:
        try:
            return self.take(self.u32()).decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise WasmError("Invalid UTF-8 Wasm name") from error

    def finished(self) -> bool:
        return self.position == len(self.data)

    def require_end(self, context: str) -> None:
        if not self.finished():
            raise WasmError(f"Trailing bytes in {context}")


@dataclass(frozen=True)
class FunctionType:
    parameters: int
    results: int


@dataclass
class Node:
    opcode: int
    immediate: int = 0
    results: int = 0
    body: tuple[Node, ...] = ()
    alternative: tuple[Node, ...] = ()
    # Filled by the independent type-validation pass, relative to function entry.
    height_before: int = 0
    height_after: int = 0
    unreachable_before: bool = False


@dataclass
class Function:
    type_index: int
    local_count: int
    body: tuple[Node, ...]
    maximum_stack: int = 0


@dataclass
class Module:
    types: tuple[FunctionType, ...]
    imports: tuple[int, ...]
    functions: tuple[Function, ...]
    exports: dict[str, int]
    calls: dict[int, set[int]] = field(default_factory=dict)
    has_memory: bool = False
    memory_exports: dict[str, int] = field(default_factory=dict)
    data_segments: tuple[tuple[int, bytes], ...] = ()

    def signature(self, index: int) -> FunctionType:
        if not 0 <= index < len(self.imports) + len(self.functions):
            raise WasmError(f"Invalid function index {index}")
        type_index = (
            self.imports[index]
            if index < len(self.imports)
            else self.functions[index - len(self.imports)].type_index
        )
        if not 0 <= type_index < len(self.types):
            raise WasmError(f"Invalid function type index {type_index}")
        return self.types[type_index]


NO_IMMEDIATE = {
    0x00,
    0x01,
    0x0F,
    0x1A,
    0x45,
    0x46,
    0x47,
    0x48,
    0x49,
    0x6A,
    0x6B,
    0x6C,
    0x71,
    0x72,
    0x73,
}
INDEX_IMMEDIATE = {0x0C, 0x0D, 0x10, 0x20, 0x21, 0x22}
# Natural byte-alignment exponents, used to validate the memarg annotation.
MEMORY_ACCESS_ALIGNMENT = {
    0x28: 2,  # i32.load
    0x2C: 0,  # i32.load8_s
    0x2D: 0,  # i32.load8_u
    0x2E: 1,  # i32.load16_s
    0x2F: 1,  # i32.load16_u
    0x36: 2,  # i32.store
    0x3A: 0,  # i32.store8
    0x3B: 1,  # i32.store16
}
MEMORY_QUERIES = {0x3F, 0x40}


def _expression(reader: Reader, budget: list[int], depth: int = 0, allow_else: bool = False):
    if depth > MAX_NESTING:
        raise WasmError(f"Control nesting exceeds {MAX_NESTING}")
    nodes = []
    while True:
        opcode = reader.byte()
        if opcode == 0x0B:
            return tuple(nodes), False
        if opcode == 0x05:
            if not allow_else:
                raise WasmError("Unexpected else instruction")
            return tuple(nodes), True
        budget[0] += 1
        if budget[0] > MAX_NODES:
            raise WasmError(f"Module exceeds {MAX_NODES} instructions")
        if opcode in (0x02, 0x03, 0x04):
            block_type = reader.byte()
            if block_type not in (0x40, 0x7F):
                raise WasmError("Only empty or single-i32 block results are supported")
            body, has_else = _expression(reader, budget, depth + 1, opcode == 0x04)
            alternative = ()
            if has_else:
                alternative, _ = _expression(reader, budget, depth + 1)
            nodes.append(
                Node(opcode, results=int(block_type == 0x7F), body=body, alternative=alternative)
            )
        elif opcode in NO_IMMEDIATE:
            nodes.append(Node(opcode))
        elif opcode in INDEX_IMMEDIATE:
            nodes.append(Node(opcode, reader.u32()))
        elif opcode in MEMORY_ACCESS_ALIGNMENT:
            alignment, offset = reader.u32(), reader.u32()
            if alignment > MEMORY_ACCESS_ALIGNMENT[opcode]:
                raise WasmError("Memory alignment exceeds the natural access width")
            nodes.append(Node(opcode, offset))
        elif opcode in MEMORY_QUERIES:
            if reader.u32() != 0:
                raise WasmError("Only memory index zero is supported")
            nodes.append(Node(opcode))
        elif opcode == 0x41:
            nodes.append(Node(opcode, reader.i32() & 0xFFFFFFFF))
        else:
            raise WasmError(f"Unsupported Wasm opcode 0x{opcode:02x}")


def _i32_vector(reader: Reader, *, result: bool = False) -> int:
    count = reader.count()
    if result and count > 1:
        raise WasmError("Multiple function results are not supported")
    for _ in range(count):
        if reader.byte() != 0x7F:
            raise WasmError("Only i32 value types are supported")
    return count


def parse_module(data: bytes) -> Module:
    """Parse the restricted binary format; type/control validation is separate."""
    if not isinstance(data, bytes):
        raise TypeError("Wasm input must be bytes")
    if len(data) > MAX_MODULE_BYTES:
        raise WasmError("Module exceeds the 1 MiB frontend limit")
    reader = Reader(data)
    if reader.take(8) != b"\x00asm\x01\x00\x00\x00":
        raise WasmError("Invalid Wasm magic or version")
    types = []
    imports = []
    function_types = []
    bodies = []
    exports = {}
    memory_exports = {}
    has_memory = False
    data_segments = []
    last_section = 0
    node_budget = [0]
    while not reader.finished():
        section_id = reader.byte()
        section = Reader(reader.take(reader.u32()))
        if section_id == 0:
            section.name()  # A custom section still requires a valid name.
            continue
        if section_id not in (1, 2, 3, 5, 7, 10, 11):
            raise WasmError(f"Unsupported Wasm section {section_id}")
        if section_id <= last_section:
            raise WasmError("Wasm sections are duplicated or out of order")
        last_section = section_id
        if section_id == 1:
            for _ in range(section.count()):
                if section.byte() != 0x60:
                    raise WasmError("Only function types are supported")
                types.append(FunctionType(_i32_vector(section), _i32_vector(section, result=True)))
        elif section_id == 2:
            for _ in range(section.count()):
                module_name, import_name, kind = section.name(), section.name(), section.byte()
                if (module_name, import_name, kind) != ("env", "putchar", 0):
                    raise WasmError("Only the env.putchar function import is supported")
                if imports:
                    raise WasmError("Only one env.putchar import is supported")
                imports.append(section.u32())
        elif section_id == 3:
            function_types = [section.u32() for _ in range(section.count())]
        elif section_id == 5:
            count = section.count()
            if count > 1:
                raise WasmError("Memory section supports at most one defined memory")
            if count:
                # The profile has one complete, fixed-size, unshared wasm32 page.
                if section.byte() != 1:
                    raise WasmError("Memory section requires explicit unshared wasm32 limits (1 1)")
                if section.u32() != 1 or section.u32() != 1:
                    raise WasmError("Memory section requires exactly one page with maximum one")
                has_memory = True
        elif section_id == 7:
            for _ in range(section.count()):
                name, kind, index = section.name(), section.byte(), section.u32()
                if name in exports or name in memory_exports:
                    raise WasmError(f"Duplicate export name {name!r}")
                if kind == 0:
                    exports[name] = index
                elif kind == 2:
                    memory_exports[name] = index
                else:
                    raise WasmError("Only function and memory exports are supported")
        elif section_id == 10:
            for _ in range(section.count()):
                body = Reader(section.take(section.u32()))
                locals_count = 0
                for _ in range(body.count()):
                    count, value_type = body.u32(), body.byte()
                    if value_type != 0x7F:
                        raise WasmError("Only i32 local variables are supported")
                    locals_count += count
                    if locals_count > MAX_ITEMS:
                        raise WasmError("Too many local variables")
                nodes, _ = _expression(body, node_budget)
                body.require_end("function body")
                bodies.append((locals_count, nodes))
        else:
            for _ in range(section.count()):
                flags = section.u32()
                if flags not in (0, 2):
                    raise WasmError("Only active data segments for memory zero are supported")
                memory_index = section.u32() if flags == 2 else 0
                if not has_memory or memory_index != 0:
                    raise WasmError("Data segment references an absent or unsupported memory")
                if section.byte() != 0x41:
                    raise WasmError("Data offsets must be constant i32 expressions")
                offset = section.i32() & 0xFFFFFFFF
                if section.byte() != 0x0B:
                    raise WasmError("Data offsets must contain exactly one i32 constant")
                # Byte vectors may contain the entire page; the module-size cap
                # bounds their total representation rather than MAX_ITEMS.
                payload = section.take(section.u32())
                data_segments.append((offset, payload))
        section.require_end(f"section {section_id}")
    if len(function_types) != len(bodies):
        raise WasmError("Function and code section lengths differ")
    module = Module(
        tuple(types),
        tuple(imports),
        tuple(
            Function(type_index, locals_count, nodes)
            for type_index, (locals_count, nodes) in zip(function_types, bodies, strict=True)
        ),
        exports,
        has_memory=has_memory,
        memory_exports=memory_exports,
        data_segments=tuple(data_segments),
    )
    for index in range(len(imports) + len(bodies)):
        module.signature(index)
    if imports and module.signature(0) != FunctionType(1, 0):
        raise WasmError("env.putchar must have type (i32) -> ()")
    for index in exports.values():
        module.signature(index)
    if memory_exports and (not has_memory or any(index != 0 for index in memory_exports.values())):
        raise WasmError("Memory export references an absent or unsupported memory")
    return module


def initialize_memory(module: Module) -> bytes | None:
    """Construct the declared initial image after the module has been validated.

    This is instantiation, not instruction execution. Ordered active segments
    overwrite earlier bytes. An empty segment is valid exactly at the page end.
    """
    if not module.has_memory:
        return None
    memory = bytearray(MEMORY_BYTES)
    for offset, payload in module.data_segments:
        end = offset + len(payload)
        if end > MEMORY_BYTES:
            raise WasmInstantiationError("Active data segment is out of memory bounds")
        memory[offset:end] = payload
    return bytes(memory)
