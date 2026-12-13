"""Typed Wasm-to-module-IR frontend for Goal 008's first integration stage.

Functions remain separate and direct calls keep their target indices. Validation
and structured-control lowering are ours; no conventional engine participates.
The profile includes fixed memory32, active data, immutable funcref tables,
indirect calls, raw IEEE floating values, and explicit start metadata. Unsupported
imports, mutations and numerical operations fail closed. The full unkernel goal
remains pending.
"""

from dataclasses import dataclass, field, replace

from neural_vm.kernel_ir import KINDS, Function, Global, Instruction, Module, Signature
from neural_vm.wasm_audit import AuditError, AuditReader, decode_instructions, parse_audit_module

BINARY = frozenset(
    "add sub mul div_s div_u rem_s rem_u and or xor shl shr_s shr_u rotl rotr "
    "eq ne lt_s lt_u le_s le_u gt_s gt_u ge_s ge_u".split()
)
COMPARISONS = frozenset("eq ne lt_s lt_u le_s le_u gt_s gt_u ge_s ge_u".split())
UNARY = frozenset("eqz clz ctz popcnt extend8_s extend16_s".split())
FLOAT_BINARY = frozenset("add sub mul div copysign eq ne lt le gt ge".split())
FLOAT_UNARY = frozenset("abs neg sqrt".split())
FLOAT_COMPARISONS = frozenset("eq ne lt le gt ge".split())
MEMORY_WIDTHS = {
    f"{kind}.{operation}": size
    for kind, full_width in (("i32", 4), ("i64", 8))
    for operation, size in (
        ("load", full_width),
        ("store", full_width),
        ("load8_s", 1),
        ("load8_u", 1),
        ("store8", 1),
        ("load16_s", 2),
        ("load16_u", 2),
        ("store16", 2),
        *((("load32_s", 4), ("load32_u", 4), ("store32", 4)) if kind == "i64" else ()),
    )
}
MEMORY_WIDTHS.update(
    {f"{kind}.{op}": size for kind, size in (("f32", 4), ("f64", 8)) for op in ("load", "store")}
)


def _constant_bits(kind, immediate):
    return int.from_bytes(bytes.fromhex(immediate), "little") if kind.startswith("f") else immediate


class KernelCompileError(ValueError):
    """Invalid Wasm or a feature outside the currently implemented typed profile."""


@dataclass
class _Control:
    kind: str
    height: int
    results: tuple[str, ...]
    loop_target: int = 0
    unreachable: bool = False
    patches: list[int] = field(default_factory=list)
    table_patches: list[tuple[int, int]] = field(default_factory=list)
    alternative: int | None = None
    has_else: bool = False

    @property
    def label_types(self):
        return () if self.kind == "loop" else self.results


class _FunctionCompiler:
    def __init__(self, source, function, globals_, has_memory, has_table):
        self.module = source
        self.function = function
        self.signature = source.types[function.type_index]
        self.parameters = tuple(self.signature["parameters"])
        self.results = tuple(self.signature["results"])
        if sum(count for count, _ in function.locals) > 4096:
            raise KernelCompileError("typed compiler local resource limit exceeded")
        self.locals = tuple(kind for count, kind in function.locals for _ in range(count))
        if any(kind not in KINDS for kind in self.locals):
            raise KernelCompileError("typed compiler supports only i32/i64/f32/f64 locals")
        self.local_types = self.parameters + self.locals
        self.globals = globals_
        self.has_memory = has_memory
        self.has_table = has_table
        self.stack: list[str | None] = []
        self.controls = [_Control("function", 0, self.results)]
        self.code = []

    def emit(self, op, immediate=0, **kwargs):
        self.code.append(Instruction(op, immediate, **kwargs))
        return len(self.code) - 1

    def patch(self, index, target):
        self.code[index] = replace(self.code[index], immediate=target)

    def pop(self, expected=None):
        frame = self.controls[-1]
        if len(self.stack) == frame.height and frame.unreachable:
            return None
        if len(self.stack) <= frame.height:
            raise KernelCompileError("operand stack underflow during typed validation")
        actual = self.stack.pop()
        if expected is not None and actual is not None and actual != expected:
            raise KernelCompileError(f"operand type mismatch: expected {expected}, got {actual}")
        return actual

    def pop_types(self, kinds):
        for kind in reversed(kinds):
            self.pop(kind)

    def unreachable(self):
        frame = self.controls[-1]
        del self.stack[frame.height :]
        frame.unreachable = True

    def finish_arm(self, frame):
        self.pop_types(frame.results)
        if len(self.stack) != frame.height:
            raise KernelCompileError("control arm leaves incorrect operand stack")

    def block_results(self, code):
        if code == -64:
            return ()
        if code in (-1, -2, -3, -4):
            return (KINDS[-code - 1],)
        if 0 <= code < len(self.module.types):
            signature = self.module.types[code]
            if signature["parameters"]:
                raise KernelCompileError("block parameters are not yet supported")
            return tuple(signature["results"])
        raise KernelCompileError("unsupported or invalid block type")

    def branch(self, depth, conditional):
        if not 0 <= depth < len(self.controls):
            raise KernelCompileError("invalid branch label depth")
        if conditional:
            self.pop("i32")
        target = self.controls[-depth - 1]
        self.pop_types(target.label_types)
        self.stack.extend(target.label_types)
        position = self.emit(
            "jump_if" if conditional else "jump",
            target.loop_target if target.kind == "loop" else 0,
            stack_height=target.height,
            result_arity=len(target.label_types),
        )
        if target.kind != "loop":
            target.patches.append(position)
        if not conditional:
            self.unreachable()

    def branch_table(self, labels, default):
        depths = (*labels, default)
        if any(not 0 <= depth < len(self.controls) for depth in depths):
            raise KernelCompileError("invalid branch table label depth")
        targets = [self.controls[-depth - 1] for depth in depths]
        label_types = targets[-1].label_types
        if any(target.label_types != label_types for target in targets):
            raise KernelCompileError("branch table labels must have identical result types")
        self.pop("i32")
        self.pop_types(label_types)
        position = self.emit(
            "br_table",
            targets=tuple(target.loop_target if target.kind == "loop" else 0 for target in targets),
            branch_heights=tuple(target.height for target in targets),
            result_arity=len(label_types),
        )
        for entry, target in enumerate(targets):
            if target.kind != "loop":
                target.table_patches.append((position, entry))
        self.unreachable()

    def compile(self):
        instructions = decode_instructions(self.function.code_bytes)
        for item in instructions:
            if not self.controls:
                raise KernelCompileError("instructions follow the function end")
            op = item.name
            immediate = item.immediates[0] if item.immediates else 0
            if op in ("block", "loop", "if"):
                if op == "if":
                    self.pop("i32")
                frame = _Control(op, len(self.stack), self.block_results(immediate), len(self.code))
                if op == "if":
                    frame.alternative = self.emit("jump_if_zero")
                self.controls.append(frame)
            elif op == "else":
                frame = self.controls[-1]
                if frame.kind != "if" or frame.has_else:
                    raise KernelCompileError("else must occur once inside an if")
                self.finish_arm(frame)
                frame.patches.append(self.emit("jump"))
                self.patch(frame.alternative, len(self.code))
                frame.has_else = True
                frame.unreachable = False
            elif op == "end":
                frame = self.controls[-1]
                self.finish_arm(frame)
                if frame.kind == "if" and not frame.has_else:
                    if frame.results:
                        raise KernelCompileError("value-producing if requires an else")
                    self.patch(frame.alternative, len(self.code))
                for position in frame.patches:
                    self.patch(position, len(self.code))
                for position, entry in frame.table_patches:
                    targets = list(self.code[position].targets)
                    targets[entry] = len(self.code)
                    self.code[position] = replace(self.code[position], targets=tuple(targets))
                self.controls.pop()
                self.stack.extend(frame.results)
                if frame.kind == "function":
                    self.emit("return")
            elif op in ("br", "br_if"):
                self.branch(immediate, op == "br_if")
            elif op == "br_table":
                self.branch_table(*item.immediates)
            elif op == "return":
                self.pop_types(self.results)
                self.emit("return")
                self.unreachable()
            elif op == "unreachable":
                self.emit(op)
                self.unreachable()
            elif op == "nop":
                self.emit(op)
            elif op == "call":
                if not 0 <= immediate < len(self.module.functions):
                    raise KernelCompileError("invalid direct-call target")
                target = self.module.types[self.module.functions[immediate].type_index]
                self.pop_types(target["parameters"])
                self.stack.extend(target["results"])
                self.emit(op, immediate)
            elif op == "call_indirect":
                type_index, table_index = item.immediates
                if not self.has_table:
                    raise KernelCompileError("call_indirect requires a declared table")
                if table_index != 0:
                    raise KernelCompileError("only table index zero is supported")
                if not 0 <= type_index < len(self.module.types):
                    raise KernelCompileError("invalid indirect-call type index")
                signature = self.module.types[type_index]
                self.pop("i32")
                self.pop_types(signature["parameters"])
                self.stack.extend(signature["results"])
                self.emit(op, type_index)
            elif op.startswith("table.") or op == "elem.drop":
                raise KernelCompileError(
                    "table operations/mutations are outside the immutable table profile"
                )
            elif op == "drop":
                self.pop()
                self.emit(op)
            elif op == "select":
                self.pop("i32")
                right, left = self.pop(), self.pop()
                if left is not None and right is not None and left != right:
                    raise KernelCompileError("select operand type mismatch")
                self.stack.append(left or right)
                self.emit(op)
            elif op in ("local.get", "local.set", "local.tee"):
                if not 0 <= immediate < len(self.local_types):
                    raise KernelCompileError("invalid local index")
                kind = self.local_types[immediate]
                if op != "local.get":
                    self.pop(kind)
                if op != "local.set":
                    self.stack.append(kind)
                self.emit(op, immediate)
            elif op in ("global.get", "global.set"):
                if not 0 <= immediate < len(self.globals):
                    raise KernelCompileError("invalid global index")
                global_ = self.globals[immediate]
                if op == "global.set":
                    if not global_.mutable:
                        raise KernelCompileError("cannot set an immutable global")
                    self.pop(global_.kind)
                else:
                    self.stack.append(global_.kind)
                self.emit(op, immediate)
            elif op in ("i32.const", "i64.const", "f32.const", "f64.const"):
                self.stack.append(op[:3])
                self.emit(op, _constant_bits(op[:3], immediate))
            elif op in MEMORY_WIDTHS:
                alignment, offset, memory_index = item.immediates
                self.check_memory(memory_index)
                if alignment > MEMORY_WIDTHS[op].bit_length() - 1:
                    raise KernelCompileError("memory alignment exceeds access width")
                if not 0 <= offset < 1 << 32:
                    raise KernelCompileError("memory32 offset exceeds unsigned 32-bit range")
                kind, operation = op.split(".")
                if operation.startswith("store"):
                    self.pop(kind)
                self.pop("i32")
                if operation.startswith("load"):
                    self.stack.append(kind)
                self.emit(op, offset)
            elif op in ("memory.size", "memory.grow", "memory.copy", "memory.fill"):
                for memory_index in item.immediates:
                    self.check_memory(memory_index)
                if op in ("memory.copy", "memory.fill"):
                    self.pop_types(("i32", "i32", "i32"))
                else:
                    if op == "memory.grow":
                        self.pop("i32")
                    self.stack.append("i32")
                self.emit(op)
            else:
                self.scalar(op)
        if self.controls:
            raise KernelCompileError("unterminated function controls")
        return Function(
            self.parameters, self.results, self.locals, tuple(self.code), self.function.name or ""
        )

    def check_memory(self, index):
        if not self.has_memory:
            raise KernelCompileError("memory instruction requires a declared memory")
        if index != 0:
            raise KernelCompileError("only memory index zero is supported")

    def scalar(self, op):
        kind, separator, operation = op.partition(".")
        if op in (
            "i32.reinterpret_f32",
            "i64.reinterpret_f64",
            "f32.reinterpret_i32",
            "f64.reinterpret_i64",
        ):
            self.pop(operation.removeprefix("reinterpret_"))
            self.stack.append(kind)
            self.emit(op)
            return
        if separator and kind in ("f32", "f64"):
            if operation in FLOAT_BINARY:
                self.pop_types((kind, kind))
                self.stack.append("i32" if operation in FLOAT_COMPARISONS else kind)
            elif operation in FLOAT_UNARY:
                self.pop(kind)
                self.stack.append(kind)
            elif op in ("f64.promote_f32", "f32.demote_f64"):
                self.pop("f32" if kind == "f64" else "f64")
                self.stack.append(kind)
            else:
                raise KernelCompileError(f"typed compiler does not yet support {op}")
            self.emit(op)
            return
        if separator and kind in ("i32", "i64"):
            if operation in BINARY:
                self.pop(kind)
                self.pop(kind)
                self.stack.append("i32" if operation in COMPARISONS else kind)
            elif operation in UNARY or (kind == "i64" and operation == "extend32_s"):
                self.pop(kind)
                self.stack.append("i32" if operation == "eqz" else kind)
            elif op == "i32.wrap_i64":
                self.pop("i64")
                self.stack.append("i32")
            elif op in ("i64.extend_i32_s", "i64.extend_i32_u"):
                self.pop("i32")
                self.stack.append("i64")
            else:
                raise KernelCompileError(f"typed compiler does not yet support {op}")
            self.emit(op)
        else:
            raise KernelCompileError(f"typed compiler does not yet support {op}")


def _memory_image(source, imported_memory_pages, max_memory_pages):
    if type(max_memory_pages) is not int or not 0 <= max_memory_pages <= 65536:
        raise KernelCompileError("max_memory_pages must be between zero and 65536")
    memory_imports = [item for item in source.imports if item["kind"] == "memory"]
    if any(item["kind"] not in ("memory", "function") for item in source.imports) or any(
        (item["module"], item["name"]) != ("env", "memory") for item in memory_imports
    ):
        raise KernelCompileError("only an explicitly configured env.memory import is supported")
    memories = memory_imports + source.memories
    if len(memories) > 1:
        raise KernelCompileError("only one memory is supported")
    if not memories:
        if source.data:
            raise KernelCompileError("active data requires a declared memory")
        if imported_memory_pages is not None:
            raise KernelCompileError("imported_memory_pages supplied without a memory import")
        return None
    memory = memories[0]
    minimum, maximum = memory["minimum"], memory["maximum"]
    if memory["shared"] or memory["address_bits"] != 32:
        raise KernelCompileError("only unshared memory32 is supported")
    if minimum > 65536 or (maximum is not None and not minimum <= maximum <= 65536):
        raise KernelCompileError("invalid memory32 limits")
    if memory_imports:
        if type(imported_memory_pages) is not int:
            raise KernelCompileError("env.memory requires explicit imported_memory_pages")
        pages = imported_memory_pages
        if not minimum <= pages <= (65536 if maximum is None else maximum):
            raise KernelCompileError("configured imported memory does not satisfy its limits")
    else:
        if imported_memory_pages is not None:
            raise KernelCompileError("imported_memory_pages supplied without a memory import")
        if minimum != maximum:
            raise KernelCompileError("defined memory requires an explicit fixed minimum=maximum")
        pages = minimum
    if pages > max_memory_pages:
        raise KernelCompileError("memory image exceeds configured max_memory_pages resource bound")
    for segment in source.data:
        if segment["flags"] == 1:
            raise KernelCompileError("passive data segments are not yet supported")
        if segment["memory_index"] != 0:
            raise KernelCompileError("active data requires memory index zero")
        expression = segment["offset"]
        if (
            len(expression) != 2
            or expression[0]["name"] != "i32.const"
            or expression[1]["name"] != "end"
        ):
            raise KernelCompileError("active data offset requires one i32 constant")
        offset = expression[0]["immediates"][0] & 0xFFFFFFFF
        if offset + segment["bytes"] > pages * 65536:
            raise KernelCompileError("active data initialization would trap: memory out of bounds")
    image = bytearray(pages * 65536)
    # The audit intentionally retains hashes, not payloads. Read only the active
    # data encodings already validated above; no guest instruction is executed.
    reader = AuditReader(source.binary)
    reader.take(8)
    while reader.position < len(source.binary):
        section_id, size = reader.byte(), reader.integer()
        section = AuditReader(reader.take(size))
        if section_id != 11:
            continue
        for _ in range(section.count()):
            flags = section.integer()
            if flags == 2:
                section.integer()
            if section.byte() != 0x41:
                raise KernelCompileError("active data offset requires i32.const")
            offset = section.integer(32, signed=True) & 0xFFFFFFFF
            if section.byte() != 0x0B:
                raise KernelCompileError("active data offset requires a single constant")
            payload = section.take(section.integer())
            image[offset : offset + len(payload)] = payload
        section.end("active data")
    return bytes(image)


def _table_elements(source, max_table_elements):
    if type(max_table_elements) is not int or not 0 <= max_table_elements < 1 << 32:
        raise KernelCompileError("max_table_elements must be an unsigned 32-bit bound")
    if any(item["kind"] == "table" for item in source.imports):
        raise KernelCompileError("imported tables are not yet supported")
    if len(source.tables) > 1:
        raise KernelCompileError("only one funcref table is supported")
    if not source.tables:
        if source.elements:
            raise KernelCompileError("active elements require a declared table")
        return None
    declaration = source.tables[0]
    if (
        declaration["element_type"] != "funcref"
        or declaration["address_bits"] != 32
        or declaration["shared"]
    ):
        raise KernelCompileError("only unshared table32 funcref tables are supported")
    minimum, maximum = declaration["minimum"], declaration["maximum"]
    if maximum is not None and maximum < minimum:
        raise KernelCompileError("invalid table limits")
    if minimum > max_table_elements:
        raise KernelCompileError("table exceeds configured max_table_elements resource bound")
    segments = []
    for segment in source.elements:
        if segment["flags"] not in (0, 2, 4, 6):
            raise KernelCompileError("passive/declarative element segments are not yet supported")
        if segment["table_index"] != 0:
            raise KernelCompileError("active elements require table index zero")
        if segment.get("element_type", "funcref") != "funcref":
            raise KernelCompileError("active elements must have funcref type")
        expression = segment["offset"]
        if (
            len(expression) != 2
            or expression[0]["name"] != "i32.const"
            or expression[1]["name"] != "end"
        ):
            raise KernelCompileError("active element offset requires one i32 constant")
        offset = expression[0]["immediates"][0] & 0xFFFFFFFF
        if offset + segment["count"] > minimum:
            raise KernelCompileError(
                "active element initialization would trap: table out of bounds"
            )
        if "function_indices" in segment:
            values = list(segment["function_indices"])
        else:
            values = []
            for expression in segment["expressions"]:
                if len(expression) != 2 or expression[1]["name"] != "end":
                    raise KernelCompileError(
                        "element initializer requires ref.func or ref.null func"
                    )
                operation = expression[0]
                if operation["name"] == "ref.func":
                    values.append(operation["immediates"][0])
                elif operation["name"] == "ref.null" and operation["immediates"] == (-16,):
                    values.append(None)
                else:
                    raise KernelCompileError(
                        "element initializer requires ref.func or ref.null func"
                    )
        if any(value is not None and not 0 <= value < len(source.functions) for value in values):
            raise KernelCompileError("invalid element function index")
        segments.append((offset, values))
    elements = [None] * minimum
    for offset, values in segments:
        elements[offset : offset + len(values)] = values
    return tuple(elements)


def compile_kernel_wasm(
    binary: bytes,
    *,
    imported_memory_pages: int | None = None,
    max_memory_pages: int = 4096,
    max_table_elements: int = 1 << 20,
    allow_function_imports: bool = False,
) -> Module:
    """Validate/lower a typed scalar module without inlining any function.

    The result is compiler IR, not executable neural weights. This entry point
    rejects the unimplemented parts of unkernel instead of pretending coverage.
    Defined memory requires fixed min=max. An env.memory import requires an
    explicit fixed page count satisfying the import type. Memory is zeroed and
    active data applied in declaration order; start is retained but never run.
    The default image resource bound is 4096 full Wasm pages (256 MiB).
    One unshared table32 funcref table is fixed at its initial size; a missing
    maximum is permitted because all table growth/mutation operations fail
    closed. Active elements are applied in order and null entries remain null.
    Function imports require explicit opt-in and become suspended host requests,
    not executed host functions or successful no-op stubs. Their binding and
    response semantics must be provided separately by an explicit host ABI.
    """
    if not isinstance(binary, bytes) or len(binary) > 64 * 1024 * 1024:
        raise KernelCompileError("typed compiler requires at most 64 MiB of Wasm bytes")
    try:
        source = parse_audit_module(binary)
    except AuditError as error:
        raise KernelCompileError(str(error)) from error
    if type(allow_function_imports) is not bool:
        raise KernelCompileError("allow_function_imports must be Boolean")
    function_imports = [item for item in source.imports if item["kind"] == "function"]
    if function_imports and not allow_function_imports:
        raise KernelCompileError("function imports require explicit allow_function_imports=True")
    if any(not 0 <= item["type_index"] < len(source.types) for item in function_imports):
        raise KernelCompileError("invalid imported function type")
    # Preserve the original function-index space for all direct/indirect calls,
    # exports and element segments. Placeholder audit rows are never compiled.
    from neural_vm.wasm_audit import AuditFunction

    imported_rows = [
        AuditFunction(
            index, item["type_index"], b"", b"", [], f"{item['module']}.{item['name']}", {}
        )
        for index, item in enumerate(function_imports)
    ]
    defined_rows = source.functions
    source = replace(source, functions=imported_rows + defined_rows)
    order = {number: index for index, number in enumerate((1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 10, 11))}
    ranks = [order[row["id"]] for row in source.sections if row["id"]]
    if ranks != sorted(ranks):
        raise KernelCompileError("standard Wasm sections are out of order")
    table_elements = _table_elements(source, max_table_elements)
    memory_image = _memory_image(source, imported_memory_pages, max_memory_pages)
    for signature in source.types:
        if any(kind not in KINDS for kind in signature["parameters"] + signature["results"]):
            raise KernelCompileError("typed compiler supports only i32/i64/f32/f64 signatures")
        if len(signature["results"]) > 1:
            raise KernelCompileError("multiple results are not yet supported")
    globals_ = []
    for item in source.globals:
        kind, expression = item["value_type"], item["initializer"]
        if (
            kind not in KINDS
            or len(expression) != 2
            or expression[0]["name"] != f"{kind}.const"
            or expression[1]["name"] != "end"
        ):
            raise KernelCompileError("global initializer requires one matching scalar constant")
        globals_.append(
            Global(kind, item["mutable"], _constant_bits(kind, expression[0]["immediates"][0]))
        )
    exports = {}
    memory_exports = []
    table_exports = []
    global_exports = {}
    export_names = set()
    for item in source.exports:
        if item["name"] in export_names:
            raise KernelCompileError("duplicate export name")
        export_names.add(item["name"])
        if item["kind"] == 1:
            if table_elements is None or item["index"] != 0:
                raise KernelCompileError("invalid table export index")
            table_exports.append(item["name"])
            continue
        if item["kind"] == 2:
            if memory_image is None or item["index"] != 0:
                raise KernelCompileError("invalid memory export index")
            memory_exports.append(item["name"])
            continue
        if item["kind"] == 3:
            if not 0 <= item["index"] < len(globals_):
                raise KernelCompileError("invalid global export index")
            global_exports[item["name"]] = item["index"]
            continue
        if item["kind"] != 0:
            raise KernelCompileError(
                "only function, table and memory exports are currently supported"
            )
        if not 0 <= item["index"] < len(source.functions):
            raise KernelCompileError("invalid export index")
        exports[item["name"]] = item["index"]
    if source.start is not None:
        if not 0 <= source.start < len(source.functions):
            raise KernelCompileError("invalid start function index")
        signature = source.types[source.functions[source.start].type_index]
        if signature["parameters"] or signature["results"]:
            raise KernelCompileError("start function must have no parameters or results")
    if not source.functions:
        raise KernelCompileError("typed compiler requires at least one function")
    functions = tuple(
        Function(
            tuple(source.types[item["type_index"]]["parameters"]),
            tuple(source.types[item["type_index"]]["results"]),
            (),
            (Instruction("host.call"),),
            f"{item['module']}.{item['name']}",
            (item["module"], item["name"]),
        )
        for item in function_imports
    ) + tuple(
        _FunctionCompiler(
            source, f, globals_, memory_image is not None, table_elements is not None
        ).compile()
        for f in defined_rows
    )
    return Module(
        functions,
        tuple(globals_),
        exports,
        memory_image,
        source.start,
        tuple(memory_exports),
        tuple(Signature(item["parameters"], item["results"]) for item in source.types),
        table_elements,
        tuple(table_exports),
        global_exports,
    )
