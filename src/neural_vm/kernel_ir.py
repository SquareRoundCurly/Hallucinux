"""Typed, module-level contract for the next neural backend.

This IR stores each function once. It contains no executor or neural operation;
the exact reference and neural backend must consume it independently.
The original small i32 backend remains a separate experiment.
"""

from dataclasses import dataclass, field

KINDS = ("i32", "i64", "f32", "f64")


def width(kind: str) -> int:
    if kind not in KINDS:
        raise ValueError(f"unsupported scalar kind: {kind}")
    return int(kind[1:])


@dataclass(frozen=True, slots=True)
class Value:
    kind: str
    bits: int

    def __post_init__(self):
        bits = width(self.kind)
        if type(self.bits) is not int:
            raise ValueError("scalar values require Python integer bit patterns")
        object.__setattr__(self, "bits", self.bits & ((1 << bits) - 1))

    @property
    def signed(self) -> int:
        if self.kind.startswith("f"):
            raise ValueError("floating values expose raw IEEE bits, not a signed integer value")
        sign = 1 << (width(self.kind) - 1)
        return (self.bits ^ sign) - sign


@dataclass(frozen=True, slots=True)
class Instruction:
    """Wasm-named scalar operation or lowered ``jump``/``jump_if``.

    ``jump_if`` consumes an i32 condition and jumps when it is nonzero.
    ``jump_if_zero`` jumps when zero. Destinations are function-local instruction
    offsets. Taken jumps optionally truncate to frame-relative ``stack_height``
    and retain ``result_arity`` top values above it, after consuming a condition.
    ``stack.trim`` uses immediate as a frame-relative height with result_arity.
    Load/store immediate is the unsigned wasm32 offset; alignment is validation
    metadata and does not change execution.
    ``call_indirect`` immediate indexes ``Module.types`` and consumes an i32
    table index above its arguments. ``br_table`` uses parallel targets/heights,
    default last, and one shared result_arity; the i32 selector is consumed first.
    """

    op: str
    immediate: int = 0
    stack_height: int | None = None
    result_arity: int = 0
    targets: tuple[int, ...] = ()
    branch_heights: tuple[int, ...] = ()

    def __post_init__(self):
        if not isinstance(self.op, str) or not self.op:
            raise ValueError("instruction needs an operation name")
        if (
            type(self.immediate) is not int
            or type(self.result_arity) is not int
            or self.result_arity < 0
            or (
                self.stack_height is not None
                and (type(self.stack_height) is not int or self.stack_height < 0)
            )
        ):
            raise ValueError("instruction immediates/branch heights have invalid values")
        targets, heights = tuple(self.targets), tuple(self.branch_heights)
        if (
            len(targets) != len(heights)
            or any(type(value) is not int or value < 0 for value in targets + heights)
            or (self.op == "br_table" and (not targets or self.stack_height is not None))
            or (self.op != "br_table" and targets)
        ):
            raise ValueError("invalid branch table targets/heights")
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "branch_heights", heights)


@dataclass(frozen=True, slots=True)
class Signature:
    parameters: tuple[str, ...]
    results: tuple[str, ...]

    def __post_init__(self):
        for field_name in ("parameters", "results"):
            kinds = tuple(getattr(self, field_name))
            for kind in kinds:
                width(kind)
            object.__setattr__(self, field_name, kinds)


@dataclass(frozen=True, slots=True)
class Function:
    parameters: tuple[str, ...]
    results: tuple[str, ...]
    locals: tuple[str, ...]
    instructions: tuple[Instruction, ...]
    name: str = ""
    host_import: tuple[str, str] | None = None

    def __post_init__(self):
        for field_name in ("parameters", "results", "locals"):
            kinds = tuple(getattr(self, field_name))
            for kind in kinds:
                width(kind)
            object.__setattr__(self, field_name, kinds)
        instructions = tuple(self.instructions)
        if any(not isinstance(item, Instruction) for item in instructions):
            raise ValueError("function instructions must be Instruction objects")
        object.__setattr__(self, "instructions", instructions)
        if not isinstance(self.name, str):
            raise ValueError("function name must be text")
        if self.host_import is not None:
            binding = tuple(self.host_import)
            if len(binding) != 2 or any(not isinstance(value, str) for value in binding):
                raise ValueError("host import requires module/name text")
            if self.locals or instructions != (Instruction("host.call"),):
                raise ValueError("imported functions require one explicit host.call instruction")
            object.__setattr__(self, "host_import", binding)

    @property
    def local_types(self) -> tuple[str, ...]:
        return self.parameters + self.locals


@dataclass(frozen=True, slots=True)
class Global:
    kind: str
    mutable: bool
    initial: int = 0

    def __post_init__(self):
        width(self.kind)
        if type(self.mutable) is not bool or type(self.initial) is not int:
            raise ValueError("global mutability and initializer have invalid types")
        object.__setattr__(self, "initial", Value(self.kind, self.initial).bits)


@dataclass(frozen=True, slots=True)
class Module:
    functions: tuple[Function, ...]
    globals: tuple[Global, ...] = ()
    exports: dict[str, int] = field(default_factory=dict)
    memory_image: bytes | None = None
    start: int | None = None
    memory_exports: tuple[str, ...] = ()
    types: tuple[Signature, ...] = ()
    table_elements: tuple[int | None, ...] | None = None
    table_exports: tuple[str, ...] = ()
    global_exports: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "functions", tuple(self.functions))
        object.__setattr__(self, "globals", tuple(self.globals))
        if not self.functions or any(not isinstance(f, Function) for f in self.functions):
            raise ValueError("module requires at least one typed function")
        if any(not isinstance(g, Global) for g in self.globals):
            raise ValueError("globals must be Global declarations")
        if not isinstance(self.exports, dict) or any(
            not isinstance(name, str)
            or type(index) is not int
            or not 0 <= index < len(self.functions)
            for name, index in self.exports.items()
        ):
            raise ValueError("invalid function export")
        object.__setattr__(self, "exports", dict(self.exports))
        if self.memory_image is not None and (
            not isinstance(self.memory_image, bytes) or len(self.memory_image) % 65536
        ):
            raise ValueError("memory image must be immutable whole Wasm pages")
        names = tuple(self.memory_exports)
        if (
            any(not isinstance(name, str) or name in self.exports for name in names)
            or len(set(names)) != len(names)
            or (names and self.memory_image is None)
        ):
            raise ValueError("invalid or duplicate memory export")
        object.__setattr__(self, "memory_exports", names)
        types = tuple(self.types)
        if any(not isinstance(signature, Signature) for signature in types):
            raise ValueError("module types must be Signature declarations")
        object.__setattr__(self, "types", types)
        if self.table_elements is not None:
            elements = tuple(self.table_elements)
            if any(
                item is not None and (type(item) is not int or not 0 <= item < len(self.functions))
                for item in elements
            ):
                raise ValueError("invalid initial table function index")
            object.__setattr__(self, "table_elements", elements)
        table_names = tuple(self.table_exports)
        if (
            any(
                not isinstance(name, str) or name in self.exports or name in names
                for name in table_names
            )
            or len(set(table_names)) != len(table_names)
            or (table_names and self.table_elements is None)
        ):
            raise ValueError("invalid or duplicate table export")
        object.__setattr__(self, "table_exports", table_names)
        global_exports = self.global_exports
        if not isinstance(global_exports, dict) or any(
            not isinstance(name, str)
            or name in self.exports
            or name in names
            or name in table_names
            or type(index) is not int
            or not 0 <= index < len(self.globals)
            for name, index in global_exports.items()
        ):
            raise ValueError("invalid or duplicate global export")
        object.__setattr__(self, "global_exports", dict(global_exports))
        if self.start is not None:
            if type(self.start) is not int or not 0 <= self.start < len(self.functions):
                raise ValueError("invalid start function")
            start = self.functions[self.start]
            if start.parameters or start.results:
                raise ValueError("start function must have no parameters or results")


@dataclass(frozen=True, slots=True)
class Limits:
    """Reference/model resource bounds, separate from Wasm guest trap semantics."""

    call_depth: int = 64
    operand_values: int = 1024
    locals_per_frame: int = 128

    def __post_init__(self):
        if any(
            type(value) is not int or value < 1
            for value in (self.call_depth, self.operand_values, self.locals_per_frame)
        ):
            raise ValueError("resource limits must be positive integers")
