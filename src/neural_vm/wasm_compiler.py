"""Validate real Wasm, then lower its restricted i32 profile to neural bytecode.

Direct calls are inlined with disjoint live local slots. Structured labels are
resolved statically, while all branches and arithmetic execute inside the model.
"""

from dataclasses import dataclass, field

from neural_vm.wasm_binary import (
    MAX_NESTING,
    MAX_NODES,
    MEMORY_ACCESS_ALIGNMENT,
    MEMORY_QUERIES,
    Function,
    Module,
    Node,
    WasmError,
    initialize_memory,
    parse_module,
)
from neural_vm.wasm_types import (
    LOCAL_CAPACITY,
    PROGRAM_CAPACITY,
    STACK_CAPACITY,
    Instruction,
    LoweredProgram,
    Op,
)

BINARY_OPS = {
    0x46: Op.EQ,
    0x47: Op.NE,
    0x48: Op.LT_S,
    0x49: Op.LT_U,
    0x6A: Op.ADD,
    0x6B: Op.SUB,
    0x6C: Op.MUL,
    0x71: Op.AND,
    0x72: Op.OR,
    0x73: Op.XOR,
}
LOAD_OPS = {
    0x28: Op.LOAD,
    0x2C: Op.LOAD8_S,
    0x2D: Op.LOAD8_U,
    0x2E: Op.LOAD16_S,
    0x2F: Op.LOAD16_U,
}
STORE_OPS = {0x36: Op.STORE, 0x3A: Op.STORE8, 0x3B: Op.STORE16}


@dataclass
class Control:
    height: int
    results: int
    label_arity: int
    unreachable: bool = False


class Validator:
    """All values are i32; stack height plus control frames suffices for typing."""

    def __init__(self, module: Module, index: int, function: Function):
        self.module = module
        self.index = index
        self.function = function
        self.signature = module.signature(index)
        self.local_count = self.signature.parameters + function.local_count
        if self.local_count > LOCAL_CAPACITY:
            raise WasmError("Function exceeds local capacity")
        self.height = 0
        self.frames: list[Control] = []

    def pop(self, count: int = 1):
        frame = self.frames[-1]
        for _ in range(count):
            if self.height == frame.height and frame.unreachable:
                continue  # The unreachable stack is polymorphic at its base.
            if self.height <= frame.height:
                raise WasmError("Wasm operand stack underflow during validation")
            self.height -= 1

    def push(self, count: int = 1):
        self.height += count
        self.function.maximum_stack = max(self.function.maximum_stack, self.height)
        if self.height > STACK_CAPACITY:
            raise WasmError("Function exceeds operand stack capacity")

    def unreachable(self):
        self.height = self.frames[-1].height
        self.frames[-1].unreachable = True

    def label(self, depth: int) -> Control:
        if not 0 <= depth < len(self.frames):
            raise WasmError(f"Invalid branch label depth {depth}")
        return self.frames[-depth - 1]

    def control(self, body: tuple[Node, ...], results: int, loop: bool = False):
        frame = Control(self.height, results, 0 if loop else results)
        self.frames.append(frame)
        self.sequence(body)
        self.pop(results)
        if self.height != frame.height:
            raise WasmError("Wasm block leaves an incorrect number of values")
        self.frames.pop()
        self.push(results)

    def sequence(self, body: tuple[Node, ...]):
        for node in body:
            node.height_before = self.height
            node.unreachable_before = self.frames[-1].unreachable
            op = node.opcode
            if op in (0x02, 0x03):
                self.control(node.body, node.results, op == 0x03)
            elif op == 0x04:
                self.pop()
                base = self.height
                self.control(node.body, node.results)
                expected_height = self.height
                self.height = base
                self.control(node.alternative, node.results)
                if self.height != expected_height:
                    raise WasmError("If branches produce different stack types")
            elif op == 0x00:
                self.unreachable()
            elif op == 0x01:
                pass
            elif op == 0x0C:
                self.pop(self.label(node.immediate).label_arity)
                self.unreachable()
            elif op == 0x0D:
                self.pop()
                arity = self.label(node.immediate).label_arity
                self.pop(arity)
                self.push(arity)
            elif op == 0x0F:
                self.pop(self.frames[0].results)
                self.unreachable()
            elif op == 0x10:
                signature = self.module.signature(node.immediate)
                self.module.calls.setdefault(self.index, set()).add(node.immediate)
                self.pop(signature.parameters)
                self.push(signature.results)
            elif op == 0x1A:
                self.pop()
            elif op in (0x20, 0x21, 0x22):
                if node.immediate >= self.local_count:
                    raise WasmError(f"Invalid local variable index {node.immediate}")
                if op != 0x20:
                    self.pop()
                if op != 0x21:
                    self.push()
            elif op == 0x41:
                self.push()
            elif op == 0x45:
                self.pop()
                self.push()
            elif op in BINARY_OPS:
                self.pop(2)
                self.push()
            elif op in MEMORY_ACCESS_ALIGNMENT or op in MEMORY_QUERIES:
                if not self.module.has_memory:
                    raise WasmError("Memory instruction requires a declared memory")
                if op in STORE_OPS:
                    self.pop(2)
                elif op == 0x3F:
                    self.push()
                else:
                    self.pop()
                    self.push()
            else:
                raise WasmError(f"Unsupported Wasm opcode 0x{op:02x}")
            node.height_after = self.height

    def validate(self):
        self.control(self.function.body, self.signature.results)


def validate_module(module: Module) -> None:
    """Validate every defined function, including functions not selected for export."""
    for offset, function in enumerate(module.functions, len(module.imports)):
        Validator(module, offset, function).validate()
    active = set()
    depths: dict[int, int] = {}

    def visit(index: int):
        if index in active:
            raise WasmError("Recursive functions are outside the supported Wasm profile")
        if index in depths:
            return depths[index]
        if len(active) >= MAX_NESTING:
            raise WasmError(f"Function-call nesting exceeds {MAX_NESTING}")
        active.add(index)
        depth = 1 + max((visit(target) for target in module.calls.get(index, ())), default=0)
        if depth > MAX_NESTING:
            raise WasmError(f"Function-call nesting exceeds {MAX_NESTING}")
        active.remove(index)
        depths[index] = depth
        return depth

    for index in range(len(module.imports) + len(module.functions)):
        visit(index)


@dataclass
class Label:
    height: int
    arity: int
    address: int | None = None
    patches: list[int] = field(default_factory=list)


class Lowerer:
    def __init__(self, module: Module, entry: int):
        self.module = module
        self.entry = entry
        self.code: list[Instruction] = []
        self.labels: list[Label] = []
        self.scratch_used = False
        self.expanded_nodes = 0
        self._local_requirements: dict[int, int] = {}
        self.local_count = self.required_locals(entry)
        if self.local_count > LOCAL_CAPACITY:
            raise WasmError("Inlined function calls exceed local capacity")

    def required_locals(self, index: int) -> int:
        if index < len(self.module.imports):
            return 0
        if index in self._local_requirements:
            return self._local_requirements[index]
        signature = self.module.signature(index)
        function = self.module.functions[index - len(self.module.imports)]
        result = (
            signature.parameters
            + function.local_count
            + max(
                (self.required_locals(target) for target in self.module.calls.get(index, ())),
                default=0,
            )
        )
        self._local_requirements[index] = result
        return result

    def emit(self, op: Op, immediate: int = 0) -> int:
        if len(self.code) >= PROGRAM_CAPACITY:
            raise WasmError("Lowered program exceeds instruction capacity")
        self.code.append(Instruction(op, immediate))
        return len(self.code) - 1

    def label(self, height: int = 0, arity: int = 0) -> Label:
        label = Label(height, arity)
        self.labels.append(label)
        return label

    def bind(self, label: Label):
        label.address = len(self.code)

    def jump(self, op: Op, label: Label):
        label.patches.append(self.emit(op))

    def cleanup(self, height: int, target: Label):
        excess = height - target.height - target.arity
        if excess < 0:
            raise WasmError("Invalid branch stack height while lowering")
        if not excess:
            return
        if target.arity:
            if self.local_count >= LOCAL_CAPACITY:
                raise WasmError("Branch-result scratch slot exceeds local capacity")
            self.scratch_used = True
            self.emit(Op.LOCAL_SET, self.local_count)
        for _ in range(excess):
            self.emit(Op.DROP)
        if target.arity:
            self.emit(Op.LOCAL_GET, self.local_count)

    def function(
        self, index: int, base: int, local_base: int, is_entry: bool = False, nesting: int = 0
    ):
        signature = self.module.signature(index)
        function = self.module.functions[index - len(self.module.imports)]
        if base + function.maximum_stack > STACK_CAPACITY:
            raise WasmError("Inlined function evaluation exceeds operand stack capacity")
        if not is_entry:
            for parameter in reversed(range(signature.parameters)):
                self.emit(Op.LOCAL_SET, local_base + parameter)
        # Wasm initializes declared locals afresh on every dynamic function call.
        if function.local_count and base + 1 > STACK_CAPACITY:
            raise WasmError("Local initialization exceeds operand stack capacity")
        for local in range(signature.parameters, signature.parameters + function.local_count):
            self.emit(Op.CONST, 0)
            self.emit(Op.LOCAL_SET, local_base + local)
        end = self.label(base, signature.results)
        self.sequence(function.body, base, local_base, function, [end], nesting)
        self.bind(end)

    def sequence(
        self,
        nodes: tuple[Node, ...],
        base: int,
        local_base: int,
        function: Function,
        controls: list[Label],
        nesting: int,
    ):
        if nesting > 2 * MAX_NESTING:
            raise WasmError(f"Combined inlined control/call nesting exceeds {2 * MAX_NESTING}")
        signature = self.module.types[function.type_index]
        next_local_base = local_base + signature.parameters + function.local_count
        for node in nodes:
            self.expanded_nodes += 1
            if self.expanded_nodes > MAX_NODES:
                raise WasmError(f"Inlining exceeds {MAX_NODES} source-instruction expansions")
            if node.unreachable_before:
                continue  # Validation still checked this source instruction.
            op = node.opcode
            height = base + node.height_before
            if op in (0x02, 0x03):
                label = self.label(height, 0 if op == 0x03 else node.results)
                if op == 0x03:
                    self.bind(label)
                self.sequence(
                    node.body, base, local_base, function, controls + [label], nesting + 1
                )
                if op == 0x02:
                    self.bind(label)
            elif op == 0x04:
                end = self.label(height - 1, node.results)
                alternative = self.label()
                self.jump(Op.JZ, alternative)
                self.sequence(node.body, base, local_base, function, controls + [end], nesting + 1)
                self.jump(Op.JMP, end)
                self.bind(alternative)
                self.sequence(
                    node.alternative, base, local_base, function, controls + [end], nesting + 1
                )
                self.bind(end)
            elif op in (0x0C, 0x0D, 0x0F):
                target = controls[0] if op == 0x0F else controls[-node.immediate - 1]
                if op == 0x0D:
                    skip = self.label()
                    self.jump(Op.JZ, skip)
                    self.cleanup(height - 1, target)
                    self.jump(Op.JMP, target)
                    self.bind(skip)
                else:
                    self.cleanup(height, target)
                    self.jump(Op.JMP, target)
            elif op == 0x10:
                target = node.immediate
                if target < len(self.module.imports):
                    self.emit(Op.OUT)
                else:
                    parameters = self.module.signature(target).parameters
                    self.function(target, height - parameters, next_local_base, nesting=nesting + 1)
            elif op in (0x20, 0x21, 0x22):
                operation = {0x20: Op.LOCAL_GET, 0x21: Op.LOCAL_SET, 0x22: Op.LOCAL_TEE}[op]
                self.emit(operation, local_base + node.immediate)
            elif op == 0x41:
                self.emit(Op.CONST, node.immediate)
            elif op in BINARY_OPS:
                self.emit(BINARY_OPS[op])
            elif op in LOAD_OPS:
                self.emit(LOAD_OPS[op], node.immediate)
            elif op in STORE_OPS:
                self.emit(STORE_OPS[op], node.immediate)
            elif op == 0x3F:
                self.emit(Op.MEMORY_SIZE)
            elif op == 0x40:
                self.emit(Op.MEMORY_GROW)
            elif op == 0x45:
                self.emit(Op.EQZ)
            elif op == 0x1A:
                self.emit(Op.DROP)
            elif op == 0x00:
                self.emit(Op.TRAP)
            elif op != 0x01:
                raise WasmError(f"Unsupported Wasm opcode 0x{op:02x}")

    def lower(self, export_name: str) -> LoweredProgram:
        signature = self.module.signature(self.entry)
        self.function(self.entry, 0, 0, is_entry=True)
        self.emit(Op.HALT)
        for label in self.labels:
            if label.address is None or label.address >= len(self.code):
                raise WasmError("Invalid lowered branch target")
            for index in label.patches:
                self.code[index] = Instruction(self.code[index].op, label.address)
        return LoweredProgram(
            tuple(self.code),
            signature.parameters,
            signature.results,
            self.local_count + int(self.scratch_used),
            export_name,
            initialize_memory(self.module),
        )


def compile_wasm(data: bytes, export_name: str = "main") -> LoweredProgram:
    """Parse, validate and lower one exported function from a real Wasm binary."""
    module = parse_module(data)
    validate_module(module)
    if export_name not in module.exports:
        raise WasmError(f"No exported function named {export_name!r}")
    entry = module.exports[export_name]
    if entry < len(module.imports):
        raise WasmError("The selected export must be a defined function")
    return Lowerer(module, entry).lower(export_name)
