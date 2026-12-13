"""Independent exact scalar oracle with typed call frames and persistent globals.

This module is verification-only. It must never supply a neural model's next
state, select a guest instruction on the model's behalf, or serve as a fallback.
"""

from dataclasses import dataclass, field

from neural_vm import kernel_float_reference
from neural_vm.kernel_ir import Limits, Module, Value, width

DEFAULT_LIMITS = Limits()


@dataclass(slots=True)
class Frame:
    function_index: int
    pc: int
    locals: list[Value]
    operand_base: int

    def copy(self):
        return Frame(self.function_index, self.pc, list(self.locals), self.operand_base)


@dataclass(frozen=True, slots=True)
class HostRequest:
    function_index: int
    module: str
    name: str
    parameters: tuple[Value, ...]


@dataclass(slots=True)
class ExecutionState:
    operands: list[Value] = field(default_factory=list)
    frames: list[Frame] = field(default_factory=list)
    globals: list[Value] = field(default_factory=list)
    memory: bytes | None = None
    status: str = "running"
    error: str | None = None
    results: tuple[Value, ...] = ()
    output: bytes = b""
    host_request: HostRequest | None = None

    def copy(self):
        return ExecutionState(
            list(self.operands),
            [frame.copy() for frame in self.frames],
            list(self.globals),
            self.memory,
            self.status,
            self.error,
            self.results,
            self.output,
            self.host_request,
        )


@dataclass(frozen=True, slots=True)
class PersistentState:
    """Model-neutral logical snapshot; not a file format or compiled-model binding."""

    globals: tuple[Value, ...]
    memory: bytes | None


@dataclass(slots=True)
class RunResult:
    final_state: ExecutionState
    steps: int
    stdout: bytes
    trace: list[ExecutionState]

    @property
    def status(self):
        return "step_limit" if self.final_state.status == "running" else self.final_state.status

    @property
    def return_values(self):
        return self.final_state.results


class _Fault(Exception):
    def __init__(self, status, code):
        self.status, self.code = status, code


def _invalid(code):
    raise _Fault("invalid", code)


def _binary(op, left, right):
    kind = left.kind
    if right.kind != kind:
        _invalid("type_mismatch")
    bits = width(kind)
    mask = (1 << bits) - 1
    a, b = left.bits, right.bits
    shift = b & (bits - 1)
    if op == "add":
        result = a + b
    elif op == "sub":
        result = a - b
    elif op == "mul":
        result = a * b
    elif op == "and":
        result = a & b
    elif op == "or":
        result = a | b
    elif op == "xor":
        result = a ^ b
    elif op == "shl":
        result = a << shift
    elif op == "shr_u":
        result = a >> shift
    elif op == "shr_s":
        result = left.signed >> shift
    elif op == "rotl":
        result = ((a << shift) | (a >> ((bits - shift) % bits))) & mask
    elif op == "rotr":
        result = ((a >> shift) | (a << ((bits - shift) % bits))) & mask
    elif op in ("div_u", "div_s", "rem_u", "rem_s"):
        if b == 0:
            raise _Fault("trap", "integer_divide_by_zero")
        if op == "div_s" and left.signed == -(1 << (bits - 1)) and right.signed == -1:
            raise _Fault("trap", "integer_overflow")
        if op.endswith("_s"):
            signed_a, signed_b = left.signed, right.signed
            quotient = abs(signed_a) // abs(signed_b)
            if (signed_a < 0) != (signed_b < 0):
                quotient = -quotient
            result = quotient if op.startswith("div") else signed_a - quotient * signed_b
        else:
            result = a // b if op.startswith("div") else a % b
    elif op in ("eq", "ne", "lt_s", "lt_u", "gt_s", "gt_u", "le_s", "le_u", "ge_s", "ge_u"):
        if op.endswith("_s"):
            a, b = left.signed, right.signed
        relation = op.split("_")[0]
        result = {"eq": a == b, "ne": a != b, "lt": a < b, "gt": a > b, "le": a <= b, "ge": a >= b}[
            relation
        ]
        return Value("i32", int(result))
    else:
        _invalid("unsupported_operation")
    return Value(kind, result)


def _unary(op, value):
    bits = width(value.kind)
    if op == "eqz":
        return Value("i32", int(value.bits == 0))
    if op == "clz":
        result = bits - value.bits.bit_length()
    elif op == "ctz":
        result = bits if value.bits == 0 else (value.bits & -value.bits).bit_length() - 1
    elif op == "popcnt":
        result = value.bits.bit_count()
    elif op in ("extend8_s", "extend16_s", "extend32_s"):
        source_bits = int(op.removeprefix("extend").removesuffix("_s"))
        if source_bits >= bits:
            _invalid("unsupported_operation")
        truncated = value.bits & ((1 << source_bits) - 1)
        sign = 1 << (source_bits - 1)
        result = (truncated ^ sign) - sign
    else:
        _invalid("unsupported_operation")
    return Value(value.kind, result)


def initial_state(
    module: Module,
    entry: str | int,
    parameters=(),
    *,
    persistent=None,
    limits: Limits = DEFAULT_LIMITS,
):
    if isinstance(entry, str):
        if entry not in module.exports:
            raise ValueError(f"unknown exported function: {entry}")
        entry = module.exports[entry]
    if type(entry) is not int or not 0 <= entry < len(module.functions):
        raise ValueError("invalid entry function")
    function = module.functions[entry]
    if len(parameters) != len(function.parameters):
        raise ValueError("argument count does not match the entry signature")
    arguments = []
    for kind, parameter in zip(function.parameters, parameters, strict=True):
        if isinstance(parameter, Value):
            if parameter.kind != kind:
                raise ValueError("argument type does not match entry signature")
            arguments.append(parameter)
        else:
            n = width(kind)
            lower = 0 if kind.startswith("f") else -(1 << (n - 1))
            if type(parameter) is not int or not lower <= parameter < 1 << n:
                raise ValueError(f"argument is outside the {kind} input range")
            arguments.append(Value(kind, parameter))
    if persistent is None:
        persistent = PersistentState(
            tuple(Value(item.kind, item.initial) for item in module.globals), module.memory_image
        )
    _validate_persistent(module, persistent)
    state = ExecutionState(globals=list(persistent.globals), memory=persistent.memory)
    if len(function.local_types) > limits.locals_per_frame:
        state.status, state.error = "resource_limit", "locals_per_frame"
        return state
    state.frames = [Frame(entry, 0, arguments + [Value(kind, 0) for kind in function.locals], 0)]
    return state


def _validate_persistent(module, snapshot):
    if not isinstance(snapshot, PersistentState) or len(snapshot.globals) != len(module.globals):
        raise ValueError("snapshot global layout does not match the module")
    for value, declaration in zip(snapshot.globals, module.globals, strict=True):
        if not isinstance(value, Value) or value.kind != declaration.kind:
            raise ValueError("snapshot global types do not match the module")
        if not declaration.mutable and value.bits != declaration.initial:
            raise ValueError("snapshot changed an immutable global")
    if module.memory_image is None:
        if snapshot.memory is not None:
            raise ValueError("snapshot adds memory to a module without memory")
    elif not isinstance(snapshot.memory, bytes) or len(snapshot.memory) != len(module.memory_image):
        raise ValueError("snapshot memory shape does not match the module")


def step(module: Module, state: ExecutionState, limits: Limits = DEFAULT_LIMITS) -> ExecutionState:
    """Execute one independent transition; faults preserve pre-instruction state."""
    result = state.copy()
    result.output = b""
    if result.status != "running":
        return result
    try:
        _step(module, result, limits)
        if len(result.operands) > limits.operand_values:
            raise _Fault("resource_limit", "operand_values")
    except _Fault as error:
        result = state.copy()
        result.output = b""
        result.status, result.error = error.status, error.code
    return result


def _step(module, state, limits):
    if not state.frames:
        _invalid("missing_frame")
    frame = state.frames[-1]
    function = module.functions[frame.function_index]

    def take(count, kinds=None):
        if len(state.operands) - frame.operand_base < count:
            _invalid("operand_underflow")
        values = state.operands[-count:] if count else []
        if kinds is not None and tuple(value.kind for value in values) != tuple(kinds):
            _invalid("type_mismatch")
        if count:
            del state.operands[-count:]
        return values

    def returning():
        values = take(len(function.results), function.results)
        del state.operands[frame.operand_base :]
        state.operands.extend(values)
        state.frames.pop()
        if not state.frames:
            state.results = tuple(values)
            state.status = "returned"

    def trim(height, arity):
        height += frame.operand_base
        if height < frame.operand_base or height + arity > len(state.operands):
            _invalid("invalid_stack_trim")
        values = state.operands[-arity:] if arity else []
        del state.operands[height:]
        state.operands.extend(values)

    def calling(index):
        if not 0 <= index < len(module.functions):
            _invalid("invalid_function")
        called = module.functions[index]
        if len(state.frames) >= limits.call_depth:
            raise _Fault("resource_limit", "call_depth")
        if len(called.local_types) > limits.locals_per_frame:
            raise _Fault("resource_limit", "locals_per_frame")
        values = take(len(called.parameters), called.parameters)
        state.frames.append(
            Frame(
                index, 0, values + [Value(kind, 0) for kind in called.locals], len(state.operands)
            )
        )

    if frame.pc == len(function.instructions):
        returning()
        return
    if not 0 <= frame.pc < len(function.instructions):
        _invalid("invalid_program_counter")
    instruction = function.instructions[frame.pc]
    op, immediate = instruction.op, instruction.immediate
    frame.pc += 1
    if op in ("nop",):
        return
    if op == "unreachable":
        raise _Fault("trap", "unreachable")
    if op == "host.call":
        if function.host_import is None or frame.pc != 1:
            _invalid("invalid_host_request")
        state.host_request = HostRequest(
            frame.function_index,
            *function.host_import,
            tuple(frame.locals[: len(function.parameters)]),
        )
        state.status = "host_request"
    elif op == "return":
        returning()
    elif op == "call":
        calling(immediate)
    elif op == "call_indirect":
        if module.table_elements is None:
            _invalid("missing_table")
        if not 0 <= immediate < len(module.types):
            _invalid("invalid_type")
        index = take(1, ("i32",))[0].bits
        if index >= len(module.table_elements):
            raise _Fault("trap", "table_out_of_bounds")
        target = module.table_elements[index]
        if target is None:
            raise _Fault("trap", "uninitialized_element")
        signature, called = module.types[immediate], module.functions[target]
        if (signature.parameters, signature.results) != (called.parameters, called.results):
            raise _Fault("trap", "indirect_call_type_mismatch")
        calling(target)
    elif op == "br_table":
        index = take(1, ("i32",))[0].bits
        position = min(index, len(instruction.targets) - 1)
        target = instruction.targets[position]
        if not 0 <= target <= len(function.instructions):
            _invalid("invalid_jump_target")
        trim(instruction.branch_heights[position], instruction.result_arity)
        frame.pc = target
    elif op in ("jump", "jump_if", "jump_if_zero"):
        if not 0 <= immediate <= len(function.instructions):
            _invalid("invalid_jump_target")
        taken = True
        if op != "jump":
            condition = take(1, ("i32",))[0].bits
            taken = bool(condition) if op == "jump_if" else condition == 0
        if taken:
            if instruction.stack_height is not None:
                trim(instruction.stack_height, instruction.result_arity)
            frame.pc = immediate
    elif op == "stack.trim":
        trim(immediate, instruction.result_arity)
    elif op.startswith("local."):
        if not 0 <= immediate < len(frame.locals):
            _invalid("invalid_local")
        if op == "local.get":
            state.operands.append(frame.locals[immediate])
        elif op in ("local.set", "local.tee"):
            value = take(1, (function.local_types[immediate],))[0]
            frame.locals[immediate] = value
            if op == "local.tee":
                state.operands.append(value)
        else:
            _invalid("unsupported_operation")
    elif op.startswith("global."):
        if not 0 <= immediate < len(module.globals):
            _invalid("invalid_global")
        declaration = module.globals[immediate]
        if op == "global.get":
            state.operands.append(state.globals[immediate])
        elif op == "global.set":
            if not declaration.mutable:
                _invalid("immutable_global")
            state.globals[immediate] = take(1, (declaration.kind,))[0]
        else:
            _invalid("unsupported_operation")
    elif op == "drop":
        take(1)
    elif op == "select":
        yes, no, condition = take(3)
        if yes.kind != no.kind or condition.kind != "i32":
            _invalid("type_mismatch")
        state.operands.append(yes if condition.bits else no)
    elif op == "out":
        state.output = bytes([take(1, ("i32",))[0].bits & 255])
    elif op in ("memory.copy", "memory.fill"):
        if state.memory is None:
            _invalid("missing_memory")
        destination, source, length = (value.bits for value in take(3, ("i32",) * 3))
        if destination + length > len(state.memory) or (
            op == "memory.copy" and source + length > len(state.memory)
        ):
            raise _Fault("trap", "memory_out_of_bounds")
        payload = (
            state.memory[source : source + length]
            if op == "memory.copy"
            else bytes([source & 255]) * length
        )
        memory = bytearray(state.memory)
        memory[destination : destination + length] = payload
        state.memory = bytes(memory)
    elif op in ("memory.size", "memory.grow"):
        if state.memory is None:
            _invalid("missing_memory")
        pages = len(state.memory) // 65536
        if op == "memory.grow":
            growth = take(1, ("i32",))[0].bits
            pages = pages if growth == 0 else -1
        state.operands.append(Value("i32", pages))
    elif op in ("i32.wrap_i64", "i64.extend_i32_u", "i64.extend_i32_s"):
        source = "i64" if op == "i32.wrap_i64" else "i32"
        value = take(1, (source,))[0]
        state.operands.append(
            Value(op.split(".")[0], value.signed if op.endswith("_s") else value.bits)
        )
    elif op in (
        "i32.reinterpret_f32",
        "i64.reinterpret_f64",
        "f32.reinterpret_i32",
        "f64.reinterpret_i64",
    ):
        target, source = op.split(".reinterpret_")
        state.operands.append(Value(target, take(1, (source,))[0].bits))
    elif op.startswith(("i32.", "i64.", "f32.", "f64.")):
        kind, operation = op.split(".", 1)
        if operation == "const":
            state.operands.append(Value(kind, immediate))
        elif operation.startswith(("load", "store")):
            _memory(state, take, kind, operation, immediate)
        elif kind.startswith("f"):
            if operation in ("promote_f32", "demote_f64"):
                source = "f32" if kind == "f64" else "f64"
                arguments = take(1, (source,))
            elif operation in kernel_float_reference.BINARY:
                arguments = take(2, (kind, kind))
            elif operation in kernel_float_reference.UNARY:
                arguments = take(1, (kind,))
            else:
                _invalid("unsupported_operation")
            state.operands.append(kernel_float_reference.operation(operation, kind, arguments))
        elif operation in ("eqz", "clz", "ctz", "popcnt", "extend8_s", "extend16_s", "extend32_s"):
            state.operands.append(_unary(operation, take(1, (kind,))[0]))
        else:
            left, right = take(2, (kind, kind))
            state.operands.append(_binary(operation, left, right))
    else:
        _invalid("unsupported_operation")


def _memory(state, take, kind, op, offset):
    full_width = width(kind) // 8
    load_widths = {"load": full_width, "load8_u": 1, "load8_s": 1, "load16_u": 2, "load16_s": 2}
    store_widths = {"store": full_width, "store8": 1, "store16": 2}
    if kind.startswith("f"):
        load_widths, store_widths = {"load": full_width}, {"store": full_width}
    if kind == "i64":
        load_widths.update(load32_s=4, load32_u=4)
        store_widths["store32"] = 4
    if state.memory is None:
        _invalid("missing_memory")
    if not 0 <= offset < 1 << 32:
        _invalid("invalid_memory_offset")
    if op in load_widths:
        address = take(1, ("i32",))[0].bits + offset
        size = load_widths[op]
        value = None
    elif op in store_widths:
        base, value = take(2, ("i32", kind))
        address = base.bits + offset
        size = store_widths[op]
    else:
        _invalid("unsupported_operation")
    if address + size > len(state.memory):
        raise _Fault("trap", "memory_out_of_bounds")
    if value is None:
        bits = int.from_bytes(
            state.memory[address : address + size], "little", signed=op.endswith("_s")
        )
        state.operands.append(Value(kind, bits))
    else:
        memory = bytearray(state.memory)
        memory[address : address + size] = (value.bits & ((1 << (size * 8)) - 1)).to_bytes(
            size, "little"
        )
        state.memory = bytes(memory)


def resume_host(module, state, response=None, *, limits=DEFAULT_LIMITS):
    """Independent external-response boundary, not a host import implementation."""
    if state.status != "host_request" or state.host_request is None or not state.frames:
        raise ValueError("reference has no suspended host request")
    frame = state.frames[-1]
    function = module.functions[frame.function_index]
    if function.host_import is None or state.host_request.function_index != frame.function_index:
        raise ValueError("host request does not match the suspended frame")
    if function.results:
        kind = function.results[0]
        if not isinstance(response, Value) or response.kind != kind:
            raise ValueError("host response requires a matching typed value")
    elif response is not None:
        raise ValueError("void host import cannot return a value")
    result = state.copy()
    result.host_request = None
    result.output = b""
    if response is not None and len(result.operands) >= limits.operand_values:
        result.status, result.error = "resource_limit", "operand_values"
        return result
    if response is not None:
        result.operands.append(response)
    result.status, result.error = "running", None
    return result


def run(module, state, max_steps=10_000, *, limits=DEFAULT_LIMITS, trace=True):
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    state = state.copy()
    history = [state] if trace else []
    stdout = bytearray()
    steps = 0
    for _ in range(max_steps):
        if state.status != "running":
            break
        state = step(module, state, limits)
        stdout.extend(state.output)
        steps += 1
        if trace:
            history.append(state)
    return RunResult(state, steps, bytes(stdout), history)


class ReferenceSession:
    """Persistent exact oracle; its state is never passed into neural execution.

    Start functions are explicit: call ``initialize()`` after construction or
    reset when the module declares one. This exposes its transitions for the
    independent neural comparison rather than silently executing guest work.
    """

    def __init__(self, module: Module, limits: Limits = DEFAULT_LIMITS):
        self.module, self.limits = module, limits
        self.reset()

    def reset(self):
        self._persistent = PersistentState(
            tuple(Value(item.kind, item.initial) for item in self.module.globals),
            self.module.memory_image,
        )

    def snapshot(self):
        return self._persistent

    def restore(self, snapshot):
        _validate_persistent(self.module, snapshot)
        self._persistent = PersistentState(tuple(snapshot.globals), snapshot.memory)

    def initialize(self, max_steps=10_000, *, trace=True):
        if self.module.start is None:
            return None
        return self.call(self.module.start, max_steps=max_steps, trace=trace)

    def call(self, entry="main", parameters=(), max_steps=10_000, *, trace=True):
        state = initial_state(
            self.module, entry, parameters, persistent=self._persistent, limits=self.limits
        )
        result = run(self.module, state, max_steps, limits=self.limits, trace=trace)
        self._persistent = PersistentState(
            tuple(result.final_state.globals), result.final_state.memory
        )
        return result
