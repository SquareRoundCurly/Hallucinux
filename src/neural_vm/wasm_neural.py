"""An i32 recurrent CPU whose instruction program is stored in frozen weights.

Compilation builds affine/ReLU circuits and folded address attention. Inference
only applies those tensor operations; neither bytecode nor an integer interpreter
is consulted. The state codecs are used at input/output boundaries only.
"""

from os import PathLike
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from neural_vm.circuit import Circuit, CompiledCircuit, weight_statistics
from neural_vm.wasm_types import (
    LOCAL_CAPACITY,
    MEMORY_BYTES,
    PC_BITS,
    PROGRAM_CAPACITY,
    SP_BITS,
    STACK_CAPACITY,
    WORD_BITS,
    Fault,
    LoweredProgram,
    MachineState,
    Op,
)

PC = slice(0, PC_BITS)
SP = slice(PC.stop, PC.stop + SP_BITS)
STACK = slice(SP.stop, SP.stop + STACK_CAPACITY * WORD_BITS)
LOCALS = slice(STACK.stop, STACK.stop + LOCAL_CAPACITY * WORD_BITS)
HALTED = LOCALS.stop
ERROR = slice(HALTED + 1, HALTED + 4)
OUTPUT = slice(ERROR.stop, ERROR.stop + 8)
OUTPUT_VALID = OUTPUT.stop
STATE_WIDTH = OUTPUT_VALID + 1
OPCODE_COUNT = len(Op)
FETCH_WIDTH = OPCODE_COUNT + WORD_BITS
CHECKPOINT_FORMAT = "neural-vm-wasm-i32-v2"


def _not(g, a):
    return g.one if a == g.zero else g.zero if a == g.one else g.not_(a)


def _and(g, a, b):
    if a == g.zero or b == g.zero:
        return g.zero
    if a == g.one:
        return b
    if b == g.one or a == b:
        return a
    return g.and_(a, b)


def _xor(g, a, b):
    if a == b:
        return g.zero
    if a == g.zero:
        return b
    if b == g.zero:
        return a
    if a == g.one:
        return _not(g, b)
    if b == g.one:
        return _not(g, a)
    return g.linear((a, 1), (b, 1), (_and(g, a, b), -2))


def _add(g, left, right, carry=None):
    """Parallel-prefix adder, returning low bits and the carry-out wire.

    Prefix (generate, propagate) pairs combine in logarithmic depth. Generate
    and propagated-generate are disjoint, so their sum is Boolean OR.
    """
    carry = g.zero if carry is None else carry
    propagate = [_xor(g, a, b) for a, b in zip(left, right, strict=True)]
    generate = [_and(g, a, b) for a, b in zip(left, right, strict=True)]
    groups = list(propagate)
    distance = 1
    while distance < len(left):
        previous_g, previous_p = generate, groups
        generate = list(previous_g)
        groups = list(previous_p)
        for index in range(distance, len(left)):
            incoming = _and(g, previous_p[index], previous_g[index - distance])
            generate[index] = g.total([previous_g[index], incoming])
            groups[index] = _and(g, previous_p[index], previous_p[index - distance])
        distance *= 2
    carries = [
        g.total([flag, _and(g, group, carry)]) for flag, group in zip(generate, groups, strict=True)
    ]
    result = [_xor(g, p, c) for p, c in zip(propagate, [carry] + carries[:-1], strict=True)]
    return result, carries[-1]


def _multiply(g, left, right):
    """Low 32 product bits using a balanced tree of shifted partial products."""
    rows = [
        [g.zero] * shift + [_and(g, left[bit], right[shift]) for bit in range(WORD_BITS - shift)]
        for shift in range(WORD_BITS)
    ]
    while len(rows) > 1:
        rows = [_add(g, rows[i], rows[i + 1])[0] for i in range(0, len(rows), 2)]
    return rows[0]


def build_transition(has_memory: bool = False) -> CompiledCircuit:
    """Construct the full instruction semantics once, before model execution."""
    g = Circuit(STATE_WIDTH + FETCH_WIDTH + (33 if has_memory else 0))
    pc = list(range(PC.start, PC.stop))
    sp = list(range(SP.start, SP.stop))
    stack = [
        list(range(STACK.start + WORD_BITS * i, STACK.start + WORD_BITS * (i + 1)))
        for i in range(STACK_CAPACITY)
    ]
    locals_ = [
        list(range(LOCALS.start + WORD_BITS * i, LOCALS.start + WORD_BITS * (i + 1)))
        for i in range(LOCAL_CAPACITY)
    ]
    op = [g.snap(STATE_WIDTH + i) for i in range(OPCODE_COUNT)]
    immediate = [g.snap(STATE_WIDTH + OPCODE_COUNT + i) for i in range(WORD_BITS)]
    depths = [g.equal(sp, i) for i in range(STACK_CAPACITY + 1)]
    top = g.mux(depths[1:], stack)
    second = g.mux(depths[2:], stack[:-1])
    top_zero = g.equal(top, 0)
    local_addresses = [g.equal(immediate[:5], i) for i in range(LOCAL_CAPACITY)]
    loaded = g.mux(local_addresses, locals_)
    binary_codes = (Op.ADD, Op.SUB, Op.MUL, Op.EQ, Op.NE, Op.LT_U, Op.LT_S, Op.AND, Op.OR, Op.XOR)
    load_codes = (Op.LOAD, Op.LOAD8_S, Op.LOAD8_U, Op.LOAD16_S, Op.LOAD16_U)
    store_codes = (Op.STORE, Op.STORE8, Op.STORE16)
    unary_codes = (
        Op.EQZ,
        Op.LOCAL_SET,
        Op.LOCAL_TEE,
        Op.DROP,
        Op.JZ,
        Op.OUT,
        Op.MEMORY_GROW,
        *load_codes,
    )
    binary = g.or_(*[op[i] for i in (*binary_codes, *store_codes)])
    unary = g.or_(*[op[i] for i in unary_codes])
    underflow = g.or_(g.and_(unary, depths[0]), g.and_(binary, g.or_(depths[0], depths[1])))
    overflow = g.and_(
        g.or_(op[Op.CONST], op[Op.LOCAL_GET], op[Op.MEMORY_SIZE]), depths[STACK_CAPACITY]
    )
    invalid_local = g.and_(
        g.or_(op[Op.LOCAL_GET], op[Op.LOCAL_SET], op[Op.LOCAL_TEE]), g.or_(*immediate[5:])
    )
    memory_fault = (
        STATE_WIDTH + FETCH_WIDTH + 32
        if has_memory
        else g.or_(*[op[i] for i in (*load_codes, *store_codes, Op.MEMORY_SIZE, Op.MEMORY_GROW)])
    )
    fault_conditions = [
        op[Op.INVALID],
        underflow,
        overflow,
        invalid_local,
        op[Op.TRAP],
        memory_fault,
    ]
    faults = []
    fault = g.zero
    for condition in fault_conditions:
        faults.append(g.and_(condition, g.not_(fault)))
        fault = g.or_(fault, condition)
    active = g.not_(HALTED)
    executing = g.and_(active, g.not_(fault), g.not_(op[Op.HALT]))
    ops = [g.and_(executing, wire) for wire in op]
    jump = g.or_(ops[Op.JMP], g.and_(ops[Op.JZ], top_zero))
    incremented_pc, _ = _add(g, pc, g.constant(1, PC_BITS))
    next_pc = [
        g.select(executing, g.select(jump, imm, inc), old)
        for old, inc, imm in zip(pc, incremented_pc, immediate[:PC_BITS], strict=True)
    ]
    grow = g.or_(ops[Op.CONST], ops[Op.LOCAL_GET], ops[Op.MEMORY_SIZE])
    shrink = g.or_(*[ops[i] for i in (*binary_codes, Op.LOCAL_SET, Op.DROP, Op.JZ, Op.OUT)])
    shrink_two = g.or_(*[ops[i] for i in store_codes])
    delta = [g.total([grow, shrink])] + [g.or_(shrink, shrink_two)] * (SP_BITS - 1)
    next_sp, _ = _add(g, sp, delta)

    added, _ = _add(g, second, top)
    subtracted, no_borrow = _add(g, second, [_not(g, bit) for bit in top], g.one)
    multiplied = _multiply(g, second, top)
    xor = [_xor(g, a, b) for a, b in zip(second, top, strict=True)]
    equal = g.equal(xor, 0)
    unsigned_less = _not(g, no_borrow)
    signed_less = g.select(_xor(g, second[-1], top[-1]), second[-1], unsigned_less)

    def bool_word(wire):
        return [wire] + [g.zero] * (WORD_BITS - 1)

    binary_values = [
        added,
        subtracted,
        multiplied,
        bool_word(equal),
        bool_word(_not(g, equal)),
        bool_word(unsigned_less),
        bool_word(signed_less),
        [_and(g, a, b) for a, b in zip(second, top, strict=True)],
        [g.or_(a, b) for a, b in zip(second, top, strict=True)],
        xor,
    ]
    binary_value = g.mux([ops[i] for i in binary_codes], binary_values)
    pushed = g.mux(
        [ops[Op.CONST], ops[Op.LOCAL_GET], ops[Op.MEMORY_SIZE]],
        [immediate, loaded, g.constant(1, WORD_BITS)],
    )
    memory_word = (
        list(range(STATE_WIDTH + FETCH_WIDTH, STATE_WIDTH + FETCH_WIDTH + 32))
        if has_memory
        else [g.zero] * 32
    )
    load_active = g.or_(*[ops[i] for i in load_codes])
    unary_active = g.or_(ops[Op.EQZ], load_active, ops[Op.MEMORY_GROW])
    unary_value = g.mux(
        [ops[Op.EQZ], load_active, ops[Op.MEMORY_GROW]],
        [bool_word(top_zero), memory_word, [g.one] + [g.not_(top_zero)] * 31],
    )
    next_stack = []
    binary_active = g.or_(*[ops[i] for i in binary_codes])
    for index, row in enumerate(stack):
        push_here = g.and_(grow, depths[index])
        binary_here = (
            g.and_(binary_active, depths[index + 2]) if index < STACK_CAPACITY - 1 else g.zero
        )
        unary_here = g.and_(unary_active, depths[index + 1])
        clear_here = g.or_(
            g.and_(g.or_(shrink, shrink_two), depths[index + 1]),
            g.and_(shrink_two, depths[index + 2]) if index < STACK_CAPACITY - 1 else g.zero,
        )
        preserve = g.not_(g.or_(push_here, binary_here, unary_here, clear_here))
        for bit, old in enumerate(row):
            next_stack.append(
                g.total(
                    [
                        g.and_(preserve, old),
                        g.and_(push_here, pushed[bit]),
                        g.and_(binary_here, binary_value[bit]),
                        g.and_(unary_here, unary_value[bit]),
                    ]
                )
            )
    writing = g.or_(ops[Op.LOCAL_SET], ops[Op.LOCAL_TEE])
    next_locals = [
        g.select(g.and_(writing, flag), value, old)
        for flag, row in zip(local_addresses, locals_, strict=True)
        for value, old in zip(top, row, strict=True)
    ]
    next_halted = g.or_(HALTED, g.and_(active, g.or_(fault, op[Op.HALT])))
    next_error = [
        g.select(
            g.and_(active, fault),
            g.total([flag for code, flag in enumerate(faults, 1) if code & (1 << bit)]),
            ERROR.start + bit,
        )
        for bit in range(3)
    ]
    next_output = [g.and_(ops[Op.OUT], bit) for bit in top[:8]]
    return g.compile(
        next_pc
        + next_sp
        + next_stack
        + next_locals
        + [next_halted]
        + next_error
        + next_output
        + [ops[Op.OUT]]
    )


class ProgramAttention(nn.Module):
    def __init__(self, address_weight, address_bias, program_weight):
        super().__init__()
        if not isinstance(program_weight, torch.Tensor) or program_weight.ndim != 2:
            raise ValueError("Instruction projection must be a matrix")
        for tensor, shape in (
            (address_weight, (PROGRAM_CAPACITY, PC_BITS)),
            (address_bias, (PROGRAM_CAPACITY,)),
            (program_weight, (program_weight.shape[0], PROGRAM_CAPACITY)),
        ):
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
                raise ValueError("Invalid i32 attention dimensions")
            if (
                tensor.layout != torch.strided
                or tensor.dtype != torch.float64
                or tensor.device.type != "cpu"
                or not bool(torch.isfinite(tensor).all())
            ):
                raise ValueError("Attention weights must be finite dense CPU FP64 tensors")
        if program_weight.shape[0] not in (22 + WORD_BITS, FETCH_WIDTH):
            raise ValueError("Unsupported attention instruction width")
        self.address_weight = nn.Parameter(address_weight, requires_grad=False)
        self.address_bias = nn.Parameter(address_bias, requires_grad=False)
        self.program_weight = nn.Parameter(program_weight, requires_grad=False)

    def forward(self, state):
        scores = F.linear(state[:, PC], self.address_weight, self.address_bias)
        return F.linear(torch.softmax(scores, dim=-1), self.program_weight)


class WasmCPU(nn.Module):
    def __init__(
        self,
        fetch,
        transition,
        parameter_count,
        result_count,
        local_count,
        export_name,
        memory_module=None,
        initializer=None,
    ):
        super().__init__()
        if (
            transition.input_width
            != STATE_WIDTH
            + fetch.program_weight.shape[0]
            + (33 if memory_module is not None else 0)
            or transition.readout.shape[0] != STATE_WIDTH
        ):
            raise ValueError("Invalid i32 transition dimensions")
        if (
            type(parameter_count) is not int
            or type(local_count) is not int
            or not 0 <= parameter_count <= local_count <= LOCAL_CAPACITY
        ):
            raise ValueError("Invalid i32 parameter/local metadata")
        if (
            type(result_count) is not int
            or result_count not in (0, 1)
            or not isinstance(export_name, str)
        ):
            raise ValueError("Invalid i32 result/export metadata")
        self.fetch = fetch
        self.transition = transition
        self.parameter_count = parameter_count
        self.result_count = result_count
        self.local_count = local_count
        self.export_name = export_name
        self.memory_module = memory_module
        if memory_module is not None and fetch.program_weight.shape[0] != FETCH_WIDTH:
            raise ValueError("Memory models require the current instruction projection width")
        if (memory_module is None) != (initializer is None):
            raise ValueError("Memory module and initializer must occur together")
        if initializer is not None:
            if (
                not isinstance(initializer, torch.Tensor)
                or initializer.shape != (MEMORY_BYTES, 8)
                or initializer.dtype != torch.float64
                or initializer.device.type != "cpu"
                or not bool(torch.all((initializer == 0) | (initializer == 1)))
            ):
                raise ValueError("Memory initializer must be a binary CPU FP64 page")
            self.initializer = nn.Parameter(initializer, requires_grad=False)
        else:
            self.register_parameter("initializer", None)

    @property
    def memory_image(self):
        return None if self.initializer is None else decode_memory(self.initializer.unsqueeze(0))

    def forward(self, state):
        if self.memory_module is not None:
            core, memory = state
            fetched = self.fetch(core)
            loaded, fault, next_memory = self.memory_module(core, fetched, memory)
            next_core = self.transition(torch.cat((core, fetched, loaded, fault), dim=-1))
            return next_core, next_memory
        return self.transition(torch.cat((state, self.fetch(state)), dim=-1))

    def statistics(self):
        return {
            **weight_statistics(self),
            "state_bits": STATE_WIDTH,
            "memory_bytes": MEMORY_BYTES if self.memory_module is not None else 0,
            "memory_state_bits": MEMORY_BYTES * 8 if self.memory_module is not None else 0,
            "initializer_coefficients": self.initializer.numel()
            if self.initializer is not None
            else 0,
            "word_bits": WORD_BITS,
            "program_tokens": 0,
            "program_capacity": PROGRAM_CAPACITY,
            "attention_heads": 1,
            "attention_head_dimension": PC_BITS,
            "attention_scale": 32.0,
            "residual_width": self.transition.residual_width,
            "feedforward_layers": len(self.transition.layers),
            "dtype": "float64",
            "device": "cpu",
        }


def compile_model(program: LoweredProgram) -> WasmCPU:
    addresses = torch.tensor(
        [_bits(address, PC_BITS) for address in range(PROGRAM_CAPACITY)], dtype=torch.float64
    )
    signed = 2 * addresses - 1
    values = torch.zeros((FETCH_WIDTH, PROGRAM_CAPACITY), dtype=torch.float64)
    values[Op.INVALID] = 1
    for address, instruction in enumerate(program.instructions):
        code = int(instruction.op)
        code = code if code < OPCODE_COUNT else Op.INVALID
        values[Op.INVALID, address] = 0
        values[code, address] = 1
        values[OPCODE_COUNT:, address] = torch.tensor(
            _bits(instruction.immediate, WORD_BITS), dtype=torch.float64
        )
    memory_module = None
    initializer = None
    if program.memory_image is not None:
        from neural_vm.wasm_memory import NeuralMemory

        memory_module = NeuralMemory()
        initializer = encode_memory(program.memory_image)[0]
    return WasmCPU(
        ProgramAttention(64 * signed, -32 * signed.sum(dim=-1), values),
        build_transition(program.memory_image is not None),
        program.parameter_count,
        program.result_count,
        program.local_count,
        program.export_name,
        memory_module,
        initializer,
    ).eval()


def _bits(value, width):
    return [(value >> bit) & 1 for bit in range(width)]


def encode_state(state: MachineState) -> torch.Tensor:
    state = state.copy()
    values = _bits(state.pc, PC_BITS) + _bits(state.sp, SP_BITS)
    values += [bit for value in state.stack + state.locals for bit in _bits(value, WORD_BITS)]
    values += [int(state.halted)] + _bits(int(state.error), 3)
    values += _bits(state.output_value, 8) + [int(state.output_valid)]
    return torch.tensor([values], dtype=torch.float64)


def decode_state(tensor: torch.Tensor) -> MachineState:
    if tensor.shape != (1, STATE_WIDTH) or not bool(torch.all((tensor == 0) | (tensor == 1))):
        raise ValueError(f"Expected an exactly binary state of shape (1, {STATE_WIDTH})")
    values = tensor[0].to(torch.int64).tolist()
    cursor = 0

    def take(width):
        nonlocal cursor
        result = sum(value << bit for bit, value in enumerate(values[cursor : cursor + width]))
        cursor += width
        return result

    return MachineState(
        pc=take(PC_BITS),
        sp=take(SP_BITS),
        stack=[take(WORD_BITS) for _ in range(STACK_CAPACITY)],
        locals=[take(WORD_BITS) for _ in range(LOCAL_CAPACITY)],
        halted=bool(take(1)),
        error=Fault(take(3)),
        output_value=take(8),
        output_valid=bool(take(1)),
    )


def encode_memory(memory: bytes) -> torch.Tensor:
    """Boundary-only byte-to-bit encoding; never used to repair live memory."""
    if not isinstance(memory, bytes) or len(memory) != MEMORY_BYTES:
        raise ValueError("Expected a complete 65536-byte memory page")
    values = torch.tensor(list(memory), dtype=torch.int64)
    return ((values[:, None] >> torch.arange(8)) & 1).to(torch.float64).unsqueeze(0)


def decode_memory(memory: torch.Tensor) -> bytes:
    """Boundary-only exact byte readout."""
    if memory.shape != (1, MEMORY_BYTES, 8) or not bool(torch.all((memory == 0) | (memory == 1))):
        raise ValueError("Expected an exactly binary full memory page")
    values = (memory[0].to(torch.int64) * (1 << torch.arange(8))).sum(dim=-1)
    return values.to(torch.uint8).numpy().tobytes()


def encode_full_state(state: MachineState):
    core = encode_state(state)
    return core if state.memory is None else (core, encode_memory(state.memory))


def decode_full_state(state) -> MachineState:
    if isinstance(state, tuple):
        core, memory = state
        result = decode_state(core)
        result.memory = decode_memory(memory)
        return result
    return decode_state(state)


def save_model(model: WasmCPU, path: str | PathLike[str]) -> None:
    payload = {
        "format": CHECKPOINT_FORMAT,
        "metadata": {
            name: getattr(model, name)
            for name in ("parameter_count", "result_count", "local_count", "export_name")
        },
        "fetch": {name: parameter.detach() for name, parameter in model.fetch.named_parameters()},
        "transition": {
            "input_width": model.transition.input_width,
            "layers": [
                {
                    "incoming": layer.incoming.detach(),
                    "bias": layer.bias.detach(),
                    "outgoing": layer.outgoing.detach(),
                }
                for layer in model.transition.layers
            ],
            "readout": model.transition.readout.detach(),
        },
    }
    if model.memory_module is not None:
        payload["memory"] = model.memory_module.tensor_payload()
        payload["initializer"] = model.initializer.detach()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _fields(value, names, context):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f"Invalid {context} fields")
    return value


def load_model(path: str | PathLike[str]) -> WasmCPU:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    has_memory = isinstance(raw, dict) and "memory" in raw
    payload = _fields(
        raw,
        ("format", "metadata", "fetch", "transition", "memory", "initializer")
        if has_memory
        else ("format", "metadata", "fetch", "transition"),
        "Wasm checkpoint",
    )
    if payload["format"] not in (CHECKPOINT_FORMAT, "neural-vm-wasm-i32-v1"):
        raise ValueError("Unsupported Wasm checkpoint format")
    metadata = _fields(
        payload["metadata"],
        ("parameter_count", "result_count", "local_count", "export_name"),
        "Wasm metadata",
    )
    fetch = _fields(
        payload["fetch"], ("address_weight", "address_bias", "program_weight"), "Wasm attention"
    )
    transition = _fields(
        payload["transition"], ("input_width", "layers", "readout"), "Wasm transition"
    )
    if not isinstance(transition["layers"], list):
        raise ValueError("Compiled transition layers must be a list")
    layers = []
    for layer in transition["layers"]:
        layer = _fields(layer, ("incoming", "bias", "outgoing"), "Wasm layer")
        layers.append((layer["incoming"], layer["bias"], layer["outgoing"]))
    memory_module = None
    if has_memory:
        from neural_vm.wasm_memory import NeuralMemory

        memory_module = NeuralMemory.from_payload(payload["memory"])
    return WasmCPU(
        ProgramAttention(**fetch),
        CompiledCircuit.from_tensors(transition["input_width"], layers, transition["readout"]),
        **metadata,
        memory_module=memory_module,
        initializer=payload.get("initializer"),
    ).eval()
