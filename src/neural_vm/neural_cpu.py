"""Bounded recurrent transformer-style CPU with neural instruction fetch and ALU.

The host provides a fixed program-token matrix and feeds each raw state output
back as the next input. It never dispatches a guest instruction. The wire graph
is used only to construct weights; inference runs attention and residual FFNs.
"""

import torch
from torch import nn
from torch.nn import functional as F

from neural_vm.circuit import Circuit, weight_statistics

# Independent layout of the binary recurrent state, least-significant bit first.
PC = slice(0, 8)
SP = slice(8, 13)
STACK = slice(13, 141)
MEMORY = slice(141, 269)
HALTED = 269
ERROR = slice(270, 273)
OUTPUT = slice(273, 281)
OUTPUT_VALID = 281
STATE_WIDTH = 282
OPCODE_COUNT = 13
TOKEN_WIDTH = 8 + OPCODE_COUNT + 8


class InstructionAttention(nn.Module):
    """Standard softmax cross-attention with explicit scale (no implicit sqrt)."""

    def __init__(self):
        super().__init__()
        query = torch.zeros((8, STATE_WIDTH), dtype=torch.float64)
        query[:, PC] = 2 * torch.eye(8, dtype=torch.float64)
        key = torch.zeros((8, TOKEN_WIDTH), dtype=torch.float64)
        key[:, :8] = 2 * torch.eye(8, dtype=torch.float64)
        value = torch.zeros((OPCODE_COUNT + 8, TOKEN_WIDTH), dtype=torch.float64)
        value[:, 8:] = torch.eye(OPCODE_COUNT + 8, dtype=torch.float64)
        self.query = nn.Parameter(query, requires_grad=False)
        self.key = nn.Parameter(key, requires_grad=False)
        self.value = nn.Parameter(value, requires_grad=False)
        self.bias = nn.Parameter(-torch.ones(8, dtype=torch.float64), requires_grad=False)
        self.scale = 32.0

    def forward(self, state: torch.Tensor, program: torch.Tensor) -> torch.Tensor:
        query = F.linear(state, self.query, self.bias)
        keys = F.linear(program, self.key, self.bias)
        values = F.linear(program, self.value)
        scores = query @ keys.T * self.scale
        return torch.softmax(scores, dim=-1) @ values


def build_transition():
    """Encode each instruction's semantics as fixed Boolean and arithmetic gates."""
    g = Circuit(STATE_WIDTH + OPCODE_COUNT + 8)
    pc = list(range(PC.start, PC.stop))
    sp = list(range(SP.start, SP.stop))
    stack = [list(range(STACK.start + 8 * i, STACK.start + 8 * (i + 1))) for i in range(16)]
    memory = [list(range(MEMORY.start + 8 * i, MEMORY.start + 8 * (i + 1))) for i in range(16)]
    op = [g.snap(STATE_WIDTH + i) for i in range(OPCODE_COUNT)]
    immediate = [g.snap(STATE_WIDTH + OPCODE_COUNT + i) for i in range(8)]
    depths = [g.equal(sp, i) for i in range(17)]
    top = g.mux(depths[1:], stack)
    second = g.mux(depths[2:], stack[:-1])
    top_zero = g.equal(top, 0)
    read_addresses = [g.equal(top, i) for i in range(16)]
    write_addresses = [g.equal(second, i) for i in range(16)]
    loaded = g.mux(read_addresses, memory)

    # Fault precedence: invalid opcode, underflow, overflow, invalid address.
    unary = g.or_(*[op[i] for i in (4, 5, 6, 7, 10, 11)])
    binary = g.or_(*[op[i] for i in (2, 3, 8)])
    underflow = g.or_(g.and_(unary, depths[0]), g.and_(binary, g.or_(depths[0], depths[1])))
    overflow = g.and_(g.or_(op[1], op[5]), depths[16])
    bad_address = g.or_(
        g.and_(op[7], g.or_(*top[4:])),
        g.and_(op[8], g.or_(*second[4:])),
    )
    fault_conditions = [op[0], underflow, overflow, bad_address]
    fault_flags = []
    already = g.zero
    for condition in fault_conditions:
        fault_flags.append(g.and_(condition, g.not_(already)))
        already = g.or_(already, condition)
    fault = already
    active = g.not_(HALTED)
    executing = g.and_(active, g.not_(fault), g.not_(op[12]))
    ops = [g.and_(executing, wire) for wire in op]

    jump = g.or_(ops[9], g.and_(ops[10], top_zero))
    incremented_pc = g.add(pc, g.constant(1, 8))
    next_pc = [
        g.select(executing, g.select(jump, imm, inc), old)
        for old, inc, imm in zip(pc, incremented_pc, immediate, strict=True)
    ]
    grow = g.or_(ops[1], ops[5])
    shrink = g.or_(*[ops[i] for i in (2, 3, 6, 10, 11)])
    shrink_two = ops[8]
    # Modulo-32 increments: +1=00001, -1=11111, -2=11110 (LSB first).
    delta = [g.total([grow, shrink])] + [g.total([shrink, shrink_two])] * 4
    next_sp = g.add(sp, delta)

    added = g.add(second, top)
    subtracted = g.add(second, [g.not_(bit) for bit in top], g.one)
    binary_value = [g.select(ops[3], sub, add) for sub, add in zip(subtracted, added, strict=True)]
    pushed = [g.select(ops[1], imm, old) for imm, old in zip(immediate, top, strict=True)]
    unary_value = [
        g.select(ops[4], top_zero if bit == 0 else g.zero, loaded[bit]) for bit in range(8)
    ]
    next_stack = []
    for index, row in enumerate(stack):
        push_here = g.and_(grow, depths[index])
        binary_here = g.and_(g.or_(ops[2], ops[3]), depths[index + 2]) if index < 15 else g.zero
        unary_here = g.and_(g.or_(ops[4], ops[7]), depths[index + 1])
        clear_here = g.or_(
            g.and_(g.or_(shrink, shrink_two), depths[index + 1]),
            g.and_(shrink_two, depths[index + 2]) if index < 15 else g.zero,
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
    next_memory = [
        g.select(g.and_(ops[8], flag), value, old)
        for flag, row in zip(write_addresses, memory, strict=True)
        for value, old in zip(top, row, strict=True)
    ]
    next_halted = g.or_(HALTED, g.and_(active, g.or_(fault, op[12])))
    next_error = [
        g.select(
            g.and_(active, fault),
            g.total([flag for code, flag in enumerate(fault_flags, 1) if code & (1 << bit)]),
            ERROR.start + bit,
        )
        for bit in range(3)
    ]
    next_output = [g.and_(ops[11], bit) for bit in top]
    return g.compile(
        next_pc
        + next_sp
        + next_stack
        + next_memory
        + [next_halted]
        + next_error
        + next_output
        + [ops[11]]
    )


class NeuralCPU(nn.Module):
    """One fixed-weight recurrent instruction step; supports batches of states."""

    def __init__(self):
        super().__init__()
        self.fetch = InstructionAttention()
        self.transition = build_transition()

    def forward(self, state: torch.Tensor, program: torch.Tensor) -> torch.Tensor:
        instruction = self.fetch(state, program)
        return self.transition(torch.cat((state, instruction), dim=-1))

    def statistics(self) -> dict[str, object]:
        return {
            **weight_statistics(self),
            "state_bits": STATE_WIDTH,
            "program_tokens": 256,
            "attention_heads": 1,
            "attention_head_dimension": 8,
            "attention_scale": self.fetch.scale,
            "residual_width": self.transition.residual_width,
            "feedforward_layers": len(self.transition.layers),
            "dtype": "float64",
            "device": "cpu",
        }
