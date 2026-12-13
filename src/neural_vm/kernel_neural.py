"""Typed recurrent CPU with frozen control and real, tensor-resident call frames.

Construction consumes the typed IR. Forward uses only frozen affine/ReLU circuits
and tensor address attention; it never consults that IR or a reference executor.
Guest words are 64 bits plus two scalar-kind bits. Small bounded addresses/counters use
exact FP64 scalars. Immutable funcref and branch tables use frozen tensor lookup;
fixed memory32 uses compact FP64 byte cells with tensor-only address selection.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from neural_vm.circuit import Circuit
from neural_vm.float_circuits import BINARY_ARITHMETIC as FLOAT_ARITHMETIC
from neural_vm.float_circuits import COMPARISONS as FLOAT_COMPARISONS
from neural_vm.float_circuits import IDENTITIES as FLOAT_IDENTITIES
from neural_vm.float_circuits import OPERATIONS as FLOAT_OPERATIONS
from neural_vm.float_circuits import (
    emit_float_operation,
    float_signature,
)
from neural_vm.kernel_ir import KINDS, Limits, Module, Value, width
from neural_vm.kernel_scheduling import SCHEDULES, ConditionalKernelMemory, KernelMemorySchedule
from neural_vm.scaling import BinaryCodec, FactorizedAddress
from neural_vm.word_circuits import BINARY_OPERATIONS, UNARY_OPERATIONS, emit_word_operation

VALUE_WIDTH = 66
DEFAULT_LIMITS = Limits()
CONTROL_WIDTH = 14  # pc, sp, depth, status, error, output-valid, output-byte bits
INSTRUCTION_WIDTH = 68  # operation, 64 immediate bits, height, trim flag, result arity
FRAME_WIDTH = 3  # function index + 1, return PC, operand base
STATUS = ("running", "returned", "trap", "resource_limit", "invalid", "host_request")
ERROR = (
    None,
    "unreachable",
    "integer_divide_by_zero",
    "integer_overflow",
    "operand_values",
    "call_depth",
    "operand_underflow",
    "invalid_program_counter",
    "memory_out_of_bounds",
    "table_out_of_bounds",
    "uninitialized_element",
    "indirect_call_type_mismatch",
)
_PLAIN = (
    "host.call",
    "nop",
    "unreachable",
    "return",
    "call",
    "call_indirect",
    "br_table",
    "jump",
    "jump_if",
    "jump_if_zero",
    "stack.trim",
    "local.get",
    "local.set",
    "local.tee",
    "global.get",
    "global.set",
    "drop",
    "select",
    "out",
    "i32.const",
    "i64.const",
    "f32.const",
    "f64.const",
)
REINTERPRETS = frozenset(
    ("i32.reinterpret_f32", "i64.reinterpret_f64", "f32.reinterpret_i32", "f64.reinterpret_i64")
)
LOADS = {
    f"{kind}.{op}": size
    for kind, width in (("i32", 4), ("i64", 8))
    for op, size in {
        "load": width,
        "load8_s": 1,
        "load8_u": 1,
        "load16_s": 2,
        "load16_u": 2,
        **({"load32_s": 4, "load32_u": 4} if kind == "i64" else {}),
    }.items()
}
STORES = {
    f"{kind}.{op}": size
    for kind, width in (("i32", 4), ("i64", 8))
    for op, size in {
        "store": width,
        "store8": 1,
        "store16": 2,
        **({"store32": 4} if kind == "i64" else {}),
    }.items()
}
LOADS.update({"f32.load": 4, "f64.load": 8})
STORES.update({"f32.store": 4, "f64.store": 8})


def _frozen(value):
    return nn.Parameter(torch.as_tensor(value, dtype=torch.float64), requires_grad=False)


def _word(value, kind):
    value = Value(kind, value)
    return [(value.bits >> bit) & 1 for bit in range(64)] + [
        (KINDS.index(kind) >> bit) & 1 for bit in range(2)
    ]


class ScalarAddress(nn.Module):
    """Exact bounded scalar address decoder; zero means no selected row."""

    def __init__(self, count):
        super().__init__()
        self.positions = _frozen(torch.arange(1, count + 1, dtype=torch.float64))

    def forward(self, address):
        difference = address.unsqueeze(-1) - self.positions
        return F.relu(1 - F.relu(difference) - F.relu(-difference))


class FrozenTable(nn.Module):
    """Factorized attention over immutable rows, including a zero-address row.

    Rows contain bits and bounded metadata, never an inexact packed i64. The two
    contractions still inspect all coefficients: this is compact O(N) lookup.
    """

    def __init__(self, rows):
        super().__init__()
        capacity = max(4, 1 << (len(rows) - 1).bit_length())
        self.decoder = FactorizedAddress(capacity)
        self.codec = BinaryCodec(self.decoder.bits)
        values = torch.zeros((capacity, len(rows[0])), dtype=torch.float64)
        values[: len(rows)] = torch.as_tensor(rows, dtype=torch.float64)
        self.values = _frozen(
            values.reshape(self.decoder.rows, self.decoder.columns, -1)
            .permute(1, 0, 2)
            .contiguous()
        )

    def forward(self, address):
        high, low = self.decoder(self.codec.unpack(address))
        columns = F.linear(low, self.values.flatten(start_dim=1).T).reshape(
            address.shape[0], self.decoder.rows, self.values.shape[-1]
        )
        return torch.bmm(high.unsqueeze(1), columns).squeeze(1)


@dataclass
class NeuralState:
    control: torch.Tensor
    operands: torch.Tensor
    frames: torch.Tensor
    locals: torch.Tensor
    globals: torch.Tensor
    memory: torch.Tensor | None = None

    def clone(self):
        return NeuralState(*(value.clone() for value in self.tensors()))

    def tensors(self):
        core = (self.control, self.operands, self.frames, self.locals, self.globals)
        return core if self.memory is None else (*core, self.memory)


class _Wires:
    def __init__(self):
        self.width = 0

    def take(self, count):
        result = list(range(self.width, self.width + count))
        self.width += count
        return result


def _memory_request(operations):
    layout = _Wires()
    control = layout.take(CONTROL_WIDTH)
    instruction = layout.take(INSTRUCTION_WIDTH)
    top, second, third = [layout.take(VALUE_WIDTH) for _ in range(3)]
    g = Circuit(layout.width)
    flags = {}
    for index, name in enumerate(operations, 1):
        above = g.linear((instruction[0], 1), bias=-index)
        below = g.linear((instruction[0], -1), bias=index)
        flags[name] = g.linear((above, -1), (below, -1), bias=1)
    loads = g.total([flags[name] for name in operations if name in LOADS])
    stores = g.total([flags[name] for name in operations if name in STORES])
    running = g.linear((control[3], -1), bias=1)
    active = g.and_(running, g.total([loads, stores]))
    address = g.mux([loads, stores], [top[:32], second[:32]])
    lanes = [
        g.total([flags[name] for name in operations if (LOADS | STORES).get(name, 0) > lane])
        for lane in range(8)
    ]
    grow = g.and_(running, flags.get("memory.grow", g.zero))
    copy = g.and_(running, flags.get("memory.copy", g.zero))
    bulk = g.and_(
        running, g.total([flags.get("memory.copy", g.zero), flags.get("memory.fill", g.zero)])
    )
    return g.compile(
        address
        + instruction[1:33]
        + top[:64]
        + lanes
        + [stores, active, grow]
        + third[:32]
        + second[:32]
        + top[:32]
        + [copy, bulk]
    )


def _routing(operations, table_size):
    """Produce bounded lookup addresses, without host opcode or index routing."""
    layout = _Wires()
    instruction, top = layout.take(INSTRUCTION_WIDTH), layout.take(VALUE_WIDTH)
    g = Circuit(layout.width)

    def op(name):
        if name not in operations:
            return g.zero
        index = operations.index(name) + 1
        above = g.linear((instruction[0], 1), bias=-index)
        below = g.linear((instruction[0], -1), bias=index)
        return g.linear((above, -1), (below, -1), bias=1)

    def gate(flag, value):
        return g.linear((value, 1), (flag, 2**33), bias=-(2**33))

    index = g.linear(*[(bit, 2**i) for i, bit in enumerate(top[:32])])
    immediate = g.linear(*[(bit, 2**i) for i, bit in enumerate(instruction[1:33])])
    indirect = op("call_indirect")
    above = g.linear((index, 1), bias=1 - table_size)
    at_or_beyond = g.linear((above, 1), (g.linear((above, 1), bias=-1), -1))
    table_address = gate(indirect, g.linear((index, 1), bias=1))
    # br_table rows encode first target address and explicit-label count; the
    # default is the final row. Unsigned selectors never wrap into the vector.
    clipped_index = g.linear((index, 1), (g.linear((index, 1), (instruction[65], -1)), -1))
    branch_address = gate(op("br_table"), g.total([immediate, clipped_index]))
    return g.compile([indirect, table_address, g.and_(indirect, at_or_beyond), branch_address])


def _controller(
    operations,
    limits,
    has_memory=False,
    has_routing=False,
    has_float_experts=False,
    integer_operations=frozenset(),
):
    layout = _Wires()
    control = layout.take(CONTROL_WIDTH)
    instruction = layout.take(INSTRUCTION_WIDTH)
    frame = layout.take(FRAME_WIDTH)
    callee = layout.take(4 + 2 * limits.locals_per_frame)
    current = layout.take(4 + 2 * limits.locals_per_frame)
    top, second, third, local, global_ = [layout.take(VALUE_WIDTH) for _ in range(5)]
    memory_response = layout.take(129) if has_memory else []
    routing_response = layout.take(6) if has_routing else []
    float_response = layout.take(64) if has_float_experts else []
    integer_response = layout.take(66) if integer_operations else []
    g = Circuit(layout.width)
    pc, sp, depth, status, error = control[:5]
    imm = instruction[1:65]
    immediate = g.linear(*[(wire, 2**bit) for bit, wire in enumerate(imm[:32])])
    height, trim_flag, arity = instruction[65:]
    base = frame[2]

    def scalar_equal(a, b):
        difference = g.total([g.linear((a, 1), (b, -1)), g.linear((b, 1), (a, -1))])
        return g.linear((difference, -1), bias=1)

    def constant(value):
        return g.linear(bias=value)

    def positive(value):
        return g.linear((value, 1), (g.linear((value, 1), bias=-1), -1))

    def greater(a, b):
        return positive(g.linear((a, 1), (b, -1)))

    def gate(flag, value, bound=2**33):
        return g.linear((value, 1), (flag, bound), bias=-bound)

    def select(flag, yes, no):
        return g.total([gate(flag, yes), gate(g.not_(flag), no)])

    flags = {
        name: scalar_equal(instruction[0], constant(i + 1)) for i, name in enumerate(operations)
    }

    def op(name):
        return flags.get(name, g.zero)

    def group(*names):
        return g.total([op(name) for name in names])

    # All choices below are graph construction. Optional experts supply results
    # through tensor predicates; there is no data-dependent Python dispatch.
    values, value_flags, pop_terms, division_zero, division_overflow = [], [], [], [], []
    comparisons = {
        "eq",
        "ne",
        "lt_s",
        "lt_u",
        "le_s",
        "le_u",
        "gt_s",
        "gt_u",
        "ge_s",
        "ge_u",
        "eqz",
    }
    for name in operations:
        if not name.startswith(("i32.", "i64.", "f32.", "f64.")) or name.endswith(".const"):
            continue
        if name in LOADS or name in STORES:
            continue
        kind, operation = name.split(".")
        word_width = width(kind)
        if kind.startswith("f") or name in REINTERPRETS:
            float_op = "reinterpret" if name in REINTERPRETS else operation
            input_count, output_count = float_signature(float_op, word_width)
            binary = float_op in FLOAT_ARITHMETIC | FLOAT_COMPARISONS or float_op == "copysign"
            inputs = second[:word_width] + top[:word_width] if binary else top[:input_count]
            result = (
                float_response[:output_count]
                if has_float_experts and float_op not in FLOAT_IDENTITIES
                else emit_float_operation(g, float_op, word_width, inputs)
            )
            result_kind = "i32" if float_op in FLOAT_COMPARISONS else kind
            values.append(
                result
                + [g.zero] * (64 - len(result))
                + [g.one if (KINDS.index(result_kind) >> bit) & 1 else g.zero for bit in range(2)]
            )
            value_flags.append(op(name))
            pop_terms.append((op(name), 2 if binary else 1))
            continue
        if operation in BINARY_OPERATIONS:
            inputs = second[:word_width] + top[:word_width]
            pop_terms.append((op(name), 2))
        else:
            source_width = (
                64
                if operation == "wrap_i64"
                else 32
                if operation.startswith("extend_i32")
                else word_width
            )
            inputs = top[:source_width]
            pop_terms.append((op(name), 1))
        if name in integer_operations:
            result = integer_response[:word_width]
            if operation in ("div_u", "div_s", "rem_u", "rem_s"):
                result = result + integer_response[64:66]
        else:
            result = emit_word_operation(g, operation, word_width, inputs)
        if len(result) > word_width:
            division_zero.append(g.and_(op(name), result[word_width]))
            division_overflow.append(g.and_(op(name), result[word_width + 1]))
        values.append(
            result[:word_width]
            + [g.zero] * (64 - word_width)
            + [g.one if kind == "i64" and operation not in comparisons else g.zero, g.zero]
        )
        value_flags.append(op(name))
    alu = g.total(value_flags)
    loads = g.total([op(name) for name in operations if name in LOADS])
    stores = g.total([op(name) for name in operations if name in STORES])
    if has_memory:
        for name, size in LOADS.items():
            if name not in operations:
                continue
            kind = name[:3]
            word_width = width(kind)
            sign = memory_response[size * 8 - 1] if name.endswith("_s") else g.zero
            values.append(
                memory_response[: size * 8]
                + [sign] * (word_width - size * 8)
                + [g.zero] * (64 - word_width)
                + [g.one if (KINDS.index(kind) >> bit) & 1 else g.zero for bit in range(2)]
            )
            value_flags.append(op(name))
        values.extend(
            [memory_response[65:97] + [g.zero] * 34, memory_response[97:129] + [g.zero] * 34]
        )
        value_flags.extend([op("memory.size"), op("memory.grow")])
    const = group("i32.const", "i64.const", "f32.const", "f64.const")
    values.extend(
        [
            imm + [group("i64.const", "f64.const"), group("f32.const", "f64.const")],
            local,
            global_,
            [
                g.select(g.not_(g.equal(top[:32], 0)), a, b)
                for a, b in zip(third, second, strict=True)
            ],
        ]
    )
    value_flags.extend([const, op("local.get"), op("global.get"), op("select")])
    normal_value = g.mux(value_flags, values)
    normal_push = g.total(
        [
            alu,
            const,
            op("local.get"),
            op("global.get"),
            op("select"),
            loads,
            op("memory.size"),
            op("memory.grow"),
        ]
    )
    pop_terms.extend(
        [
            (
                group(
                    "local.set", "global.set", "drop", "jump_if", "jump_if_zero", "out", "br_table"
                ),
                1,
            ),
            (op("select"), 3),
            (loads, 1),
            (stores, 2),
            (op("memory.grow"), 1),
            (group("memory.copy", "memory.fill"), 3),
        ]
    )
    indirect = op("call_indirect")
    call = group("call", "call_indirect")
    ret = op("return")
    nargs, nresults = callee[1], current[2]
    pops = g.total([g.linear(*pop_terms), gate(call, nargs), indirect])
    normal_sp = g.linear((sp, 1), (pops, -1), (normal_push, 1))
    condition_zero = g.equal(top[:32], 0)
    branch = g.total(
        [
            op("jump"),
            op("br_table"),
            g.and_(op("jump_if"), g.not_(condition_zero)),
            g.and_(op("jump_if_zero"), condition_zero),
        ]
    )
    trim = g.or_(g.and_(branch, trim_flag), op("stack.trim"))
    trim_height = select(op("stack.trim"), immediate, height)
    branch_target, callee_id = immediate, g.linear((immediate, 1), bias=1)
    table_bounds = table_null = table_type = g.zero
    if has_routing:
        _, table_bounds, table_function, table_signature, target_pc, target_height = (
            routing_response
        )
        callee_id = select(indirect, table_function, callee_id)
        branch_target = select(op("br_table"), target_pc, immediate)
        trim_height = select(op("br_table"), target_height, trim_height)
        table_null = g.and_(indirect, scalar_equal(table_function, g.zero), g.not_(table_bounds))
        table_type = g.and_(
            indirect,
            g.not_(scalar_equal(table_signature, immediate)),
            g.not_(g.or_(table_bounds, table_null)),
        )
    trimmed_sp = g.total([base, trim_height, arity])
    next_sp = select(ret, g.total([base, nresults]), select(trim, trimmed_sp, normal_sp))
    next_pc = select(
        call,
        callee[0],
        select(ret, frame[1], select(branch, branch_target, g.linear((pc, 1), bias=1))),
    )
    next_depth = g.linear((depth, 1), (call, 1), (ret, -1))
    root_return = g.and_(ret, scalar_equal(depth, g.one))
    branch_result = g.and_(trim, arity)
    return_result = g.and_(ret, nresults)
    special_value = [
        g.select(group("jump_if", "jump_if_zero", "br_table"), b, a)
        for a, b in zip(top, second, strict=True)
    ]
    value = g.mux([normal_push, branch_result, return_result], [normal_value, special_value, top])
    write = g.or_(normal_push, branch_result, return_result)
    write_address = gate(write, next_sp)
    available = g.linear((sp, 1), (base, -1))
    required = g.total([pops, gate(ret, nresults), op("local.tee")])
    underflow = greater(required, available)
    operand_limit = greater(next_sp, constant(limits.operand_values))
    frame_limit = g.and_(call, scalar_equal(depth, constant(limits.call_depth)))
    invalid_pc = scalar_equal(instruction[0], g.zero)
    conditions = [
        (op("unreachable"), 2, 1),
        (g.or_(*division_zero), 2, 2),
        (g.or_(*division_overflow), 2, 3),
        (table_bounds, 2, 9),
        (table_null, 2, 10),
        (table_type, 2, 11),
        (operand_limit, 3, 4),
        (frame_limit, 3, 5),
        (underflow, 4, 6),
        (invalid_pc, 4, 7),
        (memory_response[64] if has_memory else g.zero, 2, 8),
    ]
    errors, prior = [], g.zero
    for fault, fault_status, fault_code in conditions:
        errors.append((g.and_(fault, g.not_(prior)), fault_status, fault_code))
        prior = g.or_(prior, fault)
    running = scalar_equal(status, g.zero)
    execute = g.and_(running, g.not_(prior))
    fail = g.and_(running, prior)
    fault_status = g.linear(*[(wire, code) for wire, code, _ in errors])
    new_status = select(
        fail,
        fault_status,
        select(
            g.and_(execute, op("host.call")),
            constant(5),
            select(g.and_(execute, root_return), g.one, status),
        ),
    )
    new_error = select(fail, g.linear(*[(wire, code) for wire, _, code in errors]), error)
    output = g.and_(execute, op("out"))
    new_control = [
        select(execute, new, old)
        for new, old in zip([next_pc, next_sp, next_depth], control[:3], strict=True)
    ]
    new_control += [new_status, new_error, output] + [g.and_(output, bit) for bit in top[:8]]
    new_frame = [
        callee_id,
        g.linear((pc, 1), bias=1),
        g.linear((sp, 1), (nargs, -1), (indirect, -1)),
    ]
    # Outputs drive generic attention writes; values and addresses are neural.
    return g.compile(
        new_control
        + [write_address]
        + value
        + [
            g.and_(execute, group("local.set", "local.tee")),
            g.and_(execute, op("global.set")),
            g.and_(execute, call),
            g.and_(execute, ret),
            execute,
        ]
        + new_frame
    )


class KernelCPU(nn.Module):
    def __init__(
        self,
        program,
        functions,
        transition,
        limits,
        exports,
        function_metadata,
        operations,
        initial_globals,
        global_mutable,
        memory_module=None,
        memory_initializer=None,
        memory_request=None,
        start=None,
        routing=None,
        indirect_table=None,
        branch_targets=None,
        table_size=None,
        memory_schedule="dense",
        memory_backend="byte",
        float_experts=None,
        float_schedule="inline",
        host_imports=None,
        host_return=None,
        global_exports=None,
        table_storage="dense",
        integer_experts=None,
        integer_schedule="inline",
        circuit_backend="sparse",
    ):
        super().__init__()
        self.program, self.functions, self.transition = program, functions, transition
        self.limits, self.exports = limits, exports
        self.function_metadata = function_metadata
        self.host_imports = {} if host_imports is None else dict(host_imports)
        self.host_return = host_return
        self.global_exports = {} if global_exports is None else dict(global_exports)
        if table_storage not in ("dense", "packed"):
            raise ValueError("table_storage must be dense or packed")
        self.table_storage = table_storage
        self.operations = tuple(operations)
        self.initial_globals = _frozen(initial_globals)
        self.global_mutable = tuple(global_mutable)
        self.memory_module, self.memory_request, self.start = memory_module, memory_request, start
        self.routing, self.indirect_table, self.branch_targets = (
            routing,
            indirect_table,
            branch_targets,
        )
        self.table_size = table_size
        if memory_schedule not in SCHEDULES:
            raise ValueError(f"memory_schedule must be one of {SCHEDULES}")
        self.memory_schedule = memory_schedule
        if memory_backend not in ("byte", "packed"):
            raise ValueError("memory_backend must be byte or packed")
        self.memory_backend = memory_backend
        if float_schedule not in ("inline", "dense", "conditional"):
            raise ValueError("float_schedule must be inline, dense or conditional")
        self.float_experts, self.float_schedule = float_experts, float_schedule
        if integer_schedule not in ("inline", "dense", "conditional"):
            raise ValueError("integer_schedule must be inline, dense or conditional")
        self.integer_experts, self.integer_schedule = integer_experts, integer_schedule
        if circuit_backend not in ("sparse", "compact"):
            raise ValueError("circuit_backend must be sparse or compact")
        self.circuit_backend = circuit_backend
        self.memory_scheduler = (
            None
            if memory_module is None
            else KernelMemorySchedule(
                memory_schedule,
                scalar=any(name in LOADS or name in STORES for name in operations),
                bulk=any(name in ("memory.copy", "memory.fill") for name in operations),
                grow="memory.grow" in operations,
            )
        )
        self.memory_initializer = (
            None if memory_initializer is None else _frozen(memory_initializer)
        )
        self.stack_address = ScalarAddress(limits.operand_values)
        self.frame_address = ScalarAddress(limits.call_depth)
        self.local_address = ScalarAddress(limits.locals_per_frame)
        self.global_address = ScalarAddress(max(1, len(initial_globals)))
        self.imm_codec = BinaryCodec(32)
        self.local_positions = _frozen(torch.arange(limits.locals_per_frame, dtype=torch.float64))

    def forward(self, state):
        control, stack, frames, locals_, globals_ = state.tensors()[:5]
        instruction = self.program(control[:, 0])
        immediate = self.imm_codec.pack(instruction[:, 1:33])
        current_frame_mask = self.frame_address(control[:, 2])
        frame = torch.bmm(current_frame_mask.unsqueeze(1), frames).squeeze(1)
        current = self.functions(frame[:, 0])
        # Always three stack reads, even when the local capacity is one or two.
        stack_addresses = torch.cat(
            (control[:, 1:2], control[:, 1:2] - 1, control[:, 1:2] - 2), dim=1
        )
        values = torch.bmm(self.stack_address(stack_addresses), stack)
        routing_response = None
        indirect_skip = torch.zeros_like(control[:, :1])
        callee_address = immediate + 1
        if self.routing is not None:
            route = self.routing(torch.cat((instruction, values[:, 0]), dim=1))
            indirect_row = self.indirect_table(route[:, 1])
            branch_row = self.branch_targets(route[:, 3])
            indirect_skip = route[:, :1]
            callee_address = callee_address * (1 - route[:, 0]) + indirect_row[:, 0] * route[:, 0]
            routing_response = torch.cat(
                (route[:, :1], route[:, 2:3], indirect_row, branch_row), dim=1
            )
        callee = self.functions(callee_address)
        active_locals = torch.einsum("bd,bdlv->blv", current_frame_mask, locals_)
        local_mask = self.local_address(immediate + 1)
        local = torch.bmm(local_mask.unsqueeze(1), active_locals).squeeze(1)
        global_mask = self.global_address(immediate + 1)
        global_ = torch.bmm(global_mask.unsqueeze(1), globals_).squeeze(1)
        transition_inputs = [
            control,
            instruction,
            frame,
            callee,
            current,
            values.flatten(start_dim=1),
            local,
            global_,
        ]
        proposed_memory = None
        if self.memory_module is not None:
            request = self.memory_request(
                torch.cat((control, instruction, values.flatten(start_dim=1)), dim=1)
            )
            read, fault, grow, proposed_memory = self.memory_scheduler(
                self.memory_module, state.memory, request
            )
            size = self.memory_module.size(state.memory)
            transition_inputs.append(torch.cat((read, fault, size, grow), dim=1))
        if routing_response is not None:
            transition_inputs.append(routing_response)
        if self.float_experts is not None:
            # Cond inputs may not alias even when these two stack views are
            # disjoint. Cloning two 64-bit payloads avoids copying guest state.
            left, right = values[:, 1, :64], values[:, 0, :64]
            if self.float_schedule == "conditional":
                left, right = left.clone(), right.clone()
            transition_inputs.append(self.float_experts(instruction[:, 0], left, right))
        if self.integer_experts is not None:
            left, right = values[:, 1, :64], values[:, 0, :64]
            if self.integer_schedule == "conditional":
                left, right = left.clone(), right.clone()
            transition_inputs.append(self.integer_experts(instruction[:, 0], left, right))
        result = self.transition(torch.cat(transition_inputs, dim=1))
        new_control = result[:, :CONTROL_WIDTH]
        offset = CONTROL_WIDTH
        write_address = result[:, offset]
        value = result[:, offset + 1 : offset + 1 + VALUE_WIDTH]
        offset += 1 + VALUE_WIDTH
        local_write, global_write, call, ret, execute = result[:, offset : offset + 5].unbind(-1)
        new_frame = result[:, offset + 5 : offset + 8]
        stack_write = self.stack_address(write_address) * execute.unsqueeze(-1)
        # Exact prefix mask for the new height. Faulted instructions preserve
        # every raw tensor; popped/inactive slots are canonically zero.
        delta = new_control[:, 1:2] - self.stack_address.positions + 1
        keep = (F.relu(delta) - F.relu(delta - 1)) * execute.unsqueeze(-1) + (
            1 - execute.unsqueeze(-1)
        )
        next_stack = stack * (keep - stack_write).unsqueeze(-1) + stack_write.unsqueeze(
            -1
        ) * value.unsqueeze(1)
        local_write_mask = (
            current_frame_mask.unsqueeze(-1) * local_mask.unsqueeze(1) * local_write[:, None, None]
        )
        next_locals = (
            locals_ * (1 - local_write_mask.unsqueeze(-1))
            + local_write_mask.unsqueeze(-1) * values[:, 0, None, None, :]
        )
        called_frame_mask = self.frame_address(control[:, 2] + 1) * call.unsqueeze(-1)
        returned_frame_mask = current_frame_mask * ret.unsqueeze(-1)
        argument_addresses = (
            control[:, 1:2] - callee[:, 1:2] - indirect_skip + self.local_positions + 1
        )
        arguments = torch.bmm(self.stack_address(argument_addresses), stack)
        parameter_delta = callee[:, 1:2] - self.local_positions
        parameter_mask = F.relu(parameter_delta) - F.relu(parameter_delta - 1)
        called_locals = torch.cat(
            (
                arguments[:, :, :64] * parameter_mask.unsqueeze(-1),
                callee[:, 4:].reshape(-1, self.limits.locals_per_frame, 2),
            ),
            dim=-1,
        )
        clear_frames = called_frame_mask + returned_frame_mask
        next_locals = (
            next_locals * (1 - clear_frames[:, :, None, None])
            + called_frame_mask[:, :, None, None] * called_locals[:, None, :, :]
        )
        next_frames = frames * (1 - clear_frames.unsqueeze(-1)) + called_frame_mask.unsqueeze(
            -1
        ) * new_frame.unsqueeze(1)
        global_write_mask = global_mask * global_write.unsqueeze(-1)
        next_globals = (
            globals_ * (1 - global_write_mask.unsqueeze(-1))
            + global_write_mask.unsqueeze(-1) * values[:, 0, None, :]
        )
        next_memory = (
            None
            if proposed_memory is None
            else state.memory + execute[:, None, None] * (proposed_memory - state.memory)
        )
        return NeuralState(
            new_control, next_stack, next_frames, next_locals, next_globals, next_memory
        )

    def resume_host(self, state, response_bits):
        """Apply external response bits through frozen resumption circuitry."""
        if self.host_return is None:
            raise ValueError("model has no host request interface")
        active_frame = torch.bmm(
            self.frame_address(state.control[:, 2]).unsqueeze(1), state.frames
        ).squeeze(1)
        signature = self.functions(active_frame[:, 0])
        return self.host_return(state, response_bits, signature[:, 2:3])

    def initial_state(self, entry="main", parameters=(), *, globals_=None, memory=None):
        """Host call boundary; floats are Value(raw bits) or unsigned bit patterns.

        Python floats are rejected. No guest instruction executes at this boundary.
        """
        if isinstance(entry, str):
            if entry not in self.exports:
                raise ValueError(f"unknown exported function: {entry}")
            entry = self.exports[entry]
        if type(entry) is not int or not 0 <= entry < len(self.function_metadata):
            raise ValueError("invalid entry function")
        metadata = self.function_metadata[entry]
        if len(parameters) != len(metadata["parameters"]):
            raise ValueError("argument count does not match the entry signature")
        args = []
        for kind, parameter in zip(metadata["parameters"], parameters, strict=True):
            if isinstance(parameter, Value):
                if parameter.kind != kind:
                    raise ValueError("argument type mismatch")
                parameter = parameter.bits
            n = width(kind)
            lower = 0 if kind.startswith("f") else -(1 << (n - 1))
            if type(parameter) is not int or not lower <= parameter < 1 << n:
                raise ValueError(f"argument is outside the {kind} input range")
            args.append(_word(parameter, kind))
        control = torch.zeros((1, CONTROL_WIDTH), dtype=torch.float64)
        control[0, :3] = torch.tensor([metadata["entry"], 0, 1], dtype=torch.float64)
        frames = torch.zeros((1, self.limits.call_depth, FRAME_WIDTH), dtype=torch.float64)
        frames[0, 0, 0] = entry + 1
        locals_ = torch.zeros(
            (1, self.limits.call_depth, self.limits.locals_per_frame, VALUE_WIDTH),
            dtype=torch.float64,
        )
        for i, kind in enumerate(metadata["parameters"] + metadata["locals"]):
            locals_[0, 0, i] = torch.tensor(
                args[i] if i < len(args) else _word(0, kind), dtype=torch.float64
            )
        if globals_ is None:
            globals_ = self.initial_globals.unsqueeze(0).clone()
        else:
            if globals_.shape != (1, *self.initial_globals.shape):
                raise ValueError("persistent global tensor shape mismatch")
            if (
                globals_.dtype != torch.float64
                or globals_.device.type != "cpu"
                or not bool(torch.all((globals_ == 0) | (globals_ == 1)))
            ):
                raise ValueError("persistent globals must be CPU FP64 bit tensors")
            for index, mutable in enumerate(self.global_mutable):
                if not mutable and not torch.equal(globals_[0, index], self.initial_globals[index]):
                    raise ValueError("persistent state changed an immutable global")
            globals_ = globals_.clone()
        if self.memory_module is not None:
            if memory is None:
                memory = self.memory_initializer.unsqueeze(0).clone()
            elif memory.shape != (1, *self.memory_initializer.shape):
                raise ValueError("persistent memory tensor shape mismatch")
            else:
                memory = memory.clone()
        elif memory is not None:
            raise ValueError("module has no memory")
        return NeuralState(
            control,
            torch.zeros((1, self.limits.operand_values, VALUE_WIDTH), dtype=torch.float64),
            frames,
            locals_,
            globals_,
            memory,
        )


def compile_kernel_model(
    module: Module,
    *,
    limits=DEFAULT_LIMITS,
    memory_schedule="dense",
    memory_backend="byte",
    float_schedule="inline",
    table_storage="dense",
    integer_schedule="inline",
    circuit_backend="sparse",
    outer_gate=None,
):
    """Compile validated scalar IR, retaining every function once.

    The Wasm frontend performs type and mutability validation. Hand-built IR is
    a trusted construction API for experiments, not a second Wasm validator.
    ``memory_schedule='conditional'`` opts into tensor-conditional component
    execution. The default ``dense`` schedule evaluates every retained memory
    component; neither schedule uses a host opcode interpreter.
    ``memory_backend='packed'`` stores four exact bytes per FP64 word instead
    of one byte per cell; it uses the same guest byte-addressed semantics.
    Float operations are inline by default; ``float_schedule='dense'`` uses
    separate fixed-wire networks and ``'conditional'`` skips inactive experts
    through tensor predicates. These are explicit architecture alternatives.
    ``integer_schedule`` provides the same choice for multiply/divide/remainder.
    ``outer_gate=False`` keeps the original per-expert gating of early v3 models.
    ``circuit_backend='compact'`` stores only live circuit wires between layers.
    """
    if memory_schedule not in SCHEDULES:
        raise ValueError(f"memory_schedule must be one of {SCHEDULES}")
    if memory_backend not in ("byte", "packed"):
        raise ValueError("memory_backend must be byte or packed")
    if table_storage not in ("dense", "packed"):
        raise ValueError("table_storage must be dense or packed")
    if float_schedule not in ("inline", "dense", "conditional"):
        raise ValueError("float_schedule must be inline, dense or conditional")
    if integer_schedule not in ("inline", "dense", "conditional"):
        raise ValueError("integer_schedule must be inline, dense or conditional")
    if circuit_backend not in ("sparse", "compact"):
        raise ValueError("circuit_backend must be sparse or compact")
    if any(
        len(f.local_types) > limits.locals_per_frame or len(f.results) > 1 for f in module.functions
    ):
        raise ValueError("function exceeds configured local/result capacity")
    if max(limits.call_depth, limits.operand_values, limits.locals_per_frame) > 1 << 20:
        raise ValueError("state capacity exceeds bounded scalar-counter profile")
    operations = sorted({i.op for f in module.functions for i in f.instructions} | {"return"})
    for name in operations:
        if (
            name in _PLAIN
            or name in REINTERPRETS
            or name in LOADS
            or name in STORES
            or name in ("memory.size", "memory.grow", "memory.copy", "memory.fill")
        ):
            continue
        parts = name.split(".")
        if len(parts) == 2 and parts[0] in ("f32", "f64") and parts[1] in FLOAT_OPERATIONS:
            float_signature(parts[1], width(parts[0]))
            continue
        if (
            len(parts) != 2
            or parts[0] not in ("i32", "i64")
            or parts[1] not in BINARY_OPERATIONS | UNARY_OPERATIONS
        ):
            raise ValueError(f"unsupported neural kernel operation: {name}")
    metadata, entry = [], 1
    for function in module.functions:
        metadata.append(
            {
                "entry": entry,
                "parameters": list(function.parameters),
                "results": list(function.results),
                "locals": list(function.locals),
                "instruction_count": len(function.instructions),
            }
        )
        entry += len(function.instructions) + 1  # explicit implicit-return sentinel
    if entry > 1 << 24:
        raise ValueError("instruction capacity exceeds the factorized fetch profile")
    rows = [[0] * INSTRUCTION_WIDTH]
    function_rows = [[0] * (4 + 2 * limits.locals_per_frame)]
    signature_ids = {}
    for signature in (*module.types, *module.functions):
        key = (tuple(signature.parameters), tuple(signature.results))
        if key not in signature_ids:
            signature_ids[key] = len(signature_ids) + 1
    indirect_rows = [[0, 0]]
    if module.table_elements is not None:
        if len(module.table_elements) >= 1 << 24:
            raise ValueError("table exceeds the factorized fetch profile")
        for target in module.table_elements:
            function = module.functions[target] if target is not None else None
            indirect_rows.append(
                [0, 0]
                if function is None
                else [target + 1, signature_ids[(function.parameters, function.results)]]
            )
    elif "call_indirect" in operations:
        raise ValueError("call_indirect requires a funcref table")
    branch_rows = [[0, 0]]
    for index, function in enumerate(module.functions):
        info = metadata[index]
        function_rows.append(
            [
                info["entry"],
                len(function.parameters),
                len(function.results),
                len(function.local_types),
            ]
            + [(KINDS.index(t) >> bit) & 1 for t in function.local_types for bit in range(2)]
            + [0] * (2 * (limits.locals_per_frame - len(function.local_types)))
        )
        for instruction in function.instructions:
            immediate = instruction.immediate
            height, trim_flag = (
                instruction.stack_height or 0,
                int(instruction.stack_height is not None),
            )
            if instruction.op in ("i32.const", "f32.const"):
                immediate &= (1 << 32) - 1
            if instruction.op in ("jump", "jump_if", "jump_if_zero"):
                if not 0 <= immediate <= len(function.instructions):
                    raise ValueError("invalid branch target")
                immediate += info["entry"]
            if instruction.op == "call" and not 0 <= immediate < len(module.functions):
                raise ValueError("invalid direct call target")
            if instruction.op == "call_indirect":
                if not 0 <= immediate < len(module.types):
                    raise ValueError("invalid indirect-call type index")
                signature = module.types[immediate]
                immediate = signature_ids[(signature.parameters, signature.results)]
            if instruction.op == "br_table":
                if any(target > len(function.instructions) for target in instruction.targets):
                    raise ValueError("invalid branch table target")
                immediate = len(branch_rows)
                height, trim_flag = len(instruction.targets) - 1, 1
                branch_rows.extend(
                    [target + info["entry"], target_height]
                    for target, target_height in zip(
                        instruction.targets, instruction.branch_heights, strict=True
                    )
                )
                if len(branch_rows) > 1 << 24:
                    raise ValueError("branch tables exceed the factorized fetch profile")
            if instruction.result_arity not in (0, 1):
                raise ValueError("multiple branch results are not supported")
            rows.append(
                [operations.index(instruction.op) + 1]
                + [(immediate >> bit) & 1 for bit in range(64)]
                + [
                    height,
                    trim_flag,
                    instruction.result_arity,
                ]
            )
        rows.append([operations.index("return") + 1] + [0] * (INSTRUCTION_WIDTH - 1))
    globals_ = [_word(item.initial, item.kind) for item in module.globals] or [[0] * VALUE_WIDTH]
    memory_module = memory_initializer = memory_request = None
    if module.memory_image is not None:
        from neural_vm.kernel_memory import KernelMemory

        if memory_backend == "packed":
            from neural_vm.kernel_packed_memory import PackedKernelMemory

            memory_class = PackedKernelMemory
        else:
            memory_class = ConditionalKernelMemory if memory_schedule != "dense" else KernelMemory
        memory_module = memory_class(len(module.memory_image) // 65536)
        memory_initializer = memory_module.encode(module.memory_image)[0]
        memory_request = _memory_request(operations)
    elif any(name in LOADS or name in STORES or name.startswith("memory.") for name in operations):
        raise ValueError("memory instruction requires a memory image")
    has_routing = module.table_elements is not None or "br_table" in operations
    table_size = None if module.table_elements is None else len(module.table_elements)
    float_experts = None
    if float_schedule != "inline" and any(
        name[:3] in ("f32", "f64") and name[4:] in FLOAT_OPERATIONS - FLOAT_IDENTITIES
        for name in operations
    ):
        from neural_vm.float_experts import FloatExperts

        float_experts = FloatExperts(
            operations,
            conditional=float_schedule == "conditional",
            outer_gate=outer_gate,
            circuit_backend="compact" if circuit_backend == "compact" else "fixed",
        )
    integer_experts = None
    integer_operations = frozenset()
    if integer_schedule != "inline":
        from neural_vm.integer_experts import DEFAULT_OPERATIONS, IntegerExperts

        integer_operations = DEFAULT_OPERATIONS.intersection(operations)
        if integer_operations:
            integer_experts = IntegerExperts(
                operations,
                conditional=integer_schedule == "conditional",
                outer_gate=outer_gate,
                select_operations=integer_operations,
                circuit_backend="compact" if circuit_backend == "compact" else "fixed",
            )
    host_imports = {
        index: function.host_import
        for index, function in enumerate(module.functions)
        if function.host_import is not None
    }
    host_return = None
    if host_imports:
        from neural_vm.kernel_host import HostReturn

        host_return = HostReturn(limits.operand_values)
    if table_storage == "packed":
        from neural_vm.kernel_packed_table import PackedFrozenTable

        program = PackedFrozenTable(rows, 1, 64)
        functions = PackedFrozenTable(function_rows, 4, 2 * limits.locals_per_frame)
    else:
        program, functions = FrozenTable(rows), FrozenTable(function_rows)
    transition = _controller(
        operations,
        limits,
        memory_module is not None,
        has_routing,
        float_experts is not None,
        integer_operations,
    )
    routing = _routing(operations, table_size or 0) if has_routing else None
    if circuit_backend == "compact":
        from neural_vm.compact_circuit import CompactCircuit

        transition = CompactCircuit(transition)
        routing = None if routing is None else CompactCircuit(routing)
        memory_request = None if memory_request is None else CompactCircuit(memory_request)
    return KernelCPU(
        program,
        functions,
        transition,
        limits,
        dict(module.exports),
        metadata,
        operations,
        globals_,
        [item.mutable for item in module.globals] or [False],
        memory_module,
        memory_initializer,
        memory_request,
        module.start,
        routing,
        FrozenTable(indirect_rows) if has_routing else None,
        FrozenTable(branch_rows) if has_routing else None,
        table_size,
        memory_schedule,
        memory_backend,
        float_experts,
        float_schedule,
        host_imports,
        host_return,
        module.global_exports,
        table_storage,
        integer_experts,
        integer_schedule,
        circuit_backend,
    ).eval()
