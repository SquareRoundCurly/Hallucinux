"""Exact frozen i32/i64 integer circuits for the next Wasm backend.

Words are LSB-first vectors of Boolean FP64 scalars, never packed into a scalar
that would lose integers above 2**53. Operation selection happens at construction
time. Inference is the existing compiled affine/ReLU network, with no arithmetic
oracle or host opcode dispatcher. These are components, not yet an integrated
64-bit Wasm CPU.

``build_word_circuit(operation, width)`` accepts width 32 or 64. Ordinary unary
operations take ``width`` input bits; binary operations take left then right.
Results have ``width`` bits, including zero-extended comparison results. Division
and remainder append two bits: divide-by-zero, signed-division overflow. Faulted
results are zero; signed remainder of MIN/-1 is zero without overflow.

Conversions are named like Wasm: ``wrap_i64`` has width=32 and 64 input bits;
``extend_i32_s/u`` have width=64 and 32 input bits. Narrow signed extensions
``extend8_s``, ``extend16_s`` and ``extend32_s`` retain the input width (the last
is only valid for width=64). All inputs are assumed exactly binary.
"""

from neural_vm.circuit import Circuit, CompiledCircuit
from neural_vm.wasm_neural import _add, _and, _not, _xor

BINARY_OPERATIONS = frozenset(
    (
        "add",
        "sub",
        "mul",
        "and",
        "or",
        "xor",
        "eq",
        "ne",
        "lt_u",
        "lt_s",
        "le_u",
        "le_s",
        "gt_u",
        "gt_s",
        "ge_u",
        "ge_s",
        "shl",
        "shr_u",
        "shr_s",
        "rotl",
        "rotr",
        "div_u",
        "div_s",
        "rem_u",
        "rem_s",
    )
)
UNARY_OPERATIONS = frozenset(
    (
        "eqz",
        "clz",
        "ctz",
        "popcnt",
        "extend8_s",
        "extend16_s",
        "extend32_s",
        "wrap_i64",
        "extend_i32_s",
        "extend_i32_u",
    )
)
DIVISION_OPERATIONS = frozenset(("div_u", "div_s", "rem_u", "rem_s"))


def word_signature(operation: str, width: int) -> tuple[int, int]:
    """Return input/output bit counts, validating the construction request."""
    if type(width) is not int or width not in (32, 64):
        raise ValueError("word width must be 32 or 64")
    if operation not in BINARY_OPERATIONS | UNARY_OPERATIONS:
        raise ValueError(f"unsupported word operation: {operation}")
    if operation == "wrap_i64":
        if width != 32:
            raise ValueError("wrap_i64 produces i32")
        return 64, 32
    if operation in ("extend_i32_s", "extend_i32_u"):
        if width != 64:
            raise ValueError("extend_i32 operations produce i64")
        return 32, 64
    if operation == "extend32_s" and width != 64:
        raise ValueError("extend32_s requires i64")
    return width * (2 if operation in BINARY_OPERATIONS else 1), width + (
        2 if operation in DIVISION_OPERATIONS else 0
    )


def _negate(graph, value):
    return _add(graph, [_not(graph, bit) for bit in value], [graph.zero] * len(value), graph.one)[0]


def _choose(graph, flag, yes, no):
    return [graph.select(flag, a, b) for a, b in zip(yes, no, strict=True)]


def _subtract(graph, left, right):
    return _add(graph, left, [_not(graph, bit) for bit in right], graph.one)


def _multiply(graph, left, right):
    width = len(left)
    rows = [
        [graph.zero] * shift
        + [_and(graph, left[bit], right[shift]) for bit in range(width - shift)]
        for shift in range(width)
    ]
    while len(rows) > 1:
        rows = [_add(graph, rows[i], rows[i + 1])[0] for i in range(0, len(rows), 2)]
    return rows[0]


def _count(graph, flags, width):
    """Pack at most 64 Boolean flags, then recover the small count's bits."""
    remainder = graph.total(flags)
    bits = []
    for bit in reversed(range(width.bit_length())):
        place = 1 << bit
        low = graph.linear((remainder, 1), bias=1 - place)
        high = graph.linear((remainder, 1), bias=-place)
        present = graph.linear((low, 1), (high, -1))
        bits.append(present)
        remainder = graph.linear((remainder, 1), (present, -place))
    return list(reversed(bits)) + [graph.zero] * (width - len(bits))


def _unsigned_divmod(graph, numerator, denominator):
    """Restoring division; every stage is compiled, with no data-dependent loop."""
    width = len(numerator)
    remainder = [graph.zero] * (width + 1)
    quotient = [graph.zero] * width
    divisor = denominator + [graph.zero]
    for index in reversed(range(width)):
        shifted = [numerator[index]] + remainder[:width]
        difference, at_least_divisor = _subtract(graph, shifted, divisor)
        remainder = _choose(graph, at_least_divisor, difference, shifted)
        quotient[index] = at_least_divisor
    return quotient, remainder[:width]


def emit_word_operation(graph: Circuit, operation: str, width: int, inputs: list[int]) -> list[int]:
    """Emit wires into a caller's construction graph, using the public bit layout."""
    input_width, _ = word_signature(operation, width)
    if len(inputs) != input_width:
        raise ValueError(f"{operation} requires {input_width} input wires")
    left, right = inputs[:width], inputs[width:]
    if operation == "wrap_i64":
        return inputs[:32]
    if operation in ("extend_i32_s", "extend_i32_u"):
        fill = inputs[31] if operation.endswith("_s") else graph.zero
        return inputs + [fill] * 32
    if operation.startswith("extend"):
        narrow = int(operation.removeprefix("extend").removesuffix("_s"))
        return left[:narrow] + [left[narrow - 1]] * (width - narrow)
    if operation == "add":
        return _add(graph, left, right)[0]
    if operation == "sub":
        return _subtract(graph, left, right)[0]
    if operation == "mul":
        return _multiply(graph, left, right)
    if operation in ("and", "or", "xor"):
        function = {"and": _and, "xor": _xor, "or": lambda g, a, b: g.or_(a, b)}[operation]
        return [function(graph, a, b) for a, b in zip(left, right, strict=True)]
    if operation == "eqz":
        return [graph.equal(left, 0)] + [graph.zero] * (width - 1)
    if operation in ("eq", "ne", "lt_u", "lt_s", "le_u", "le_s", "gt_u", "gt_s", "ge_u", "ge_s"):
        equal = graph.equal([_xor(graph, a, b) for a, b in zip(left, right, strict=True)], 0)
        if operation in ("eq", "ne"):
            result = equal if operation == "eq" else _not(graph, equal)
        else:
            if operation.startswith(("gt", "le")):
                left, right = right, left
            _, carry = _subtract(graph, left, right)
            result = _not(graph, carry)
            if operation.endswith("_s"):
                sign_differs = _xor(graph, left[-1], right[-1])
                result = graph.select(sign_differs, left[-1], result)
            if operation.startswith(("ge", "le")):
                result = _not(graph, result)
        return [result] + [graph.zero] * (width - 1)
    if operation in ("shl", "shr_u", "shr_s", "rotl", "rotr"):
        result = left
        for stage in range(width.bit_length() - 1):
            distance = 1 << stage
            if operation == "shl":
                shifted = [graph.zero] * distance + result[:-distance]
            elif operation == "shr_u":
                shifted = result[distance:] + [graph.zero] * distance
            elif operation == "shr_s":
                shifted = result[distance:] + [left[-1]] * distance
            elif operation == "rotl":
                shifted = result[-distance:] + result[:-distance]
            else:
                shifted = result[distance:] + result[:distance]
            result = _choose(graph, right[stage], shifted, result)
        return result
    if operation in ("clz", "ctz", "popcnt"):
        if operation == "popcnt":
            flags = left
        else:
            ordered = list(reversed(left)) if operation == "clz" else left
            flags = []
            prefix = graph.one
            for value in ordered:
                prefix = _and(graph, prefix, _not(graph, value))
                flags.append(prefix)
        return _count(graph, flags, width)
    if operation in DIVISION_OPERATIONS:
        zero = graph.equal(right, 0)
        signed = operation.endswith("_s")
        numerator = _choose(graph, left[-1], _negate(graph, left), left) if signed else left
        denominator = _choose(graph, right[-1], _negate(graph, right), right) if signed else right
        quotient, remainder = _unsigned_divmod(graph, numerator, denominator)
        if operation.startswith("div"):
            result = quotient
            if signed:
                sign = _xor(graph, left[-1], right[-1])
                result = _choose(graph, sign, _negate(graph, result), result)
        else:
            result = remainder
            if signed:
                result = _choose(graph, left[-1], _negate(graph, result), result)
        overflow = (
            _and(graph, graph.equal(left, 1 << (width - 1)), graph.equal(right, (1 << width) - 1))
            if operation == "div_s"
            else graph.zero
        )
        allowed = _not(graph, graph.or_(zero, overflow))
        return [_and(graph, allowed, bit) for bit in result] + [zero, overflow]
    raise AssertionError("validated operation was not implemented")


def build_word_circuit(operation: str, width: int) -> CompiledCircuit:
    """Construct one exact integer operation as frozen affine/ReLU weights."""
    input_width, output_width = word_signature(operation, width)
    graph = Circuit(input_width)
    outputs = emit_word_operation(graph, operation, width, list(range(input_width)))
    assert len(outputs) == output_width
    return graph.compile(outputs).eval()
