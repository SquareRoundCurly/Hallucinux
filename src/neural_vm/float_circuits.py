"""Frozen IEEE binary32/binary64 circuits operating only on raw bit vectors.

All inputs and float results are LSB-first Boolean FP64 vectors. A guest f64
is never reconstructed as a native host floating value. Operation selection is
construction-time; inference uses only compiled affine/ReLU layers. Comparisons
return a 32-bit Wasm i32 result. Conversion/arithmetic NaNs are positive canonical
quiet NaNs, while abs/neg/copysign preserve all non-sign bits.

``promote_f32`` is width=64 with 32 input bits, and ``demote_f64`` is width=32
with 64 input bits. Rounding is nearest, ties to even, including subnormal and
overflow boundaries. Add/sub use exact wide fixed-point bit vectors followed
by one final IEEE rounding. Multiplication uses a full significand product and
exact guard/round/sticky formatting. Sizes and latency must be measured before
CPU integration; the addition/subtraction networks are particularly large.

Division and square root use unrolled integer restoring algorithms on normalized
significands, with exact remainder-to-sticky-bit handling. Their stages are
construction-time loops, not runtime integer code. Unsupported operations fail
during construction; there is no native-float fallback.
"""

from neural_vm.circuit import Circuit, CompiledCircuit
from neural_vm.wasm_neural import _add, _and, _not, _xor
from neural_vm.word_circuits import _choose, _negate, _subtract

SIGN_OPERATIONS = frozenset(("abs", "neg", "copysign"))
COMPARISONS = frozenset(("eq", "ne", "lt", "le", "gt", "ge"))
BINARY_ARITHMETIC = frozenset(("add", "sub", "mul", "div"))
ARITHMETIC = BINARY_ARITHMETIC | frozenset(("sqrt",))
CONVERSIONS = frozenset(("promote_f32", "demote_f64"))
IDENTITIES = frozenset(("reinterpret", "reinterpret_i32", "reinterpret_i64"))
OPERATIONS = SIGN_OPERATIONS | COMPARISONS | ARITHMETIC | CONVERSIONS | IDENTITIES


def _format(width):
    return (23, 8, 127) if width == 32 else (52, 11, 1023)


def float_signature(operation: str, width: int) -> tuple[int, int]:
    """Validate the request and return raw input/output bit counts."""
    if type(width) is not int or width not in (32, 64):
        raise ValueError("float width must be 32 or 64")
    if operation not in OPERATIONS:
        raise ValueError(f"unsupported float operation: {operation}")
    if operation == "promote_f32":
        if width != 64:
            raise ValueError("promote_f32 produces f64")
        return 32, 64
    if operation == "demote_f64":
        if width != 32:
            raise ValueError("demote_f64 produces f32")
        return 64, 32
    if operation in ("reinterpret_i32", "reinterpret_i64") and operation != f"reinterpret_i{width}":
        raise ValueError("reinterpret source width must match the float width")
    binary = operation in COMPARISONS | BINARY_ARITHMETIC or operation == "copysign"
    return width * (2 if binary else 1), 32 if operation in COMPARISONS else width


def _any(graph, values):
    return graph.or_(*values) if values else graph.zero


def _pack_small(graph, bits):
    """Pack exponent/count fields only, never a float or arbitrary significand."""
    return graph.linear(*[(wire, 1 << bit) for bit, wire in enumerate(bits)])


def _unpack_small(graph, value, width):
    result = []
    for bit in reversed(range(width)):
        flag = _at_least(graph, value, 1 << bit)
        result.append(flag)
        value = graph.linear((value, 1), (flag, -(1 << bit)))
    return list(reversed(result))


def _at_least(graph, value, threshold):
    low = graph.linear((value, 1), bias=1 - threshold)
    high = graph.linear((value, 1), bias=-threshold)
    return graph.linear((low, 1), (high, -1))


def _parts(graph, value, width):
    fraction, exponent, _ = _format(width)
    mantissa = value[:fraction]
    exp = value[fraction : fraction + exponent]
    max_exp = graph.equal(exp, (1 << exponent) - 1)
    nonzero_fraction = _any(graph, mantissa)
    nan = _and(graph, max_exp, nonzero_fraction)
    infinity = _and(graph, max_exp, _not(graph, nonzero_fraction))
    zero = graph.equal(value[:-1], 0)
    return mantissa, exp, value[-1], nan, infinity, zero


def _canonical_nan(graph, width):
    fraction, exponent, _ = _format(width)
    return graph.constant(((1 << exponent) - 1) << fraction | (1 << (fraction - 1)), width)


def _infinity(graph, width, sign):
    fraction, exponent, _ = _format(width)
    return [graph.zero] * fraction + [graph.one] * exponent + [sign]


def _rounded_right(graph, value, drop, output_width):
    """Round an exact nonnegative bit-vector right shift to nearest/even."""
    kept = value[drop : drop + output_width] + [graph.zero] * max(
        0, output_width - max(0, len(value) - drop)
    )
    if drop == 0:
        return kept, graph.zero
    guard = value[drop - 1] if drop <= len(value) else graph.zero
    sticky = _any(graph, value[: drop - 1])
    increment = _and(graph, guard, graph.or_(sticky, kept[0]))
    return _add(graph, kept, [graph.zero] * output_width, increment)


def _promote(graph, value):
    fraction, exponent, sign, nan, infinity, _ = _parts(graph, value, 32)
    normal = graph.and_(
        _not(graph, graph.equal(exponent, 0)), _not(graph, _any(graph, [nan, infinity]))
    )
    extended_exponent = _add(graph, exponent + [graph.zero] * 3, graph.constant(896, 11))[0]
    flags = [normal]
    values = [[graph.zero] * 29 + fraction + extended_exponent]
    subnormal = graph.equal(exponent, 0)
    for highest in range(23):
        selected = graph.and_(
            subnormal, fraction[highest], _not(graph, _any(graph, fraction[highest + 1 :]))
        )
        flags.append(selected)
        values.append(
            [graph.zero] * (52 - highest) + fraction[:highest] + graph.constant(highest + 874, 11)
        )
    finite = graph.mux(flags, values) + [sign]
    result = _choose(graph, infinity, _infinity(graph, 64, sign), finite)
    return _choose(graph, nan, _canonical_nan(graph, 64), result)


def _demote(graph, value):
    fraction, exponent, sign, nan, _, _ = _parts(graph, value, 64)
    exp = _pack_small(graph, exponent)
    significand = fraction + [graph.one]
    rounded, carry = _rounded_right(graph, significand, 29, 24)
    normal_exp = _add(graph, exponent[:8], graph.constant(128, 8), carry)[0]
    normal = graph.and_(_at_least(graph, exp, 897), _not(graph, _at_least(graph, exp, 1151)))
    flags = [normal]
    values = [rounded[:23] + normal_exp]
    for encoded_exp in range(873, 897):
        small, _ = _rounded_right(graph, significand, 926 - encoded_exp, 24)
        flags.append(graph.equal(exponent, encoded_exp))
        values.append(small + [graph.zero] * 7)
    result = graph.mux(flags, values) + [sign]
    result = _choose(graph, _at_least(graph, exp, 1151), _infinity(graph, 32, sign), result)
    return _choose(graph, nan, _canonical_nan(graph, 32), result)


def _comparison(graph, operation, left, right, width):
    *_, nan_left, _, zero_left = _parts(graph, left, width)
    *_, nan_right, _, zero_right = _parts(graph, right, width)
    ordered = _not(graph, graph.or_(nan_left, nan_right))
    both_zero = _and(graph, zero_left, zero_right)
    identical = graph.equal([_xor(graph, a, b) for a, b in zip(left, right, strict=True)], 0)
    equal = _and(graph, ordered, graph.or_(identical, both_zero))
    if operation in ("eq", "ne"):
        result = equal if operation == "eq" else _not(graph, equal)
    else:
        if operation in ("gt", "ge"):
            left, right = right, left
        _, ge_magnitude = _subtract(graph, left[:-1], right[:-1])
        _, le_magnitude = _subtract(graph, right[:-1], left[:-1])
        same_sign_less = graph.select(
            left[-1], _not(graph, le_magnitude), _not(graph, ge_magnitude)
        )
        less = graph.select(_xor(graph, left[-1], right[-1]), left[-1], same_sign_less)
        less = graph.and_(ordered, _not(graph, both_zero), less)
        result = graph.or_(less, equal) if operation in ("le", "ge") else less
    return [result] + [graph.zero] * 31


def _shift_left(graph, value, amount):
    for bit, flag in enumerate(amount):
        distance = 1 << bit
        shifted = [graph.zero] * distance + value[:-distance]
        value = _choose(graph, flag, shifted, value)
    return value


def _normalize_left(graph, value):
    count = []
    for bit in reversed(range((len(value) - 1).bit_length())):
        distance = 1 << bit
        shift = graph.equal(value[-distance:], 0)
        count.append((shift, distance))
        value = _choose(graph, shift, [graph.zero] * distance + value[:-distance], value)
    return value, graph.linear(*count)


def _encode_fixed(graph, magnitude, sign, quantum, width):
    """Round magnitude * 2**quantum once, with exact subnormal handling."""
    fraction, exponent, bias = _format(width)
    precision = fraction + 1
    minimum_normal_bit = 1 - bias - quantum
    normal = _any(graph, magnitude[minimum_normal_bit:])
    normalized, shifts = _normalize_left(graph, magnitude)
    rounded, carry = _rounded_right(graph, normalized, len(normalized) - precision, precision)
    exp = graph.linear((shifts, -1), (carry, 1), bias=len(magnitude) - 1 + quantum + bias)
    exp_bits = _unpack_small(graph, exp, exponent + 1)[:exponent]
    overflow = _at_least(graph, exp, (1 << exponent) - 1)
    normal_result = rounded[:fraction] + exp_bits + [sign]
    normal_result = _choose(graph, overflow, _infinity(graph, width, sign), normal_result)
    subnormal_drop = 1 - bias - fraction - quantum
    small, _ = _rounded_right(graph, magnitude, subnormal_drop, precision)
    subnormal_result = small + [graph.zero] * (exponent - 1) + [sign]
    return _choose(graph, normal, normal_result, subnormal_result)


def _significand(graph, value, width):
    fraction, exponent, sign, nan, infinity, zero = _parts(graph, value, width)
    nonzero_exponent = _not(graph, graph.equal(exponent, 0))
    shift = _subtract(graph, exponent, graph.constant(1, len(exponent)))[0]
    shift = [_and(graph, bit, nonzero_exponent) for bit in shift]
    return fraction + [nonzero_exponent], shift, sign, nan, infinity, zero


def _finite_add(graph, left, right, width):
    fraction, exponent, bias = _format(width)
    wide = (1 << exponent) + fraction - 1
    a, shift_a, sign_a, *_ = _significand(graph, left, width)
    b, shift_b, sign_b, *_ = _significand(graph, right, width)
    a = _shift_left(graph, a + [graph.zero] * (wide - len(a)), shift_a)
    b = _shift_left(graph, b + [graph.zero] * (wide - len(b)), shift_b)
    summed = _add(graph, a, b)[0]
    difference, ge = _subtract(graph, a, b)
    absolute_difference = _choose(graph, ge, difference, _negate(graph, difference))
    same_sign = _not(graph, _xor(graph, sign_a, sign_b))
    magnitude = _choose(graph, same_sign, summed, absolute_difference)
    sign = graph.select(same_sign, sign_a, graph.select(ge, sign_a, sign_b))
    sign = _and(graph, sign, graph.or_(same_sign, _any(graph, magnitude)))
    return _encode_fixed(graph, magnitude, sign, 1 - bias - fraction, width)


def _full_product(graph, left, right):
    width = len(left) + len(right)
    rows = [
        [graph.zero] * index
        + [_and(graph, bit, right[index]) for bit in left]
        + [graph.zero] * (width - index - len(left))
        for index in range(len(right))
    ]
    while len(rows) > 1:
        paired = [_add(graph, rows[i], rows[i + 1])[0] for i in range(0, len(rows) - 1, 2)]
        rows = paired + ([rows[-1]] if len(rows) % 2 else [])
    return rows[0]


def _finite_multiply(graph, left, right, width):
    fraction, _, bias = _format(width)
    precision = fraction + 1
    a, exponent_a, leading_a = _normalized_input(graph, left, width)
    b, exponent_b, leading_b = _normalized_input(graph, right, width)
    product = _full_product(graph, a, b)
    high = product[-1]
    drop = precision - 4
    quotient = product[drop:]
    quotient[0] = graph.or_(quotient[0], _any(graph, product[:drop]))
    upper = quotient[1:]
    upper[0] = graph.or_(upper[0], quotient[0])
    significand = _choose(graph, high, upper, quotient[:-1])
    positive = graph.linear(
        (exponent_a, 1), (exponent_b, 1), (leading_a, -1), (leading_b, -1), (high, 1), bias=-bias
    )
    underflow = graph.linear(
        (exponent_a, -1),
        (exponent_b, -1),
        (leading_a, 1),
        (leading_b, 1),
        (high, -1),
        bias=bias + 1,
    )
    return _round_normalized(
        graph, significand, positive, underflow, _xor(graph, left[-1], right[-1]), width
    )


def _shift_right_jam(graph, value, amount):
    """Fixed barrel shift preserving whether any discarded bit was nonzero."""
    for bit, flag in enumerate(amount):
        distance = 1 << bit
        if distance >= len(value):
            shifted = [_any(graph, value)] + [graph.zero] * (len(value) - 1)
        else:
            shifted = value[distance:] + [graph.zero] * distance
            shifted[0] = graph.or_(shifted[0], _any(graph, value[:distance]))
        value = _choose(graph, flag, shifted, value)
    return value


def _round_normalized(graph, significand, positive_exponent, underflow_shift, sign, width):
    """Round precision+3 bits with guard/round/sticky and encoded exponent."""
    fraction, exponent, _ = _format(width)
    shifted = _shift_right_jam(
        graph, significand, _unpack_small(graph, underflow_shift, exponent + 2)
    )
    rounded, carry = _rounded_right(graph, shifted, 3, fraction + 1)
    normal = _at_least(graph, positive_exponent, 1)
    encoded = graph.linear((positive_exponent, 1), (carry, 1))
    exp_bits = _unpack_small(graph, encoded, exponent + 1)[:exponent]
    exp_bits = _choose(graph, normal, exp_bits, [rounded[fraction]] + [graph.zero] * (exponent - 1))
    result = rounded[:fraction] + exp_bits + [sign]
    return _choose(
        graph, _at_least(graph, encoded, (1 << exponent) - 1), _infinity(graph, width, sign), result
    )


def _normalized_input(graph, value, width):
    fraction, exponent, *_ = _parts(graph, value, width)
    zero_exponent = graph.equal(exponent, 0)
    significand = fraction + [_not(graph, zero_exponent)]
    normalized, shifts = _normalize_left(graph, significand)
    effective_exponent = graph.linear((_pack_small(graph, exponent), 1), (zero_exponent, 1))
    return normalized, effective_exponent, shifts


def _finite_divide(graph, left, right, width):
    fraction, _, bias = _format(width)
    precision = fraction + 1
    a, exponent_a, leading_a = _normalized_input(graph, left, width)
    b, exponent_b, leading_b = _normalized_input(graph, right, width)
    divisor = b + [graph.zero]
    difference, enough = _subtract(graph, a + [graph.zero], divisor)
    remainder = _choose(graph, enough, difference, a + [graph.zero])
    quotient = [enough] + [graph.zero] * (precision + 2)
    for _ in range(precision + 2):
        candidate = [graph.zero] + remainder[:-1]
        difference, enough = _subtract(graph, candidate, divisor)
        remainder = _choose(graph, enough, difference, candidate)
        quotient = [enough] + quotient[:-1]
    quotient[0] = graph.or_(quotient[0], _any(graph, remainder))
    normalize = _not(graph, quotient[-1])
    quotient = _choose(graph, normalize, [graph.zero] + quotient[:-1], quotient)
    # Store only a small bounded exponent difference as a scalar.
    exponent_offset = 2 * bias + fraction - 1
    difference = graph.linear(
        (exponent_a, 1),
        (exponent_b, -1),
        (leading_b, 1),
        (leading_a, -1),
        bias=exponent_offset,
    )
    positive = graph.linear((difference, 1), (normalize, -1), bias=bias - exponent_offset)
    underflow = graph.linear((difference, -1), (normalize, 1), bias=exponent_offset - bias + 1)
    return _round_normalized(
        graph, quotient, positive, underflow, _xor(graph, left[-1], right[-1]), width
    )


def _integer_square_root(graph, value):
    """Restoring square root, consuming two radicand bits per compiled stage."""
    root_width = len(value) // 2
    root = [graph.zero] * root_width
    remainder = [graph.zero] * (root_width + 2)
    for pair in reversed(range(root_width)):
        candidate = value[2 * pair : 2 * pair + 2] + remainder[:-2]
        trial = [graph.one, graph.zero] + root
        difference, enough = _subtract(graph, candidate, trial)
        remainder = _choose(graph, enough, difference, candidate)
        root = [enough] + root[:-1]
    root[0] = graph.or_(root[0], _any(graph, remainder))
    return root


def _finite_square_root(graph, value, width):
    fraction, exponent, bias = _format(width)
    precision = fraction + 1
    significand, encoded, leading = _normalized_input(graph, value, width)
    # e + bias + fraction is nonnegative for every finite nonzero input.
    offset = graph.linear((encoded, 1), (leading, -1), bias=fraction)
    offset_bits = _unpack_small(graph, offset, exponent + 1)
    offset_constant = bias + fraction
    parity = _xor(graph, offset_bits[0], graph.one if offset_constant & 1 else graph.zero)
    radicand = [graph.zero] * (precision + 5) + significand + [graph.zero]
    radicand = _choose(graph, parity, [graph.zero] + radicand[:-1], radicand)
    root = _integer_square_root(graph, radicand)
    output_exponent = graph.linear(
        (_pack_small(graph, offset_bits[1:]), 1),
        (offset_bits[0], offset_constant & 1),
        bias=bias - offset_constant // 2 - (offset_constant & 1),
    )
    return _round_normalized(graph, root, output_exponent, graph.zero, graph.zero, width)


def emit_float_operation(
    graph: Circuit, operation: str, width: int, inputs: list[int]
) -> list[int]:
    """Emit one supported IEEE operation into an existing construction graph."""
    input_width, _ = float_signature(operation, width)
    if len(inputs) != input_width:
        raise ValueError(f"{operation} requires {input_width} input wires")
    left, right = inputs[:width], inputs[width:]
    if operation in IDENTITIES:
        return inputs
    if operation == "abs":
        return left[:-1] + [graph.zero]
    if operation == "neg":
        return left[:-1] + [_not(graph, left[-1])]
    if operation == "copysign":
        return left[:-1] + [right[-1]]
    if operation == "promote_f32":
        return _promote(graph, inputs)
    if operation == "demote_f64":
        return _demote(graph, inputs)
    if operation in COMPARISONS:
        return _comparison(graph, operation, left, right, width)
    if operation == "sqrt":
        _, _, sign, nan, infinity, zero = _parts(graph, left, width)
        result = _finite_square_root(graph, left, width)
        result = _choose(graph, infinity, left, result)
        result = _choose(graph, zero, left, result)
        invalid = graph.or_(nan, _and(graph, sign, _not(graph, zero)))
        return _choose(graph, invalid, _canonical_nan(graph, width), result)
    if operation in ARITHMETIC:
        if operation == "sub":
            right = right[:-1] + [_not(graph, right[-1])]
        _, _, sign_a, nan_a, inf_a, zero_a = _parts(graph, left, width)
        _, _, sign_b, nan_b, inf_b, zero_b = _parts(graph, right, width)
        if operation == "div":
            invalid = graph.or_(_and(graph, inf_a, inf_b), _and(graph, zero_a, zero_b))
            sign = _xor(graph, sign_a, sign_b)
            result = _finite_divide(graph, left, right, width)
            result = _choose(
                graph, graph.or_(inf_b, zero_a), [graph.zero] * (width - 1) + [sign], result
            )
            result = _choose(graph, graph.or_(inf_a, zero_b), _infinity(graph, width, sign), result)
        elif operation == "mul":
            invalid = graph.or_(_and(graph, inf_a, zero_b), _and(graph, inf_b, zero_a))
            finite = _finite_multiply(graph, left, right, width)
            sign = _xor(graph, sign_a, sign_b)
            finite = _choose(
                graph, graph.or_(zero_a, zero_b), [graph.zero] * (width - 1) + [sign], finite
            )
            special = _infinity(graph, width, sign)
            result = _choose(graph, graph.or_(inf_a, inf_b), special, finite)
        else:
            invalid = graph.and_(inf_a, inf_b, _xor(graph, sign_a, sign_b))
            finite = _finite_add(graph, left, right, width)
            result = _choose(graph, inf_b, _infinity(graph, width, sign_b), finite)
            result = _choose(graph, inf_a, _infinity(graph, width, sign_a), result)
        return _choose(
            graph, graph.or_(nan_a, nan_b, invalid), _canonical_nan(graph, width), result
        )
    raise AssertionError("validated float operation was not implemented")


def build_float_circuit(operation: str, width: int) -> CompiledCircuit:
    input_width, output_width = float_signature(operation, width)
    graph = Circuit(input_width)
    result = emit_float_operation(graph, operation, width, list(range(input_width)))
    assert len(result) == output_width
    return graph.compile(result).eval()
