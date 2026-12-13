"""Independent exact IEEE oracle: integer/Fraction arithmetic and one rounding.

No native floating arithmetic, circuit implementation or Wasm runtime is used.
NaN-producing arithmetic/conversions choose positive canonical quiet NaNs;
sign-only operations and reinterpretation preserve payloads. Rounding is nearest
with ties to even. This is a verification oracle, never a neural fallback.
"""

from fractions import Fraction
from math import isqrt

from neural_vm.kernel_ir import Value, width

BINARY = frozenset("add sub mul div copysign eq ne lt le gt ge".split())
UNARY = frozenset("abs neg sqrt promote_f32 demote_f64".split())


def _format(bits):
    return (23, 8, 127) if bits == 32 else (52, 11, 1023)


def _parts(value):
    count = width(value.kind)
    fraction, exponent, bias = _format(count)
    sign = value.bits >> (count - 1)
    significand = value.bits & ((1 << fraction) - 1)
    encoded = (value.bits >> fraction) & ((1 << exponent) - 1)
    if encoded == (1 << exponent) - 1:
        return sign, "nan" if significand else "inf", None
    significand += (1 << fraction) if encoded else 0
    power = (encoded or 1) - bias - fraction
    exact = Fraction(significand << max(power, 0), 1 << max(-power, 0))
    return sign, "finite", -exact if sign else exact


def _nan(kind):
    fraction, exponent, _ = _format(width(kind))
    return Value(kind, (((1 << exponent) - 1) << fraction) | (1 << (fraction - 1)))


def _infinity(kind, sign):
    fraction, exponent, _ = _format(width(kind))
    return Value(kind, (sign << (width(kind) - 1)) | (((1 << exponent) - 1) << fraction))


def _floor_log2(value):
    numerator, denominator = value.numerator, value.denominator
    power = numerator.bit_length() - denominator.bit_length()
    if (numerator < denominator << power) if power >= 0 else (numerator << -power < denominator):
        power -= 1
    return power


def _scaled(value, power):
    return value / (1 << power) if power >= 0 else value * (1 << -power)


def _pack_rounded(kind, sign, significand, power):
    fraction, exponent, bias = _format(width(kind))
    sign_bits = sign << (width(kind) - 1)
    if significand < 1 << fraction:
        return Value(kind, sign_bits | significand)
    if significand >= 1 << (fraction + 1):
        significand >>= 1
        power += 1
    encoded = power + fraction + bias
    if encoded >= (1 << exponent) - 1:
        return _infinity(kind, sign)
    return Value(kind, sign_bits | (encoded << fraction) | (significand - (1 << fraction)))


def _round(kind, value, zero_sign=0):
    if value == 0:
        return Value(kind, zero_sign << (width(kind) - 1))
    sign = int(value < 0)
    value = abs(value)
    fraction, _, bias = _format(width(kind))
    power = max(_floor_log2(value) - fraction, 1 - bias - fraction)
    scaled = _scaled(value, power)
    quotient, remainder = divmod(scaled.numerator, scaled.denominator)
    if 2 * remainder > scaled.denominator or (2 * remainder == scaled.denominator and quotient & 1):
        quotient += 1
    return _pack_rounded(kind, sign, quotient, power)


def _sqrt(kind, value):
    fraction, _, bias = _format(width(kind))
    power = max(_floor_log2(value) // 2 - fraction, 1 - bias - fraction)
    squared = _scaled(value, 2 * power)
    quotient = isqrt(squared.numerator // squared.denominator)
    midpoint = squared.denominator * (2 * quotient + 1) ** 2
    if 4 * squared.numerator > midpoint or (4 * squared.numerator == midpoint and quotient & 1):
        quotient += 1
    return _pack_rounded(kind, 0, quotient, power)


def operation(name, kind, values):
    """Return a raw-bit Value after an independently computed IEEE operation."""
    left = values[0]
    bits = width(kind)
    sign_a, class_a, a = _parts(left)
    if name == "abs":
        return Value(kind, left.bits & ((1 << (bits - 1)) - 1))
    if name == "neg":
        return Value(kind, left.bits ^ (1 << (bits - 1)))
    if name == "copysign":
        return Value(
            kind, (left.bits & ((1 << (bits - 1)) - 1)) | (values[1].bits & (1 << (bits - 1)))
        )
    if name in ("promote_f32", "demote_f64"):
        if class_a == "nan":
            return _nan(kind)
        return _infinity(kind, sign_a) if class_a == "inf" else _round(kind, a, sign_a)
    if name == "sqrt":
        if class_a == "nan" or (sign_a and (class_a == "inf" or a != 0)):
            return _nan(kind)
        if class_a == "inf" or a == 0:
            return Value(kind, left.bits)
        return _sqrt(kind, a)
    sign_b, class_b, b = _parts(values[1])
    if name in ("eq", "ne", "lt", "le", "gt", "ge"):
        if "nan" in (class_a, class_b):
            result = name == "ne"
        else:
            if class_a == class_b == "inf":
                comparison = sign_b - sign_a
            elif class_a == "inf":
                comparison = -1 if sign_a else 1
            elif class_b == "inf":
                comparison = 1 if sign_b else -1
            else:
                comparison = (a > b) - (a < b)
            result = {
                "eq": comparison == 0,
                "ne": comparison != 0,
                "lt": comparison < 0,
                "le": comparison <= 0,
                "gt": comparison > 0,
                "ge": comparison >= 0,
            }[name]
        return Value("i32", int(result))
    if "nan" in (class_a, class_b):
        return _nan(kind)
    if name in ("add", "sub"):
        if name == "sub":
            sign_b ^= 1
            b = -b if b is not None else None
        if class_a == class_b == "inf" and sign_a != sign_b:
            return _nan(kind)
        if class_a == "inf" or class_b == "inf":
            return _infinity(kind, sign_a if class_a == "inf" else sign_b)
        return _round(kind, a + b, sign_a & sign_b)
    sign = sign_a ^ sign_b
    if name == "mul":
        if (class_a == "inf" and b == 0) or (class_b == "inf" and a == 0):
            return _nan(kind)
        if class_a == "inf" or class_b == "inf":
            return _infinity(kind, sign)
        return _round(kind, a * b, sign)
    if name == "div":
        if (class_a == class_b == "inf") or (a == b == 0):
            return _nan(kind)
        if class_a == "inf" or b == 0:
            return _infinity(kind, sign)
        if class_b == "inf" or a == 0:
            return Value(kind, sign << (bits - 1))
        return _round(kind, a / b, sign)
    raise ValueError(f"unsupported floating reference operation: {kind}.{name}")
