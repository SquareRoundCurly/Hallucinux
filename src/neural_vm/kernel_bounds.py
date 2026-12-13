"""Conservative bit bounds inferred from the sparse affine/ReLU topology."""

from functools import lru_cache

import numpy as np


def binary_wires(input_bits, offsets, columns, weights, biases):
    """Prove additional binary wires by local identities and mutual exclusion.

    Each certificate concerns the actual coefficients, independent of the
    source compiler or value of the program embedding. Failure to prove an
    upper bound leaves the original interval calculation in force.
    """
    binary = list(input_bits)
    # None denotes an input or intermediate with no proven integer bound.
    maximum = [1 if bit else None for bit in binary]
    shift = {}
    both, either, opposite = {}, {}, set()

    @lru_cache(maxsize=16384)
    def exclusive(a, b, depth=32):
        # A product implies each of its factors. A sum of two disjoint bits
        # can conflict with a third bit only if both summands do.
        if (a, b) in opposite or (b, a) in opposite:
            return True
        if a == b or not depth:
            return False
        for first, second in ((a, b), (b, a)):
            if first in either:
                return all(exclusive(k, second, depth - 1) for k in either[first])
        for first, second in ((a, b), (b, a)):
            if first in both and any(exclusive(k, second, depth - 1) for k in both[first]):
                return True
        return False

    for i, bias in enumerate(biases):
        k = len(binary)
        binary.append(False)
        maximum.append(None)
        begin, end = int(offsets[i]), int(offsets[i + 1])
        terms = [(int(columns[j]), float(weights[j])) for j in range(begin, end)]
        if not float(bias).is_integer() or not all(
            w.is_integer() and maximum[source] is not None for source, w in terms
        ):
            continue
        sizes = [int(w) * maximum[source] for source, w in terms]
        if abs(int(bias)) + sum(map(abs, sizes)) > 2**53:
            continue
        maximum[k] = max(0, int(bias) + sum(max(0, size) for size in sizes))
        if len(terms) == 1 and terms[0][1] == 1:
            shift[k] = (terms[0][0], int(bias))
        if len(terms) == 2 and bias == 0 and {w for _, w in terms} == {1, -1}:
            # ReLU(x+b) - ReLU(x+b-1) is a bit for integral x.
            a, b = (s for s, _ in sorted(terms, key=lambda term: -term[1]))
            base, delta = shift.get(a, (a, 0))
            if shift.get(b) == (base, delta - 1) or shift.get(b) == (a, -1):
                maximum[k] = min(1, maximum[k])
        binary[k] = maximum[k] <= 1
        if not all(binary[source] for source, _ in terms):
            continue
        if len(terms) == 1 and terms[0][1] == -1 and bias == 1:
            opposite.add((terms[0][0], k))
            binary[k] = True
        elif len(terms) == 2 and all(w == 1 for _, w in terms):
            a, b = (s for s, _ in terms)
            if bias == -1:
                both[k] = (a, b)
                binary[k] = True
            elif bias == 0 and exclusive(a, b):
                either[k] = (a, b)
                binary[k] = True
        elif len(terms) == 3 and bias == 0:
            # XOR = a+b-2*AND(a,b). It excludes the product.
            ab = [s for s, w in terms if w == 1]
            product = [s for s, w in terms if w == -2]
            if len(ab) == 2 and len(product) == 1 and set(both.get(product[0], ())) == set(ab):
                opposite.add((product[0], k))
                binary[k] = True
        if binary[k]:
            maximum[k] = min(maximum[k], 1)
    return np.asarray(binary, dtype=np.uint8)
