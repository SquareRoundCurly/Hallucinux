# Experiment 001: an eight-bit adder encoded in weights

- **Date:** 2026-12-11
- **Status:** Implemented and exhaustively verified on CPU in FP64.
- **Goal:** [Goal 002, checkpoint A](../goals/002-weight-encoded-cpu.md#checkpoint-a-arithmetic-encoded-in-weights)
- **Implementation:** [adder.py](../../src/neural_vm/adder.py)
- **Tests:** [test_adder.py](../../tests/test_adder.py)

## What this establishes

A small fixed-weight neural network can compute unsigned byte addition and overflow
carry using affine transformations and ReLU. No parameters are trained, no table of
answers is stored, and the forward path does not use integer addition to compute the
answer. This network is an arithmetic component; it is not yet a transformer or CPU.

## Representation and contract

`WeightAdder8` takes a CPU `torch.float64` tensor of shape `(..., 16)`:

```text
[a0, a1, ..., a7, b0, b1, ..., b7]
```

Each coordinate must be exactly zero or one. Bits are least-significant first, so
the integer 5 is represented as `[1, 0, 1, 0, 0, 0, 0, 0]`. The leading dimensions
are arbitrary batch dimensions. The output has shape `(..., 9)`:

```text
[sum0, sum1, ..., sum7, carry_out]
```

The low eight bits represent `(a + b) mod 256`; the last coordinate represents
`floor((a + b) / 256)`. There is no incoming carry at the byte boundary.

`encode_operands(a, b)` converts integers to input bits, with broadcasting for tensor
operands. `decode_result(output)` converts output coordinates to a byte and carry
using a fixed threshold of 0.5. These helpers change representation; they do not
compute the guest arithmetic.

## Constructing a one-bit full adder

A full adder receives `x`, `y`, and the incoming carry `c`. Let `s = x + y + c`.
Since the inputs are bits, `s` can only be 0, 1, 2, or 3. One affine layer followed
by ReLU constructs:

```text
h0 = ReLU(s)
h1 = ReLU(s - 1)
h2 = ReLU(s - 2)
```

A second affine layer reads out:

```text
sum_bit = h0 - 2*h1 + 2*h2
carry   = h1 - h2
```

| s | h0 | h1 | h2 | sum_bit | carry |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 1 | 0 | 0 | 1 | 0 |
| 2 | 2 | 1 | 0 | 0 | 1 |
| 3 | 3 | 2 | 1 | 1 | 1 |

The first layer has a 3-by-3 matrix of ones and bias `[0, -1, -2]`. The readout
matrix is `[[1, -2, 2], [0, 1, -1]]`, with no bias. These are stored as explicit
PyTorch parameters with `requires_grad=False`; construction uses no random numbers.

Eight such cells are wired from the least-significant bit to the most-significant
bit. The first carry is zero; each cell's carry coordinate is passed to the next
cell. The Python loop describes this fixed wiring and does not branch on inputs or
execute an arithmetic shortcut. The assembled network has **144 stored parameters**,
of which **128 are nonzero**, and **zero trainable parameters**.

## Verification

Run the tests and the standalone verifier from the repository root:

```bash
./scripts/uv run --locked --offline pytest -q tests/test_adder.py
./scripts/uv run --locked --offline neural-vm verify-adder
```

The independent oracle uses ordinary integer addition outside the network. Every
pair from `0..255` is checked, including all carry-chain lengths and wraparound.
The verifier compares both decoded answers and the raw nine output coordinates.
Tests additionally cover parameter serialization, batched operand broadcasting,
frozen parameters, preservation of PyTorch's default dtype and RNG state, and
rejection of inputs outside the contract.

Observed on Python 3.14.4 / PyTorch 2.15.0+cpu, using one CPU thread:

| Measurement | Result |
| --- | --- |
| Operand pairs | 65,536 |
| Wrong decoded byte/carry pairs | 0 |
| Pairs with a non-exact output bit | 0 |
| Maximum absolute bit error | 0.0 |
| Minimum distance from the 0.5 decoding threshold | 0.5 |
| Network evaluation time across all batches | About 0.0106 seconds |
| Full verification time including oracle/checks | About 0.0183 seconds |
| Test result | 11 passed |

Times are observations from one local run, not performance guarantees. The verifier
temporarily selects one CPU thread for the small matrices and restores the previous
setting afterward. Its timing excludes process startup and model construction.

## Limits and next step

The tested contract is unsigned eight-bit arithmetic with exact Boolean inputs on
CPU FP64. It does not establish robustness to noisy inputs, lower precision,
arbitrary numerical ranges, or a long autoregressive trace. The next checkpoint
is implemented and documented separately in [Experiment 002](002-neural-cpu.md):
arithmetic and instruction selection inside a recurrent transformer-style CPU.
