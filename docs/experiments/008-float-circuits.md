# Goal 008 floating-point circuit evidence

Implemented on 2026-12-12 in
[`float_circuits.py`](../../src/neural_vm/float_circuits.py). These are frozen
numerical components for [Goal 008](../goals/008-unkernel-model-weights.md);
component results do not establish full neural Linux execution.

## Contract and supported operations

`build_float_circuit(operation, width)` returns a frozen `CompiledCircuit`.
`emit_float_operation(graph, operation, width, input_wires)` embeds the same
construction in another graph. `float_signature` gives input/output bit counts.

Guest values remain LSB-first raw IEEE bit vectors. Binary operands are left
then right. Ordinary results have 32/64 bits; comparisons return a 32-bit Wasm
i32. `promote_f32` uses width 64 and 32 input bits; `demote_f64` uses width 32
and 64 input bits. Supported operations are:

- `abs`, `neg`, `copysign`, `eq`, `ne`, `lt`, `le`, `gt`, `ge` for both widths.
- `add`, `sub`, `mul`, `div`, `sqrt` for both widths.
- `promote_f32`, `demote_f64`, and identity reinterpretation (`reinterpret`,
  or matching `reinterpret_i32` / `reinterpret_i64`).

This covers the numerical floating operations retained by the minimal unkernel
target. Constants, stores and integer reinterpretation are raw bit transport in
the surrounding CPU. Other floating instructions, such as numeric conversions
to integers and `floor`, are not implemented here and fail during construction.

Rounding follows nearest, ties to even. Arithmetic and conversion operations
produce positive canonical quiet NaNs; sign-only instructions preserve payload
bits. This is within the [Wasm numeric semantics](https://webassembly.github.io/spec/core/exec/numerics.html),
including their NaN result allowances. Signed zero, infinities, underflow,
subnormal operands/results and overflow are handled explicitly.

## Construction and execution

The implementation builds our own Boolean affine/ReLU circuits. A guest f64
is never converted to a host FP64 arithmetic value. Only small bounded exponent
and shift-count fields are packed into scalars. Mantissas remain bit vectors.
There is no native floating operation, host arithmetic oracle or unsupported
operation fallback on inference paths.

Add/sub align finite inputs into exact fixed-point bit vectors (278 bits for
f32, 2,099 for f64), perform signed-magnitude arithmetic, and round once.
Multiplication computes the complete 48/106-bit significand product, then
normalizes and rounds using guard/round/sticky bits. Division uses restoring
integer division of normalized significands. Square root uses a restoring
integer square-root circuit, consuming two radicand bits per stage. Exact
remainders contribute sticky bits before the final rounding.

Division and square-root stages are currently **unrolled at construction**;
they are not recurrent microstep components. Their many frozen layers still
cost time. Conditional expert scheduling or recurrent reuse remains relevant
before these components become practical on every CPU step.

## Validation

[`test_float_circuits.py`](../../tests/test_float_circuits.py) uses independent
Wasmtime functions whose inputs and outputs are integer bit reinterpretations.
No host float conversion can discard payload or precision before comparison.
NaN-producing arithmetic is compared using the allowed canonical result;
sign-only instructions require exact payload preservation.

The tests cover more than 27,000 raw-input cases: every encoded exponent for
promotion/demotion, subnormal leading positions, rounding ties and their
neighbors, cancellation, signed zeros, infinities, quiet/signaling NaNs,
overflow/underflow and seeded random patterns. Saved conversion weights execute
with the circuit and float constructors disabled.

The final combined run passed **41 tests in 173.62 seconds**, including the
compacted multiplier. An additional directed check verified 16 signed
subnormal division ties (`1/2`, `3/2`, `5/2`, `7/2` in minimum-subnormal units,
both signs and widths). Reproduce the main test run with:

```sh
./scripts/uv run --locked --offline pytest -q tests/test_float_circuits.py
```

## Measured component cost

CPU FP64, batch one, one PyTorch thread, `torch.inference_mode()`, on the local
Intel Core Ultra 9 285H / PyTorch 2.15.0+cpu environment. Times are the mean of
three forwards on ordinary finite inputs; they are indicative local measurements.
All stored coefficients are frozen, with zero trainable parameters.

| Component | Frozen coefficients | Residual wires | Layers | Forward |
| --- | ---: | ---: | ---: | ---: |
| f32.add | 139,689 | 34,431 | 146 | 3.92 ms |
| f64.add | 1,309,146 | 323,202 | 187 | 63.45 ms |
| f32.mul | 57,608 | 14,069 | 227 | 3.23 ms |
| f64.mul | 291,624 | 71,281 | 291 | 12.47 ms |
| f32.div | 61,509 | 15,066 | 548 | 6.68 ms |
| f64.div | 298,079 | 73,003 | 1,126 | 45.61 ms |
| f32.sqrt | 66,231 | 16,377 | 567 | 7.26 ms |
| f64.sqrt | 304,318 | 75,242 | 1,152 | 48.71 ms |
| f64.promote_f32 | 3,984 | 759 | 16 | 0.15 ms |
| f32.demote_f64 | 12,999 | 2,767 | 20 | 0.25 ms |

Subtraction has effectively the same size/cost as addition (three additional
stored coefficients). Sparse storage counts above exclude sparse index bytes,
runtime activation storage and checkpoint metadata; they are not file sizes.
Evaluating all these networks unconditionally for every instruction would be
expensive and is not justified by these correctness results.

## Conditional float experts

[`float_experts.py`](../../src/neural_vm/float_experts.py) provides
`FloatExperts(full_operation_tuple, conditional=True)`. Opcode IDs are tuple
positions plus one. Inputs are `opcode[batch]`, `left[batch,64]` and
`right[batch,64]`; unary operations consume right. Results are zero-padded to
64 bits. Frozen affine/ReLU opcode flags select results; reinterpretation stays
in the controller.

The installed PyTorch rejects sparse parameter capture inside `torch.cond`.
`FixedWireCircuit` therefore expresses the same affine/ReLU network through
dense coefficient vectors and fixed circuit-wire `index_select`/`scatter_add`
topology. These indices never come from guest addresses or opcode values.
Registered topology buffers are model state and must be hashed with parameters.
Restoration reconstructs the topology from saved tensors without invoking the
float or sparse-circuit builders.

`torch.cond` skips an expert when no batch row selects it. If a mixed batch
contains that operation, the expert evaluates all rows and tensor gates select
the relevant results. There is no Python extraction/dispatch of the opcode.
`conditional=False` is the same exact fixed-wire network without skipping.

**21 expert tests passed in 20.53 seconds.** They establish equivalence with
all 14 retained numerical networks, mixed-batch routing, checkpoint restoration,
and malformed-topology rejection. A CPU profiler check confirms that inactive
f64 division executes no circuit-wire gathers/scatters.

For all 14 retained experts together, construction took 3.98 seconds and the
first inactive call took 44.52 seconds to capture the conditional graphs.
Warm inactive calls averaged **3.10 ms**; calls selecting f64.div averaged
**25.69 ms**, including the other experts' inactive gates. The combined fixed-
wire networks contain 2,783,464 frozen coefficient scalars and 37,335,344 bytes
of registered topology buffers. These measurements use the same batch-one,
single-thread CPU conditions as above and exclude CPU-controller/memory work.

## Compact circuits and an outer expert gate

`circuit_backend="compact"` uses the liveness-compacted network described in
[the compaction evidence](008-compact-circuits.md). `outer_gate=True` adds one
tensor predicate over the existing frozen expert opcode coefficients. When no
batch row needs a float expert, it returns zero payloads without visiting each
individual conditional. New conditional models enable this gate by default;
checkpoints without an `outer_gate` field restore the earlier ungated behavior.
The gate adds no parameters or topology buffers, but its Boolean setting must
be included in the containing model's architecture fingerprint.

A local one-thread, batch-one prototype with all 14 compact retained float
experts measured warm inactive calls at **0.405 ms**, versus **2.900 ms** with
only per-expert gates. Calls selecting f64.div measured **11.218 ms**, versus
**13.517 ms**. Cold graph capture remained expensive: 41.17 versus 43.29 seconds.
These are component timings, not complete CPU instruction timings. Mixed-batch
outputs matched the earlier architecture exactly.
