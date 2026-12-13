# Goal 008 conditional integer experts

Verified on 2026-12-12. [`integer_experts.py`](../../src/neural_vm/integer_experts.py)
provides optional scheduling for the existing exact frozen integer circuits.
This is component evidence, not a full-kernel execution claim.

```python
model = IntegerExperts(full_operations, conditional=True)
result_and_faults = model(opcode, left_bits64, right_bits64)
```

Opcode IDs are positions in `full_operations` plus one. Inputs have shapes
`[batch]`, `[batch,64]`, `[batch,64]`. The `[batch,66]` output contains a
zero-padded 64-bit result, divide-by-zero bit, and signed-division-overflow bit.
Faulted results are zero. Signed remainder `MIN / -1` remains legal and returns
zero. The controller handles stack kinds, pops and fault commitment.

The default `select_operations=DEFAULT_OPERATIONS` selects ten full names:
i32/i64 `mul`, `div_u`, `div_s`, `rem_u`, `rem_s`. Only selected operations
present in the complete tuple get experts. Additional supported word operations
can be selected explicitly; unary operations consume the right operand.
An empty selection produces zero result/fault tensors.

Each expert converts its compiled affine/ReLU network to the tested
`FixedWireCircuit` representation described in
[the floating-point evidence](008-float-circuits.md#conditional-float-experts).
Frozen tensor opcode flags control `torch.cond`; Python never extracts an
opcode or chooses an arithmetic routine from its value. Mixed batches evaluate
an expert if any row selects it, then tensor gates select per-row results.
`conditional=False` evaluates the same networks without skipping them.

`tensor_payload()` and `from_payload()` preserve frozen coefficients, fixed
wire topology, opcode bindings and the selected operation set. Restoration
does not rebuild integer circuits. Registered topology buffers must join model
parameters in fingerprinting.

```sh
./scripts/uv run --locked --offline pytest -q tests/test_integer_experts.py
```

**19 tests passed in 38.78 seconds.** They cover all ten default operations,
values above `2**53`, wrapping multiplication, signed/unsigned division and
remainder, exact trap flags, mixed batches, unary extensions, empty selection,
invalid metadata and builder-free checkpoint restoration. A CPU profiler check
confirms that inactive selected integer experts execute no circuit-wire gathers
or scatters.

These are the existing unrolled integer networks, scheduled conditionally.
The smaller recurrent divider remains a separate component; this module does
not replace an operation with that divider automatically. Conditional graph
capture has a cold-start cost, and the complete ten-expert capture/runtime cost
has not been benchmarked here. Backend integration and kernel-level throughput
must be reported separately.

`circuit_backend="compact"` selects the exact liveness-compacted network.
New conditional models also default to `outer_gate=True`, a tensor predicate
that skips the complete expert group when no row selects any retained expert.
It reuses the saved opcode coefficients and introduces no new parameters or
buffers. Its Boolean setting is architecture metadata; older payloads missing
that setting restore `False` to preserve their original behavior.

A batch-one, one-thread prototype selecting four compact experts (i32/i64
multiply and signed divide) reduced warm inactive time from **0.874 ms** to
**0.318 ms**. Active i64.div_s calls measured 12.06 ms versus 12.94 ms, and cold
capture took 18.50 seconds versus 21.44 seconds. Mixed-batch outputs matched
exactly. These figures describe that four-expert component, not the complete
ten-expert set or CPU instruction throughput.
