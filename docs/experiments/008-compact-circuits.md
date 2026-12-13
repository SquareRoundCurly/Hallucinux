# Goal 008 live-wire circuit compaction

Verified on 2026-12-12. [`compact_circuit.py`](../../src/neural_vm/compact_circuit.py)
optimizes execution of our frozen affine/ReLU circuits. It does not replace
them with a guest instruction interpreter or host arithmetic implementation.

## Representation

`CompactCircuit(compiled)` starts from the compiled coefficient tensors. It
traces dependencies backward from the readout, prunes unused neurons/inputs,
and records each remaining wire's last consumer. At each depth, inference
gathers the required live wires, evaluates the saved affine/ReLU coefficients,
and joins surviving earlier values with the newly computed neurons. It never
keeps the complete history of circuit wires in a full residual tensor.

All local source, destination, survivor and readout mappings are fixed neural
topology. None comes from guest addresses or decoded guest opcodes. Frozen
parameters hold coefficients and biases; registered buffers hold topology,
layer sizes and shape metadata. All must participate in model fingerprinting.
`tensor_payload()` / `from_payload()` restore this representation without
rebuilding a semantic graph. Identity neuron insertion is required; arbitrary
readout coefficients are preserved.

`FloatExperts` and `IntegerExperts` now accept
`circuit_backend="compact"`; their existing default remains `"fixed"`.
Payloads preserve this choice, and old expert payloads without the field restore
as fixed-wire networks. The CPU's separate `circuit_backend` integration is
maintained by the backend, not this component.

## Correctness

The first 16 component tests passed in 10.43 seconds. After adding expert
selection/restore support, 29 targeted tests passed in 32.38 seconds:

```sh
./scripts/uv run --locked --offline pytest -q tests/test_compact_circuit.py tests/test_float_experts.py tests/test_integer_experts.py -k 'compact or payload or empty'
```

Checks include unused branches, constant-only and identity circuits, weighted
readouts, shared dependencies, seeded affine/ReLU graphs, exact deep float/int
outputs, and every raw tensor across 24 typed-CPU transitions through calls,
locals, mutable globals and 64-bit arithmetic. Checkpoint restoration runs with
constructors disabled. Dense and tensor-conditional compact experts both pass;
a profiler check confirms inactive conditional circuits skip their layers.

## Measurements

The benchmark uses a real captured input to a small typed CPU controller with
external integer experts, plus f64 addition and signed i64 division circuits.
This controller is a small fixture, not the complete unkernel controller.
All outputs match the original sparse circuit bit for bit.

```sh
./scripts/uv run --locked --offline python scripts/benchmark_compact_circuit.py --iterations 10 --profile-memory
```

Local CPU FP64, batch one, one PyTorch thread, inference mode, ten timed forwards,
Intel Core Ultra 9 285H / PyTorch 2.15.0+cpu:

| Circuit | Sparse residual | Full fixed-wire residual | Compact live wires |
| --- | ---: | ---: | ---: |
| Small typed controller | 0.405 ms | 0.424 ms | 0.428 ms |
| f64.add | 70.02 ms | 26.40 ms | 6.30 ms |
| i64.div_s | 58.55 ms | 28.48 ms | 12.39 ms |

Compaction took 5 ms, 411 ms and 188 ms respectively. The small controller gets
no measured speedup: per-layer dispatch overhead dominates it. Large arithmetic
circuits benefit from reducing repeated residual copies.

| Circuit | Original residual wires | Peak live wires | Retained layers | Pruned neurons |
| --- | ---: | ---: | ---: | ---: |
| Small typed controller | 3,228 | 879 | 48 | 81 |
| f64.add | 323,202 | 31,119 | 187 | 2,218 |
| i64.div_s | 99,915 | 800 | 1,238 | 2,740 |

Most improvement comes from releasing intermediates, not deleting semantics.
The summed live-vector sizes across layers are 999,393 slots for f64 addition
and 730,137 for i64 division, versus full-residual baselines of 60,438,774 and
123,694,770 slots. The long sequence of affine/ReLU layers remains.

## Memory tradeoff

The CPU profiler's memory timeline measures tensor storage lifetimes, not total
process RSS. Extra allocation peaks above preexisting tensors were:

| Circuit | Full fixed-wire extra peak | Compact extra peak |
| --- | ---: | ---: |
| Small typed controller | 64,672 bytes | 35,480 bytes |
| f64.add | 5,372,712 bytes | 855,568 bytes |
| i64.div_s | 1,604,888 bytes | 23,384 bytes |

Survivor-index mappings increase persistent topology storage. Coefficients plus
registered topology occupy 21,084,128 → 23,804,200 bytes for f64 addition and
6,602,376 → 10,732,792 bytes for i64 division. Consequently, lower activation
peaks do **not** always imply lower total model-plus-activation memory. Further
mapping compression or register reuse could address this separate cost.

The timeline does not consistently account for preexisting sparse parameter
storage, so sparse/fixed total-memory comparisons should use the script's
explicit coefficient/topology byte counts rather than its sparse preexisting
timeline total. Python/profiler bookkeeping is excluded throughout.

These are component measurements. They do not measure instruction-table access,
guest memory, host I/O, conditional expert dispatch or full kernel throughput.
