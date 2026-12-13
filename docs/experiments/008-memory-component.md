# Goal 008 memory component evidence

Verified on 2026-12-12. This is component correctness and resource evidence for
[Goal 008](../goals/008-unkernel-model-weights.md), not evidence of neural Linux
boot or feasible kernel execution throughput.

Later work in the same goal added exact four-byte cells and optional conditional
neural scheduling. The original measurements below describe the dense byte-cell
component; the final section records these subsequent improvements separately.

## Representation and API

[`kernel_memory.py`](../../src/neural_vm/kernel_memory.py) stores each guest byte
as one exact FP64 scalar. A raw state is `[batch, rows + 1, columns]`: a padded
power-of-two byte table and a final header row. The first header cell stores the
current logical page count; the other header cells remain zero. One Wasm page
is 65,536 bytes. Construction fixes initial and maximum page counts and supports
up to 1,024 pages / 64 MiB backing. Declared page counts need not be powers of
two; padding is inaccessible to the guest.

```python
model = KernelMemory(initial_pages, maximum_pages=None, backing_bytes=None)
memory = model.encode(initial_bytes)  # Host initialization boundary.
read_bits64, fault, next_memory = model(
    memory, base_bits32, offset_bits32, value_bits64,
    lane_mask8, write_flag, active_flag,
)
page_count_bits32 = model.size(memory)
old_pages_or_minus1_bits32, next_memory = model.grow(memory, delta_bits32, active_flag)
fault, next_memory = model.bulk(
    memory, destination_bits32, source_or_value_bits32,
    length_bits32, copy_flag, active_flag,
)
```

Words are LSB-first Boolean FP64 vectors. Flags have shape `[batch, 1]`.
The eight-byte value is never packed into a single scalar: only its individual
bytes are packed. Prefix lane masks select 1/2/4/8-byte accesses. Reads return
the selected pre-write bytes with unused lanes zeroed. Signed extension and
typed stack-result formatting belong to the CPU controller.

Base + unsigned memarg offset + lane is evaluated without wasm32 wrapping.
Its maximum, `2**33 + 5`, remains exactly representable and uses a 34-bit codec.
An out-of-bounds active lane faults the entire operation, zeroes all read lanes,
and suppresses every write. Inactive requests return zero reads/no fault and
preserve the complete raw memory state.

Growth returns the previous page count on success, or all-one i32 bits on
failure. Inactive growth returns zero and preserves state. Newly exposed pages
are zero because the fixed allocation starts zeroed and bounds checks prevent
earlier writes into inaccessible pages. `size` reads only the header. `grow`
currently copies the backing state to produce a functional result.

`tensor_payload()` and `from_payload()` save and restore the frozen codecs,
selectors, coordinate weights and layout. Restoration tests disable the weight
constructors. `encode` and `decode` are host boundary helpers; guest execution
does not convert tensor addresses into Python integers or host indices.

## Bulk semantics and algorithm

`bulk` supports `memory.fill` and `memory.copy`, including overlapping memmove
semantics. It validates complete source/destination intervals before enabling
any update. A zero-length operation permits an address equal to current memory
size, but an address beyond that size still faults. Fill ignores the high 24
bits of its value and does not treat the value as a source address.

A fixed row/column coordinate mask selects the destination interval. Copy
derives the low capacity bits of `source - destination + 2**32` through the
frozen codec. A fixed sequence of power-of-two tensor permutations, gated by
those bits, rotates the original memory snapshot into the destination range.
Each `torch.roll` has a construction-fixed shift; no shift comes from a Python
conversion of a guest value. Internal wraparound is safe because the original
request's whole-range bounds gates control whether anything is written.

This permutation network has **O(N log N)** work in padded backing bytes, even
for an eight-byte copy. Fill, faulted and inactive requests execute the same
permutation path. No data-dependent Python branch skips it. This establishes
semantics, not an efficient bulk implementation.

## Validation

```sh
./scripts/uv run --locked --offline pytest -q tests/test_kernel_memory.py
```

Result: **21 tests passed in 4.59 seconds**. Coverage includes:

- 272 directed/seeded load/store requests checked against Python bytes and
  independent Wasmtime, including all access widths, immediate offsets,
  non-wrapping address overflow, traps and atomic fault behavior.
- 42 bulk requests checked against Python and Wasmtime, including both overlap
  directions, identical source/destination, zero lengths, large values and
  full-range faults; additional batched and row-boundary tests.
- Positive, zero, failed and inactive growth; zero-page initial memories;
  preservation of existing bytes and zero initialization of new pages.
- Non-power-of-two logical bounds, mixed batch faults, high-bit i64 store
  values, and saved-state execution with constructors disabled.
- Actual 175-page and 768-page allocations backed by padded 32 MiB / 64 MiB
  tables, including the last valid eight-byte access and a one-byte-overrun
  atomic fault.

## Measured resource cost

Measurements used an Intel Core Ultra 9 285H, Python 3.14.4, PyTorch 2.15.0+cpu,
CPU FP64, batch size one, `torch.inference_mode()` and one PyTorch thread.
These are local wall-clock observations, not calibrated cross-machine claims.
RSS includes the Python/PyTorch process and intermediate tensors.

The 175-page benchmark explicitly requests 32 MiB backing. The default smallest
power-of-two backing for 175 fixed pages would be 16 MiB. The 768-page backing
must be 64 MiB.

| Logical pages | Logical guest bytes | Padded backing | Raw state bytes | Stored frozen coefficients |
| --- | ---: | ---: | ---: | ---: |
| 175 | 11,468,800 | 32 MiB | 268,468,224 | 184,402 |
| 768 | 50,331,648 | 64 MiB | 536,936,448 | 254,034 |

All coefficients are non-trainable. Packed storage uses eight host bytes per
guest byte, plus padding and the header. It is smaller than an eight-FP64-bit
representation, but is still much larger than conventional byte memory.

Eight-byte ordinary access, mean of three calls:

| Padded backing | Active write | Inactive request | Observed process peak RSS |
| --- | ---: | ---: | ---: |
| 32 MiB | 237 ms | 235 ms | 1,032,684 KiB |
| 64 MiB | 490 ms | 493 ms | 1,822,836 KiB |

The ordinary decoder performs factorized dense contractions over the full byte
table. An inactive gate guarantees correctness, but does not reduce the scan
or output allocation. Calling this component at every CPU step at full kernel
capacity therefore limits throughput to roughly a few steps per second before
the CPU circuitry's own cost.

Eight-byte bulk requests:

| Padded backing | Copy | Fill | Inactive | Repetitions per mode |
| --- | ---: | ---: | ---: | ---: |
| 64 KiB | 6.45 ms | 5.85 ms | 4.16 ms | 3 |
| 1 MiB | 236 ms | 239 ms | 235 ms | 3 |
| 32 MiB | 16.14 s | Not measured | 16.58 s | 1 |
| 64 MiB | 33.81 s | Not measured | 34.41 s | 1 |

At 32 MiB, bulk process peak RSS was 2,342,220 KiB; the 64 MiB run reached
4,441,020 KiB (about 4.24 GiB). Large-copy results were checked at the destination,
and inactive results were compared with the full input state.

Reproduce the ordinary and bulk measurements with:

```sh
./scripts/uv run --locked --offline python scripts/benchmark_kernel_memory.py --pages 175 --backing-mib 32 --iterations 3
./scripts/uv run --locked --offline python scripts/benchmark_kernel_memory.py --pages 768 --backing-mib 64 --iterations 3
./scripts/uv run --locked --offline python scripts/benchmark_kernel_memory.py --pages 175 --backing-mib 32 --iterations 1 --bulk
./scripts/uv run --locked --offline python scripts/benchmark_kernel_memory.py --pages 768 --backing-mib 64 --iterations 1 --bulk
```

The next architecture work must reduce scanning and functional copying, and
address neural scheduling of inactive memory paths. These measurements do not
support a claim that full kernel initialization or a Linux shell will execute
at a practical speed with this memory architecture.

## Four-byte cells and conditional neural scheduling

`PackedKernelMemory` stores four bytes in one unsigned 32-bit FP64 scalar. Every
integer in a cell is exactly representable; i64 payloads still span multiple
cells. An unaligned eight-byte request reads/modifies at most three aligned
words. Frozen routing selects its byte alignment and preserves unrequested
bytes. Bounds are checked against the original effective byte address and
logical memory size, before any padded-table selection.

Packed bulk copy uses fixed word permutations and exact byte decomposition.
It preserves overlapping-copy semantics, partial first/last words and atomic
faults. This still scans the complete padded table; it is not sublinear memory.
Ten component tests passed, including every byte alignment, row boundaries,
full-capacity bounds, mixed batches, growth, overlap and constructor-free model
restoration. Saved packed weights also execute bulk copy with constructors
disabled. Integrated scalar/bulk memory tests cover both backends and schedules.

At 768 pages / padded 64 MiB backing, raw state drops from 536,936,448 bytes to
134,250,496 bytes. A separate three-call ordinary-read measurement observed
123.60 ms active and 122.73 ms inactive, compared with about 490 ms for the
earlier byte-cell access. This is a local component comparison across runs;
there was concurrent development/build activity and no calibrated benchmarking
environment. Peak RSS in the packed measurement process was 787,226,624 bytes.

`compile_kernel_model` now exposes `memory_backend="byte"|"packed"` and
`memory_schedule="dense"|"conditional"`. Dense remains the explicit default.
Conditional scheduling uses tensor predicates inside a captured `torch.cond`
graph. It never decodes an opcode or address into a Python instruction handler;
the selected component remains the frozen neural memory implementation. For
byte cells, an additional conditional graph avoids copy permutations for an
all-fill batch. Mixed batches retain the per-lane gates and exact semantics.

This changes the execution architecture to conditional neural computation; it
is not an ordinary dense transformer. PyTorch documents this operator as a
prototype structured-control-flow feature. Graph-export tests preserve its
conditional nodes, and saved CPU tests disable semantic constructors during
restoration and execution. [PyTorch 2.15 `torch.cond` documentation](https://docs.pytorch.org/docs/2.15/generated/torch.cond.html).

One-thread warmed scheduler measurements, 1 MiB guest memory, median of three
samples, with both scalar and bulk components retained:

| Backend / schedule | Inactive | Fill | Copy |
| --- | ---: | ---: | ---: |
| Byte / dense | 208.3 ms | 207.6 ms | 202.6 ms |
| Byte / conditional | 0.754 ms | 49.2 ms | 184.0 ms |
| Packed / dense | 100.3 ms | 100.9 ms | 99.9 ms |
| Packed / conditional | 0.401 ms | 82.7 ms | 82.0 ms |

Initial conditional graph capture took about 1.5–1.6 s. State storage was
8,396,800 bytes for byte cells and 2,101,248 bytes for packed cells. Reproduce
with `scripts/benchmark_kernel_scheduling.py`; direct component benchmarks can
select packed cells with `scripts/benchmark_kernel_memory.py --backend packed`.

These are component/scheduler timings, not CPU instruction or kernel throughput.
Inactive conditional branches still clone memory because the framework rejects
input/output aliasing across a conditional. The CPU also retains its atomic
commit selection. Scanning and functional-copy costs remain material. The
[authentic initializer probe](008-initialization-probe.md) is a separate measured
execution result and must not be conflated with a full kernel boot.
