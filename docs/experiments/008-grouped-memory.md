# Goal 008 grouped memory scheduling

Measured on 2026-12-12. This is a scheduling optimization for the existing
frozen neural memory components, not a change to guest memory semantics or a
kernel-boot claim.

The original `memory_schedule="conditional"` visits each retained component
in sequence. During a scalar load/store, its inactive bulk and growth branches
each clone the entire memory tensor to satisfy conditional-graph non-aliasing
requirements. These copies remain expensive even though their arithmetic is
skipped.

The optional `memory_schedule="conditional-grouped"` uses the frozen
controller's mutually exclusive scalar/bulk/growth request flags to select one
component directly when the static batch size is one. The selected component
returns its proposed memory without the two inactive-component copies. This
mode requires the controller's at-most-one-active-request invariant for batch
one; manually constructed simultaneous requests are outside that contract.
For larger batches it delegates to the original conditional schedule, retaining
mixed-request and sequential multi-flag behavior. The batch-size decision is
static shape specialization; runtime opcode/address values never enter Python.

No-memory execution still produces one full-memory clone. Scalar access still
scans the backing table; this change does not introduce sublinear access or
remove the CPU's separate fault-commit work. Bulk operations retain their
existing whole-table cost. Existing `dense` and `conditional` modes are unchanged.
The mode is architecture metadata and belongs in the model fingerprint.

## Local production-mode measurements

CPU FP64, batch one, one PyTorch thread, ten warm iterations, packed four-byte
cells, 175 declared pages, 16 MiB padded guest backing. The raw host memory
tensor occupies 33,570,816 bytes including its header row. The same initial
state and request produced exactly equal output tensors in both schedules.

| Request | Original conditional | Grouped | Change |
| --- | ---: | ---: | ---: |
| Inactive | 13.22 ms | 13.34 ms | essentially unchanged |
| Eight-byte scalar load | 56.79 ms | 32.64 ms | 43% less time |
| Eight-byte scalar store | 56.59 ms | 31.30 ms | 45% less time |
| `memory.grow(0)` | 39.21 ms | 13.66 ms | 65% less time |

Cold inactive capture took 2.71 seconds versus 1.87 seconds. These timings
exclude the CPU controller, instruction lookup and final state commit; they
are not complete instruction timings. The benchmark is intentionally bounded;
it does not claim fast large-memory bulk copies.

Reproduce the production-mode comparison with:

```sh
./scripts/uv run --locked --offline python scripts/benchmark_grouped_memory.py
./scripts/uv run --locked --offline python scripts/benchmark_grouped_memory.py --pages 1 --bulk
./scripts/uv run --locked --offline pytest -q tests/test_kernel_grouped_memory.py
```

The tests compare scalar access, unaligned values above `2**53`, whole-access
faults, overlapping bulk copies, fill, zero-length bounds, successful/failed
growth, inactive states and mixed batches against the original exact schedule.
They also restore an exported tensor graph without component construction and
profile the removal of both inactive full-memory clones from scalar execution.
The component/export suite passed **14 tests in 45.55 seconds**.
