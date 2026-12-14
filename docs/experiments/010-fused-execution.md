# Profiling the frozen Linux forward pass

This work uses the [same Goal 009 model](009-grafted-linux.md) on an Intel
Core Ultra 9 285H. The reference is commit `2d690a9`. We pinned timed runs to
a single performance core with one PyTorch thread. The measurements below
explain which paths to investigate. The [paired benchmark](010-benchmark.md)
measures the effect on complete turns.

## What took time

We restored workspace A from the first autonomous test, then forced
`cat /tmp/orbit` through the reference workspace engine. The file contained
`63685`. With Python profiling enabled, 8,891,228 transitions and 120 imports
took 35.27 seconds. Native execution and the surrounding Python runner
accounted for 22.68 seconds of self time. The 142 calls to `validate_state`
took 8.04 seconds including their descendants. Tensor cloning accounted for
3.11 seconds of self time. These timings overlap in the call tree.

A second diagnostic build sampled one in 127 transitions, using a monotonic
clock around stages of the C++ step. It also counted native entry and graph
construction. It finished in 35.54 seconds with the same raw console output
and saved state. Sampling has overhead. The 70,010 samples give an ordering
of costs within the native kernel, not an independent end-to-end benchmark.

| Stage | Approximate nanoseconds per sampled step |
|---|---:|
| Reduced transition evaluation | 708 |
| Checking the transition input domain | 636 |
| Generating memory requests | 347 |
| Memory response before commit | 242 |
| Program projection | 227 |
| Routing and target tables | 179 |
| Fetching operands and current function | 116 |
| Callee projection | 111 |
| Expert banks | 96 |

The 133 calls into the native kernel constructed 6,978 reduced graphs.
Each call started with empty caches, even when resuming the same model
after a single import. This motivated sharing immutable work across calls.
The 1,008 transition inputs are a second opportunity. Their domain can be
checked in parallel without changing a single floating-point reduction.

## Implementation and limits

- **Cache lifetime.** Each [runner](../../src/neural_vm/kernel_fused.py)
  owns a plan with private copies of the validated coefficients. The
  [native cache](../../src/neural_vm/fused.cpp) is bound to the address of
  that plan. A lock serializes access when the Python GIL is released.
  The cache stores projected immutable table rows and reduced coefficient
  graphs. Query hashes select candidate slots, and an exact key check is
  required to use one. Collisions replace rows. The transition and request
  caches each retain at most 256 regions and fall back to the full graph on
  misses beyond that limit. The tape, state and command output stay outside
  the cache. Destroying the plan releases its native cache.
- **Projected coefficients.** The program table retains at most 16,384
  rows and the function table at most 2,048. Function rows also have a
  limit of 524,288 FP64 elements in total, with room for at least one row.
  At an integral nonnegative input, if the next eight decoder thresholds
  are all strictly above the residual, all eight outputs are zero and
  the residual is unchanged. The rest of the decoder runs as before.
  Expert selection caches the projection of the frozen key only. Every
  selected expert recomputes its output on live operands.
- **Validation.** [FP64 comparisons](../../src/neural_vm/fused_checks.h)
  run across independent AVX2 lanes when supported, with scalar handling of
  tails and other CPUs. Bit fields must equal zero or one. Packed cells must
  be finite, integral, nonnegative and within the cell limit. A failed
  certificate or an unsuitable tensor layout takes the PyTorch validation
  path. The model fingerprint, frame validity, word types, page header,
  inaccessible memory, task and ABI checks remain in force. Both ends of
  a verified run still use the full PyTorch validator.
- **State copies.** A verified run keeps a private free list of up to
  three large allocations per shape. Each copy overwrites every element.
  The PyTorch storage owns a NumPy view, so any surviving tensor, slice,
  detached alias or exported NumPy array keeps the allocation out of the
  free list. The pool is discarded when the exclusive run ends. The
  [tests](../../tests/test_fused_optimizations.py) hold aliases across
  several copies, force reuse after release and race overlapping runs.
  A nonblocking lock covers entry and cleanup. Only the owner thread
  uses the internal checks. Other threads calling the runner directly
  retain full validation.
- **Graph specialization.** The [region compiler](../../src/neural_vm/fused_pruning.h)
  checks running status and input bounds. An affine/ReLU row depending on
  a single binary wire and constants can alias the wire when evaluating its
  endpoints in original order gives exactly zero and one. Identity readouts
  retain the readout's initial positive zero. Other readouts retain the
  original term order. If every gate that can consume a memory request is
  provably zero, the payload is dead. The page count is still returned.
- **Sparse memory.** The [packed memory kernel](../../src/neural_vm/fused_memory.h)
  uses lane masks and the alignment projection to identify words needed by
  a scalar read. Committed writes keep the full three-cell projection.
  For page counts up to 1,024, all thresholds above bit ten have zero
  support. Other values take the original 32-bit path.

No guest opcode, shell string or Linux function is a case in these
optimizations. The frozen weights drive all guest state transitions.
The compiler still uses `-ffp-contract=off`. See the [earlier derivation](008-fused-cpu.md)
for the factorized attention, rank-one writes and interval proof.

### Keeping a run private

The runner takes a nonblocking lock before inspecting weights and holds
it through final state validation. The session has a separate reentrant
lock so the driver can issue nested task and session operations on its
own thread. A concurrent reset or snapshot fails immediately, even during
the initial and final fingerprint checks. Calls directly into the runner
on another thread retain full validation. A native lock serializes updates
to the plan cache, including across shallow copies of the runner.

During review we found that an earlier guard only protected the interval
after the temporary identity check was installed. An operation already
inside the previous check could finish during a run. The workspace engine
already serialized its own operations. We fixed the lower-level API, added
[overlap tests](../../tests/test_fused_optimizations.py) and repeated
verification on the new build.

## What changed the decision

On the profiled read, retaining immutable work reduced region construction
from 6,978 to 176. With the new input guards and graph reductions, the
sampled transition evaluation took about 333 ns and domain checking 97 ns.
Tensor cloning still took 3.18 seconds of a 14.48-second read. This
motivated the separate allocation experiment.

We also tested an explicit two-input loop for hidden rows. Seven alternating
repetitions of a 320,000-step interval from the Goal 008 `boot2.pt` state
gave a 0.317 s median against 0.310 s with the general sparse loop. We
discarded the extra branch. A second screen used the same interval. Every
variant matched the input and final tensors. The last column comes from
two separate forced reads of the original workspace A, reversing the order
of builds on the second pass. All builds returned identical text, raw bytes,
counts and workspace digests. These are exploratory measurements.

| Change relative to the build with buffer reuse | Interval median | Guest read seconds |
|---|---:|---:|
| Original 2,048 program and 128 function slots | 0.3106 s | 11.113, 11.099 |
| Larger caches | 0.2894 s | 10.312, 10.316 |
| Skip inactive upper thresholds | 0.2980 s | 10.451, 10.379 |
| Larger caches and threshold pruning | 0.2866 s | 10.260, 10.163 |

### Frozen candidate

The [interval comparison](010-benchmark.md#short-host-free-comparison) ran
three repetitions after a full warmup per variant. All six raw state tensors
agreed, including with the full graph. The reference and candidate medians
were 0.5202 s and 0.1832 s over 200,000 steps. The median paired speedup
was **2.83×**. Disabling specialization took 0.2635 s, disabling reusable
storage 0.1942 s and running the entire transition graph 2.7972 s.
Removing the persistent cache or the session predicates made little
difference in a single call without any imports. See the separate runs
with real host requests for their effect on Linux.

### Measurements with real imports

Before the final session lock change we ran
[two rounds of alternating reads](010-benchmark.md#alternating-restored-workspaces)
on the original A and B snapshots. The same process retained one runner
per variant. All 20 reads produced the expected distinct workspace values
and agreed across variants on output bytes, transitions, host calls and
the complete state digests. The process used 1,126,560 KiB after its
first two reads and 1,163,952 KiB after each of the remaining 18 reads.
This short check cannot establish a long-term memory bound.

| Enabled settings | A, B first round (s) | A, B second round (s) | Median (s) |
|---|---:|---:|---:|
| All | 10.292, 10.114 | 10.252, 10.170 | 10.211 |
| Rebuild caches on every native invocation | 10.481, 10.472 | 10.600, 10.579 | 10.530 |
| PyTorch validation at internal boundaries | 17.034, 17.010 | 16.999, 16.958 | 17.005 |
| Allocate fresh storage for all copies | 12.722, 12.802 | 12.844, 12.834 | 12.818 |
| Disable additional graph specialization | 13.396, 13.507 | 13.486, 13.521 | 13.496 |

Each row disables one change relative to the complete optimized runner.
The costs interact, so their differences cannot be added to predict the
full reference time. The [paired turns](010-results.md) compare the actual
builds, including model generation.
