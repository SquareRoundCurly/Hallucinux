# Executing the frozen model on a laptop CPU

The fused runner is a second implementation of the forward pass of the
[compact neural CPU](008-compact-circuits.md). It shares the saved PyTorch
parameters, topology and workspace format with eager execution. The measured
target was an Intel Core Ultra 9 285H with one CPU thread per run.

## What executes the program

[The loader](../../src/neural_vm/kernel_fused.py) prepares private, contiguous
arrays from the saved model. It resolves survivor-wire aliases, groups terms
by neuron in stable order and checks selector coefficients, dimensions and
typed memory layout. On the first use in a process, it builds the packaged
[C++17 tensor kernel](../../src/neural_vm/fused.cpp) with `g++` in a temporary
directory. The compiler sees only these fixed sources. The same binary can
run different programs. The loaded weights supply the function and program
tables, instruction behavior, control transitions and arithmetic networks.

The forward pass keeps counters and exact bit lanes in FP64. Each sparse
affine row accumulates terms in order, followed by ReLU on hidden rows. The
build disables floating-point contraction. Wider integers and IEEE operands
stay in bit lanes, including every i64 value outside FP64's exact integer range.
The host supplies a step limit and collects console bytes. A suspended import
returns control to the [host transport](008-host-runtime.md).

The runner specializes the following operations on the validated model layout.

- Factorized attention propagates the supported paths through binary trees of
  ReLU matches. The resulting row and column select one tensor row. A bounded
  cache stores repeated unpacked rows of the immutable program and function
  tables. Guest RAM is excluded from that cache.
- Stack, frame and local attention use ReLU equality masks over positions.
  Rank-one writes update their supported rows. Retired slots return to zero.
- [Packed RAM](../../src/neural_vm/fused_memory.h) uses exact four-byte words,
  gated byte alignment, fault and commit masks, and staged reads for overlapping
  copies. Bulk fills can skip intervals where every byte mask is zero.
- Arithmetic experts use their stored scalar keys and exact activation gates.
  Their sparse networks supply the result bits. The C++ kernel contains no
  guest instruction switch, Wasm decoder, guest integer ALU or native kernel.

## Skipping inactive neurons

[Bit bounds](../../src/neural_vm/kernel_bounds.py) follow from the actual
coefficients. The proof uses exact integer ranges up to the FP64 limit, adjacent
ReLU thresholds and mutually exclusive bit products and sums. For example,
`ReLU(a+b-1)` and `ReLU(a+b-2*ReLU(a+b-1))` cannot both be one on binary
inputs. A failed proof leaves the wider interval intact.

[Region pruning](../../src/neural_vm/fused_pruning.h) fixes one scalar input
of the transition graph, the program embedding feature shared with the
expert banks. It propagates conservative lower and upper activation bounds,
then walks backwards from **every** readout. A hidden row with an exactly
constant output has no live parents. A provably zero term can be omitted.
An identity ReLU on a nonnegative input can share the input wire.

The cache holds at most 256 such reduced graphs per native call. Each use
checks the input domain and exact feature equality. Out-of-domain inputs,
overflowing bounds or a full cache with no match use the original full neural
graph. There is no tolerance for an approximately zero activation. The cache
has no guest state and is discarded at each call boundary.

## Checks and limitations

Run the focused checks from the project root.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./scripts/uv run --locked --offline pytest -q \
  tests/test_kernel_bounds.py tests/test_fused_memory.py tests/test_kernel_fused.py
```

The tests compare raw states at individual steps and after long loops. They
cover repeated table hits, call and branch targets, faults, integer and float
experts, byte lanes, overlapping copies, inactive state and output bytes.
They also check counterexamples to unsafe bound inference and deliberately
overflow a conservative interval while the actual tensor result is finite.

On the real compact model, 200,000 guest transitions starting at step
25,436,463 took 0.53–0.54 seconds with pruning and 2.93 seconds with the full
transition graph. All six final state tensors agreed. This was a host-free
interval with loaded weights. It excludes compilation, workspace loading and
serialization. Import-heavy intervals can be much slower. To repeat the
comparison, load the same workspace separately with
`FusedRunner(model, prune=False)` and `FusedRunner(model)`, enter each runner's
`verified_run(driver.runtime.tasks)` scope, then time `driver.run(200000,
chunk_size=200000)`. Check exact tensor equality and the absence of imports.

The [bounded state audit](008-state-audit.md) reran with pruning enabled and
reproduced the same report. It compares all private state as well as RAM
at 306 observations. The [live driver](008-live-driver.md) and offline
continuation verifier separately check the I/O path. These observations do
not establish equivalence for every possible guest or for arbitrary weights.
Use only trusted model artifacts. A fingerprint detects a mismatch and
does not authenticate a checkpoint.
