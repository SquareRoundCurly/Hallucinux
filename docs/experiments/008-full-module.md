# Complete minimal unkernel model

Status: the entire pinned module has been compiled, saved and restored from frozen
weights. Neural execution reached the [BusyBox shell](008-linux-workspace.md)
at 218,584,917 guest transitions.

## Reproduction

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./scripts/uv run --locked --offline python \
  scripts/compile_unkernel_model.py \
  artifacts/unkernel/minimal-build/output/kernel/vmlinux32.wasm \
  --sha256 feeb0670470be3362e9643f74dfcb6eb8236a6f0925fa12347afd1f659db63ca \
  --circuit-backend compact --output artifacts/unkernel/full-model/compact.pt
```

The command above reproduces the compact checkpoint used by the live driver.
A clean compilation on 2026-12-13 matched the original 215,311,153-byte file
and its provenance sidecar byte for byte. The checkpoint file SHA-256 was
`3a805c1f7354304d59ac81779cffda3452af760944f7fbcbd03a93e09819a93d`.
The original v3 schedule gates individual arithmetic experts. The optional
`--outer-gates` adds a bank-level gate and changes the canonical model identity.
Keep the original schedule to restore workspaces from this experiment.

The command retains all 4,864 defined functions and 17 host imports: 805,379
lowered instructions, six globals, the 2,241-entry immutable function table,
all active data and the original module start function. Host imports become
explicit suspended requests, never successful unsupported-operation fallbacks.
The Wasm source and typed IR are discarded before checkpoint restoration.
Separate inference tests prohibit semantic builders and development oracles.

This architecture uses frozen affine/ReLU circuits, exact bit arithmetic and
factorized attention over program/function weights. Program immediates and local
types use packed exact words; RAM uses four bytes per FP64 word. Optional tensor
conditions skip inactive memory, integer and floating-point networks. It is an
explicit conditional neural architecture, not a standard dense transformer or a
trained language model. [Goal 009](009-grafted-linux.md) pairs this frozen
model with a pretrained decoder and trains language-side adapters.

## Historical sparse artifact

- **Model identity:** `0773484a260ff9e20253a686eea07c1e960bc022add32060ed18e27d8589397a`
- **Checkpoint size:** `182173703` bytes
- **Frozen coefficients:** `15159121`
- **Trainable coefficients:** `0`
- **Topology buffers:** `59511928` bytes
- **Raw single-context state:** `39254224` bytes
- **Peak construction-process RSS:** `2122514432` bytes
- **Frontend:** `2.186670793000303` seconds
- **Weight construction:** `9.227881229000559` seconds
- **Complete build/save/reload:** `12.559077334000904` seconds

Runtime capacities are 128 call frames, 512 operands and 80 locals per frame;
16 MiB guest RAM occupies a larger exact FP64 tensor. Resource limits are explicit
and produce a resource outcome. They are not claims of unlimited kernel workloads.
The numerical coefficients and fixed wiring buffers are both bound into model
identity. The saved checkpoint contains execution circuitry, not an opaque Wasm
archive or an instruction interpreter.

## Independent execution target

The full-module reference executor reproduced all 13 host boundaries through the
first console fragment, `[    0.000000] L`. It performed 1,436,463 guest transitions
including module initialization, plus 13 external response transitions. All
pre/post 16 MiB RAM hashes and both mutable globals matched the separately
recorded conventional execution. Maximum observed depth was 15, stack height 36,
locals in one frame 56 and total live locals 239. Those are prefix measurements,
not full-boot bounds. Dynamic execution included 89 indirect calls, 386 bulk
copies and 511 fills.

The neural replay must execute the same computation from its own initial data,
accepting only documented external results and input bytes. Neither recorded
whole-memory images nor reference-computed guest results may initialize or repair
neural state. The [live driver](008-live-driver.md) records the verified results.


## Compact architecture and CPU/GPU check

The new v3 checkpoint records compact circuit topology as well as coefficients;
the earlier developmental v2 checkpoint is intentionally not accepted by the v3
loader. Rebuild with `--circuit-backend compact` to reproduce the current format.
The compact model retains all code and uses the same runtime capacities. Its
checkpoint is 215,311,153 bytes and model identity is
`78b96a029f81f6eb64a85ad4d91ca5f0aeae1223e698b1e8d18d1c60c86e0f5b`.
It has 15,049,135 frozen coefficients. Additional survivor-wire topology increases
file size while reducing intermediate tensor work; compression here refers to live
activations, not a smaller file.

`scripts/benchmark_kernel_device.py` loaded those same weights for CPU and CUDA.
Both executed the original module start in 13 transitions and independently
produced the exact full-memory SHA-256
`8f12c1c4ac7901eea11a124d763f718763e17120c0d7f434391d1eea56f05744`.
Both then executed 100 actual `_start` transitions, reaching global PC 160383,
operand height 1 and depth 2, still running. This benchmark does not inject the
recorded input IRQ, so it is a bounded early-entry measurement rather than the
host-trace replay or a console claim.

| Measurement | CPU | Laptop GPU |
|---|---:|---:|
| PyTorch | 2.15.0+cpu | 2.15.0+cu132 |
| Cold initialization, including graph capture | 161.86 s | 140.65 s |
| Next 100 entry transitions | 7.077 s | 2.476 s |
| Early entry transitions/second | 14.13 | 40.39 |

GPU: RTX 5070 Laptop, driver 595.112.07, CUDA runtime 13.2, reported available
memory 8,082,096,128 bytes. Peak allocated CUDA memory was 865,686,528 bytes.
The separate environment lives under ignored `artifacts/unkernel/cuda-env`; the
locked CPU development environment is unchanged. Installation used PyTorch's
[official CUDA wheel index](https://download.pytorch.org/whl/cu132) following its
[installation documentation](https://pytorch.org/get-started/locally/).
These short timings were collected while other verification work was running;
they establish scale and feasibility, not a stable whole-boot throughput claim.
The full prefix has a different instruction mix and includes bulk operations.

An earlier regression checkpoint passed 1,214 tests in 540.55 seconds.
The [goal record](../goals/008-unkernel-model-weights.md) tracks later tests.


GPU arithmetic equivalence additionally passed 112 cases over all 14 retained
floating-point expert operations and 70 cases over i32/i64 multiply/divide/remainder,
including faults, signed overflow, infinities, NaNs, signed zero, subnormals and
full-width conversion inputs. `scripts/verify_kernel_arithmetic_device.py` checks
every output bit against the same CPU weights; independent Wasmtime arithmetic
conformance remains a separate CPU test suite. A persistent GPU host-call fixture
also matched every final raw tensor against CPU, including a result above `2**53`
and external byte patches. The device runner transfers raw tensors only at run
boundaries and verifies both models' canonical weights/wiring identities.


## Compiler experiment at pause

Whole-graph GPU compilation was stopped after 701.73 seconds of compilation and
about 2,167 observed generated CUDA kernels without reaching its first compiled
transition. A deliberate segmented backend left arithmetic experts in unchanged
frozen tensor execution while compiling the surrounding core. It passed exact
comparisons for every initializer state, the complete initialized memory hash,
eight individual entry states and the final state after 100 entry steps.
Measured throughput was 57.19 versus 43.18 transitions/second (1.32x), potentially
contended with another GPU replay. Dynamo reached its recompilation limit, so
some continuation work used eager tensor execution. This remains an experimental
backend with a recorded compiler limitation, not a fully compiled core or evidence
of kernel console output. No conventional guest execution was substituted.


## Bounded GPU replay and CPU continuation

The complete compact checkpoint executed **16,000 guest transitions on CUDA**
and two explicit host-response transitions. Its first two real imports,
`args_sizes_get` at guest transition 15,054 and `args_get` at 15,073, matched the
independent trace's exact arguments, signatures, full pre/post RAM hashes and
mutable globals. Only recorded external input/response bytes crossed the boundary;
source Wasm, oracle RAM images and reference guest computation were not used.
The run ended at its requested budget, still running at PC 694710 with three
frames. Report: `artifacts/unkernel/host-replay/neural-cuda-16000.json`; raw snapshot:
`artifacts/unkernel/host-replay/neural-cuda-16000-session.pt`.
Elapsed time was 487.13 seconds including cold setup, with about 44.8 entry
transitions/second. The [resumed replay](008-replay-resume.md) and independent
[live driver](008-live-driver.md) subsequently verified the first console write.
The [fused CPU runner](008-fused-cpu.md) accelerates inference from the same
model. The [bounded audit](008-state-audit.md) compares complete states, and
the [conventional profile](008-transition-counts.md) supplies independent
transition counts, RAM hashes and globals for the offline continuation check.
