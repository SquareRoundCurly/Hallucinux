# Whole-state differential audit

On 2026-12-13 the restored compact checkpoint executed 16,000 guest transitions
from cold initialization. **All 306 sampled guest states matched** the independent
typed IR executor in every raw FP64 field. The historical GPU session also
matched the final IR state. This adds coverage of private continuations and
locals to the [first-console boundary checks](008-live-driver.md).

## Scope

| Observation | Result |
| --- | --- |
| Complete post-instruction comparisons | 301 |
| Consecutive prefix | All 13 initializer transitions and the first 256 entry transitions |
| Remaining checks | At most 512 guest transitions apart, stopping at each import and at the budget |
| Other full states | Initializer input, post-IRQ state, entry input, two host responses |
| Observed host requests | `args_sizes_get` at 15,054 and `args_get` at 15,073 |
| Sampled peaks | 9 frames, 109 simultaneous locals and 5 operands |
| RAM checked each time | 16,777,216 bytes, plus header and padding |
| Final control | Running, PC 694710, depth 3, 2 operands |
| Final RAM SHA-256 | `b31b0d2cde83c299ed798b3b9ea43bddade1a74fe6bddba52bb68e78cfd2fa2f` |

These counts describe individual complete states at the indicated checkpoints.
After guest transition 269, a transient discrepancy between samples could go
undetected. A full comparison after every transition is available with
`--interval 1`. This prefix precedes console output and task switches. The audit
checks the active guest state only. It makes no claim about parked tasks or
internal host bookkeeping.

## Reproduce

Use the [full module checkpoint](008-full-module.md) with its adjacent
`.provenance.json` file and a C++17 compiler for the fused runner. Omit
`--compare-session` if the original laptop GPU snapshot is unavailable.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./scripts/uv run --locked --offline \
  python scripts/verify_unkernel_state.py \
  artifacts/unkernel/minimal-build/output/kernel/vmlinux32.wasm \
  artifacts/unkernel/full-model/compact.pt \
  --compare-session artifacts/unkernel/host-replay/neural-cuda-16000-session.pt \
  --output artifacts/unkernel/state-audit.json

./scripts/uv run --locked --offline pytest -q tests/test_kernel_state_audit.py
```

The report checks the original source and code-section digests against the
recording and checkpoint provenance. It records file digests, model identity,
sampling bounds and the observed endpoint. The tested frozen model fingerprint
was `78b96a029f81f6eb64a85ad4d91ca5f0aeae1223e698b1e8d18d1c60c86e0f5b`.
The optional session SHA-256 was
`e741aadafb60b2bbd68ec29abdd7073ebe10ea2f2e4e17920e76eb5785f4a6f0`.
The verifier opens this session only after both executions finish. A session
contains no guest transition counter, so its independent check establishes
equality at the chosen endpoint. The historical count comes from the
[paired GPU report](008-replay-resume.md).

## Independence and exactness

The verifier compiles the original Wasm for the independent scalar executor.
The neural path loads only frozen weights and executes through `FusedRunner`
and `KernelTasks`. The two sides share a sampling schedule and initial stdin.
The neural host derives the IRQ and both import responses using
`UnkernelRuntime`. Only the reference applies recorded external writes and
return values. It checks observed ABI arguments, reads, full RAM hashes and
mutable globals at the recorded boundaries. Neither path loads a recorded
guest RAM image. The IR executor shares the Wasm frontend with weight
construction, so a common lowering error remains possible.

`StateAudit` reconstructs the flattened PC space from IR function lengths
including each implicit return. It checks the active PC, every caller's saved
return PC, function IDs, operand bases, status/error fields, depth, stack
pointer, output-valid flag and byte bits. All operand, local and global words
include 64 payload bits and both type bits. All unused bits, spare rows, dummy
globals and inactive frames must be zero. The expected memory view interprets
raw bytes as unsigned little-endian 32-bit cells for the packed model. All
observations are compared as numeric values without tolerances, rounding or
conversion of neural floats to integers. Signed FP64 zeros compare equal.
Guest floating-point signed zeros remain distinct through their payload bits.

Five focused tests passed. A small Wasm program with nested direct and indirect
calls executes through both eager PyTorch and fused CPU weights after save and
restore. Every step matches IR through successful unaligned i64 access and a
separate out-of-bounds store trap. Wasmtime independently matches the returned
value or trap code and final RAM. Further tests cover output pulses, the dummy
global, corrupt control and continuation fields, unused slots and inaccessible
RAM behind a three-page guest. Changing recorded response bytes and the
corresponding oracle checksum together still causes a mismatch against the live
neural host.
