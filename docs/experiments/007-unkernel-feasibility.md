# Experiment 007: Unkernel compatibility and scaling feasibility

- **Goal:** [007](../goals/007-unkernel-feasibility.md)
- **Date:** 2026-12-12
- **Status:** Complete; acceptance probes and regression checks passed.

## Result boundaries and provenance

This experiment separates four results: a conventional Linux boot, an audit of
the published module, an isolated compiled kernel routine executed through
frozen weights, and component-level neural access prototypes. No full Linux
kernel has executed through our neural CPU. The integrated CPU retains its
previous i32, call-inlining and fixed-page limits.

The [pinned manifest](007-unkernel-manifest.json) records source revision
`8c60aa603a3e57e385b2abc7217702faf9a6cf81`, release
`v0.3.0-261211-8c60aa6`, download URLs, lengths and SHA-256 digests. The single-CPU
artifact is 11,081,691 bytes; its matching Node package is 6,588,404 bytes.
`scripts/fetch_unkernel.py` verifies both before unpacking the package. Large
downloads, detailed audits, generated models and benchmark logs remain ignored
under `artifacts/`.

Upstream compiles its Linux port and linked ARM64 userspace emulator to Wasm.
The build starts with wasm64, then lowers memory/table addresses for the shipped
32-bit-memory module. Its i64 values and signatures remain. See the pinned
[kernel build](https://github.com/pithings/unkernel/blob/8c60aa603a3e57e385b2abc7217702faf9a6cf81/kernel/build.sh)
and [runtime](https://github.com/pithings/unkernel/blob/8c60aa603a3e57e385b2abc7217702faf9a6cf81/js/core/kernel.ts).

## Conventional baseline

The actual published UP kernel booted in Node **24.21.0** with **48 MiB** guest
memory, one CPU, and JIT, networking and vsock disabled. No host filesystems were
mounted. The bundled base initramfs supplied its BusyBox shell without downloading
a distribution. It executed `uname -a`, printed a separate exact marker line and
ran `poweroff -f` with host exit code zero.

```text
Linux unkernel 7.3.8+ #bdb9ff8723eb Tue Dec  8 09:12:39 UTC 2026 aarch64 Linux
NEURAL_VM_BASELINE_OK
```

| Baseline measurement | Observed value |
| --- | --- |
| Host process wall time | 0.175634 seconds |
| Kernel-reported time to `/init` | 0.030938 seconds |
| Kernel-reported time to poweroff | 0.084130 seconds |
| Child peak RSS | 143,708,160 bytes |
| Guest RAM | 48 MiB |

This is one local run, not a stable latency benchmark. Host time includes startup,
Wasm compilation, boot, input delivery and shutdown. Kernel timestamps are its
own elapsed-time measurements. None measures neural execution or counts executed
Wasm instructions. The checker requires actual marker output, kernel identity,
init and poweroff events; an echoed command or zero exit code alone is insufficient.

Evidence: `artifacts/unkernel/baseline.json`, `baseline.stdout.log` and
`baseline.stderr.log`. Runtime `--no-jit` disables JIT use but does not strip
compiled JIT support. A source rebuild with `KWEMU_JIT=0` was not performed.

## Exact static inventory

`wasm_audit.py` decodes section boundaries, function bodies, operations and their
immediates. It does not search for byte values resembling opcodes. Unsupported
audit encodings fail explicitly. The complete pinned module also passed
independent Wasmtime 51.0.0 validation without instantiation or guest execution.

| Measured module property | Value |
| --- | --- |
| Defined / imported functions | 15,849 / 83 |
| Function types | 375 |
| Static function-body instructions | 3,812,108 |
| Distinct opcode names | 131 |
| Opcode names outside our current frontend | 96 |
| Function table | 8,829 `funcref` entries |
| Globals | 6 |
| Imported memory | Unshared wasm32, minimum 175 pages, maximum 65,536 pages |
| Data segments | 36; total payload 1,594,345 bytes |
| Largest function body | 218,763 bytes; 111,375 static instructions |
| Largest declared locals / including parameters | 86 / 89 |
| Import namespaces | 70 `unkernel` functions, 13 WASI functions, one `env.memory` |

The 175-page declaration minimum is 10.9375 MiB, not a working Linux boot size.
The observed baseline allocated 48 MiB. The maximum is a declaration limit of
4 GiB, not allocated RAM. All defined functions have names in this release.
There is a module start function and element/data initialization to implement.

The instruction total includes structural `end` and `else` operations in function
bodies. Initializer expressions are listed separately. It counts the complete
file, not a dynamic boot trace or future lowered neural instructions. The largest
function is a compiled JIT emitter, even with runtime JIT disabled. Unsupported
opcode counts do not measure semantic coverage or boot progress.

Missing groups include i64 arithmetic/load/store/conversions, shifts, rotates,
division/remainder and bit counts; globals; `br_table`, `select`, indirect calls;
bulk memory copy/fill; and a small set of f32/f64 instructions. The full audit
reports each operation's count. The current loader also rejects the artifact's
size, imported memory, import ABI, non-i32 types, globals, tables, start function
and element sections. The program and local capacities need redesign. Expanding
the opcode enum alone cannot resolve these requirements.

The detailed JSON includes each named function's signature, body identity, size
and opcode counts, plus module imports, exports and initialization data.

## Authentic neural routine

The selected routine is Linux's `tcp_bpf_bypass_getsockopt`, function index
12,432 in the pinned artifact. Its complete original 13-byte body is extracted
unchanged into a 48-byte standalone module with the same `(i32, i32) -> i32`
signature. Only the container, function index and exported entry name change.
It returns whether the arguments match `SOL_TCP` (6) and
`TCP_ZEROCOPY_RECEIVE` (35).

This compiled leaf uses only its arguments and needs no backend extensions.
It does not perform a syscall, access kernel memory, invoke the network stack or
exercise the boot path. Extraction verifies the complete kernel digest, named
function/index/signature, body digest and fixture digest. The retained fixture
and attribution are in [examples/unkernel](../../examples/unkernel/README.md).

| Neural routine evidence | Observed result |
| --- | --- |
| Models compiled / reloaded | 1 / 1 |
| Lowered instructions | 8 |
| Invocations | 313 |
| Cases | 121 Cartesian boundary/near-match, 64 single-bit mismatches, 128 seeded pairs |
| Seed | 7007 |
| Exact complete-state comparisons | 2,504 |
| Reference / Wasmtime / predicate disagreements | 0 |
| Positive / negative results | 1 / 312 |
| Stored / trainable coefficients | 160,294 / 0 |
| Checkpoint bytes | 2,413,979 |
| Model-forward time / throughput | 4.0336 seconds / 620.78 lowered instructions/s |

The verification subrun took 4.4094 seconds, excluding prior full-artifact parsing
and extraction. This small memoryless predicate's throughput is not a kernel
performance estimate. Tests additionally run the saved model with compilers and
both oracles disabled. Without the large kernel argument, the verifier explicitly
reports fixture-only checking rather than full artifact-backed acceptance.

## Compact neural access prototypes

`scaling.py` contains experiments separate from the integrated CPU. Guest addresses
remain tensors: fixed affine/ReLU decoders produce high/low address selectors,
and tensor contractions perform selection. No decoded host integer selects a
guest bank, word or byte.

`PackedByteMemory` stores a byte as one exact FP64 scalar instead of eight FP64
bits. Frozen threshold circuits unpack selected bytes. Four-lane reads and
rank-one updates handle widths one, two and four; an out-of-bounds active lane
suppresses the entire write. It takes a u32 base and width mask. CPU opcode
decoding, memarg effective-address construction, signed-load extension and the
whole CPU transition are outside this benchmark. Both measured variants have
that same reduced component contract.

`FactorizedProgramFetch` packs frozen program bytes and selects them through two
address contractions before unpacking. The attention baseline uses the same fixed
64-bit rows. Both keep program data in frozen weights and vary runtime address
bits. Packing reduces storage and temporary work; both proposed accesses still
scan O(N) coefficients. This is not a sublinear algorithm or an integrated CPU.

Measurements used CPU FP64, one thread, batch one and 64 operations per variant,
with seed 7007. The benchmark checks reads and exact full final memory against an
independent encoding before any byte casts. Small tests check every raw memory
state, including high-bit byte values, unaligned boundaries and trapped stores.

| Guest memory | Bit-plane baseline accesses/s | Packed-byte accesses/s | Live state: baseline / packed |
| --- | ---: | ---: | --- |
| 64 KiB | 345.73 | 3,216.65 | 4 MiB / 512 KiB |
| 256 KiB | 60.01 | 1,819.47 | 16 MiB / 2 MiB |
| 1 MiB | 6.46 | 549.84 | 64 MiB / 8 MiB |

| Instruction positions | Attention fetches/s | Packed factorized fetches/s |
| --- | ---: | ---: |
| 1,024 | 94,134 | 17,941 |
| 16,384 | 3,947 | 15,666 |
| 65,536 | 524.36 | 7,235 |

Packed fetch is slower at our current small capacity, so it is not an unconditional
replacement. At 65,536 positions, frozen weights fall from 42,467,328 bytes to
4,231,232 bytes. Memory state is eight times smaller. Total benchmark time was
12.621 seconds; peak process RSS was 613,515,264 bytes including both variants,
reference data, checks and allocator retention. It is not packed-model-only RSS.

## Resource implications

For the observed 48 MiB guest configuration, current bit-plane storage would use
3 GiB of live memory and another 3 GiB of initializer, before code and temporaries.
Packed-byte storage arithmetic reduces these to 384 MiB each, or 768 MiB combined.
These are representation estimates, not measured 48 MiB runs. The prototype was
measured only through 1 MiB and accepts power-of-two capacities up to 16 MiB;
extending/padding it to 64 MiB would require 512 MiB each for live RAM and an
equally represented initializer, plus code and temporary storage.

The storage reduction gives a plausible laptop memory budget for further work.
It does not establish practical boot time: O(N) access remains, the full CPU
transition still costs time, kernel code needs a much larger representation, and
no dynamic kernel instruction count was measured. Component speed ratios cannot
be multiplied into the integrated CPU's throughput or Node's boot latency.
The 64-bit instruction-row probe does not encode this kernel's full instruction
set or establish its eventual model size.

## Host boundary and compatibility roadmap

Unkernel needs imported memory, initialization, WASI functions, device hooks and
suspended task contexts. Its `wasm_switch_to` uses JSPI to park one Wasm stack and
resume another; our sessions currently discard invocation cores between calls.
A future host may transport context tensors, device data, clocks and entropy,
but must not calculate Linux syscalls, emulate guest instructions or choose
guest-computed results on behalf of the neural model.

The evidence supports this sequence:

1. Implement i64 operations with exact tests, mutable globals and actual function
   frames/returns. Replace universal call inlining before a large compiled call graph.
2. Integrate and verify compact memory and code lookup. Add imported memory,
   tables/indirect calls, start functions and initialization sections. Measure
   the complete CPU rather than extrapolating component ratios.
3. Build a reduced UP kernel with JIT compiled out and unnecessary devices
   disabled. Audit it again; memory32 lowering still leaves i64 and host ABI needs.
4. Instrument a conventional run to capture deterministic host inputs and the
   path to first console output, supplying an executed-work baseline.
5. Attempt bounded neural execution from initialization/entry to the first actual
   console write. Compare state and imports with the reference, cap instructions
   and wall time, and report a timeout as a measured limit. Full shell and
   userspace CPU execution follow only after that checkpoint.

The next implementation milestone should be **64-bit values, globals and real
function calls on compiled routines**, followed by integrated scaling. The
evidence does not justify jumping directly to a full kernel boot.

## Reproduction and regression

```bash
./scripts/uv run --locked python scripts/fetch_unkernel.py
./scripts/uv run --locked python scripts/audit_wasm.py \
  artifacts/unkernel/unkernel-up.wasm --validate --report artifacts/unkernel/audit.json
./scripts/uv run --locked python scripts/benchmark_unkernel.py
./scripts/uv run --locked python scripts/verify_unkernel_routine.py \
  --kernel artifacts/unkernel/unkernel-up.wasm
./scripts/uv run --locked python scripts/benchmark_scaling.py --report artifacts/scaling.json
./scripts/uv run --locked pytest -q
```

All **576 tests passed in 47.66 seconds**, preserving the previous 516 tests. The
45 warnings are PyTorch's informational sparse-tensor validation notices during
saved-model loading. Ruff lint/format and whitespace checks passed. Targeted tests
cover malformed/immediate-aware audits, exact component state, authenticity,
compiler/oracle-independent execution and baseline output verification.

The study does not measure a dynamic kernel boot instruction count, prove
correctness over arbitrary Wasm, test GPU execution, or graft execution into an
LLM. It preserves all earlier byte-CPU and Wasm experiments while making a real
Linux target's requirements concrete.
