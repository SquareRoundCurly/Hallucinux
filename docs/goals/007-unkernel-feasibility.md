# Goal 007: Unkernel compatibility and scaling feasibility

- **Created:** 2026-12-12
- **Status:** Complete; acceptance probes and regression checks passed on 2026-12-12.
- **Prerequisite:** [Goal 006](006-persistent-workspace-sessions.md), complete.

## Objective

Determine the concrete work and resources required to execute unkernel's real
Linux-to-Wasm build through our own frozen neural backend. Replace an assumed
opcode checklist with an audit of an actual published binary, a conventional
boot baseline, an authentic compiled-function demonstration, and measured neural
access prototypes. Use these results to define a bounded first-kernel-output
milestone. Full neural Linux boot is outside this feasibility goal.

This takes precedence over the proposed toy filesystem milestone. Existing
experiments remain intact. Conventional Wasm engines may assemble, inspect or
verify artifacts and establish a baseline; they may not execute guest work on
the neural runtime path.

## Pinned upstream target

- Repository: <https://github.com/pithings/unkernel>
- Release: `v0.3.0-261211-8c60aa6`
- Source revision: `8c60aa603a3e57e385b2abc7217702faf9a6cf81`
- Initial artifact: the published `unkernel-up.wasm` and its matching Node package
  `unkernel.tgz`. Record byte lengths and SHA-256 digests in the evidence.
- Baseline: single CPU, JIT disabled, base initramfs shell, networking disabled,
  no host directory mounts. Record actual memory, kernel identity, stdout,
  timing and termination rather than adopting upstream performance claims.

The upstream compiler starts with wasm64 but distributes a build with memory
and table addressing lowered to 32 bits. That lowering does not remove all i64
values or runtime requirements. A JIT-disabled run of the published binary may
still contain JIT-related imports; distinguish static inventory from exercised
runtime features. A source build with those imports removed is a separate task.

## Tasks and acceptance

### A. Inventory the actual module

- [x] Download and identify the pinned public artifacts; keep large binaries and
  generated reports under ignored `artifacts/unkernel/`.
- [x] Decode instructions and immediates to count operations accurately. Never
  infer opcode use by searching raw bytes. Fail explicitly on unsupported audit
  encodings and report whether the walk covered every function.
- [x] Record function types/counts/sizes/locals, imports/exports, globals, tables,
  memory declarations, data and element segments, and available function names.
- [x] Map measured requirements against the current restricted neural profile,
  separating missing opcodes from loader, calls, state and host-ABI changes.

### B. Establish an independent baseline

- [x] Run the pinned kernel conventionally with the smallest practical local
  configuration and verify kernel identity, a shell command and clean shutdown.
- [x] Record runtime version, flags, memory, wall time and guest output. Separate
  shell-input scheduling delays from kernel boot latency.
- [x] Record host import/task-suspension responsibilities and the boundary that
  a future neural implementation must preserve.

### C. Execute an authentic compiled routine neurally

- [x] Select a named, nontrivial routine from the pinned compiled artifact or
  compile an exact upstream source routine with documented provenance.
- [x] Prefer byte-for-byte extraction of an eligible function body into a small
  standalone module. Document any excluded caller, global or memory context.
- [x] Compile that authentic routine into our weights, save/reload it, vary
  runtime inputs, and compare results and full states against both independent
  execution paths. Extend the backend only if required by the chosen routine.
- [x] Record source/artifact identity, function index, body digest, supported
  domain, cases, measured steps and limitations. Preserve attribution for any
  retained upstream-derived fixture.

### D. Prototype more scalable neural access

- [x] Implement and test a component-level memory representation/access prototype
  that reduces the current 64-fold RAM expansion or full-page temporary costs.
- [x] Implement and test a more scalable frozen instruction lookup prototype.
- [x] Keep guest addresses as neural/tensor values: no decoded Python address
  may select the bank or byte that performs a guest access.
- [x] Measure correctness, stored/live bytes and CPU FP64 batch-one throughput
  across multiple sizes. Clearly distinguish prototypes from the integrated CPU
  and storage improvements from changes to asymptotic access cost.
- [x] Estimate resources for the measured kernel configuration and identify
  remaining memory, code-size and execution-time blockers without inventing
  kernel boot instruction counts.

### E. Conclude and document

- [x] Run prior regressions plus targeted audit/prototype/routine tests and lint.
- [x] Publish a reproducible experiment document with actual results and sources.
- [x] Give a concrete compatibility roadmap and a bounded first-kernel-output
  experiment, with evidence-based limits on what the laptop can currently do.

## Scope boundaries

This is a feasibility study with working components, not a promise of interactive
Linux performance or a complete Wasm engine. Do not copy Percepta's CPU solution.
Using unkernel as guest software and an independent oracle is consistent with
building our own VM, neural circuits and weight construction.

Neural execution of the kernel and its linked userspace emulator must ultimately
remain inside the model. Running that work conventionally establishes only a
baseline. Kernel/program logic can be encoded in frozen weights; mutable guest
RAM and suspended contexts belong in runtime state. Integration with a small
language model remains a later goal.

## Evidence and status

All feasibility tasks are complete. The conventional kernel reaches its base
shell and powers off cleanly with 48 MiB RAM. One unchanged compiled Linux
predicate executes through saved neural weights. Compact neural memory and
program lookup prototypes reduce representation costs, with limits measured and
documented. The integrated CPU has not booted Linux.

| Acceptance evidence | Observed result |
| --- | --- |
| Pinned artifact | 11,081,691 bytes; digest recorded in the manifest |
| Static inventory | 15,849 defined functions, 83 imported functions, 131 opcode names |
| Static body instruction count | 3,812,108; includes dormant code and structural operations |
| Independent artifact validation | Wasmtime 51.0.0 passed |
| Conventional baseline | Linux 7.3.8+, Node 24.21.0, single CPU, 48 MiB RAM, JIT/network off |
| Baseline process wall time | 0.175634 seconds for this local run |
| Authentic neural routine | Original 13-byte `tcp_bpf_bypass_getsockopt` body, eight lowered instructions |
| Routine invocations / full-state comparisons | 313 / 2,504; zero disagreements |
| Memory prototype | Eightfold smaller live state; measured through 1 MiB guest memory |
| 1 MiB component throughput | Packed 549.84 accesses/s versus matched bit-plane baseline 6.46 |
| 65,536-position fetch | Packed 7,235 fetches/s versus attention 524.36 |
| Small-fetch tradeoff | At 1,024 positions, packed is slower: 17,941 versus 94,134 fetches/s |
| Regression suite | All 576 tests passed in 47.66 seconds, including the previous 516 |
| Development checks | Ruff lint/format and whitespace checks passed |

The 48 MiB memory estimate falls from 3 GiB live FP64 bit-plane state to 384 MiB
with one FP64 scalar per byte, plus a similarly sized initializer in either
design. Those are storage calculations, not measured 48 MiB prototype runs.
Access remains O(N), and component timing does not establish full-CPU throughput
or kernel boot duration. The published UP artifact still contains JIT code even
when JIT use is disabled; no source rebuild or dynamic boot trace was claimed.

The next recommended implementation milestone is i64 values, mutable globals and
real function frames on compiled routines, followed by integrated scaling. A
reduced-kernel audit and deterministic first-console-output trace must precede
the bounded neural boot attempt. The [experiment document](../experiments/007-unkernel-feasibility.md)
contains the host boundary, reproduction commands, measured results, unresolved
requirements and complete roadmap; the [manifest](../experiments/007-unkernel-manifest.json)
pins the upstream source and binary identities.
