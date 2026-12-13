# Initial idea: a virtual workspace inside a small language model

- **Created:** 2026-12-11
- **Status** — The frozen [Linux VM](experiments/008-linux-workspace.md) now runs inside a [trained SmolLM2 graft](experiments/009-grafted-linux.md). The first demonstration covers a narrow set of persistent shell tasks.
- **Project:** `neural-vm`

## Decision update: build it ourselves

The subsequent discussion established that learning through implementation is a primary goal. We will use Python and PyTorch but build our own VM specification, reference interpreter, transformer, and analytic weight construction. Percepta's work remains research background; its code will not be a dependency or copied implementation.

The first CPU milestone is divided into smaller checkpoints: an exhaustively tested 8-bit adder, one instruction executed by a transformer, a bounded running stack CPU, and differential/long-run validation. Ordinary attention, CPU FP64 execution, and handwritten bytecode keep the initial scope bounded. C/WASM compilation and an optimized C++ runner are deferred.

The actionable plans are [Goal 001: project setup](goals/001-project-setup.md), [Goal 002: weight-encoded CPU](goals/002-weight-encoded-cpu.md), and [Goal 003: program specialization](goals/003-program-specialization.md). The implementation and measurements are described in [Experiment 001: adder](experiments/001-adder.md), [Experiment 002: recurrent neural CPU](experiments/002-neural-cpu.md), and [Experiment 003: program specialization](experiments/003-program-specialization.md). The research findings below preserve the context that motivated this approach.

Program specialization on the byte CPU is complete. The user expanded the next
milestone to include real Wasm arithmetic, functions and stdout together; see
[Goal 004](goals/004-wasm-functions-stdout.md). It starts with i32 arithmetic,
nonrecursive direct calls, structured control and a small byte-output import.
Linear memory, WASI and broader compiler output remain later extensions. Similar
opcode names alone do not provide compatibility: integer widths, control flow,
validation and the supported runtime profile must agree.

## 1. Goal

Embed a small virtual machine inside a small language model so the model can use it similarly to a Bash tool connected to a remote workspace: issue commands, manipulate files, execute programs, inspect results, and continue reasoning with state preserved between interactions.

The initial experiment is to encode a small WASM-like CPU into the weights of a purpose-built transformer. From that foundation, progressively add program specialization, operating-system behavior, and Linux execution. The end goal is to graft a weight-based Linux VM into a small pretrained language model, then train that model to use its embedded persistent Linux VM as a Bash-like tool workspace.

The remote-workspace comparison describes the desired interface and behavior. The intended execution mechanism is computation inside the model, with the VM's logic encoded in weights. An external shell or emulator may serve as a development reference, but does not fulfill the final goal.

## 2. Motivation and research context

The project began with two demonstrations:

- [Percepta: Can LLMs be computers?](https://www.percepta.ai/blog/can-llms-be-computers) explores executing programs through transformer-generated traces and accelerating the structured attention lookups used during execution.
- [Rick Blalock's UNKERNEL-NANO demo](https://x.com/rblalock/status/2131368522387235267) claims a tiny Unix-style kernel encoded in transformer weights, taking shell commands as tokens and supporting files, pipes, syscalls, and processes.

The central question is whether this can become a usable computational workspace within a small language model, developed initially on the existing laptop at a reasonable budget.

### What the available evidence establishes

[Percepta's open-source transformer-vm](https://github.com/Percepta-Core/transformer-vm) provides evidence and background for the approach:

- It constructs interpreter weights analytically rather than learning them through gradient descent.
- It runs supported WebAssembly programs using a transformer and provides a CPU inference implementation.
- Its `wasm-specialize` command can bake a particular program into the weights.
- Its accelerated attention path uses structured two-dimensional lookups; its performance claims should not be generalized to arbitrary pretrained language models.

The UNKERNEL-NANO demo identifies itself as a Unix microkernel, which does not establish that it boots Linux. Its display reports eight layers, model dimension 40, 20 heads, and 144,842 nonzero parameters at 99.1% sparsity, running on one CPU. Nonzero parameters are not the total dense parameter count. No public implementation was found during the initial investigation, so these remain demo claims rather than independently reproduced results.

## 3. Important distinctions

### Compiling weights and training weights

The first experiment will construct execution logic in weights. This gives a concrete baseline for testing correctness before exploring learned execution.

Training a small model on VM traces is a separate, useful research track. High next-token accuracy alone is insufficient: rare mistakes can invalidate long computations. For illustration, independent instruction success of 99.99% yields only about a 37% chance of completing 10,000 instructions without error. This calculation is illustrative, not a measured model result.

### Interpreter weights, program weights, and runtime state

Two execution arrangements are relevant:

1. **General interpreter:** weights implement the VM; program instructions and input arrive as tokens.
2. **Specialized program:** weights also encode a particular program, such as a small kernel; input tokens carry commands and data.

Mutable state still needs storage. Registers, stacks, memory, files, and process state can be represented through activations, execution traces, and attention caches. Writing a simulated file does not require changing model weights. Persistence across model calls, context limits, reset behavior, and checkpointing must be designed explicitly.

### A small Unix-like environment and actual Linux

A custom kernel with files, pipes, and a scheduler is a useful intermediate milestone. Actual Linux adds a substantially larger compatibility and execution problem.

Percepta's current [compiler](https://github.com/Percepta-Core/transformer-vm/blob/main/transformer_vm/compilation/compile_wasm.py) targets a restricted WASM environment with a custom runtime. It is not a complete Linux or WASI platform. Linux support will require additional platform work, not simply passing kernel source to the existing compiler.

## 4. Initial hardware and budget

The initial read-only inspection found:

| Resource | Observation |
| --- | --- |
| Laptop | Lenovo ThinkPad T1g Gen 8 |
| CPU | Intel Core Ultra 9 285H |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU |
| GPU memory | 8 GB GDDR7 according to Lenovo's model-family specifications; not directly queried |
| System memory | About 64 GB installed; approximately 61 GiB visible and 52 GiB available during inspection |
| Free disk | Approximately 942 GiB at inspection time |
| GPU access from this session | GPU device nodes were unavailable, so CUDA was not benchmarked |
| Default Python environment | PyTorch was not installed |

[Lenovo hardware reference](https://psref.lenovo.com/syspool/Sys/PDF/ThinkPad/ThinkPad_T1g_Gen_8/ThinkPad_T1g_Gen_8_Spec.pdf).

The failed `nvidia-smi` call in the isolated execution session does not establish a broken laptop driver. NVIDIA driver modules were present, but GPU devices were not exposed to the session.

**Initial budget target: EUR 0 in cloud compute and no new hardware.** Start with our own CPU-based arithmetic and execution experiments, and use the laptop GPU for suitable experiments once access is available. A roughly 1–20 million parameter model with short traces is a proposed starting range for learned execution, not a measured capacity or throughput guarantee. Engineering time and execution-trace growth may matter more than weight storage.

## 5. Staged experiment plan

### Stage 1 — Encode a small WASM-like CPU in a transformer

This is the first implementation target.

- Begin with our own analytically constructed 8-bit adder and exhaustively verify all 65,536 input pairs, including the overflow carry.
- Build an independent conventional interpreter and use it to establish expected execution traces.
- Define a deliberately limited instruction set: integer constants and arithmetic, stack/local access, memory loads and stores, branching, output, and halt.
- Encode the instruction semantics in transformer weights and execute programs through model inference.
- Compare the generated transitions and output against a conventional interpreter.
- Measure model size, tokens per instruction, throughput, memory growth, and numerical sensitivity.

**Exit criterion:** previously untested programs execute correctly within documented instruction, memory, and trace-length limits. The reference interpreter checks results but does not supply the model's next execution step.

### Stage 2 — Specialize programs into weights

- Bake a small program into the transformer weights.
- Vary runtime inputs without including the program code in the prompt.
- Compare specialized execution against the general interpreter and conventional reference.

**Exit criterion:** the same specialized weights correctly process new inputs with program logic absent from the prompt.

The concrete experiment in [Goal 003](goals/003-program-specialization.md) compiles
one fixed summation program. It reads `N` from memory, uses a state-only model
interface, and checks all 256 byte inputs against both existing executors.

### Stage 2b — Real Wasm arithmetic, functions and stdout

- Define an explicit supported Wasm profile with i32 arithmetic, locals,
  nonrecursive direct functions, structured control flow and byte stdout.
- Preserve actual supported Wasm semantics and reject unsupported features.
- Implement our own lowering and neural execution path, keeping an independent
  conventional Wasm runtime available for differential validation.
- Reuse public kernels only when they fit the supported profile and runtime ABI.

**Exit criterion:** actual Wasm modules perform arithmetic, call functions and
emit computed stdout through a saved neural model, matching independent runtime
results and full-state traces under a documented compatibility contract.
[Goal 004](goals/004-wasm-functions-stdout.md) tracks this expanded milestone.

### Stage 3 — Build a small Unix-like workspace

- Add an in-memory filesystem and a minimal command parser.
- Begin with `echo`, `cat`, listing, and redirection; then add pipes, syscall dispatch, process records, and a minimal scheduler.
- Define standard input/output, error reporting, and command exit status as part of the workspace interface.
- Define state retention between successive commands and explicit reset semantics.
- Use ordinary C execution as the reference for the same kernel logic.

**Exit criterion:** unseen command sequences produce matching output and filesystem/process state, including cases where later commands depend on earlier changes. This stage is a custom Unix-like environment, not yet Linux.

### Stage 4 — Explore actual Linux execution

- Select a minimal Linux configuration and the virtual hardware it needs.
- Investigate a small RISC-V platform without an MMU as one candidate. [mini-rv32ima](https://github.com/cnlohr/mini-rv32ima) is a conventional emulator reference that can run Linux; it is not itself a transformer implementation.
- Implement the required instruction semantics, memory behavior, interrupts, timers, boot interface, and console support.
- Establish whether runtime and memory growth permit useful execution on local hardware.
- Distinguish loading a kernel image as input from encoding that image or its specialized logic in weights.

**Exit criterion:** a real Linux kernel reaches a defined boot milestone, eventually runs a small userspace command, and has a documented account of what is in weights versus runtime input/state. A complete boot or interactive performance is not yet a promised outcome.

### Stage 5 — Graft the VM into a small language model

- Select a pretrained model and investigate compatible representations and numerical precision for the execution component.
- Define how the language model invokes the VM, passes commands, receives results, and resumes normal text generation.
- Isolate execution circuitry from ordinary language computation and test that each mode activates only when intended.
- Preserve workspace state across repeated reasoning/execution cycles.
- Train the LLM's invocation and result-use behavior on tasks requiring its embedded workspace; evaluate held-out command sequences and multi-step tasks while preserving neural VM correctness.
- Evaluate whether grafting preserves the base model's language abilities and execution correctness.
- Progress toward the weight-based Linux workspace as the final integrated system.

**Exit criterion:** the language model completes tasks requiring several stateful workspace operations through the embedded VM, then uses their results in its answer. The integration does not delegate the guest computation to an external Bash process or conventional emulator.

## 6. Evaluation principles

- Check exact state transitions as well as visible output; plausible shell text is insufficient.
- Separate correctness on known examples from generalization to new programs and command sequences.
- Test longer executions than the initial examples, including memory aliasing, repeated writes, branches, loops, and boundary cases.
- Report end-to-end execution success alongside any token or instruction accuracy.
- Track precision requirements, cache growth, and performance as execution length increases.
- Document host responsibilities. Running tensor operations, maintaining inference caches, and transporting input/output are necessary; hidden host execution of guest instructions would change what the experiment demonstrates.
- Treat kernel correctness, transformer execution correctness, and language-model integration as separate things to validate.

## 7. Open questions

- Which smallest instruction subset is sufficient for the first useful programs?
- Which published constructions best explain the arithmetic, memory lookup, and control mechanisms we need to implement ourselves?
- How can long-lived mutable workspace state be retained or compacted without changing execution semantics?
- What numerical precision and decoding constraints are needed for reliable long runs?
- Should Linux support use an emulated instruction set or another execution target?
- What does grafting require: extra dimensions, layers, execution modes, or changes to the pretrained architecture?
- Can the base model learn when and how to invoke the embedded VM while its execution logic remains fixed?
- What measurable bottleneck would justify cloud compute or additional hardware?

## 8. Immediate next action

[Goal 003: program specialization](goals/003-program-specialization.md) is complete:
one saved model passed all 256 summation inputs, with 557,440 exact full-state
comparisons per neural model. [Goal 004](goals/004-wasm-functions-stdout.md) extends
this to actual Wasm arithmetic, functions and stdout and is now complete: seven
modules, 57 invocations, 1,334 exact full-state transitions and 277 passing tests.
The agreed next task is [Goal 005: Wasm linear memory, arrays and strings](goals/005-wasm-linear-memory.md).
It targets one full 64 KiB page, neural loads/stores and bounds traps, active data
segments, runtime input buffers, and array/string programs verified against both
independent execution paths. It is complete: eight modules, 290 invocations, 2,488 successful memory accesses,
9,334 exact full-state transitions and 436 passing tests.
[Goal 006: persistent neural workspace sessions](goals/006-persistent-workspace-sessions.md)
is now complete: memory persists across calls, the guest parses small buffer
commands, and session state saves/reloads separately from frozen model weights.
Fifty sequential invocations, five snapshot continuation checks, 3,443 exact
instruction-state comparisons and 516 passing tests establish this milestone.
A filesystem or larger workspace can now build on these verified session semantics.
The user chose [Goal 007: unkernel feasibility](goals/007-unkernel-feasibility.md)
before the proposed toy filesystem. It audits a pinned real Linux-to-Wasm
artifact, establishes a conventional baseline, runs an authentic compiled
routine neurally, and measures more compact memory and instruction access.
This investigates a direct path toward Linux while preserving the original
requirement that the model execute guest computation itself.
Goal 007 is complete: the pinned kernel booted conventionally in 48 MiB, an
unchanged compiled kernel predicate passed 313 neural invocations and 2,504
state comparisons, and compact access probes reduced memory representation by
eightfold. All 576 tests passed. Full neural Linux execution still requires
i64 values, globals, real calls, a broader loader/host ABI and integrated scaling.
Broader compiler output, Linux and pretrained-model grafting remain later stages.

## 9. Longer goal selected on 2026-12-12

The user reaffirmed that the experiment ends with a small LLM containing the
neural Linux VM and trained to use it like a persistent Bash workspace.
[Goal 008](goals/008-unkernel-model-weights.md) now targets compilation of an
entire minimal unkernel Wasm module into our model weights. i64 values, globals,
real calls, scalable access and the host ABI are intermediate checkpoints in
that larger goal. The kernel may be configured down to the simplest real Linux
target; encoding a small isolated predicate does not satisfy this goal.

## 10. First trained workspace on 2026-12-13

[Goal 008](experiments/008-linux-workspace.md) reached the BusyBox prompt
and verified persistence and shutdown. [Goal 009](goals/009-grafted-linux-language-model.md)
put the same frozen kernel and a pretrained decoder in one PyTorch model.
After adapter training, the model chose its own writes and reads. With
the chat removed, it answered the same question differently in two restored
workspaces and a clean control. The [experiment report](experiments/009-grafted-linux.md)
records the small test set, ordinary language regressions and substantial
latency that still limit practical use.
