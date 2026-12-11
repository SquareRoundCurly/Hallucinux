# Goal 003: embed a fixed program in neural weights

- **Created:** 2026-12-11
- **Status:** Complete; all acceptance checks verified locally on 2026-12-11.
- **Prerequisite:** [Goal 002: weight-encoded CPU](002-weight-encoded-cpu.md), complete.

## Objective

Compile one fixed summation program into the existing neural CPU's frozen weights.
Save and reload that model, then execute it with only machine state as input.
The same checkpoint must compute `1 + ... + N` modulo 256 for every `N` in `0..255`.
`N` is runtime data in memory cell 1; it must not be baked into the program or weights.

This finishes the agreed specialization experiment before expanding the instruction
set. A genuine restricted wasm32 target is the next proposed milestone. This goal
retains our documented byte ISA, stack and memory limits, CPU execution, and FP64.

## Construction and execution contract

- Build the compiler and runtime ourselves using PyTorch and our existing CPU.
- Fold fixed instruction-address attention projections into frozen affine weights.
  Encode each instruction's opcode and immediate in the attention value projection.
- Inference accepts only the 282-bit recurrent state. No runtime program-token
  matrix, source bytecode, instruction dispatch, or reference next-state feedback.
- Keep mutable memory, stack, program counter, and output in runtime state.
- Save tensor weights and generic architecture metadata. Reload without invoking
  the program compiler or rebuilding the transition graph from its source.
- Host code may initialize data, recur on raw tensor outputs, stop on halt or a
  step budget, and decode results. The model performs guest arithmetic and control.

## Acceptance

- [x] Implement a reusable bytecode-to-weight compiler and state-only neural step.
- [x] Prove program-specific weights affect behavior and test a second program.
- [x] Save and reload a standalone checkpoint without invoking either compiler.
- [x] Run one reloaded checkpoint for all 256 inputs with no weight changes.
- [x] Compare every state bit at every executed instruction against both the
  independent interpreter and the universal neural CPU.
- [x] Check the mathematical summation result, output, termination and memory.
- [x] Record model coefficients, checkpoint size, execution counts, and measured
  throughput with batch size and threading specified; no speedup is assumed.
- [x] Provide reproducible CLI commands, regression tests and documented evidence.

## Evidence

The saved summation model passed every input from 0 through 255. Both neural
execution paths matched the independent interpreter exactly after every step.

| Check | Observed result |
| --- | --- |
| Fixed program / checkpoint | One 24-instruction program, compiled once and loaded once |
| Input domain | All 256 byte values, supplied only through initial memory |
| Full-state comparisons | 557,440 transitions per neural model; zero bit differences |
| Largest run | 4,345 instructions for `N = 255`; output 128 |
| Saved model | 308,377 bytes (about 301 KiB), including CPU transition weights |
| Coefficients | 17,270 stored, 11,536 nonzero, zero trainable |
| Observed specialized throughput | About 9,202 instructions/s, CPU FP64, one thread, batches up to 8 |
| Same-run universal throughput | About 8,945 instructions/s with the same batching |
| Total verification time | 136.32 seconds, including oracle and comparisons |
| Regression suite | 128 tests passed, including separate-process loading and disabled-compiler execution |
| Development checks | Ruff lint/format and Git whitespace checks passed |

The throughput difference is one interleaved local observation, not an established
speedup. Sparse checkpoint loads emit an informational PyTorch invariant-validation
warning; those checks remain enabled. The full construction, commands, environment,
measurement scope and limitations are in [Experiment 003](../experiments/003-program-specialization.md).

Reproduce the acceptance experiment:

```bash
./scripts/uv run --locked neural-vm verify-specialization \
  --checkpoint artifacts/sum.pt --report artifacts/specialization.json
./scripts/uv run --locked pytest -q
```

## Limits

This is analytic program specialization, not training, a pretrained LLM, WebAssembly
binary compatibility, Linux, or an embedded shell. It establishes that program logic
can join instruction semantics in model weights while inputs and mutable state stay
outside those weights. Full trace checks cover the declared finite summation input
domain; they do not prove all possible programs or states correct.
