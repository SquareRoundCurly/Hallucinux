# Goal 001: establish the local research environment

- **Created:** 2026-12-11
- **Status:** Complete; verified locally on 2026-12-11.
- **Next goal:** [Weight-encoded CPU](002-weight-encoded-cpu.md)
- **Context:** [Initial idea](<../initial idea.md>)

## Objective

Create a small, reproducible Python/PyTorch project in which we can build and inspect our own weight-encoded arithmetic and CPU experiments. The setup must run on the existing laptop's CPU without requiring cloud compute, GPU access, or a pretrained model.

The learning objective determines the implementation approach: write our own VM specification, reference interpreter, weight construction, transformer, and verification code. Research publications can explain the ideas; Percepta's implementation will not be a dependency or copied starting code.

## Deliverables

- A project-local environment managed with `uv`, a recorded Python version, and a dependency lockfile.
- An installable Python package with a minimal command-line entry point for environment diagnostics.
- PyTorch for tensor operations, explicit FP64 experiments, and later transformer construction.
- A test runner and straightforward development commands.
- A README explaining setup, verification, project structure, and the next experiment.
- Ignore rules for environments, caches, and generated experiment artifacts.
- Goal documents that distinguish completed setup from planned research work.

## Scope decisions

| Decision | Initial choice |
| --- | --- |
| Framework | Python and PyTorch |
| Execution device | CPU baseline; GPU diagnostics are informative, not a prerequisite |
| Numerical precision | Explicit 64-bit floating point for the initial constructed circuits |
| Weight generation | Analytic construction; no optimizer, training dataset, or pretrained checkpoint |
| Model implementation | Our own code using PyTorch operations |
| Attention | Ordinary attention when the transformer stage begins |
| Program frontend | Handwritten bytecode when the CPU stage begins |
| Budget | Existing hardware; no cloud compute or hardware purchase |

LLVM/WASM compilation, a custom C++ runner, geometric attention acceleration, Linux, and pretrained-model integration are outside this setup goal.

## Acceptance checklist

- [x] A documented command creates or synchronizes the environment from the project metadata and lockfile.
- [x] The package imports and its diagnostic command runs from the project environment.
- [x] A CPU PyTorch operation runs successfully in FP64.
- [x] Diagnostics report Python, PyTorch, device availability, and the experiment's numerical-precision choice without treating unavailable CUDA as a failure.
- [x] Development verification commands succeed.
- [x] The README and goal documents match the actual files and commands.
- [x] Generated environments, caches, and model artifacts are excluded from version control.
- [x] Verification results and any environment limitation are recorded below.

## Verification record

Verified on Linux x86-64 on 2026-12-11:

| Component | Installed version |
| --- | --- |
| Python | 3.14.4, using the existing system interpreter |
| uv | 0.13.14, installed locally under `.tools/uv` |
| neural-vm | 0.1.0, editable package from this repository |
| PyTorch | 2.15.0+cpu |
| NumPy | 2.5.5 |
| pytest | 9.2.0 |
| Ruff | 0.17.7 |

Commands and results:

| Command | Result |
| --- | --- |
| `./scripts/uv sync` | Created `.venv`, resolved dependencies, wrote `uv.lock`, and installed the editable package |
| `./scripts/uv sync --locked --offline` | Passed using the resolved lockfile and local cache |
| `./scripts/uv run --locked --offline neural-vm doctor` | Passed CPU FP64 matrix multiplication with exact expected result `[[19, 22], [43, 50]]` |
| `./scripts/uv run --locked --offline python -m neural_vm --help` | Module entry point loaded successfully |
| `./scripts/uv run --locked --offline pytest --version` | Test runner available; no model tests exist yet |
| `./scripts/uv run --locked --offline ruff check .` | Passed |
| `./scripts/uv run --locked --offline ruff format --check .` | Passed |
| `sh -n scripts/uv` | Passed shell syntax check |
| `git diff --check` | Passed |

Ignore rules were checked for `.venv`, `.tools`, `.cache`, pytest/Ruff caches, and generated artifacts. The initial download required network access; subsequent locked synchronization and verification completed offline with the populated cache.

The selected PyTorch build is CPU-only: `torch.version.cuda` is `null` and CUDA availability is `false`. This is expected for this environment and does not diagnose the physical GPU or its driver. No GPU benchmark was run. FP64 was explicit in the smoke-check tensors; no global dtype setting was changed.

The smoke check validates environment operation only. No arithmetic circuit, transformer CPU, or performance benchmark has been implemented by this setup goal.

## Completion boundary

This goal is complete when the environment and package are reproducibly usable. It does not claim that arithmetic has been encoded in weights or that a transformer CPU works. Those are experiments in [Goal 002](002-weight-encoded-cpu.md).

## References

- [PyTorch installation documentation](https://pytorch.org/get-started/locally/)
- [uv documentation](https://docs.astral.sh/uv/)
- [Repository commit conventions](../../AGENTS.md)
