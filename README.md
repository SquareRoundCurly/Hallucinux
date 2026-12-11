# neural-vm

Build a small virtual CPU in transformer weights to learn how neural execution works.
The longer-term goal is a stateful Linux workspace grafted into a small language model.

We implement the VM, reference interpreter, network, and weight construction ourselves
using PyTorch. Research projects such as Percepta are reading material, not implementation
dependencies. The first checkpoint is an analytically constructed 8-bit adder, followed
by a bounded WASM-like stack CPU. Neither is implemented yet.

## Local setup

The initial environment targets Python 3.14, with 3.14.4 pinned in `.python-version`.
It uses CPU PyTorch on Linux and Windows; macOS uses the PyPI build. Only the local
Linux x86-64 setup is validated at this stage.

From the repository root:

```bash
./scripts/uv sync --locked
./scripts/uv run --locked neural-vm doctor
./scripts/uv run --locked ruff check .
./scripts/uv run --locked ruff format --check .
```

`scripts/uv` uses an existing `uv` or bootstraps uv 0.13.14 with `python3 -m pip` into
`.tools/uv`. Its default caches and downloaded Python interpreters stay inside the
repository. Dependencies are installed into `.venv`. Initial setup requires network
access; generated tools, environments, and caches are ignored by Git. Commit `uv.lock`
alongside `pyproject.toml` to retain the resolved dependency versions.

If uv is already configured on your machine, the equivalent commands are
`uv sync --locked` and `uv run --locked neural-vm doctor`.

The doctor command checks real CPU matrix multiplication with explicitly selected
`torch.float64` tensors, prints environment information as JSON, and exits nonzero
on failure. It does not test a VM or establish the correctness of a future circuit.
It reports CUDA availability for the installed build/session, not the physical
presence or health of a GPU. The initial CPU build is sufficient for setup.

## Development approach

- Start with explicit FP64 tensors; do not change PyTorch's global defaults on import.
- Construct weights analytically. Training and lower-precision execution are later experiments.
- Use ordinary attention and handwritten bytecode for the first CPU.
- Check outputs and internal state against an independently implemented reference.
- Add meaningful `pytest` tests with the arithmetic circuit, starting with all 65,536
  pairs of 8-bit operands. There is no model test suite yet.
- Store generated models, traces, and benchmark reports under the ignored `artifacts/`
  directory. Keep small explanatory results in the documentation.
- Format commits as `emoji commit_msg` according to [AGENTS.md](AGENTS.md).

The Python package lives under `src/neural_vm/`, local tooling under `scripts/`,
and research plans under `docs/`. PyTorch and NumPy are runtime dependencies;
pytest and Ruff are development tools. Add model tests under `tests/` when the
first circuit is implemented.

## Goals and research notes

- [Project setup](docs/goals/001-project-setup.md)
- [Weight-encoded CPU milestone](docs/goals/002-weight-encoded-cpu.md)
- [Initial idea and research context](docs/initial%20idea.md)

LLVM, a C/WASM frontend, a custom C++ runner, accelerated attention, Linux, and
pretrained-model integration are deferred until the smaller experiments justify them.
