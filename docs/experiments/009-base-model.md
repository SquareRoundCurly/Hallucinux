# Goal 009 pretrained decoder and model packaging

The language branch uses
[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)
at revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`. Its
[model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/README.md)
lists Apache-2.0. The safetensors file has 134,515,008 BF16 parameters in
269,060,552 bytes. The local tokenizer has 49,152 entries. SHA-256 digests
and byte counts for the model, tokenizer and both configs are
[pinned together](../../src/neural_vm/graft_pins.py).

## Setup

Run from the repository root with the project's Python 3.14 environment.
The first command downloads missing files to `artifacts/graft/base`. The
second only verifies them. For an existing cache, only the second is needed.

```sh
PYTHONPATH=src .venv/bin/python scripts/prepare_graft.py
PYTHONPATH=src .venv/bin/python scripts/prepare_graft.py --check
```

The [installer](../../scripts/prepare_graft.py) requires no account, token or
remote Python code. It verifies size and SHA-256 before publishing each file.
A bad local file causes an error. Move it aside or specify a fresh directory
with `--output`. The integrated model checks all four digests again at load.

### Laptop GPU

The experiment reused the Goal 008 environment. This separate environment
leaves the project's CPU lock and virtual environment intact. For a new
environment on a compatible Linux x86-64 laptop, use the following commands
with an unused path.

```sh
envdir=artifacts/graft/cuda-env
./scripts/uv venv --python 3.14.4 "$envdir"
./scripts/uv pip install --python "$envdir/bin/python" \
  --index-url https://download.pytorch.org/whl/cu132 \
  'torch==2.15.0+cu132' 'numpy==2.5.4'
```

For the existing laptop installation, use
`envdir=artifacts/unkernel/cuda-env` instead and skip creation. Install the
local readers once. The tokenizer reads a local JSON file, so these commands
omit optional model hub clients.

```sh
./scripts/uv pip install --python "$envdir/bin/python" --no-deps \
  'tokenizers==0.22.2' 'safetensors==0.7.0' 'packaging==26.4'
export PYTHONPATH=src
"$envdir/bin/python" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
```

Use `"$envdir/bin/python"` for the experiment scripts. GPU access requires
the NVIDIA driver to be visible. Only the language branch uses CUDA. The
[Linux VM](008-linux-workspace.md) keeps FP64 CPU tensors and its own
compiler and workspace prerequisites.

### CPU

For CPU experiments, install the same readers into an isolated import path.

```sh
./scripts/uv pip install --python .venv/bin/python --target artifacts/graft/deps \
  --no-deps 'tokenizers==0.22.2' 'safetensors==0.7.0' 'packaging==26.4'
export PYTHONPATH=src:artifacts/graft/deps
```

The following quick check requires the four model files, without any Linux
execution. Use the CPU environment from the preceding block.

```sh
.venv/bin/python - <<'PY'
import torch
from neural_vm.graft_language import Language

torch.set_num_threads(1)
torch.manual_seed(9)
m = Language("artifacts/graft/base", device="cpu", rank=16, layers=16).eval()
with torch.no_grad():
    for text in ["Which planet is closest to the Sun?", "Save 27418 in /tmp/oak.", "Read /tmp/oak."]:
        ids = torch.tensor([m.codec.prompt([("user", text)])])
        m.toggle(False)
        base = m(ids)
        m.toggle(True)
        fresh = m(ids)
        assert torch.isfinite(base).all() and torch.equal(base, fresh)
        print(text, (fresh - base).abs().max().item())
PY
```

On 2026-12-13 both Python environments verified the pinned files offline.
The CUDA install recipe resolved the same 30 core packages in a dry run.
An isolated CPU reader installation with PyTorch 2.15.0+cpu loaded the
pretrained decoder. The fresh 1,228,800-parameter adapter gave exactly zero
change across all 49,152 next-token logits for each of the three prompts.
This measures initialization within our own implementation. It leaves
post-training behavior and live VM routing for separate evaluation.

## Model bundle

[The bundle helper](../../src/neural_vm/graft_bundle.py) packages the four
pinned files, the byte-identical [Goal 008 Linux weights](008-full-module.md),
a learned adapter and a digest manifest in one uncompressed archive. A new
bundle replaces the destination only after the frozen inputs pass verification.
The reader checks the entry list, sizes, digests and manifest in a temporary
directory before loading the adapter on CPU with `weights_only=True`. The
serialized adapter limit is 256 MiB. Allow roughly half a gigabyte of
temporary disk space when loading the full model.

Use trusted local bundles. A self-contained adapter digest detects corruption
but cannot authenticate its author. Each conversation supplies its own
mutable workspace, such as a copy of the clean prompt in
`artifacts/unkernel/driver/ready.pt`. The bundle excludes writable sessions.

The following tests use tiny substitutes and require no network or model files.

```sh
.venv/bin/pytest -q tests/test_prepare_graft.py tests/test_graft_bundle.py
```
