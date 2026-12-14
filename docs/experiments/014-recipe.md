# Goal 014 · Build Python into the guest

Use these commands from the repository root with fresh output directories.
[The laptop already has a restored bundle](../../models/goal-014/README.md).
Inference uses the CPU. The optional training section uses CUDA.

## Build the guest

The source build uses the [Goal 008 inputs and host tools](008-minimal-kernel-target.md#pinned-inputs-and-source-build).
The measured host was Ubuntu x86-64 with compatible LLVM 21 shared libraries.
Use a path without spaces. The build needs Git, a C/C++ toolchain, Make,
CMake, Ninja, binutils, bc, Perl, curl, dpkg-deb, Node and the local tools
provisioned below. The patched linker is the expensive build step.

```sh
./scripts/uv sync --locked
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=artifacts/goal014
build="$root/build"
py=.venv/bin/python
export PYTHONPATH=src:"$root/deps"
./scripts/uv pip install --python "$py" --target "$root/deps" --no-deps \
  'tokenizers==0.22.2' 'safetensors==0.7.0' 'packaging==26.4'
"$py" scripts/build_minimal_unkernel.py tools --build-root "$build"
"$py" scripts/build_guest_micropython.py --toolchain "$build/toolchain"
for step in prepare linker kwemu initramfs kernel manifest audit baseline; do
  "$py" scripts/build_minimal_unkernel.py "$step" --build-root "$build" \
    --micropython "$root/micropython/release/bin/micropython" \
    --jobs 4 --memory-mib 16 || break
done
```

Check for a passed conventional boot in `$build/output/baseline.json`.
This check uses the unkernel SDK. Wasmtime validates the module offline.
Neither runs a neural guest instruction.

The [cross-build](../../scripts/build_guest_micropython.py) checks the source
archive, revision, static ARM64 executable and license notices by digest.
It uses MicroPython v1.26.1's Unix port, its minimal dependency settings,
core language features, arbitrary-precision integers and double precision.
The executable and notices go in the built-in cpio with a relative
`/bin/python` symlink. Both commands work in noninteractive shells.

The measured build reused Goal 008's patched linker and cached source trees.
The kernel banner contains the linker Git revision. A new build pins the
LLVM patch committer date to reproduce `326d6a76f323db8d0037500fb137f8a7160de1fe`.
The build script pins Git's diff abbreviation length because the upstream
kernel stamp hashes those bytes. Leave `KBUILD_BUILD_*` overrides unset.
A fresh checkout of all toolchain dependencies has yet to be verified.

## Compile, boot and restore

Keep the output name `compact.pt`. The archive contains its basename. The
SHA-256 check ties the resulting VM to this particular guest image.

```sh
mkdir -p "$root/full-model" "$root/driver"
"$py" scripts/compile_unkernel_model.py "$build/output/kernel/vmlinux32.wasm" \
  --sha256 1cdaf0d05ef1218555d34c962c70be6012d2cd99c3d487ef61c67acdc9e7c4e8 \
  --circuit-backend compact --output "$root/full-model/compact.pt"
"$py" scripts/run_neural_unkernel.py "$root/full-model/compact.pt" \
  --device fused --max-steps 550000000 --chunk-size 5000000 \
  --stop-on-suffix 'neural-linux# ' --save "$root/driver/ready.pt" \
  --report "$root/driver/boot.json" > "$root/driver/boot.stdout" 2> "$root/driver/boot.log"
"$py" scripts/verify_guest_micropython.py --output "$root/guest.json"
"$py" scripts/prepare_graft.py --qwen
"$py" scripts/restore_graft.py --goal014
model="$root/restored/selected/linux-0.5b.nvm"
"$py" scripts/chat_graft.py --device cpu --bundle "$model" --trace \
  --ask 'What is the sum of the squares of all integers from 1 to 100?'
```

Check `status` in the boot report for `console`. The forced probe checks
the actual prompt, output bytes and a script across a snapshot restore.
The last command lets Qwen generate its own solution. Chat infers the
correct clean shell from the bundle. Keep old sessions on their own kernel.

## Reproduce the training

Skip this section to use the saved adapter. First follow the
[Goal 013 recipe](013-training.md#fit-on-the-laptop) through its workspace
fit and keep the original Goal 008 checkpoint available. The following
commands assume fresh trial directories on the experiment laptop.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=artifacts/unkernel/cuda-env/bin/python
root=artifacts/goal014
"$py" scripts/generate_graft_python.py --out "$root/mix" --rehearse artifacts/goal013/mix
"$py" scripts/train_graft.py --qwen --device cuda --out "$root/trial1" \
  --data "$root/mix" --init-from artifacts/goal013/trial1 --adapter-only \
  --bucket-batches 40 --steps 1450 --batch-size 5 --lr 0.00015 --seed 14015
"$py" scripts/train_graft_qwen_router.py --computation "$root/mix" \
  --contrasts --seed 14016 --out "$root/gate1"
"$py" scripts/calibrate_graft_qwen_router.py --computation \
  --gate "$root/gate1" --out "$root/gate2"
"$py" scripts/package_graft_python.py --out "$root/gated1" \
  --workspace "$root/trial1" --gate "$root/gate2"
```

The trainer checks the original frozen model identity. Training uses
synthetic conversations. Only the packaging step binds the adapter to
the new pinned VM. The comparison package below uses the unchanged
Goal 013 LoRA and gate with this same VM.

## Compare the two models

The following commands run the full live suite serially on fresh guests.
The experiment used six parallel shards per model, each with `--start`
set to 0, 2, 4, 6, 8 or 10 and `--count 2`. Combine those reports with
`--python --split test --merge FILE... --output NEW_FILE` on the same
evaluation script. Merging rechecks configurations, coverage, raw console
frames and scores. The training audit flags overlap in both corpus splits.

```sh
"$py" scripts/package_graft_python.py --out "$root/parent"
for pkg in parent gated1; do
  "$py" scripts/evaluate_graft_computation.py --python --split test --device cpu \
    --training "$root/mix/train.jsonl" --training "$root/mix/validation.jsonl" \
    --bundle "$root/$pkg/linux-0.5b.nvm" --live --max-calls 3 \
    --output "$root/$pkg/test-live.json"
done
```

For greedy predictions with supplied prefixes, replace
`--bundle ... --live` with `--adapter "$root/$pkg/adapter.pt"` and use a
new output file. Omit `--python` for the older computation suite and
its own training audit. The [results](014-results.md) distinguish those
predictions from the live CPU comparison.
