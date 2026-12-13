# Goal 008: unchanged kernel memory initializer

Status: **verified isolated module initialization, not kernel entry or boot**.
This isolated probe does not compile the complete kernel; broader compilation
and bounded entry results are recorded in [the full-module report](008-full-module.md).
This experiment retains one function out of 4,864 and all 32 active data
segments. It does not satisfy the full-module acceptance gates in
[Goal 008](../goals/008-unkernel-model-weights.md).

The source is the successfully built minimal unkernel module, SHA-256
`feeb0670470be3362e9643f74dfcb6eb8236a6f0925fa12347afd1f659db63ca`.
Its start function #17, `__wasm_init_memory`, contains 13 instructions and has
body SHA-256
`5e23fad46f17d5ee882acfa7af0c68a2876286a45dc5bc62d0317025c9bcdafc`.
The probe copies that complete body unchanged. It replaces the surrounding
module with fixed 256-page memory, a callable initializer export and the
unchanged active data section. It rejects initializers with dependencies beyond
constants, fills and end; it cannot silently drop calls or global references.

The 16 MiB memory choice has an independent conventional boot/workspace baseline
for this exact custom kernel. It is not inferred solely from its import minimum.
The isolated probe deliberately exposes initialization as a call so its
pre-initialization state can be checked and challenged with sentinel bytes.

Reproduce:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./scripts/uv run --locked --offline \
  python scripts/verify_kernel_initialization.py \
  artifacts/unkernel/minimal-build/output/kernel/vmlinux32.wasm \
  --sha256 feeb0670470be3362e9643f74dfcb6eb8236a6f0925fa12347afd1f659db63ca \
  --pages 256 --backend byte --schedule conditional \
  --artifacts artifacts/unkernel/minimal-initialization
```

The run compiled, saved and restored the frozen model before executing either
case. Every step compared the full raw memory tensor against the separately
encoded reference result; oracle encodings were only compared and were never
fed into neural execution. Wasmtime independently executed the extracted binary
and checked final memory. The sentinel case starts every byte at `0xa5`, which
ensures that clearing already-zero BSS cannot accidentally make an ineffective
fill appear correct.

| Input image | Neural steps | Compared bytes per step | Neural execution time |
| --- | ---: | ---: | ---: |
| Actual active-data image | 13 | 16,777,216 | 7.301 s |
| Nonzero sentinel image | 13 | 16,777,216 | 6.034 s |

Both cases returned successfully, with zero disagreements. Their final memory
SHA-256 values were respectively
`8f12c1c4ac7901eea11a124d763f718763e17120c0d7f434391d1eea56f05744`
and `55d7f3aacca8db007ac4f289f9f79aa8674a20587eecfa4169b7e66cab98fd2d`.

The checkpoint is 135,431,037 bytes, including the full frozen memory initializer.
It has 16,907,536 stored coefficients and zero trainable coefficients. Network
construction took 0.136 s; these execution timings exclude verification and disk
I/O, and include first-use conditional graph overhead. They are single local
measurements, not kernel boot throughput.

The conditional architecture preserves memory work as neural tensor operations.
Tensor predicates schedule the retained components through `torch.cond`; no
guest address or opcode is decoded into a Python instruction handler. This is
conditional neural computation, not an ordinary dense transformer. A separate
export test confirms that conditional nodes survive graph export. Inactive
branches still clone raw memory because the current framework disallows aliased
conditional outputs; this remains a significant cost.

The remaining kernel execution gate is first console output from the complete
model; isolated initialization alone does not establish that result. The eventual LLM graft/training experiment remains beyond those gates.


The initializer probe was rebuilt and rerun after the typed-kernel checkpoint
format moved to v3. Both 13-transition cases still pass full per-instruction
memory comparison and the independent final Wasmtime check. The complete model
has since independently executed this same initializer on CPU and CUDA; see the
[full-module report](008-full-module.md) for that broader evidence.
