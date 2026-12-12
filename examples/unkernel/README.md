# Unchanged compiled Linux routine

`tcp_bpf_bypass_getsockopt.wasm` contains the exact complete function body of
`tcp_bpf_bypass_getsockopt` from the pinned unkernel release. It is an isolated
two-argument predicate used by Linux's socket-option handling, not a reimplementation
of a syscall or network stack. The fixture returns one exactly when `level == 6`
and `optname == 35` (`SOL_TCP` and `TCP_ZEROCOPY_RECEIVE`), otherwise zero.

The original function body is 13 bytes including the local-declaration vector.
Extraction copies it unchanged into a 48-byte module with the same
`(i32, i32) -> i32` signature and an export named `main`. Only the surrounding
module container and function/export identity change. The body references no
other function, memory, global, table or host import, so the isolated inputs
fully determine its original behavior.

`provenance.json` identifies the upstream revision, release artifact, whole-file
SHA-256, function index, exact body bytes and digest, fixture digest, and Linux
base/source path. The full acceptance command verifies the pinned artifact and
the retained fixture are byte-for-byte identical at that function body:

```bash
./scripts/uv run --locked python scripts/verify_unkernel_routine.py \
  --kernel artifacts/unkernel/unkernel-up.wasm
```

Omitting `--kernel` runs a fixture-only regression and explicitly does not satisfy
the full provenance acceptance target. No neural ISA extension is needed for
this small existing compatible part of the compiled kernel. Broader kernel
features and boot remain unimplemented.

## Attribution and license

The compiled routine derives from Linux's
[`net/ipv4/tcp.c` at the pinned base](https://github.com/gregkh/linux/blob/5c986616994475d0e5f56f22dfddd2fadcd2c07b/net/ipv4/tcp.c#L4871),
whose SPDX license is **GPL-2.0-or-later**, and was extracted from
[unkernel release v0.3.0-261211-8c60aa6](https://github.com/pithings/unkernel/releases/tag/v0.3.0-261211-8c60aa6).
The original Linux source and unkernel's pinned build/patch source are identified
in the provenance file. [LICENSE.GPL-2.0](LICENSE.GPL-2.0) is the GPL version 2
license text distributed with that upstream package. Our extraction and
verification machinery is separate from the attributed compiled fixture.
