# Goal 015 · The browser demo

[Open Hallucinux](https://squareroundcurly.github.io/Hallucinux/) in a
recent desktop browser with WebAssembly SIMD and streaming decompression.
All inference runs on the CPU in a dedicated worker. No GPU or account is
required.

- **Linux only** loads about 11 MB. Try `python -c 'print(6*7)'` or
  `micropython -c 'print(6*7)'` at the shell prompt.
- **Load model** fetches about 1.02 GB on a cold start. Allow additional
  memory for Wasm, the tokenizer and the browser. Enable **Trace**, then ask
  “What is the sum of the squares of all integers from 1 to 100?”
- **Chat** lets Qwen generate commands. **Shell** sends a line directly
  to the same neural guest. You can start with Linux only and add Qwen
  later by selecting **Chat** and then **Load model**.
- **Clear** forgets the conversation, display and input history. The
  Linux files survive. **Reboot** discards all of that state and restores
  the clean shell captured after boot. **Stop & reboot** interrupts a
  running worker and starts over. Reloading the tab loses the session.

Use disposable data. The model can write the wrong file. Prompts and
guest files stay in the tab. The browser requests public runtime files
from GitHub Pages and the pinned base model and tokenizer from Hugging
Face. It caches verified model chunks when storage permits. Browser site
data controls can remove them.

## Try a second turn

Turn on **Trace** and send these two chat messages in order.

```text
Save 317 in /tmp/cedar
Use Python to read /tmp/cedar and square the number.
```

In the local browser test Qwen wrote the file with `echo`. On the second
turn it ran `cat /tmp/cedar`, saw `317`, ran `python -c 'print(317*317)'`
and answered `100489`. The two turns took 29,902,713 guest transitions.
To give Qwen a number it hasn't seen in chat, switch to **Shell**, run
`echo 42 > /tmp/cedar`, clear the conversation and repeat the second
question in **Chat**.

In another test I started with the 11 MB shell and saved `42` before
loading Qwen. The model read the number from the file and returned
`1764`. Its initial chat history contained only the system prompt.

## What runs

The [VM exporter](../../scripts/export_browser_vm.py) takes the actual
Goal 014 compact tensor plan, a clean model-bound shell snapshot and the
neural host-return circuit. It converts pointers to offsets, stores
sparse parked state and packs exact RAM values. The [Wasm entry
point](../../browser/vm.cpp) runs the existing [FP64 forward
pass](../../src/neural_vm/fused.cpp). The JavaScript host services
suspensions, clocks, input and console output. No ordinary Linux process,
external shell or execution of the original kernel Wasm is involved.

The [Qwen decoder](../../browser/qwen.c) uses the original BF16 weight
bytes with FP32 arithmetic, the learned router, rank-16 LoRA and cached
attention. The [tokenizer](../../web/codec.js) mirrors the pinned Qwen
NFC, regex, byte BPE and chat framing. [The loop](../../web/workspace.js)
recognizes the same one-line command protocol and supplies real console
replies to the next generation. A turn allows 16 calls, 100 million
guest transitions per call and 48 tokens per generated message. Browser
numerics may change individual token choices.

Tensor memory counts the packed VM plan, active FP64 state and loaded
Qwen and adapter tensors. The shell reports 136 MiB and full chat reports
1,089 MiB. The counter excludes snapshot copies, parked tasks, attention
cache, scratch space and other browser allocations. Context includes
the system message and role framing, with a limit of 1,024 tokens.
Transitions accumulate across commands until reboot.

## Reproduce

The checked-in static files are sufficient to run the demo. From the
repository root, use `python3 -m http.server 8147 --bind 127.0.0.1 --directory web`
and open [localhost](http://127.0.0.1:8147/). For a local copy with
source downloads, copy `web/` to a new directory and run
`python3 scripts/browser_sources.py DIRECTORY` before serving it.

To rebuild, start from the [Goal 014 setup](014-recipe.md), including
the original clean boot snapshot, Qwen base and CPU dependencies. Use
the pinned Zig toolchain. The build scripts use the paths below by default.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=src:artifacts/goal014/deps
sh browser/build-vm.sh
sh browser/build-qwen.sh
.venv/bin/python scripts/browser_assets.py
node browser/test-pages.mjs
node browser/test-console.mjs
node browser/test-vm.mjs --full
node browser/test-guest.mjs
.venv/bin/python scripts/export_browser_qwen.py --reference
node browser/test-qwen.mjs
```

The [Pages workflow](../../.github/workflows/pages.yml) checks the
committed Wasm and model data under Node 24 and stages checksum-pinned
source downloads and notices. A separate job publishes only `web/`.
The workflow runs on browser, site and workflow changes on main.
You can also start it manually.

The original Qwen files stay upstream. The browser verifies each 16 MiB
chunk with SHA-256 before caching it. The decoder starts after all
chunks pass verification. With the last chunk missing from the test
cache, the browser fetched just the final 15,019,296 bytes.

## Local checks

- The six active FP64 tensors matched desktop hashes at 302 and
  250,000 transitions. A complete `python -c 'print(sum(range(11)))'`
  returned `55` after 18,761,602 transitions. All 19 parked tasks
  matched the native driver too.
- Qwen agreed on 18 route decisions and 44 generated token IDs for
  three messages with supplied prefixes. The largest first-logit
  difference in these examples was 0.000052.
- In Chromium the live sum-of-squares question gave `338350`. Qwen
  issued `python -c 'print(sum(i*i for i in range(1,100+1)))'`. The
  command took 53.9 seconds and the same 27,771,635 transitions as the
  desktop trial. This is a single timing on the experiment laptop.
- The direct shell wrote a file, kept it through Clear and lost it on
  Reboot. A separate narrow-window test exercised a failed download,
  retry and interruption with a fresh worker.
- Rebuilding both Wasm modules, the VM image, adapter and manifest
  reproduced the five checked-in files byte for byte.

## Public deployment

[GitHub Actions](https://github.com/SquareRoundCurly/Hallucinux/actions/runs/49382576109)
published [`5aff2b5`](https://github.com/SquareRoundCurly/Hallucinux/commit/5aff2b5679e93bd68cdb251e789685fd88c84be2)
on 2026-12-14. The public site files and source downloads matched the
local SHA-256 checksums. The guest source archives are separate downloads.
Neither mode fetches them during startup.

In a 375-pixel Chromium window, the Linux-only test simulated a failed
download, retried and interrupted a running command with **Stop & reboot**.
The restored guest ran `micropython -c 'print(6*7)'` and returned `42`
after 16,243,680 transitions in 27.5 seconds. The browser contacted only
the Pages site. This was a desktop test with a narrow viewport.

In a fresh desktop Chromium profile, Qwen generated the same Python
command as the local run and answered `338350`. The guest used 27,771,635
transitions in 47.4 seconds. The context grew from 58 to 133 tokens.
After saving `hello` in `/tmp/test`, Clear restored the 58-token
context and a shell read still returned `hello`. Reboot reset the
transition counter to zero and the next read reported a missing file.
The [test record](../../examples/graft/goal-015.json) separates the
desktop comparison, local tests and live results.

![The live terminal showing Qwen's Python command, the guest output and the final answer](../assets/015-browser-trace.png)
