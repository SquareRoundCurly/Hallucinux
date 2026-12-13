# Linux workspace from frozen weights

On 2026-12-13 the saved 15,049,135-coefficient model executed the pinned
Linux 7.3.8+ build to a BusyBox shell. Linux started the init script, which
printed `NEURAL_LINUX_INIT` at transition 194,142,255. The first
`neural-linux# ` prompt followed at transition **218,584,917**. At the prompt,
the independent run agreed on all 1,034 imports, 150 task switches, all
2,972 console bytes and 2,070 full-memory and mutable-global observations.
The [FP64 forward pass](008-fused-cpu.md) ran on the laptop CPU. The model
was restored without Wasm, a language model, a system shell or a reference
executor on the guest execution path.

The scripted workspace ran seven commands through a clean shutdown at
**284,026,934 guest transitions**. A separate boot with no queued commands
produced a reusable prompt. After restoring that workspace in different
processes, the guest retained a file, its working directory and a shell
variable. See the [machine-readable results](../../examples/unkernel/minimal/neural-evidence.json).

### What the guest did

```text
neural-linux# uname -a
Linux neural-linux 7.3.8+ #98edca902070 Tue Dec  8 09:12:39 UTC 2026 aarch64 Linux
neural-linux# mkdir -p /root/work
neural-linux# echo WORKSPACE_PERSIST_OK > /root/work/state
neural-linux# cat /root/work/state
WORKSPACE_PERSIST_OK
neural-linux# expr 19 + 23
42
neural-linux# /bin/sh -c "echo CHILD_EXEC_OK"
CHILD_EXEC_OK
neural-linux# poweroff -f
[    0.000660] reboot: Power down
```

The offline verifier reported `shutdown_verified`. All 1,544 imports matched
including the transition count at each boundary. Task switching accounted for
244 calls, with 31 fresh entries, 213 resumes, at most 20 parked contexts and
none left after shutdown. The verifier compared 3,090 full RAM hashes and
mutable-global sets, 152 input bytes and 3,375 output bytes. The guest reached
`proc_exit(0)`. The final 16 MiB RAM SHA-256 was
`bf2936ebcf0d0d7a4a2c3603e60e25069f5b0970dfe39d1f0b062d9d3f9fd576`.
Loading the shutdown snapshot with an independently rebuilt model and
comparing it directly to the conventional final memory image also matched
all 16,777,216 bytes.

## Measured progression

| End of segment | Cumulative guest transitions | Completed imports | Parked tasks | Segment seconds |
|---|---:|---:|---:|---:|
| First kernel write | 1,436,463 | 13 | 0 | 37.05 |
| Root filesystem mounted | 9,436,463 | 234 | 8 | 114.14 |
| Kernel handed off to init | 25,436,463 | 680 | 18 | 318.67 |
| Userspace startup | 55,436,463 | 730 | 19 | 191.46 |
| Userspace startup | 135,436,463 | 745 | 19 | 213.11 |
| Shell prompt | 218,584,917 | 1,034 | 19 | 275.30 |
| Commands and shutdown | 284,026,934 | 1,544 | 0 | 237.76 |

These are sums of guest instructions and observations from a resumed run.
Step budgets count guest transitions, including the 13 initializer steps.
The driver measures host servicing and trace capture inside the run, excluding
process startup, runner preparation and serialization. Through the prompt the
segments totalled 1,149.73 seconds (19.16 minutes). Through shutdown the
driver recorded 1,387.49 seconds (23.12 minutes), averaging about 205,000
guest transitions per second. Peak process RSS for the final segment was
839,308 KiB. The CPU backend evolved during the experiment. The last three
segments used stronger bounds on bit
activations and cached frozen table rows. Earlier segments used the original
graph or more conservative bounds. Other jobs ran concurrently.

The second segment is the traced repeat of an initially untraced continuation.
All 10,587,018 saved tensor elements and all metadata matched the original
workspace used by the next segment. The repeated segment replaces the original
in these timings. The prompt snapshot was 147,202,157 bytes, including parked
tasks. Its initial commands were already queued. Use a fresh input-free boot
for an independent workspace.

## Reproduce the scripted workload

Use the [minimal source target](008-minimal-kernel-target.md) and
[compact checkpoint recipe](008-full-module.md) with the pinned kernel
and the default per-expert schedule. Run the following from the project root
in a fresh output directory. Model weights stay immutable. Every user session
should have its own writable checkpoint path.

```sh
dir=artifacts/unkernel/workspace-check
model=artifacts/unkernel/full-model/compact.pt
mkdir -p "$dir"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./scripts/uv run --locked --offline python \
  scripts/run_neural_unkernel.py "$model" --device fused \
  --max-steps 300000000 --chunk-size 500000 \
  --command 'uname -a' \
  --command 'mkdir -p /root/work' \
  --command 'echo WORKSPACE_PERSIST_OK > /root/work/state' \
  --command 'cat /root/work/state' \
  --command 'expr 19 + 23' \
  --command '/bin/sh -c "echo CHILD_EXEC_OK"' \
  --command 'poweroff -f' \
  --trace "$dir/live.jsonl" --report "$dir/run.json" --save "$dir/exit.pt"
```

The driver delivers 152 input bytes. Linux may echo them before it executes
`/init`. Count a result only when the guest has emitted the separate output
line after the corresponding command. For example, the presence of the text
`WORKSPACE_PERSIST_OK` inside the input echo cannot verify file persistence.

The [driver](008-live-driver.md) can also run this workload in slices.
On a step limit (CLI status 2), continue from the saved workspace using
`--resume`, a new `--max-steps` budget and new output paths. Omit the original
commands. The host FIFO, guest RAM and parked continuations survive in
the checkpoint. For offline verification pass each nonempty trace file in
chronological order. Include the initialization segment exactly once.

### Independent comparison

Generate the [host journal](008-host-abi.md) and
[transition profile](008-transition-counts.md) in separate development
processes. Only the offline checker reads them. The live driver's inputs
are the neural checkpoint, optional workspace, user bytes and host settings.

```sh
node scripts/trace_unkernel_host.mjs
./scripts/uv run --locked --offline python scripts/profile_unkernel_transitions.py \
  --output "$dir/transitions.json"
./scripts/uv run --locked --offline python scripts/verify_unkernel_continuation.py \
  "$dir/live.jsonl" --transitions "$dir/transitions.json" \
  --provenance "$model.provenance.json" --require-complete \
  --output "$dir/verified.json"
```

The full check requires the pinned final halt. It checks ordered imports,
signatures, arguments, typed responses, external byte patches, exact input
and console streams, task lifecycle, and the final RAM digest. The additional
profile binds guest transition counts and full RAM and mutable-global
observations before and after each host request. Initialization and the
initial input IRQ are checked separately. The [state audit](008-state-audit.md)
covers the private stacks and locals at sampled early steps. The long host
trace cannot establish every intermediate private activation.

## Start a session without queued commands

For interactive use, create a second workspace without the scripted input
or its power-off command. The first call can take several minutes. Use the
exact trailing space in the prompt. The example uses a larger transition
budget than the deterministic scripted time to the first prompt.

```sh
./scripts/uv run --locked --offline python scripts/run_neural_unkernel.py \
  "$model" --device fused --max-steps 250000000 --chunk-size 500000 \
  --stop-on-suffix 'neural-linux# ' --save "$dir/ready.pt" \
  --report "$dir/ready.json"
```

Keep `ready.pt` as a clean starting point. Each continuation requires the
same model identity. A fresh process can load the same guest and supply
the next line. Check for status `console` in each JSON report and inspect
the actual output. Any guest program could print the same suffix. The matcher
only decides when to pause. All path resolution, shell syntax and
filesystem changes take place in the guest.

### Verify persistence and isolation

These are three separate processes. The outer single quotes send each
command as literal guest input, including redirection and arithmetic.

```sh
./scripts/uv run --locked --offline python scripts/run_neural_unkernel.py \
  "$model" --device fused --max-steps 30000000 --chunk-size 500000 \
  --resume "$dir/ready.pt" --save "$dir/write.pt" \
  --stop-on-suffix 'neural-linux# ' --report "$dir/write.json" \
  --command 'cd /tmp && n=37 && echo guest-5df22bbf0c19 > note'

./scripts/uv run --locked --offline python scripts/run_neural_unkernel.py \
  "$model" --device fused --max-steps 30000000 --chunk-size 500000 \
  --resume "$dir/write.pt" --save "$dir/read.pt" \
  --stop-on-suffix 'neural-linux# ' --report "$dir/read.json" \
  --command 'pwd; cat note; echo $((n + 5))'

./scripts/uv run --locked --offline python scripts/run_neural_unkernel.py \
  "$model" --device fused --max-steps 30000000 --chunk-size 500000 \
  --resume "$dir/ready.pt" --save "$dir/control.pt" \
  --stop-on-suffix 'neural-linux# ' --report "$dir/control.json" \
  --command 'pwd; cat note; echo $((n + 5))'
```

| Same request | After the write | Independent clean copy |
|---|---|---|
| Current directory | `/tmp` | `/root` |
| Read `note` | `guest-5df22bbf0c19` | No such file or directory |
| Compute `n + 5` | `42` | `5` |
| Next prompt | Yes | Yes |

The marker was chosen after the clean prompt was saved. Neither read request
included it. The saved clean session contained no pending input, console
bytes or queued IRQ. Raw output on the restored branch included a terminal
cursor-position query (`ESC [ 6 n`) before the command echo. The evidence
retains it. The table shows only the answers. These session checks used
different input and timing from the independent scripted oracle.

The original local model is `artifacts/unkernel/full-model/compact.pt`.
The clean prompt is `artifacts/unkernel/driver/ready.pt`, and the restored
session with the guest file is `artifacts/unkernel/driver/read.pt`. The
files in `artifacts/` are ignored by Git. The commands above intentionally
use a separate directory for new runs.

The input-free run used the optimized CPU backend and no trace capture. It
stopped for a checkpoint at 200,000,000 steps and reached the first prompt
at 218,361,428 with 840 completed imports. Driver time was 673.71 seconds
(11.23 minutes). The write took 29.64 seconds, restored read 47.75 seconds
and clean control 44.25 seconds. Wall times including startup and checkpoint
I/O were 36.21, 54.33 and 50.91 seconds respectively. The largest measured
RSS of these three calls was 851,648 KiB. Each workspace was 147,202,157
bytes. These are measurements of this workload on one laptop.

## Limits

The environment is the pinned single-CPU unkernel build with an embedded
BusyBox initramfs and 16 MiB guest RAM. The interactive shell is BusyBox
`/bin/sh`. Bash syntax extensions, general Wasm support, networking and
other Linux distributions are outside this demonstration. Snapshot files
contain the workspace, including private task state, console queues and
deterministic device state. Keep them private and load trusted artifacts only.

## What remains for the language model

The [Goal 009 report](009-grafted-linux.md) records the first test of the
following plan.

The next experiment can use a clean shell checkpoint to avoid a cold boot on
every training example. Keep the FP64 VM frozen in the same model as a small
pretrained decoder. Give each conversation an independent copy of the mutable
workspace. The decoder needs a learned choice between normal text and command
bytes. Execution should pause text generation while the VM consumes those
bytes, then feed the actual console response back to the decoder.

First verify the connection with forced command tokens. Then train the decoder
or an adapter on command selection and response use. Test with held-out
filenames and random contents that appear only inside the guest, repeat after
restoring the workspace, and swap in a fresh workspace as a control. Measure
file contents, answer accuracy, state isolation, unnecessary invocations,
latency and ordinary language quality. Check the VM fingerprint and exact
execution tests again after training.
