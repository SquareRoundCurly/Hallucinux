# A trained language model with an embedded Linux workspace

On 2026-12-13 we trained a small language model on a laptop to issue commands
to its own frozen Linux VM. We asked **“Tell me the contents of /tmp/orbit”**
three times with an empty chat. The answers were `63685`, `67696` and
`Missing.` The model generated `cat /tmp/orbit` each time. Only the guest
state changed.

This is a narrow demonstration of [Goal 009](../goals/009-grafted-linux-language-model.md).
The [recorded evidence](../../examples/graft/goal-009.json) includes raw
console bytes in hex, model identities, supervision and ordinary answer errors.
The first model has limited language reliability and high command latency.

## Run it on the experiment laptop

From the repository root, use the existing environment and trained bundle.
Both commands below run on CPU. Use an unused session filename for a fresh test.

```sh
export PYTHONPATH=src
py=artifacts/unkernel/cuda-env/bin/python
"$py" scripts/chat_graft.py --session artifacts/graft/demo.pt \
  --ask 'Save 12345 in /tmp/orbit' --ask 'Read it back.'
"$py" scripts/chat_graft.py --session artifacts/graft/demo.pt \
  --ask 'Tell me the contents of /tmp/orbit'
```

The first invocation should answer `Saved.` and `12345`. The second starts a
new process with no chat history and should answer `12345`. Omit the
`--ask` arguments for interactive chat. The CLI shows generated commands and
guest observations on stderr and the model's answers on stdout. `/clear`
forgets the transcript while retaining the guest. `/quit` exits.

Each successful turn that called the VM saves the guest atomically when
`--session` is set. Without that flag, changes live only for this process.
Use disposable data. The decoder can generate arbitrary guest commands,
including destructive ones. Keep snapshots private and use trusted
artifacts. The CLI never asks the host shell to interpret a model response.

## What runs inside the model

[The PyTorch module](../../src/neural_vm/graft.py) owns two registered
submodules, a [SmolLM2 decoder](../../src/neural_vm/graft_language.py) and the
[Goal 008 Linux CPU](008-full-module.md). This is a modular graft with an
explicit control loop. The kernel occupies its own frozen tensors, separate
from the decoder's attention layers. The `.nvm` bundle includes both sets of
weights, the learned adapter, tokenizer and pinned configs. Writable RAM,
stacks, suspended tasks and device state belong to each session.

1. The decoder greedily generates a reply. A reply beginning with the exact
   characters `linux` and LF carries a command. An ordinary reply ends the turn.
2. The router checks the frame and sends the generated UTF-8 bytes plus LF
   to the [resident workspace](009-workspace.md). The guest BusyBox shell
   parses the line. The router has no mapping from questions to commands.
3. The [fused FP64 forward pass](008-fused-cpu.md) runs on the CPU until a
   checked shell prompt. The host services the existing device ABI. The
   transport removes the line echo, prompt and terminal framing, normalizes
   line endings and feeds the observation back as a tool message.
4. The same decoder produces the answer or another call. No component
   corrects a generated command or substitutes a known result.

The first setup in a process uses `g++` to build the fixed CPU tensor
kernel. The live evaluator blocks Python's `subprocess.Popen` and `os.system`
during the turns. No host Bash, conventional Wasm engine or trace supplies
guest execution. Supervised training uses decoder logits only. The VM receives
no gradients and never executes synthetic examples.

## Training and integrity

We used [SmolLM2-135M-Instruct](009-base-model.md) and wrote its decoder
in PyTorch. The frozen base contains 134,515,008 parameters. Rank-16 LoRA
updates with scale 2 target the combined query, key and value projection,
attention output and MLP down projection in the last 16 of 30 blocks.
The adapter has 1,228,800 trainable parameters. An initially zero update
left the tested logits exactly unchanged.

The [curriculum](../../src/neural_vm/graft_curriculum.py) sampled 4,800
synthetic conversations, including writes, overwrites, reads, follow-ups,
missing files, changed observations, directory and kernel queries, shell
arithmetic and 20% ordinary conversations. Only assistant payloads and their
end tokens were scored. Example outputs came from the generator during
training. Every observation in the live test came from Linux.

| Training measurement | Value |
|---|---|
| Device | NVIDIA GeForce RTX 5070 Laptop GPU, PyTorch 2.15.0+cu132 |
| Precision | BF16 language compute, FP32 adapters, FP64 CPU guest |
| Optimizer | AdamW, 300 batches of 16, seed 9009 |
| Schedule | 15 warmup steps to 0.0007, cosine decay to 0.00007 |
| Training loop | 12.45 s excluding setup, data preparation and packaging |
| Peak CUDA tensor allocation | 2,278,153,216 bytes, about 2.12 GiB |
| Combined bundle | 491,425,826 bytes |
| Clean workspace | 147,202,157 bytes |

On a fixed set of 16 additional synthetic conversations, teacher-forced
cross-entropy fell from 1.967 to 0.014. The last token accuracy was 99.3%
under teacher forcing. This measures next-token prediction given the correct
prefix. The generated-message tests below measure autonomous decisions.

Before training we forced `linux\npwd` through the new module. The guest
returned `/root`. Frozen language and VM tensor digests matched before and
after training. A separate [integrity check](../../scripts/check_graft_vm.py)
ran the same forced command from identical initial state in a fresh graft
and the reloaded trained bundle. Both used 2,870,723 transitions and 32
imports, emitted identical bytes and saved byte-identical complete workspaces.
Peak process RSS for this two-model check was 1,760,988 KiB. This checks one
command after training. The [earlier boot and shutdown evidence](008-linux-workspace.md)
covers the larger kernel workload.

## Autonomous live test

The [live evaluator](../../scripts/evaluate_graft_live.py) sampled two
distinct five-digit values after loading the trained model. Neither value,
the path `/tmp/orbit`, nor the blind question wording occurred in the
training conversations. The write and follow-up templates were familiar.
The expected values and commands are available only to the scorer. It
compares the generated command, actual guest text and final answer, and
requires positive step and host-call counts for each invocation.

| Turn | User request | Generated command | Guest observation | Answer | Guest s | Turn s |
|---|---|---|---|---|---:|---:|
| A | Save 63685 in /tmp/orbit | `echo 63685 > /tmp/orbit` | empty | Saved. | 19.01 | 21.93 |
| A with chat | Read it back. | `cat /tmp/orbit` | 63685 | 63685 | 36.18 | 39.43 |
| B | Save 67696 in /tmp/orbit | `echo 67696 > /tmp/orbit` | empty | Saved. | 18.99 | 21.87 |
| Restored A | Tell me the contents of /tmp/orbit | `cat /tmp/orbit` | 63685 | 63685 | 36.23 | 38.33 |
| Restored B | Tell me the contents of /tmp/orbit | `cat /tmp/orbit` | 67696 | 67696 | 36.76 | 39.05 |
| Clean | Tell me the contents of /tmp/orbit | `cat /tmp/orbit` | No such file or directory | Missing. | 36.12 | 38.11 |
| Direct | What is the capital of France? | none | — | Paris | — | 0.31 |

**Seven of seven checks passed** with six generated invocations and one
direct answer. The France question appeared in training and checks routing.
Only the follow-up retained prior chat. The three identical blind prompts
force the model to rely on new information to distinguish these states.
A separate CLI run generated `expr 19 + 23` and answered `42` after
10,724,924 guest transitions in 45.3 seconds. These are individual examples.

### Latency

The live evaluation used one CPU thread on an Intel Core Ultra 9 285H
and FP32 language compute. Bundle preparation took 3.45 seconds. In the
separate integrity check, restoring a ready shell took 1.67–1.74 seconds.
Reusing this snapshot skips the measured 11.23-minute clean boot. Each turn
time includes decoding, transport and execution. It excludes loading and
saving snapshots. Other jobs ran concurrently.

We also forced two commands separately from the same saved A state. Both
returned `63685`. The shell built-ins `read x < /tmp/orbit && echo "$x"`
took 6,146,063 transitions in 30.06 s. The command `cat /tmp/orbit` took
8,891,228 transitions in 35.36 s. This one-line shortcut changes shell state
and has different behavior for multiline files. The trained model still
uses `cat`. No timing above assumes that the host rewrites commands.

## Offline controls and failures

The [offline probe](../../scripts/evaluate_graft_language.py) toggles the
adapter on the same decoder, with identical chat prefixes, system prompt
and greedy decoding up to 30 tokens per message. These are synthetic inputs,
including the observations. No VM runs in this comparison. Six filenames
were withheld from training. The live path is one of those six.

| Exact generated message | Base | Adapted |
|---|---:|---:|
| Read or write a held-out name with familiar wording | 0/12 | 12/12 |
| Read or write with new wording | 0/12 | 12/12 |
| Resolve a follow-up referring to the previous file | 0/6 | 6/6 |
| Copy a supplied numeric observation | 0/6 | 6/6 |
| Copy a new observation conflicting with a previous write | 0/6 | 6/6 |
| Ordinary answer with exact formatting | 0/8 | 3/8 |

The base emitted no valid calls on the 30 command requests. In total 25 of
its 50 generations hit the limit. The adapted model completed all 50,
matched both substituted answers in all six pairs and made zero unwanted
calls on the eight ordinary questions. Ignoring case, surrounding spaces
and terminal punctuation, five of its eight ordinary answers matched.
The strict score penalizes the base for correct answers in longer sentences.
For example it said `11 + 4 = 15.` while the adapted model said `7`.
The adapted model also gave `7` hours per day and replied `One word.` to
the question about an animal that meows. The evidence includes all eight
answer pairs. This small test exposes regressions and cannot establish
general language quality.

## Reproduce the experiment

1. Prepare the [pinned minimal guest](008-minimal-kernel-target.md), then
   follow the [compact model recipe](008-full-module.md#reproduction).
   Use the original per-expert schedule and filename `compact.pt`.
2. Build the [input-free shell](008-linux-workspace.md#start-a-session-without-queued-commands)
   with `model=artifacts/unkernel/full-model/compact.pt` and
   `dir=artifacts/unkernel/driver`. Keep the clean `ready.pt` separate from
   all session files. A scripted boot can have queued input inside Linux.
3. Follow the [base download and Python environment instructions](009-base-model.md).
   Set `py="$envdir/bin/python"` for the GPU environment and export
   `PYTHONPATH=src`. For CPU only, use `py=.venv/bin/python`, preserve
   `PYTHONPATH=src:artifacts/graft/deps` from those instructions and pass
   `--device cpu` to training. CPU training time and results can differ.
4. Run from the repository root. Training writes the adapter, bundle and
   metrics under the ignored `artifacts/graft/` directory. The live evaluator
   requires a new output directory for each run to prevent stale restores.

```sh
"$py" scripts/prepare_graft.py --check
"$py" scripts/train_graft.py --device cuda
"$py" scripts/check_graft_vm.py
"$py" scripts/evaluate_graft_language.py
"$py" scripts/evaluate_graft_live.py --out artifacts/graft/live-repeat
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/*graft*.py
```

The live evaluator writes `turns.json`, `live.json` and the saved workspaces.
Fresh random values, timings and learned weights can vary across runs.
The model bundle includes the base and Linux weights. Running the chat
requires the project code, local readers, C++17 compiler and a trusted
shell snapshot. No model download is needed at inference time.

## Current limits

The model operates a minimal 16 MiB Linux guest with BusyBox `/bin/sh`.
Training concentrates on short numbers, short paths and simple commands.
A prompt signals console readiness only. A silent command can fail, and
the model may report success incorrectly. Check results by reading them
back. The trial caps chat at 1,024 tokens, generation at 48 tokens per
message, commands at one printable line of 160 UTF-8 bytes, and execution
at two calls per turn and 30 million transitions per call by default.
Terminal wrapping and prompt-like output can disrupt framing. Use `/clear`
before a long chat fills the context. After interruption or a decoding
failure following a command, restore the last saved prompt. The CLI exits
without saving an incomplete turn.
