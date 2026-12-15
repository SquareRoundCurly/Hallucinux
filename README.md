# Hallucinux

Linux runs PyTorch. PyTorch runs a small language
model. **The language model runs Linux.**

Reading [this paper](https://arxiv.org/pdf/2609.11999) and
[this one](https://arxiv.org/pdf/2607.26637) got me thinking. Test time compute has been key to improving model's capabilities, what if we give the minimal tools to the model... inside the model? In this experiment I outline how I thought Qwen to run Linux inside it's own weights.

![everything is computer](docs/assets/everything-is-computer.webp)

## What it is

Hallucinux is an experiment in giving a small language model its own
persistent Linux workspace. The fun part is that Qwen and the computer
it talks to are both part of the same PyTorch model, meaning the computer is implemented in it's own weights.

Getting there took a few detours.

1. **Add two numbers.** I worked out the weights of a tiny neural network
   by hand so it could [add two bytes](docs/experiments/001-adder.md).
   So far, a very elaborate calculator.

2. **Build a CPU.** I combined circuits like that into a small
   [instruction set](docs/experiments/002-neural-cpu.md).
   [Attention fetches the next instruction](docs/instruction-fetch.md).
   The weights define what `PUSH`, `ADD`, `JMP`
   and friends do to the machine.

3. **Give it memory.** I stored the stack, program counter and RAM in
   tensors. Each step takes the previous step's output as its input.
   [Like Qwen's context, this gives the model information it can use later](docs/memory.md).
   The CPU can also overwrite an exact address and read back the same bits.

4. **Run WebAssembly.** Writing my own bytecode was fun until I wanted to
   run someone else's code. [I built a compiler](docs/wasm-compiler.md) for a
   [subset of WebAssembly](docs/experiments/004-wasm-functions-stdout.md)
   and added instructions as I needed them.

5. **Boot Linux.** I used [unkernel](https://github.com/pithings/unkernel)
   to build a minimal Linux kernel as WebAssembly, then compiled the
   [entire module](docs/experiments/008-full-module.md) into frozen weights.
   With 16 MiB of guest RAM, it [booted to a BusyBox shell](docs/experiments/008-linux-workspace.md).

6. **Teach Qwen to use it.** I kept Qwen2.5-0.5B-Instruct and the CPU
   weights frozen. Using [low-rank adaptation (LoRA)](docs/experiments/012-training.md),
   I trained a small set of extra weights on conversations that included
   shell commands and their results.

7. **Let it keep going.** After each command, Qwen sees what Linux actually
   returned and decides whether to run another command or answer me.
   I trained it on pairs of examples where only the result changes.
   Did the file exist? Great, use it. Was it missing? Try the backup.
   In [one test](docs/experiments/013-results.md), I gave Qwen a single
   filename. The first 15 files each pointed to the next one. The 16th
   contained the answer.

8. **Give Linux Python.** I put MicroPython in the guest and taught Qwen
   to write little programs. When I asked for the sum of the squares from
   1 to 1,000, it [ran a loop inside Linux](docs/experiments/014-results.md)
   and came back with `333833500`. It took about 86 seconds.

I wanted to see whether the model could use a shell, make decisions based
on the output and check its own work.

## How to run it

[Try Hallucinux in your browser](https://squareroundcurly.github.io/Hallucinux/).
The shell is about 11 MB. Loading Qwen takes about 1 GB on the first visit.
Turn on **Trace** and ask for the sum of the squares from 1 to 100.
The [browser notes](docs/experiments/015-browser.md) explain what runs locally.

I tested this on Linux x86-64. You can run the chat on a CPU using the
trained adapter and router included in the repository.

From the repository root, set up the Python environment.

```sh
./scripts/uv sync --locked
```

For a fresh checkout, follow the [one-time setup guide](models/goal-012/README.md)
to build the Linux guest, save a clean shell snapshot, download Qwen and
restore the model bundle. Once the bundle is ready, start a chat.

```sh
PYTHONPATH=src:artifacts/graft/deps .venv/bin/python scripts/chat_graft.py \
  --device cpu \
  --bundle artifacts/goal012/restored/gated3/linux-0.5b.nvm \
  --session artifacts/goal012/playground.pt
```

Try these messages in order.

```text
Create a shopping list containing milk, bread and eggs.
Add butter to my shopping list.
/clear
What's on my shopping list?
```

`/clear` erases the chat history but keeps the Linux files. You should
still get all four items back. Type `/quit` and run the same command
again to resume the saved workspace with an empty chat.

Use disposable files and keep the session private. The model can generate
commands that overwrite the wrong file.

For Python, use the [MicroPython build](models/goal-014/README.md).
It has its own Linux image and needs a fresh session. Both `python` and
`micropython` run the same interpreter inside the guest.

The [lab manual](docs/lab-manual.md) covers the earlier models and the
[original CPU experiments](docs/lab-manual.md#run-the-first-experiments),
which you can run without building Linux.

## How it works

**The virtual machine.** I used [unkernel](https://github.com/pithings/unkernel)
to compile a minimal Linux kernel to WebAssembly. I then wrote a
[compiler](scripts/compile_unkernel_model.py) that turns the WebAssembly
module into tensor circuits and program tables stored in frozen weights.
A [C++ implementation of the forward pass](docs/experiments/008-fused-cpu.md)
runs those circuits on the laptop CPU. Linux boots to a BusyBox shell.

**The language model.** I trained a [router](src/neural_vm/graft_router.py)
to choose between ordinary chat and a [LoRA adapter](docs/experiments/012-training.md)
trained for workspace tasks. Qwen generates the commands, and the guest
shell executes them. [Python passes the console output back to Qwen](src/neural_vm/graft.py),
which can issue another command or answer the user. The laptop's own shell
never executes the generated commands.

**The workspace.** The guest's files live in its RAM. The session file
saves that state separately from the model weights and chat history.

To test whether Qwen was using the file, I asked for the second-to-last
item on the same list in two sessions. Both answered `jam`. I appended
`cake` in one session without mentioning it in the chat. When I asked
Qwen to check again, it ran `cat` in both sessions.

| File contents on the second read | Answer |
|---|---|
| `bread ham nuts jam`<br>`olives` | `jam` |
| `bread ham nuts jam`<br>`olives`<br>`cake` | `olives` |

The [full results](docs/experiments/012-results.md) cover the live tests
and remaining limitations, including mistakes when counting backwards and
regressions on earlier arithmetic tasks. The [boot comparison](docs/experiments/008-linux-workspace.md)
shows how I checked the neural VM against an independent WebAssembly runtime.

## Interesting notes and further research

### How many computers does it take to multiply 6 by 7?

Here's how I did it on my laptop's CPU.

```text
My x86-64 laptop running Linux
└── Python
    └── PyTorch
        └── Hallucinux
            ├── Qwen, who usually types the commands
            └── A WebAssembly CPU built out of frozen weights
                └── Linux, again
                    └── An emulated ARM64 CPU for user programs
                        └── BusyBox sh
                            └── MicroPython
                                └── print(6 * 7)
```

For this test I sent `micropython -c 'print(6*7)'` straight to the guest
shell. [15,608,276 transitions and 21.8 seconds later](examples/graft/goal-014.json#L475-L484),
I got `42`.

I could have stopped at the second line.

I also [turned my GPU into a CPU](docs/gpu-as-cpu.md). A remarkably slow
one. I started both versions of the VM at the same saved Linux prompt.
After 100 steps they agreed down to the last bit of guest RAM. The last
90 steps took about 4 milliseconds on the CPU and 1.6 seconds on the GPU.

I have a confession to make. This experiment is **completely useless**.
I also find it immensely amusing.

### Things I'd love to see someone try

- **Can a language model think without tokens?** Qwen and its computer
  are both made of tensors, yet they talk to each other in shell commands.
  I'd love to train Qwen to use the neural VM in latent space. Could it
  send a request straight from its hidden state and feed the result back
  into that state without turning either into text?

- **Can a filesystem replace part of the context window?** Let Qwen
  decide what to write down during a long conversation. Clear the chat,
  leave the files alone and see if it can pick up where it left off.
  What did it think was worth remembering?

- **Can you compile a new skill into a model?** I [compiled a Wasm
  program into neural network weights](docs/wasm-compiler.md). Perhaps there might be a usecase for compiling traditional programs into neural networks.

- **Can a neural network discover its own CPU?** I worked out the
  [adder](docs/experiments/001-adder.md) weights by hand. Could a network
  learn them from examples? Replace one circuit at a time, then see how
  long the resulting CPU can run a program before it gets a bit wrong.

- **Can the GPU win if it runs a hundred Linux machines at once?**
  Share the frozen weights, give each guest its own RAM and measure how
  many shell commands finish per second as the batch grows.

## Looking at the horizon

Today, we build elaborate harnesses to give AI models access to computers,
virtual machines and the software that runs on them.

I keep wondering what happens if the model *is* the computer. Maybe one
day we'll compile programs to run inside a model as casually as we
compile them for a particular CPU today.

It's a hard sell when it takes 22 seconds to get Python to print `42`.
But if enough of our software ends up running inside models, a breakthrough
in inference speed could make all that software faster too. I wonder what would
a chip designed for that world look like?

## References

### Tools and agent harnesses

- [Is Bash All You Need? An Empirical Study of Tool Interfaces for Enterprise Digital Worker Agents](https://arxiv.org/pdf/2609.11999)
- [Freehand: The Bitter Lesson Comes to Agent Harnesses](https://arxiv.org/pdf/2612.02442)
- [Harnessing LLMs as Agents: What Does It Cost?](https://arxiv.org/pdf/2610.02488)
- [Agent Harness for Large Language Model Agents: A Survey](https://www.preprints.org/manuscript/202604.0428/v3/download)

### Memory and filesystems

- [Filesystem-Based Memory for LLM Agents: Organization, Evolution, and Sustainability](https://arxiv.org/pdf/2607.26637)
- [Storage Is Not Memory: A Retrieval-Centered Architecture for Agent Recall](https://arxiv.org/pdf/2605.04897)
- [Training a Team of Language Models as Options to Build an SQL-Based Memory](https://www.mdpi.com/2076-3417/15/21/11399/pdf)
- [Externalization in LLM Agents: A Unified Review of Memory, Skills, Protocols and Harness Engineering](https://arxiv.org/pdf/2604.08224)
