# How I turned my GPU into a CPU

I had a CPU written in PyTorch and a GPU that runs PyTorch. Naturally,
I wanted to know what would happen if I put the CPU on the GPU.

It worked. It took **1.6 seconds to run 90 steps**.

## What ran on the GPU?

The [compiler](wasm-compiler.md) had already turned Linux and unkernel's
ARM64 emulator into frozen weights. The VM's
[forward pass](../src/neural_vm/kernel_neural.py#L638-L762) takes the
current state of that computer, fetches the instruction at the program
counter and returns the next state. One pass is one VM transition.

I used [the device runner](../src/neural_vm/kernel_device.py) to copy
those same weights to CUDA. I also copied the six state tensors from a
saved BusyBox prompt. With everything in GPU memory, the clock looked
like this.

```python
for _ in range(100):
    state = vm(state)
```

Python on the laptop drove the loop. The GPU did the instruction fetch,
arithmetic, memory accesses and program counter updates. Even the choice
of which instruction to fetch next came from the previous forward pass.

I started the [fused CPU runner](../src/neural_vm/kernel_fused.py) at
the same prompt and let it advance 100 transitions too. Neither run
received any keyboard input. Both stopped at program counter `104579`.

The nice thing about building a computer is that I can check more than
what it prints. I compared the raw bits of the two machines.

```python
for gpu, cpu in zip(state.tensors(), cpu_state.tensors(), strict=True):
    assert torch.equal(gpu.cpu().view(torch.int64), cpu.view(torch.int64))
```

All six matched bit for bit. That includes the control registers, operand
stack, call frames, locals, globals and the entire contents of guest RAM.
Viewing the FP64 tensors as integers lets me check every bit, including
the sign of a zero.

## Did Qwen fit next to it?

Yes. I used the [MicroPython build](../models/goal-014/README.md) on an
NVIDIA GeForce RTX 5070 Laptop GPU with 8 GB of VRAM.

| What was on the GPU | Total allocated by PyTorch |
| --- | ---: |
| Qwen2.5-0.5B in BF16, its LoRA adapter and the router | 957.17 MiB |
| All of the above plus the frozen VM, active state and 19 parked tasks | 1,309.18 MiB |
| Peak during the whole check | 1,448.33 MiB |

These are PyTorch tensor allocations. Driver memory and unused space in
PyTorch's cache sit outside that count.

With both models resident, I asked Qwen for the sum of the squares from
1 to 100. It generated this command on the GPU.

```sh
python -c 'print(sum(i*i for i in range(1,100+1)))'
```

I tested generation and the 100 VM steps separately. I didn't feed that
command to the CUDA guest or boot Linux from scratch on the GPU. An
[earlier GPU run](experiments/008-full-module.md#bounded-gpu-replay-and-cpu-continuation)
covered the first 16,000 transitions of boot with an older Linux build.

In [the chat program](../scripts/chat_graft.py#L21-L23), `--device cuda` puts
the language side on the GPU. The [workspace](../src/neural_vm/graft_workspace.py#L110-L118)
still runs on the laptop CPU.

## How slow is remarkably slow?

I used the first 10 transitions to warm up each runner and timed
transitions 11 through 100 from the same saved state.

| Time for the same 90 transitions | Elapsed |
| --- | ---: |
| GPU, one eager PyTorch forward pass per step | 1,602.49 ms |
| CPU, fused runner including the state copy | 4.05 ms |
| Just the native loop within that CPU measurement | 0.28 ms |

The GPU figure is one run with CUDA synchronized at both ends. The state
was already on the GPU. For the CPU I replayed the same slice ten times,
discarded the first run and took the median of the other nine. The CPU
runner copied about 39 MB of state on each run. The last row is part of
the row above it. All timings exclude loading the model and generating
text.

The two runners do very different amounts of work to get the same bits.
The [optimized C++ loop](experiments/010-fused-execution.md) reuses
decoded table rows and skips parts of the circuit that contribute zero.
Eager PyTorch launches many small GPU operations for each step. And if
step 42 is a jump, I need its result before I know what to fetch at
step 43. A million steps ahead of me doesn't mean I can run a million
steps in parallel.

I'd try keeping the loop on the GPU until Linux needs input or produces
output. Then I'd give it a batch of independent guests. Step 43 on one
computer can quite happily run alongside step 42 on another.

[Back to Hallucinux](../README.md#interesting-notes-and-further-research)
