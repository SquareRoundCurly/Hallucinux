# Goal 014 · Python inside Hallucinux

On the CPU, the trained Qwen answered **12 of 12** small Python challenges
correctly. The previous Qwen answered **5 of 12** with access to exactly
the same MicroPython-enabled Linux guest. Each model generated its own
commands and saw the guest's real replies.

[Try the model](../../models/goal-014/README.md) ·
[Build and training recipe](014-recipe.md) ·
[Recorded evidence](../../examples/graft/goal-014.json)

## A question with no mention of Python

I asked the restored model, “What is the sum of the squares of all integers
from 1 to 1000?” The trace showed

```text
Linux $ python -c 'print(sum(i*i for i in range(1,1000+1)))'
returned '333833500' in 85.9s (62,238,645 transitions)
```

Qwen answered `333833500`. This extra example used CPU-only PyTorch and
the default budget. The old 30 million transition limit would have cut
it off. The Python guest now defaults to 100 million per command. The
older models keep their previous limits.

## What changed in Linux

The [guest build](../../scripts/build_guest_micropython.py) produced
a 284,240-byte static ARM64 MicroPython v1.26.1 executable. The initramfs
contains that program, its license notices and a relative symlink from
`/bin/python` to `micropython`. Scripts and noninteractive shells see
both names. The default MicroPython heap is 128 KiB in a 16 MiB guest.

The interpreter lives in the kernel's initial data. Linux launches it as
an ARM64 user process through unkernel's CPU emulator. The complete Wasm
module, including that data, became frozen VM weights. The host transports
console bytes. It never evaluates Qwen's Python code.

| Stage | Observation |
| --- | --- |
| Conventional build check | Wasmtime validated the module. The Node/V8 boot passed both names and a script. |
| Frozen VM | 4,016,766 Wasm bytes, 4,864 defined functions, 17 imports, 805,379 lowered instructions and 15,049,135 frozen coefficients. |
| Neural boot | The fused CPU reached the BusyBox prompt after 218,887,773 guest transitions in 286.4 s. |
| Forced guest checks | `readlink /bin/python` returned `micropython`, `micropython -c 'print(6*7)'` returned `42`, and `python` summed squares through 100 to `338350`. |
| Persistence | The probe saved a script in `/tmp`, saved and reopened the guest snapshot, then ran `python /tmp/test.py` and got `6643`. |
| Additional direct command | `python -c 'import math; print(math.factorial(20))'` returned `2432902008176640000`. |

These checks bypass Qwen. Two MicroPython builds from separate extractions
matched. A second kernel build with another directory, job count and
fresh kwemu build reproduced the Wasm and the 215,311,153-byte checkpoint
byte for byte. The intermediate `libkwemu.a` archives had different
digests. Both kernel builds reused cached sources and the same linker.
Reapplying the three LLVM patches separately reproduced the linker's Git
revision. Neither run built all dependencies from scratch.

## Training and evaluation

The sampling pool combined 12,000 synthetic Python chats with the 38,000
earlier chats. The workspace fit started from Goal 013 and sampled 7,250
examples in 1,450 batches. It updated 2,457,600 rank-16 LoRA parameters
in the upper 16 layers. The pretrained 494,032,768 parameters stayed
frozen. The fit took 87.3 s on the laptop GPU and peaked at 4.44 GiB of
allocated CUDA memory. The learned gate trained separately on CPU.
The earlier development probes calibrated its workspace bias.

The selected adapter and gate were recorded before testing. The evaluator
checked all 50,000 training and 1,600 validation chats against held-out
prompts and paths, and checked numeric literals in generated Python calls.
Small structural constants such as 1 recur. Earlier arithmetic training
may contain individual numbers from the Python tests. The first ten cases
use familiar task families. Two extra tasks test cubes and a copied range
expression outside those templates. This small, related test set measures
specific skills. It cannot establish general programming ability.

Each live trial started with a fresh neural guest and empty chat. Both
models had three calls available, with up to 48 generated tokens per
message. A full pass requires the exact command sequence, console replies,
valid prompt framing and a correct scalar answer. The separate answer
score accepts correct results computed by other means. All traces and
the two forced setup writes per model are in the recorded evidence.

| Live CPU results | Goal 013 adapter | Goal 014 adapter |
| --- | ---: | ---: |
| Correct final answers | 5/12 | 12/12 |
| Exact workflows | 0/12 | 12/12 |
| Correct answers with all inputs visible | 4/10 | 10/10 |
| Correct answers with hidden file contents | 1/2 | 2/2 |
| Model-generated guest calls | 13 | 14 |
| Calls to Python or MicroPython | 0 | 12 |
| Turns ending in a protocol error | 2 | 0 |

Goal 013 got several answers using BusyBox `expr`. It also emitted invalid
shell syntax and two malformed command frames. Goal 014 used `python` ten
times, `micropython` twice and `cat` twice. The generic file-mutation
diagnostic leaves unknown syntax unclassified. The recorded commands and
outputs are the evidence for these operations.

For the file pair, both users asked “Use Python to read /tmp/cedar and
square the number.” Neither saw the setup write in chat.

| Guest reply to `cat /tmp/cedar` | Qwen's next command | Final answer |
| --- | --- | ---: |
| `317` | `python -c 'print(317*317)'` | 100489 |
| `812` | `python -c 'print(812*812)'` | 659344 |

The median Python invocation took 31.8 s, ranging from 26.3 to 71.2 s.
The median whole turn was 40.7 s. Six parallel evaluations and other
work shared the laptop, so these timings show the cost under load.

## Where it still fails

- **Device sensitivity.** With the expected history supplied separately
  before each generation, the new decoder matched 12/12 workflows on
  CPU (FP32) and 11/12 on CUDA (BF16). For cubes through 100 the CUDA
  decoder generated squares. The CPU generated `i*i*i` and the live guest
  returned `25502500`.
  Supplying the expected reply can hide a wrong program if only the final
  answer is scored.
- **Corrections.** On the earlier offline reasoning suite the score fell
  from 12/12 turns to 10/12. Both failures came after “Are you sure?
  Please take another look.” The router chose ordinary chat and Qwen
  apologized without rereading the file. The previous bundle remains
  available.
- **Earlier skills.** On supplied histories the CUDA decoder matched
  20/20 computation workflows and 128/128 workspace skills. On 100
  ordinary chat prompts its direct replies matched the base decoder.
  That measures agreement, not factual accuracy. Four of sixteen prose
  passages went to the workspace branch and perplexity was 1.26 times
  the base. These are offline checks.
- **Program size.** The protocol accepts one printable command of up to
  160 bytes per invocation. MicroPython has a limited library and heap.
  The training examples focus on short numeric programs. Running a saved
  script is verified at the guest level. Autonomous multi-file programming
  remains untested.
