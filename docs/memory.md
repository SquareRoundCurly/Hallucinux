# How does a neural CPU remember anything?

I put the number `42` in a file **before I loaded Qwen**. Then I asked
Qwen to read the file and square the number. It answered `1764`.

Where was the `42` while Qwen was still downloading?

It was in the Linux guest's RAM. The bytes were sitting in a tensor.
To see how they got there, let's start with a computer whose entire RAM
fits on one line.

## 1. Sixteen bytes ought to be enough for anybody

Here's all the RAM in our [first neural CPU](experiments/002-neural-cpu.md),
freshly initialized.

```text
Address    0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
Contents   0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
```

Suppose I want to put `5` at address `2`, read it back, then overwrite it
with `9`. In Python I'd write something like this.

```python
ram[2] = 5
print(ram[2])
ram[2] = 9
print(ram[2])
```

Our CPU has a stack. `PUSH` puts a byte on top. `STORE` takes an address
and a value off the stack and writes the value to RAM. `LOAD` replaces
the address on top of the stack with the byte it finds there.

Here's what happened when I ran the equivalent program through the
PyTorch model. The top of the stack is on the right.

| PC | Instruction | Stack afterwards | RAM at address 2 | Output byte |
|---:|---|---|---:|---:|
| 0 | `PUSH 2` | `[2]` | 0 | |
| 1 | `PUSH 5` | `[2, 5]` | 0 | |
| 2 | `STORE` | `[]` | **5** | |
| 3 | `PUSH 2` | `[2]` | 5 | |
| 4 | `LOAD` | `[5]` | 5 | |
| 5 | `OUT` | `[]` | 5 | **5** |
| 6 | `PUSH 2` | `[2]` | 5 | |
| 7 | `PUSH 9` | `[2, 9]` | 5 | |
| 8 | `STORE` | `[]` | **9** | |
| 9 | `PUSH 2` | `[2]` | 9 | |
| 10 | `LOAD` | `[9]` | 9 | |
| 11 | `OUT` | `[]` | 9 | **9** |
| 12 | `HALT` | `[]` | 9 | |

Look at the first `STORE`. The stack is empty. The instruction is over.
The weights are frozen. **So where did the 5 go?**

## 2. One forward pass hands its state to the next

The CPU returns a tensor describing the whole machine after one instruction.
We feed that tensor straight back in.

```math
s_{t+1} = F_{\theta}(s_t, P)
```

Here $P$ is the program, $\theta$ is the fixed set of weights that implements
the CPU, and $s_t$ is the machine state at step $t$.
**The weights tell the CPU how to write. The state holds what it wrote.**

```text
    State in          Instruction        State out
┌────────────────┐                 ┌────────────────┐
│ Stack = [2, 5] │ ───► STORE ───► │ Stack = []     │
│ RAM[2] = 0     │                 │ RAM[2] = 5     │
└────────────────┘                 └────────────────┘
         ▲                                  │
         └──── input to the next step ──────┘
```

For one machine, the [state tensor](../src/neural_vm/neural_cpu.py#L12-L23)
has shape `[1, 282]`. Each number is a 64-bit float holding exactly
`0` or `1`. We spent 2,256 bytes to represent 282 bits. Very economical.

| Part of the state | Bits | What it remembers |
|---|---:|---|
| Program counter | 8 | Which instruction to fetch |
| Stack pointer | 5 | How many of the 16 stack slots are occupied |
| Stack | 128 | Sixteen bytes of working values |
| RAM | 128 | Sixteen independently addressable bytes |
| Halt and error flags | 4 | Whether and why execution stopped |
| Output byte and valid flag | 9 | Whether this step emitted a byte, and which one |

RAM starts at position 141. Each address takes eight positions, so byte
`2` starts at `141 + 2 × 8 = 157`. We can inspect the same slice of the
output after either write.

```text
                          state[0, 157:165]
Bit value                 1  2  4  8 16 32 64 128
After the first STORE     1  0  1  0  0  0  0  0    = 1 + 4 = 5
After the second STORE    1  0  0  1  0  0  0  0    = 1 + 8 = 9
```

That's how *we* can find the byte when debugging. How does the network
find it when the address itself is a tensor?

## 3. Turn an address into sixteen switches

In [instruction fetch](instruction-fetch.md), we used softmax attention
to pick an instruction. For RAM, the original CPU uses a little circuit
that gives an exact yes or no for every address.

Suppose the stack holds `2`. For each possible address, count how many
bits differ from `2`. Subtract that count from one and pass the result
through ReLU, which turns negative numbers into zero.

```math
m_i = \operatorname{ReLU}\bigl(1 - \operatorname{HammingDistance}(a,i)\bigr)
```

| Candidate address | Binary | Bits different from `00000010` | Switch |
|---:|---|---:|---:|
| 0 | `00000000` | 1 | 0 |
| 1 | `00000001` | 2 | 0 |
| **2** | **`00000010`** | **0** | **1** |
| 3 | `00000011` | 1 | 0 |
| 4 | `00000100` | 2 | 0 |

Only the exact match survives. That's called a **one-hot mask**.

```text
Address    0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
Mask       0  0  1  0  0  0  0  0  0  0  0  0  0  0  0  0
                 ▲
             address 2
```

Each candidate is fixed when we build the network. For an incoming bit
$x$, a position expecting `0` contributes $x$ mismatches. A position
expecting `1` contributes $1-x$. Adding those terms only takes a
weighted sum and a bias. That's
why [the equality test](../src/neural_vm/circuit.py#L71-L75) fits in a
single ReLU neuron per address.

The stack works much the same way. The circuit compares the stack pointer
against the possible depths from 0 to 16. At depth 2 it picks slot 1 as
the top and slot 0 as the value underneath.

## 4. Reading a byte

Imagine a few other addresses also contain data. To read address `2`,
we keep the selected byte, silence the others and add up the result.

```text
Address    0    1    2    3    4   ...
RAM       41   17    5   99    6   ...
Mask       0    0    1    0    0   ...
          ──   ──   ──   ──   ──
Result     0 +  0 +  5 +  0 +  0 + ... = 5
```

The CPU does this for each of the eight bits in parallel. For two binary
inputs, multiplication is just an AND gate.

```math
\operatorname{AND}(m,b) = \operatorname{ReLU}(m+b-1)
```

If the switch is off, the result is zero. If it's on, the bit passes
through unchanged. The circuit that combines these switches is called
a [multiplexer](../src/neural_vm/circuit.py#L88-L92).

Here are the [actual lines that build the read circuit](../src/neural_vm/neural_cpu.py#L62-L68).

```python
read_addresses = [g.equal(top, i) for i in range(16)]
write_addresses = [g.equal(second, i) for i in range(16)]
loaded = g.mux(read_addresses, memory)
```

The Python loops run when we construct the weights. During inference,
the model evaluates the resulting matrix operations and ReLUs.

## 5. Writing a byte without disturbing its neighbors

For `STORE`, we have two values on the stack. The top holds the new byte
and the one underneath holds its address. With `[2, 9]`, the circuit
turns on the write switch for address `2`.

For each row $i$, let $w_i$ be one if a valid `STORE` targets that row
and zero otherwise. If $v$ is the new byte, the update works out to

```math
M'_i = (1-w_i)M_i + w_i v
```

| Address | Old byte | Write switch | Calculation | New byte |
|---:|---:|---:|---|---:|
| 0 | 41 | 0 | `1 × 41 + 0 × 9` | 41 |
| 1 | 17 | 0 | `1 × 17 + 0 × 9` | 17 |
| **2** | **5** | **1** | `0 × 5 + 1 × 9` | **9** |
| 3 | 99 | 0 | `1 × 99 + 0 × 9` | 99 |

Here's the [write circuit](../src/neural_vm/neural_cpu.py#L131-L135).
Opcode `8` is `STORE`. Each `g.select` chooses between one incoming bit
and the corresponding old bit.

```python
next_memory = [
    g.select(g.and_(ops[8], flag), value, old)
    for flag, row in zip(write_addresses, memory, strict=True)
    for value, old in zip(top, row, strict=True)
]
```

On an ordinary `ADD`, all write switches are off. If we try to store at
address `16`, the CPU faults and leaves RAM intact.

We could overwrite address `2` a million times. The next `LOAD` still
reads the same eight positions. There's no growing list of past writes
to search.

## 6. From sixteen bytes to Linux

Our Linux guest has **16 MiB** of RAM. Keeping one 64-bit float per bit
would cost a whole GiB just for RAM. So we pack four bytes into one
unsigned 32-bit number. A 64-bit float can represent every such integer
exactly.

| | First CPU | Linux guest |
|---|---:|---:|
| Guest RAM | 16 bytes | 16 MiB |
| One FP64 number holds | 1 bit | 4 bytes |
| RAM data layout | 16 × 8 bits | 2,048 × 2,048 packed words |
| Host space for the RAM data | 1 KiB | 32 MiB |

The Linux RAM tensor also has a 16 KiB header row. Its first cell records
the current size in WebAssembly pages. In the browser's clean snapshot,
that's 256 pages of 64 KiB each.

Let's find a real byte. I opened the [browser's boot snapshot](../web/assets/vm.bin)
and found a copy of the shell prompt `neural-linux# ` starting at byte
150,296. Here's how the memory circuit locates the `e` at **150,297**.

```text
Byte address 150,297
    │
    ├── 150,297 ÷ 4       = 37,574 remainder 1
    │                       word             byte within word
    │
    └──  37,574 ÷ 2,048   =     18 remainder 710
                                row          column

RAM[18, 710]           n     e     u     r
Byte within word       0     1     2     3
Hexadecimal           6e    65    75    72
```

The low two address bits choose the byte. The next eleven choose the
column and the next eleven choose the row. The [packed memory circuit](../src/neural_vm/kernel_packed_memory.py#L73-L108)
uses separate row and column masks. The [optimized runtime](../src/neural_vm/fused_memory.h#L33-L109)
follows only the paths that can produce a match, so a scalar read can
skip the rest of the table.

I tried a one-byte write on a **copy** of this snapshot. I changed the
`e` to an uppercase `E` through the PyTorch memory circuit.

| | Four bytes in address order | Packed number | Text |
|---|---|---|---|
| Before | `6e 65 75 72` | `0x7275656e` | `neur` |
| After | `6e 45 75 72` | `0x7275456e` | `nEur` |

The numbers look backwards because the lowest-addressed byte holds the
least significant eight bits. I compared the entire input and output
tensors. **Exactly one cell changed**, at row 18, column 710. Reading
address 150,297 again returned `E`.

The same rule applies across word boundaries. An eight-byte write can
touch three packed words. If even one byte falls outside guest RAM, the
whole write faults before any bytes change.

## 7. Is this how Qwen remembers things too?

Both systems carry information forward. What they carry and how they
retrieve it are different.

| | Qwen's context | The neural computer's RAM |
|---|---|---|
| What goes in? | Tokens from the selected conversation, including tool replies | Bytes written by the running guest |
| How is it read? | Attention weights the available token positions | An address selects exact bytes |
| What happens when `5` becomes `9`? | Both messages can remain in the conversation | The addressed byte now holds `9` |
| What limits it here? | 1,024 tokens per model input and generation combined | 16 MiB in the Linux guest |
| What does **Clear** do? | Removes the conversation, keeping the system prompt | Leaves the guest running |

The app keeps [chat history](../web/workspace.js#L84-L113) as messages.
It [turns them into tokens](../web/codec.js#L67-L81) for Qwen. Some
requests use just the current turn. When Qwen runs a command, the app
adds its output as a tool message so Qwen can use it in the next pass.
Turning off **Trace** only hides those lines on screen.

Inside Qwen, each attention layer computes **keys and values** for token
positions. The **KV cache** keeps those intermediate vectors so the
decoder can reuse work as it generates the next token. Our browser
decoder can also [reuse a matching prefix](../web/qwen.js#L102-L119)
when the adapter setting stays the same.

How many tokens does it cost Qwen to run a few million instructions?
In the [live browser test](experiments/015-browser.md#public-deployment),
Qwen asked Linux to sum the squares of the integers from 1 through 100.
I ran the recorded messages through the browser tokenizer to count
the tokens at each stage.

| What happened | Qwen context | Guest transitions so far |
|---|---:|---:|
| Ready, with the system prompt | 58 tokens | 0 |
| Qwen has the question and is ready to generate a command | 85 tokens | 0 |
| Python has returned `338350` and Qwen is ready to answer | 125 tokens | 27,771,635 |
| Qwen has answered | 133 tokens | 27,771,635 |

**Where did 27 million steps go?** Each step updated the guest's state.
Only the command and its console reply crossed the boundary between
Qwen and Linux. The CPU could spend another million steps computing the
same answer and the reply would still be six digits long.

## 8. Try it yourself

Here's the [experiment with 42](../examples/graft/goal-015.json)
from the beginning. You can repeat it in the
[browser demo](https://squareroundcurly.github.io/Hallucinux/).

1. Choose **Linux only**. In the shell, run `echo 42 > /tmp/cedar`.
2. Switch to **Chat**, enable **Trace** and load Qwen.
3. Ask *Use Python to read /tmp/cedar and square the number.*

Our [guest startup script](../examples/unkernel/minimal/init#L6) mounts
`/tmp` as `tmpfs`, a filesystem backed by memory. The shell writes three
bytes into the file, the characters `4` and `2` followed by a newline.
Linux keeps track of which bytes belong to `/tmp/cedar`.

The direct shell command stays out of Qwen's chat history. Here's what
Qwen did in my run.

```text
linux $ cat /tmp/cedar
42
linux $ python -c 'print(42*42)'
1764
qwen › 1764
```

Now press **Clear**, switch to **Shell** and run `cat /tmp/cedar`.
The file is still there. Press **Reboot** and try it again. The browser
has [restored the clean snapshot](../web/vm.js#L69-L76), so the file is gone.
Reloading the tab also loses the session. On the desktop, the
[`--session` option](../scripts/chat_graft.py#L77-L107) lets you save
the guest and reopen it later with an empty chat.

The interesting moment is the first `cat`. Until then, the number lived
in Linux. Once the shell printed it, it was in Qwen's context too.
