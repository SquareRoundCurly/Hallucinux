# How attention fetches the next instruction

The neat trick is that **attention can act as a memory lookup mechanism.**

In a language model, attention lets a token look up relevant information
from other tokens. In our original neural CPU, we use the same mathematical
mechanism to look up an instruction by its address.

## 1. Imagine a tiny program

```asm
Address    Instruction
0          PUSH 5
1          PUSH 3
2          ADD
3          OUT
4          HALT
```

The **program counter** (PC) holds the address of the instruction to execute.
A conventional CPU's instruction fetch boils down to something like this.

```python
instruction = program[pc]
```

Our original transformer CPU achieves the same result using attention.

## 2. Queries, keys and values

You may be familiar with the attention formula.

```math
\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
```

We give each component a very specific meaning.

| Component | Language model | Our neural CPU |
|---|---|---|
| Query (Q) | What am I looking for? | Current program counter |
| Key (K) | What information do I represent? | Instruction address |
| Value (V) | What information can I provide? | Opcode and operand |

Suppose we've just pushed `5` and `3` onto the stack. The program counter
is now `2`. Which instruction do we fetch?

```text
        PC = 2
           │
         Query
           │
           ▼
       Keys         Values       Attention
       ────────     ───────      ─────────
       00000000     PUSH 5       ≈ 0%
       00000001     PUSH 3       ≈ 0%
 PC ─► 00000010     ADD          ≈ 100%
       00000011     OUT          ≈ 0%
       00000100     HALT         ≈ 0%
                      │
                      ▼
                     ADD
```

But how do we make the attention head reliably select the correct address?

## 3. Turning similarity into equality

We encode both the program counter and instruction addresses as eight bits.
Then we transform each bit.

- `0` becomes `-1`
- `1` becomes `+1`

All it takes is a little arithmetic.

```math
f(x) = 2x - 1
```

Here's what happens to our program counter.

```text
PC = 2

Binary:   0  0  0  0  0  0  1  0
Query:   -1 -1 -1 -1 -1 -1 +1 -1
```

I'm writing the bits in the usual reading order here. The
[encoder](../src/neural_vm/encoding.py) stores the least significant bit
first. Reversing both vectors leaves their dot product unchanged.

Now take the dot product between that query and each address key.
Every matching bit contributes `+1`. Every mismatching bit contributes
`-1`. Even two zero bits count as a match, because `-1 × -1 = +1`.

| Address | Binary | Matching bits | Dot product |
|---|---|---:|---:|
| 0 | `00000000` | 7 | 6 |
| 1 | `00000001` | 6 | 4 |
| **2** | **`00000010`** | **8** | **8** |
| 3 | `00000011` | 7 | 6 |
| 4 | `00000100` | 6 | 4 |

An exact match is mathematically guaranteed to have the highest score.
Only address `2` can score a perfect eight.

## 4. Making attention almost perfectly sharp

Softmax gives every address some weight. We really don't want to execute
a little bit of `PUSH` along with our `ADD`. How small can we make those
other weights?

In our implementation, we replace the usual transformer scaling factor
with a multiplier of 32.

```math
s_i = 32 \cdot (Q \cdot K_i)
```

| Address | Raw score | Scaled score | Softmax weight |
|---|---:|---:|---:|
| 0 | 6 | 192 | ≈ 1.6 × 10⁻²⁸ |
| 1 | 4 | 128 | ≈ 2.6 × 10⁻⁵⁶ |
| **2** | **8** | **256** | **≈ 1** |
| 3 | 6 | 192 | ≈ 1.6 × 10⁻²⁸ |
| 4 | 4 | 128 | ≈ 2.6 × 10⁻⁵⁶ |

Even the closest competitor trails by 64 points. Softmax gives it
just $e^{-64}$ times the weight of the winner.

Attention then computes a weighted sum of all the instruction vectors.
Here are the five we care about. The other 251 addresses hold `INVALID`.

```text
instruction =
    0.000... × PUSH 5
  + 0.000... × PUSH 3
  + 1.000... × ADD
  + 0.000... × OUT
  + 0.000... × HALT
  + ...
```

The result is almost exactly the binary encoding of `ADD`.

Each instruction vector has 13 bits for the opcode, with just one switched
on, and eight bits for the operand. We pass each of those 21 values through
a small ReLU circuit that restores exact binary values.

```math
\operatorname{snap}(x) = \operatorname{ReLU}(2x - 0.5) - \operatorname{ReLU}(2x - 1.5)
```

Anything at or below `0.25` becomes exactly `0`. Anything at or above
`0.75` becomes exactly `1`. That gives us plenty of room for the tiny
contributions from the other instructions.

## 5. This is literally our implementation

Here's the whole [instruction fetch in PyTorch](../src/neural_vm/neural_cpu.py#L45-L50).

```python
def forward(self, state: torch.Tensor, program: torch.Tensor) -> torch.Tensor:
    query = F.linear(state, self.query, self.bias)
    keys = F.linear(program, self.key, self.bias)
    values = F.linear(program, self.value)
    scores = query @ keys.T * self.scale
    return torch.softmax(scores, dim=-1) @ values
```

The first line picks the PC bits out of the machine state. The next two
split each program token into its address and its instruction. The last
two score the addresses and mix the instruction vectors.

We constructed the projection matrices by hand. No training was necessary.

## 6. How does it fetch the *next* instruction?

Attention retrieves the instruction at the **current** program counter.
The feed-forward network executes it and calculates the **next** program
counter. We feed the resulting machine state straight back into the CPU.

```text
       ┌─────────────────────────────┐
       │        Machine state        │◄─────┐
       │   PC, stack, memory, flags  │      │
       └──────────────┬──────────────┘      │
                      │                     │
                      ▼                     │
              ┌───────────────┐             │
              │   Attention   │◄── Program  │
              │     Fetch     │             │
              └───────┬───────┘             │
                      │                     │
                  Instruction               │
                      │                     │
                      ▼                     │
              ┌───────────────┐             │
              │ Feed-forward  │             │
              │    Execute    │             │
              └───────┬───────┘             │
                      │                     │
                  New state ────────────────┘
```

Here's our entire program running, one forward pass per line.

```text
PC = 0    PUSH 5    stack = [5]       PC → 1
PC = 1    PUSH 3    stack = [5, 3]    PC → 2
PC = 2    ADD       stack = [8]       PC → 3
PC = 3    OUT       stack = []        PC → 4    output = 8
PC = 4    HALT                        Stop
```

Now imagine replacing `HALT` with `JMP 0`. The execution circuit writes
`0` into the PC. On the next pass, the very same attention head fetches
`PUSH 5` again. We've built a loop that outputs `8` forever.

With `JZ`, the CPU can also pop a value from the stack and jump only
when that value is zero. That's conditional execution.

## 7. Does our current Linux model still do this?

Conceptually, yes. The implementation evolved considerably for performance.

| Experiment | Instruction fetch mechanism |
|---|---|
| [Goal 002](experiments/002-neural-cpu.md) | Softmax cross-attention over program tokens |
| [Goal 003](experiments/003-program-specialization.md) | Softmax attention with the program embedded into frozen weights |
| [Goal 008](experiments/008-fused-cpu.md) | Factorized, exact address selection over frozen instruction tensors, with a sparse execution path and caching |
| [Goal 015](experiments/015-browser.md) | The same optimized lookup compiled to WebAssembly for the browser |

Scanning the entire Linux program with softmax for every single instruction
would be prohibitively expensive. Our current runtime splits the address
bits into two groups. One selects a row, the other a column. Their
intersection gives us exactly one instruction. The [fused implementation](../src/neural_vm/fused.cpp#L105-L142)
skips the zero entries and caches instructions it has already unpacked.

Qwen has its own attention for language. When Qwen asks Linux to run a
command, the neural CPU handles instruction fetch inside the guest.

---

What I find particularly fascinating about this experiment is that we can
give familiar transformer components very concrete jobs.

- **Attention** retrieves instructions.
- **Feed-forward layers** implement arithmetic and logic.
- **Frozen weights** store the program and execution rules once we've
  compiled the program into the model.
- **Recurrent activations** hold mutable machine state.
- **Repeated forward passes** provide the clock.

And suddenly, a neural network starts looking remarkably like a computer.
