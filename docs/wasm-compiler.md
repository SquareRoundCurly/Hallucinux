# How a Wasm program becomes neural network weights

I compiled a little WebAssembly program into a PyTorch model. I gave it
`6` and `7`. It printed `r=42`.

Then I changed **one weight**.

```python
model.fetch.program_weight[37, 6] = 0
```

It printed `R=42`.

The multiplication still worked. The loop that printed the decimal
digits still worked. I'd found the lowercase `r` in a neural network.

How did I know where to look?

```text
stdout.wasm         41 f2 00 10 00
      │                    │
      ▼                    ▼
Parsed Wasm         i32.const 114, call 0
      │                    │
      ▼                    ▼
Lowered program     6: CONST 114    7: OUT
      │                    │
      ▼                    ▼
Frozen weights      column 6, row 37 holds the bit we'll change
```

## 1. Start with a real program

The [source](../examples/wasm/stdout.wat) is written in WebAssembly's
text format, usually called WAT. Here's the body of `main`.

```wat
(local.set $product (i32.mul (local.get $a) (local.get $b)))
(call $putchar (i32.const 114))
(call $putchar (i32.const 61))
(call $two_digits (local.get $product))
(call $putchar (i32.const 10))
local.get $product
```

The first line multiplies two arguments. The next four calls print
`r` (114), `=` (61), the two decimal digits and a newline (10). The last
line returns the product as an integer. The little formatting routine
expects a product between 0 and 99.

Our compiler starts with the [assembled binary](../examples/wasm/stdout.wasm).
It's 233 bytes long. Here are the five bytes responsible for printing
that first letter.

```text
41  f2 00  10  00
│   │      │   └── function 0, the imported env.putchar
│   │      └────── call
│   └───────────── 114, encoded as a signed variable-length integer
└───────────────── i32.const
```

The [binary reader](../src/neural_vm/wasm_binary.py#L225-L269) reads the
module's sections, function signatures, imports, exports and bodies.
The [validator](../src/neural_vm/wasm_compiler.py#L60-L203) follows the
stack through each function. For example, `i32.mul` consumes two integers
and leaves one. Give it only one and compilation fails before we build
a single weight.

## 2. Give every instruction an address

Wasm has functions, loops and named blocks in the source. Our first
Wasm CPU understands a flat list of simpler operations. Translating one
into the other is called **lowering**.

Here's what [the compiler](../src/neural_vm/wasm_compiler.py#L277-L408)
produces for the start of `main`. The program counter (PC) addresses
these operations. For example, the `41` byte above is at offset 120 in
the binary. The operation it becomes is at PC 6.

| PC | Operation | What happens with inputs 6 and 7 |
|---:|---|---|
| 0–1 | `CONST 0`, `LOCAL_SET 2` | Initialize the local variable `$product` |
| 2 | `LOCAL_GET 0` | Push the first argument, 6 |
| 3 | `LOCAL_GET 1` | Push the second argument, 7 |
| 4 | `MUL` | Pop both numbers and push 42 |
| 5 | `LOCAL_SET 2` | Save 42 in `$product` |
| **6** | **`CONST 114`** | **Push the character code for `r`** |
| 7 | `OUT` | Pop it and emit its low eight bits |
| 8–9 | `CONST 61`, `OUT` | Emit `=` |

That's where the **6** in `[37, 6]` came from.

What happened to the function calls? This compiler recognizes the
special import `env.putchar` and emits `OUT`. For our own functions, it
copies the helper's instructions into the caller and assigns its
parameters and locals their own slots. This is called **inlining**.
This small compiler rejects recursive calls because it would have to
keep copying the same function into itself.

The compiler can also work out *where* a loop jumps without knowing
*how many times* it will run. Here's the decimal conversion loop inside
`$two_digits`.

```text
PC 14–16    Is the remaining number less than 10?
PC 17       JZ 19      If false, go subtract another ten.
PC 18       JMP 28     If true, go print the digits.
PC 19–26    Subtract 10 and increment the tens counter.
PC 27       JMP 14     Try again.
```

With `42`, the remainder goes `42 → 32 → 22 → 12 → 2`. The tens
counter is now `4`. The guest adds 48 to each digit to get the character
codes for `4` and `2`. All the host has to do is collect the bytes.

## 3. Turn the program into a matrix

So far we have a fairly ordinary compiler. Now we take that list of
instructions and turn it into the **value projection of an attention head**.

The [current small Wasm CPU](../src/neural_vm/wasm_types.py#L8-L48) has
a 10-bit program counter, enough for 1,024 instruction addresses. Each
address gets one column in a matrix called `fetch.program_weight`.

| Rows | Meaning | At column 6 |
|---|---|---|
| 0–31 | One switch for each operation | Row 1 is on for `CONST` |
| 32–63 | The 32 bits of the instruction's operand, least significant first | The bits of 114 |

That's a **64 × 1,024** matrix. This program uses 44 columns. Unused
columns select `INVALID`. The [original experiment](experiments/004-wasm-functions-stdout.md)
had 22 operation rows. Adding [memory instructions](experiments/005-wasm-linear-memory.md)
brought that count to 32.

Let's zoom in on column 6. The low eight bits of 114 are enough to
explain the whole trick.

```text
Matrix row       32  33  34  35  36  37  38  39
Bit value         1   2   4   8  16  32  64 128
                                      ▼
r = 114           0   1   0   0   1   1   1   0
R =  82           0   1   0   0   1   0   1   0
```

The letters differ by 32. That's bit 5, counting from zero. The
operand starts at row 32, so the bit we want lives at **row 32 + 5 = 37**.

Here's how the [compiler writes each column](../src/neural_vm/wasm_neural.py#L399-L429).

```python
values[Op.INVALID, address] = 0
values[code, address] = 1
values[OPCODE_COUNT:, address] = torch.tensor(
    _bits(instruction.immediate, WORD_BITS), dtype=torch.float64
)
```

During execution, [attention fetches the instruction](instruction-fetch.md).
The address weights turn the ten PC bits $p$ into 1,024 scores.
Softmax gives almost all the weight to the matching column.

```math
\underbrace{W_{\mathrm{program}}}_{64\times 1024}
\;\underbrace{\operatorname{softmax}(W_{\mathrm{address}}p+b)}_{1024\times 1}
= \underbrace{\text{instruction}}_{64\times 1}
```

At PC 6, the network reads column 6. A small ReLU circuit restores
the near-binary values to exact bits. The CPU now sees `CONST 114`.

## 4. Where does the multiplication live?

Column 4 tells the CPU to multiply. A second set of weights implements
the arithmetic. Every `MUL` in the program shares that same circuit.

Remember long multiplication? In binary, every digit of the multiplier
is either zero or one. That makes each partial product a row of AND gates.

```text
       0110     6
     × 0111     7
     ──────
     000110     6 × 1
     001100     6 × 2
   + 011000     6 × 4
     ──────
     101010     42
```

For binary inputs, a single neuron with weights `[1, 1]` and bias `-1`
implements AND.

```math
\operatorname{AND}(a,b) = \operatorname{ReLU}(a+b-1)
```

The [multiplier](../src/neural_vm/wasm_neural.py#L72-L107) builds the
shifted rows and adds them in pairs until one result remains. It keeps
the low 32 bits, just as Wasm's `i32.mul` requires.

The [circuit compiler](../src/neural_vm/circuit.py#L103-L147) groups
gates that can run at the same time into layers. Each gate's incoming
connections become a row of a sparse weight matrix. A second matrix
places its result where later layers can use it.

```math
x_{\ell+1} = x_\ell + W_{\mathrm{out}}\operatorname{ReLU}(W_{\mathrm{in}}x_\ell+b)
```

The opcode switches select which results go into the next
[machine state](memory.md). At PC 4 the product replaces the two
arguments on the stack, and the PC advances to 5.

This example has **70 feed-forward layers per instruction** and **zero
trainable coefficients**. We calculate the weights directly. The inputs
`6` and `7` arrive later, when we run the model.

## 5. Try changing the letter

From the repository root, run this in the [project environment](../README.md#how-to-run-it).
It compiles the checked-in binary and edits just the in-memory model.

```sh
./scripts/uv run --locked python - <<'PY'
from pathlib import Path

from neural_vm.wasm_compiler import compile_wasm
from neural_vm.wasm_execution import run_wasm
from neural_vm.wasm_neural import compile_model

program = compile_wasm(Path("examples/wasm/stdout.wasm").read_bytes())
model = compile_model(program)
weights = model.fetch.program_weight
assert weights.shape == (64, 1024) and weights[37, 6] == 1

def demo():
    for args in [(6, 7), (3, 4)]:
        result = run_wasm(model, args)
        print(args, repr(result["stdout_text"]), result["return_value"], result["steps"])

demo()
weights[37, 6] = 0
demo()
PY
```

The last two columns are the integer return value and the number of
neural CPU steps.

```text
(6, 7) 'r=42\n' 42 87
(3, 4) 'r=12\n' 12 48
(6, 7) 'R=42\n' 42 87
(3, 4) 'R=12\n' 12 48
```

I also tried it the other way round. I changed `i32.const 114` to
`i32.const 82` in a copy of the WAT, assembled it and compiled both
versions. I compared all 214 tensors in the two models.
**The only difference was `fetch.program_weight[37, 6]`.**

The [saved checkpoint](../src/neural_vm/wasm_neural.py#L500-L526)
contains the fetch weights, the transition layers and the entry point's
metadata. The [runner](../src/neural_vm/wasm_execution.py#L45-L81)
feeds each output state back into the model. We even [test it in a fresh
process after removing the Wasm file](../tests/test_wasm_execution.py#L65-L110).

## 6. How did we get from this to Linux?

Inlining every function into its caller gets expensive quickly. And our
tiny CPU runs out of program addresses at 1,024. The [MicroPython-enabled
Linux build](experiments/014-results.md#what-changed-in-linux) needs
805,379 lowered instructions.

| | Small Wasm compiler | Linux compiler |
|---|---|---|
| Compilation unit | One exported function and its inlined helpers | All 4,864 defined functions and 17 imports |
| Function calls | Copy the helper's instructions into the caller | Keep each function once and use call frames |
| Instruction fetch | Softmax over 1,024 columns | Exact row and column selection over packed weights |
| Output | `env.putchar` becomes `OUT` | The guest suspends for host services such as console I/O |

The [Linux compiler](../src/neural_vm/kernel_compiler.py#L516-L537)
keeps function boundaries and types. Its [weight builder](../src/neural_vm/kernel_neural.py#L947-L1001)
turns instructions, function signatures and branch targets into frozen
tables. Separate circuits implement the operations. The initial data
becomes the starting image for [mutable guest memory](memory.md).
That's where the BusyBox and MicroPython executables start out. Once
Linux boots, it can launch them as guest processes.

You can still find individual instructions in those weights. In the
Goal 014 Linux checkpoint, address 80,315 holds `i32.const 42`. Its
[packed representation](../src/neural_vm/kernel_packed_table.py#L33-L62)
uses six numbers.

```text
  31       42         0          0       0       0
  │        └────┬─────┘          └───────┬───────┘
  opcode    low and high             control
  ID        halves of 42             metadata
```

Here `31` is the ID assigned to `i32.const` in this particular module.
We can locate that instruction just as precisely as we located the
lowercase `r`. Whether the CPU ever reaches it depends on the running
program.
