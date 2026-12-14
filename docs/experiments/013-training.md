# Training Qwen to keep computing

[Goal 013](../goals/013-autonomous-internal-computation.md) continues the
[Goal 012 fit](012-training.md). For inference alone, follow the
[model restore instructions](../../models/goal-013/README.md).

## What runs inside a turn

The gate chooses between the original Qwen decoder and a LoRA adapter on
the same frozen Qwen weights. It sees the most recent request and two
history flags. The workspace decoder sees the whole conversation. It can
answer or emit a `linux` frame and one command. The graft executes the
command in the frozen neural Linux guest, appends the console text as a
tool message and asks Qwen again. This repeats until Qwen answers or
a limit fires. No prompt parser decides which command to issue. No host
shell evaluates an expression.

The loop is explicit in [GraftedLinux.turn](../../src/neural_vm/graft.py).
The computation uses repeated model calls with textual feedback. The
decoder still has a 1,024-token context and generates at most 48 tokens
per message. Qwen allows sixteen guest calls and then one last chance
to answer. An overlong history can exhaust the context earlier.
A command has a separate default budget of 30 million guest transitions.
The [chat CLI](../../scripts/chat_graft.py) sends diagnostics to standard
error and prints the final answer on standard output. Add `--trace` to
inspect commands, actual results and timing. Tool messages stay in context.

## Data

The [new teacher](../../src/neural_vm/graft_computation.py) generates
24,000 synthetic chats. Four thousand pairs share a prompt and differ in
an observation. The right next move can be to stop, try another file,
take a different branch or report a verification failure. Depth varies
from one to sixteen calls. Twenty-nine examples in the training pool
use all sixteen. The teacher exercises integer addition, subtraction,
multiplication and greater-than comparisons. We checked the escaped
BusyBox operators, negative values and missing-file output on a real
guest before fitting.

Training includes following file paths, falling back after a failed read,
doing arithmetic and verifying writes. It combines these skills in pairs.
Two test tasks require a new combination of three skills. One starts with
a missing file, the other with an indirect file reference. Both continue
through arithmetic, a write and a readback. The evaluator audits held-out
prompts, file prefixes, control operands in either order and the
five-command sequence against the training files.

The [mixture](../../scripts/mix_graft_computation.py) adds the 8,000
Goal 012 follow-up chats and 6,000 Goal 010 file examples. The resulting
38,000 chats form a sampling pool. The run used 12,500 distinct chats,
including ten sixteen-call examples, with 1,933,459 input tokens and
386,525 assistant targets. Training and validation use synthetic
observations throughout.

## Fit on the laptop

First follow [Goal 012](012-training.md#reproduce-the-fits) through
`trial2`. That produces the pinned Qwen base, the parent workspace
adapter and the two earlier corpora. The following commands assume
fresh output paths and the same CUDA Python environment.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=artifacts/unkernel/cuda-env/bin/python
root=artifacts/goal013
"$py" scripts/generate_graft_computation.py --out "$root/computation"
"$py" scripts/mix_graft_computation.py --out "$root/mix"
"$py" scripts/train_graft.py --qwen --device cuda --out "$root/trial1" \
  --data "$root/mix" --init-from artifacts/goal012/trial2 \
  --bucket-batches 40 --steps 2500 --batch-size 5 --lr 0.00020 --seed 13015
"$py" scripts/train_graft_qwen_router.py --computation "$root/mix" \
  --contrasts --seed 13016 --out "$root/gate1"
"$py" scripts/calibrate_graft_qwen_router.py --computation \
  --gate "$root/gate1" --out "$root/gate2"
"$py" scripts/package_graft_router.py --qwen --workspace "$root/trial1" \
  --gate "$root/gate2" --mode gated --out "$root/gated1"
```

The rank-16 LoRA updates 2,457,600 parameters in the upper 16 layers.
The 494,032,768 pretrained parameters and the FP64 guest stayed frozen.
On the RTX 5070 Laptop GPU, the optimizer run took 162.5 seconds and
peak allocated CUDA memory was 4.27 GiB. With the preceding messages
supplied, validation gave 37,379 correct token predictions out of 37,431
on 1,216 chats. This metric includes easy tokens such as repeated parts
of commands.

The CPU router trained for three epochs on 89,301 examples. Development
calibration reduced the workspace logit by 7.51427. The 132 ordinary and
93 workspace inputs include the earlier skills and new development tasks.
The original shopping regression is excluded. We selected one fit before
running the test split and preserved the [package identity](../../models/goal-013/selected/bundle.json).
Use the archived adapter for exact reproduction. Refitting can change
floating-point results.

## Reproduce the comparison

Use the CPU for both sides. Set `model` to the restored bundle path if
using the archived weights. The corpus flags below audit the training
data. They can be omitted for an inference-only checkout. The evaluator
requires a new output file on every run.

```sh
model="$root/gated1/linux-0.5b.nvm"
adapter=models/goal-013/selected/adapter.pt
out="$root/recheck"
mkdir -p "$out"
"$py" scripts/compare_graft_computation.py --split test --device cpu \
  --adapter "$adapter" --output "$out/controls.json"
"$py" scripts/evaluate_graft_computation.py --split test --device cpu \
  --bundle "$model" --live --training "$root/mix/train.jsonl" \
  --training artifacts/goal012/reasoning/train.jsonl --output "$out/live.json"
"$py" scripts/compare_graft_computation.py --live "$out/live.json" \
  --controls "$out/controls.json" --output "$out/comparison.json"
"$py" scripts/compare_graft_computation.py --split test --device cpu \
  --adapter "$adapter" --direct-tokens 192 --output "$out/long-controls.json"
"$py" scripts/compare_graft_computation.py --live "$out/live.json" \
  --controls "$out/long-controls.json" --output "$out/long-comparison.json"
```

The comparison keeps the original response-format score in `summary`
and the final-integer score in `numeric_summary`. The latter also
accepts complete equations, boxed results and sentences ending in the correct integer.
The extended run changes only the single-response limit for the two
direct-answer conditions. The execution-disabled condition uses the
same system message and per-message budget as the live run throughout.

To recheck both comparisons from the saved evidence without loading
Qwen or executing Linux, run the archived comparison test.

```sh
.venv/bin/python -m pytest -q tests/test_graft_computation_controls.py -k archived
```

The recorded live run used six concurrent CPU workers. Each selected
a consecutive range with `--start` and `--count`. The start/count pairs
were 0/9, 9/4, 13/3, 16/2, 18/1 and 19/1. To combine those separate
reports, use `evaluate_graft_computation.py --split test --merge` followed
by all six filenames and `--output` with a fresh path. The merger checks
coverage, identities, console records and scores. The serial command above
exercises the same tasks.

## Additional checks

```sh
"$py" scripts/evaluate_graft_interference.py --bundle "$model" \
  --output "$out/interference.json"
"$py" scripts/evaluate_graft_shopping.py --device cpu --bundle "$model" \
  --output "$out/shopping.json"
"$py" scripts/evaluate_graft_skills.py --qwen --live --device cpu \
  --bundle "$model" --split test --output "$out/skills-live.json"
"$py" scripts/evaluate_graft_computation.py --device cuda --split test \
  --adapter "$adapter" --output "$out/prefixes.json"
"$py" scripts/evaluate_graft_verification.py --device cuda --split test \
  --adapter "$adapter" --output "$out/verification.json"
"$py" scripts/evaluate_graft_reasoning.py --device cuda --split test \
  --adapter "$adapter" --output "$out/reasoning.json"
"$py" scripts/evaluate_graft_skills.py --qwen --candidate-only --device cuda \
  --split test --adapter "$adapter" --output "$out/skills.json"
"$py" scripts/evaluate_graft_chat.py --qwen --device cuda --split test \
  --bundle "$model" --output "$out/chat.json"
```

The first three checks use real guests. The final five evaluate the decoder
without guest execution. The [interference test](../../scripts/evaluate_graft_interference.py)
repeats the first held-out verification pair with real files. In the
second guest an independent test writer changes one digit after Qwen's
third command. The write and its reply stay outside the chat. Each new
observation still comes from Linux.
