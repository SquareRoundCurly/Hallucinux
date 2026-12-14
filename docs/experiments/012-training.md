# Goal 012 training and evaluation

The [goal](../goals/012-reasoning-capable-embedded-workspace.md) starts
from a [fixed regression conversation](../../examples/graft/goal-012-shopping.json).
The fixture preserves the original 11 user messages and the old answers.
Only user messages enter the live evaluation. Every new command, observation
and answer comes from that run. Each blind file check restores a separate
copy of the saved guest.

## Frozen inputs

The first candidate uses
[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775).
The [four pinned inputs](../../src/neural_vm/graft_qwen_pins.py) include
the tokenizer, configs and 494,032,768 frozen BF16 parameters. We implemented
the decoder in the same PyTorch code as the [135M control](009-base-model.md).
The [Qwen configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json)
uses 24 layers, width 896, 14 query heads and two key/value heads. The
decoder includes the frozen QKV biases. Rotary positions start at zero on
each generation. A private key/value cache reuses the causal prefix for
one answer, then expires. The context limit remains 1,024 tokens.

The bundle holds one backbone, one trained LoRA, an optional learned gate
and the unchanged Goal 008 Linux weights. The gate can select the original
language model or the workspace adapter. Both see full history. The
decoder emits either an answer or a complete command frame. Python transports
these frames and the guest observations. Qwen has a budget of four calls
per turn to allow a read, write and verification read. The 135M default
remains two. The language model runs in BF16 on CUDA or FP32 on CPU.
The embedded Linux CPU always runs in FP64.

## Reproduce the fits

Start with the [Goal 009 environment and guest](009-grafted-linux.md#reproduce-the-experiment),
steps 1–3. Follow the Python setup in step 3 and use the Qwen download
below. No pretrained 135M files are needed for Qwen. The experiment
laptop already has this Python environment and a clean shell snapshot.
Use new output directories when repeating the fits.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=artifacts/unkernel/cuda-env/bin/python
root=artifacts/goal012
"$py" scripts/prepare_graft.py --qwen
"$py" scripts/prepare_graft.py --qwen --check
"$py" scripts/generate_graft_reasoning.py --out "$root/reasoning"
"$py" scripts/generate_graft_followups.py --out "$root/followups"
"$py" scripts/train_graft.py --qwen --device cuda --out "$root/trial1" \
  --bucket-batches 40 --data "$root/reasoning" --seed 12012 \
  --batch-size 6 --steps 1600 --lr 0.00035
"$py" scripts/train_graft.py --qwen --device cuda --out "$root/trial2" \
  --bucket-batches 40 --init-from "$root/trial1" --data "$root/followups" \
  --seed 12013 --batch-size 5 --steps 840 --lr 0.00016
```

The [initial generator](../../src/neural_vm/graft_reasoning.py) produces
24,000 training conversations, including challenges, multiline answers,
failed checks, positions from both ends, counts, membership, joining,
replacement and deletion. The [second stage](../../src/neural_vm/graft_followups.py)
adds unfamiliar words, questions after interrupted edits and pairs in
which the file may have gained an extra line. It produces 8,000 conversations.
Both generators exclude the regression prompts and four shopping items.
The path convention `/tmp/shopping` is shared with training. The familiar
regression is a development check. New paths test transfer.

The fits sample 9,600 and 4,200 conversations respectively. Each uses
rank 16 on the combined QKV, attention output and MLP down projections in
the final 16 layers. Only assistant text and termination tokens contribute
to the language loss. The second fit starts from the first adapter with
a new optimizer schedule. The observations during training are synthetic.
We check the frozen tensors and VM identity before and after each fit.

## Measure ordinary conversation and guest behavior separately

The [conversation controls](../../scripts/evaluate_graft_chat.py) compare
ordinary answers and unwanted calls with an unadapted Qwen decoder on
the same prompts. The [development workflow evaluator](../../scripts/evaluate_graft_reasoning.py)
can generate individual messages from correct prefixes. In live mode,
it runs the model's own commands, feeds back actual guest bytes and
checks the files after independent restores. The paired challenges use
identical chat histories. In one guest an evaluator appends an item outside
the chat, so the correct answer changes. The setup commands do not count
as learned actions.

## Fit and calibrate the gate

Train the [router](../../scripts/train_graft_qwen_router.py) on the CPU.
It sees the current user message and two bits indicating earlier chat and
guest use. As in Goal 011, it uses frozen subword embeddings, a convolution
and a small classifier. The Qwen variant has 151,620 learned parameters
and two active outputs. The ordinary branch shares the frozen weights,
including the attention biases.

```sh
"$py" scripts/train_graft_qwen_router.py --out "$root/gate1"
"$py" scripts/train_graft_qwen_router.py --contrasts --out "$root/gate2"
"$py" scripts/calibrate_graft_qwen_router.py --gate "$root/gate2" --out "$root/gate3"
for i in 1 2 3
do
  "$py" scripts/package_graft_router.py --qwen --mode gated \
    --workspace "$root/trial2" --gate "$root/gate$i" --out "$root/gated$i"
done
```

Gate 2 adds examples contrasting questions about supplied information
or shell syntax with requests to consult the guest. The
[calibration step](../../scripts/calibrate_graft_qwen_router.py) fits a
single bias on development examples. We excluded the shopping prompts
and used 100 ordinary and 11 workspace requests. With the second gate's
weights, the two ranges of scores were separate. We moved the decision
threshold to the midpoint of the gap, reducing the workspace logit by
2.82713. The value is stored in the learned weights. Neither a prompt
matcher nor a command lookup runs at inference time.

## Evaluate

Choose fresh output paths. The original conversation can help development.
Keep transfer tests separate until the model is selected. The commands
below assume the environment variables from the training section.

```sh
model="$root/gated3/linux-0.5b.nvm"
adapter="$root/gated3/adapter.pt"
out="$root/recheck"
mkdir -p "$out"
"$py" scripts/evaluate_graft_reasoning.py --pretrained --split dev \
  --device cpu --output "$out/base-dev.json"
"$py" scripts/evaluate_graft_reasoning.py --adapter "$adapter" --split dev \
  --device cpu --output "$out/dev.json"
"$py" scripts/evaluate_graft_shopping.py --bundle "$model" --device cpu \
  --output "$out/shopping.json"
"$py" scripts/evaluate_graft_reasoning.py --bundle "$model" --live --device cpu \
  --training "$root/reasoning/train.jsonl" --training "$root/followups/train.jsonl" \
  --split test --output "$out/live.json"
"$py" scripts/evaluate_graft_chat.py --qwen --bundle "$model" --device cuda \
  --split test --output "$out/chat.json"
"$py" scripts/evaluate_graft_answers.py --adapter "$adapter" --device cuda \
  --split test --output "$out/answers.json"
"$py" scripts/evaluate_graft_skills.py --qwen --adapter "$adapter" --candidate-only \
  --device cuda --split test --output "$out/legacy.json"
```

For the recorded live transfer runs, each of four processes selected one
workflow with `--start i --count 1` and a distinct output file. Use
`--start 0` for the first workflow. For comparison with the original
regression, substitute the preserved Goal 011 `expert5` bundle in the
shopping command. Its nonzero exit indicates a failed regression.
The [answer probes](../../scripts/evaluate_graft_answers.py) generate the
last answer given a synthetic history through the final tool response.
Only the two live evaluators execute guest commands.
