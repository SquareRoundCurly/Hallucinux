# Goal 011 training and inference

## What runs inside the graft

The local bundle contains the original SmolLM2-135M-Instruct tensors,
the exact Goal 008 kernel weights and one adapter payload. The ready
console snapshot still lives outside the weights. Every session has its
own mutable guest state and transient conversation. An empty-chat restore
can use files, but has no transcript from which to retrieve a name.

| Architecture | Inference |
|---|---|
| Shared | One mixed LoRA processes the entire prefix for every assistant message. |
| Gated | A trained classifier turns that same LoRA on or selects the pretrained decoder. |
| Experts | The classifier selects the pretrained decoder, a recall LoRA or a workspace LoRA. |

In routed bundles, all three views alias the pretrained tensors. Their
low-rank tensors are private. The [router](../../src/neural_vm/graft_router.py)
reads frozen embeddings of the current user message, plus two bits for
earlier history and earlier tool use. A projection, temporal convolution,
pooling and a two-layer classifier choose among four outputs. The two
workspace outputs differ in whether to attend to all messages or just the
latest exchange. Both retain **every** command and observation in the
current turn. The same user input produces the same decision after a
guest reply. The gated control uses the mixed adapter for both recall
and workspace decisions. There is no per-session module switching.

The router cannot emit commands. The selected autoregressive decoder must
produce the literal `linux` header, newline and command. The existing
transport accepts a well-formed frame from any branch, subject to the
turn limit. The ordinary-call metric therefore detects unwanted calls
even from the pretrained branch. No prompt pattern or known path is
consulted during inference. Neither the gate nor a turn boundary can
enforce the correct target. Any bad generated command may modify the
guest. Use disposable snapshots.

The [mixture builder](../../scripts/generate_graft_mixture.py) uses the
paths in **gold training answers** to identify requests that stand alone.
It leaves references that require earlier messages in their full chats.
The gate also gets these training labels. Validation excludes matching
training utterances for this classifier. Generated commands, outcomes and
future observations are unavailable as classifier inputs. The
[training audit](011-training-audit.md) distinguishes identical histories,
reused generic follow-ups and genuinely new paths.

## Training

Use the pinned environment, Goal 008 compact model and ready snapshot,
Goal 009 pretrained files and Goal 010 expanded data and anchors. Keep
each output directory new. See [workflow data](011-workflows.md) and
[recall data](011-conversational-memory.md) for regeneration of
`workflows`, `workflows2`, `context` and `context2`. Commands run from
the repository root, with the CUDA-capable Python also used for the CPU
tokenizer and safetensors loader.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=artifacts/unkernel/cuda-env/bin/python
root=artifacts/goal011
"$py" scripts/generate_graft_mixture.py --shared --out "$root/shared"
"$py" scripts/generate_graft_mixture.py --out "$root/tool"
"$py" scripts/generate_graft_mixture.py --out "$root/tool2" \
  --workflows "$root/workflows2" --context "$root/context2" \
  --standalone-interruptions --seed 1115 --single 0.76 \
  --count 96000 --validation-count 1024

fit_workspace_adapter() {
    trial=$1
    corpus=$2
    shift 2
    "$py" scripts/train_graft.py --adapter-only --device cuda \
      --out "$root/trials/$trial" --data "$root/$corpus" \
      --seed 11011 --rank 16 --layers 16 --bucket-batches 32 "$@"
}
fit_workspace_adapter memory1 context --steps 4000 --batch-size 16 --lr 0.0004
fit_workspace_adapter shared1 shared --steps 9000 --batch-size 8 --lr 0.00032
fit_workspace_adapter tool1 tool --steps 6000 --batch-size 8 --lr 0.00032
fit_workspace_adapter memory2 context2 --steps 8000 --batch-size 16 \
  --lr 0.00032 --last-reply
fit_workspace_adapter tool2 tool2 --steps 9000 --batch-size 8 \
  --lr 0.00032 --separate-spaces
```

The first two workspace corpora share 80,000 draws from the same pools.
The mixed version adds 40,000 ordinary and memory chats. The fits sample
60% of each shuffled corpus, giving comparable expected workspace exposure.
The recall trial with `--last-reply` trains the final answer and terminator
only. Earlier messages remain visible. In the first tool trial, ticket
questions appeared in the middle of training dialogues but could be
isolated at inference. The second tool corpus also presents those requests
alone. It has 1,871 no-tool training rows and 20 in validation.

Another failure involved moving words from prose to paths. With the
pretrained tokenizer, a leading space and the word `camping` form one
token. After a slash the same letters use two tokens. The second tool
trial isolates whitespace uniformly before BPE across roles. It keeps
the same vocabulary, output projection and byte decoder. No path or
command is special. The base, recall and router inputs retain the original
tokenization. This trial changes both data diversity and tokenization,
so it cannot isolate the effect of either change.

## Gate trials

```sh
fit_chat_router() {
    trial=$1
    shift
    "$py" scripts/train_graft_router.py --epochs 2 --out "$root/$trial" "$@"
}
fit_chat_router gate2
fit_chat_router gate3 --contrasts
fit_chat_router gate4 --contrasts --history-pairs --context "$root/context2"
fit_chat_router gate5 --contrasts --history-pairs --context "$root/context2" \
  --digressions
fit_chat_router gate6 --contrasts --history-pairs --context "$root/context2" \
  --digressions --balanced-history
```

Gate 1 was a discarded five-label prototype with an unused class. The
four-label runs began with gate 2. Contrasts pair mental arithmetic with
shell requests and distinguish explanations from file operations. History
pairs show the same recall question with and without a remembered exchange.
Digressions add ordinary topics and references to earlier outputs.
Balancing changes the frequency of history flags in training.

## Packaging and evaluation

```sh
package_chat_trial() {
    trial=$1
    shift
    "$py" scripts/package_graft_router.py --out "$root/candidates/$trial" "$@"
}
package_chat_trial shared1 --mode shared --workspace "$root/trials/shared1"
package_chat_trial gated2 --mode gated --workspace "$root/trials/shared1" \
  --gate "$root/gate3"
package_chat_trial expert1 --mode experts --workspace "$root/trials/tool1" \
  --gate "$root/gate3" --context "$root/trials/memory1"
```

Each output has `adapter.pt`, `linux-135m.nvm` and `bundle.json`. The
packager checks each fit against its digest and immutable model identities.
The adapter in the bundle must match the offline file byte for byte.
Use [ordinary conversation controls](011-chat.md),
[workspace scenarios](011-scenarios.md), [the demonstration](011-shopping-list.md)
and [warm timing checks](011-warm-latency.md). Greedy scores on gold
prefixes cannot substitute for executing the model against the actual guest.

Gate 7 uses the Gate 6 data and increases the gradient on the two
structural features relative to the 288 lexical features. It trains for
one epoch and folds that scale into the first classifier matrix for
inference. The trainer checks the validation counts again after folding.

```sh
"$py" scripts/train_graft_router.py --epochs 1 --out "$root/gate7" \
  --contrasts --history-pairs --context "$root/context2" \
  --digressions --balanced-history --history-scale 24
package_chat_trial gated3 --mode gated --workspace "$root/trials/shared1" \
  --gate "$root/gate7"
```

## Revised experts

`expert1b` checks recall with gate 7 and the first workspace head.
`expert2` uses that gate and the revised workspace head. The last trial
continues the second recall adapter with a fresh optimizer and a smaller
learning rate on the [extra recall mix](011-conversational-memory.md#optional-memory3-continuation).
An attempt to start it alongside the full workspace fit ran out of CUDA
memory while loading the backbone. No checkpoint was produced. Use
sequential training jobs on this 8 GB GPU.

```sh
package_chat_trial expert1b --mode experts --workspace "$root/trials/tool1" \
  --gate "$root/gate7" --context "$root/trials/memory2"
package_chat_trial expert2 --mode experts --workspace "$root/trials/tool2" \
  --gate "$root/gate7" --context "$root/trials/memory2"
"$py" scripts/train_graft.py --adapter-only --device cuda \
  --data "$root/context3" --out "$root/trials/memory3b" \
  --rank 16 --layers 16 --seed 11013 --steps 1500 --batch-size 16 \
  --bucket-batches 32 --lr 0.000085 --last-reply --init-from "$root/trials/memory2"
package_chat_trial expert3 --mode experts --workspace "$root/trials/tool2" \
  --gate "$root/gate7" --context "$root/trials/memory3b"
```

## Arithmetic repair

The second tool fit passed all 169 development workflow messages but
generated a file write on each of eight shell arithmetic paraphrases.
These offline errors failed the regression check. The repair mixes 3,600
additional additive shell requests with 10,800 sampled file and interruption
chats and starts a fresh optimizer from the second tool head. The additional
sums omit every operand ending in seven, reserving the previous arithmetic
probe inputs. The ordinary decoder and the gate do not train during this
repair.

```sh
"$py" scripts/generate_graft_arithmetic.py --out "$root/tool3"
"$py" scripts/train_graft.py --adapter-only --device cuda \
  --data "$root/tool3" --out "$root/trials/tool3" \
  --rank 16 --layers 16 --seed 11017 --steps 1800 --batch-size 8 \
  --bucket-batches 32 --lr 0.00007 --separate-spaces --init-from "$root/trials/tool2"
package_chat_trial expert4 --mode experts --workspace "$root/trials/tool3" \
  --gate "$root/gate7" --context "$root/trials/memory2"
```

## Separate path-copying follow-up

After the first test split was opened, the GPU result showed a lost
directory prefix. Keep that test as a historical result. It cannot
provide independent evidence for a subsequent repair. The additional
fit starts from `tool3`, rehearses 9,600 previous training rows and adds
6,400 path examples. Component strings are generated independently from
syllables. The source and destination may share a directory, have
different depths or have unrelated prefixes. There is no inference-time
path correction.

```sh
"$py" scripts/generate_graft_paths.py --out "$root/tool4"
"$py" scripts/train_graft.py --adapter-only --device cuda \
  --data "$root/tool4" --out "$root/trials/tool4" \
  --rank 16 --layers 16 --seed 11019 --steps 2000 --batch-size 8 \
  --bucket-batches 32 --lr 0.00006 --separate-spaces --init-from "$root/trials/tool3"
package_chat_trial expert5 --mode experts --workspace "$root/trials/tool4" \
  --gate "$root/gate7" --context "$root/trials/memory2"
```
