# Goal 013 · Qwen with internal Linux calls

This is the [selected 0.5B model](selected/bundle.json) for the
[autonomous computation experiment](../../docs/goals/013-autonomous-internal-computation.md).
The [adapter](selected/adapter.pt) contains the learned gate and LoRA
weights. The frozen Qwen files and compiled Linux weights are separate
inputs to the byte-exact restore.

## Try it on the experiment laptop

From the repository root, start a fresh workspace.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=artifacts/unkernel/cuda-env/bin/python
model=artifacts/goal013/gated1/linux-0.5b.nvm
"$py" scripts/chat_graft.py --device cpu --bundle "$model" \
  --session artifacts/goal013/playground.pt
```

Try `Start with 46, add 31, then multiply by 15.` The model should
answer `1155`. To see what it did, run a separate one-shot request.

```sh
"$py" scripts/chat_graft.py --device cpu --bundle "$model" --trace \
  --ask 'Start with 46, add 31, then multiply by 15.'
```

The trace on standard error shows two guest commands. The second uses
the number the first returned. Standard output contains just the answer.
A command can take tens of seconds. Use `--max-calls 4` for a shorter
budget. The default for Qwen is sixteen invocations per user message.
A limit stops the turn and reports an error.

Try a file-backed calculation. Clear chat after creating the file to
make the model use the guest as the source of the number.

```text
Save 768 in /tmp/amount
/clear
Read /tmp/amount and add 157 in the shell. Save the result to /tmp/total, verify it and return the number.
Read /tmp/total
```

This gave `Saved.`, `925` and `925`. Without `/clear`, our model wrote
the right value but skipped the requested check and replied `Saved.`
on the second turn.

Use disposable guest files. Qwen can issue incorrect commands and
overwrite data. A session saves the guest after successful turns with
commands. Reopening it starts with empty chat history. Use `/clear`
to clear the history while keeping the files, or `/quit` to exit.

## Restore from a checkout

Prepare the [compact kernel and clean shell](../../docs/experiments/009-grafted-linux.md#reproduce-the-experiment)
in steps 1–2 and install the [CPU dependencies](../../docs/experiments/009-base-model.md#cpu).
Run these commands once in place of the laptop setup above.

```sh
export PYTHONPATH=src:artifacts/graft/deps OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
"$py" scripts/prepare_graft.py --qwen
"$py" scripts/restore_graft.py --goal013
model=artifacts/goal013/restored/selected/linux-0.5b.nvm
"$py" scripts/chat_graft.py --device cpu --bundle "$model"
```

The restore checks the original bundle digest and refuses to overwrite
an existing output. The restored file is 1,220,917,657 bytes. Its SHA-256
is `325a29409c841776f0147d59d29bf38bb9662c9b6223dce43af34de566415ced`.

See the [training recipe](../../docs/experiments/013-training.md) and
[results](../../docs/experiments/013-results.md) for what was measured.
