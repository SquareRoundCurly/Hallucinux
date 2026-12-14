# Goal 012 trained model

`gated3/adapter.pt` holds the trained Qwen workspace adapter and the learned
router. The [bundle record](gated3/bundle.json) pins both frozen inputs
and the complete 1,220,917,657-byte model. The adapter SHA-256 is
`d500e74b61c5dd8ce06eed11cab73854c608e16dc334902f39632823bdcda374`.
The original bundle and a reconstruction matched byte for byte.

## Restore without fitting

Prepare the [compact kernel and clean shell](../../docs/experiments/009-grafted-linux.md#reproduce-the-experiment)
in steps 1–2. Follow the [CPU reader setup](../../docs/experiments/009-base-model.md#cpu)
for the Python dependencies. Use the Qwen download below. Run from
the repository root with the project's Python 3.14 environment.

```sh
export PYTHONPATH=src:artifacts/graft/deps
py=.venv/bin/python
"$py" scripts/prepare_graft.py --qwen
"$py" scripts/restore_graft.py gated3
model=artifacts/goal012/restored/gated3/linux-0.5b.nvm
"$py" scripts/chat_graft.py --device cpu --bundle "$model" \
  --session artifacts/goal012/playground.pt
```

Restore once. The script refuses to overwrite an existing output file.
Use `--output` to select a different path. Run the chat command again to
resume the guest with fresh chat history. Keep sessions private and
separate from the clean `ready.pt` snapshot.

Use the [live regression](../../scripts/evaluate_graft_shopping.py) to
try the original conversation with a fresh guest. The evaluator writes
its own report and never loads a playground session.

```sh
"$py" scripts/evaluate_graft_shopping.py --device cpu --bundle "$model" \
  --output artifacts/goal012/my-regression.json
```

The [measured limits](../../docs/experiments/012-results.md) include
reverse counting, earlier shell skills, context length and latency.
Commands can alter or remove files. Use disposable guest data.
