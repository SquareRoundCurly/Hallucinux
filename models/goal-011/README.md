# Goal 011 trained weights

Each `adapter.pt` contains all the weights learned for one model, including
the workspace and recall adapters and the routing network. The models share
the same frozen SmolLM2 backbone and neural Linux kernel. Each `bundle.json`
records the input hashes, the original ZIP manifest timestamp and the
SHA-256 of the complete 496,855,374-byte model.

| Checkpoint | Role in the [experiment](../../docs/experiments/011-results.md) |
|---|---|
| [expert4](expert4/bundle.json) | Primary model selected before the test split was opened |
| [expert5](expert5/bundle.json) | Follow-up trained to improve path copying, evaluated on fresh workflows |

## Restore without training

Run from the repository root. For a fresh checkout, follow steps 1–3 of
[the graft setup](../../docs/experiments/009-grafted-linux.md#reproduce-the-experiment).
These prepare the pinned `compact.pt`, a clean `ready.pt` shell and the
SmolLM2 files. You can skip the training steps. The commands below use the
[CPU environment](../../docs/experiments/009-base-model.md#cpu).

```sh
export PYTHONPATH=src:artifacts/graft/deps
py=.venv/bin/python
candidate=expert5
"$py" scripts/restore_graft.py "$candidate"
"$py" scripts/chat_graft.py --device cpu \
  --bundle "artifacts/goal011/restored/$candidate/linux-135m.nvm" \
  --session "artifacts/goal011/$candidate-demo.pt"
```

Set `candidate=expert4` for the primary model. Restore each bundle once.
The [restore script](../../scripts/restore_graft.py) checks the frozen
inputs, adapter and final bundle against their recorded SHA-256 values.
It refuses to overwrite a file. Use `--output` to choose another filename.

Run just the chat command again to resume the guest. Keep the clean shell
separate from writable sessions. Neither the saved weights nor the restored
bundle contains a conversation or a user's files. Use disposable guest data.
The model can misread multiline output or repeat a read when asked to edit.
