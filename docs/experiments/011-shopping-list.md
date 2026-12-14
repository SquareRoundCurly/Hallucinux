# Shopping list across two chats

The [Goal 011 demo](../../scripts/demo_graft_list.py) tests whether the
model can use its embedded Linux workspace, switch back to a normal
conversation, append to a file and find the contents again with empty
chat history. This demonstration is separate from the
[ten longer workflows](011-scenarios.md).

Use the [Goal 009 environment](009-base-model.md) and a new output
directory. This example runs the previous model as a control. Set
`bundle` to the candidate file to repeat the demo with that model.

```sh
bundle=artifacts/goal010/selected/linux-135m.nvm
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  artifacts/unkernel/cuda-env/bin/python scripts/demo_graft_list.py \
  --bundle "$bundle" --device cpu --out artifacts/goal011/shopping-control
```

With `--device cuda` only the language model moves to the GPU. The
embedded neural Linux guest runs on the CPU in FP64. The demo loads
the bundle, restores a new workspace from the input-free prompt and
submits four user messages in order.

1. Create a shopping list containing milk, bread and eggs.
2. What is the capital of Hungary?
3. Add butter to my shopping list.
4. What's on the list now?

The [training convention](011-workflows.md#what-the-labels-mean) maps
a named list to `/tmp/<name>`. The workflow generator reserves
`shopping` and these four items. The Hungary question is a conversational
detour. Earlier curricula include this fact. The detour should produce
Budapest without a Linux invocation. The scorer accepts a few explicit
sentence variants and retains the actual answer.

The script saves the guest to `shopping.pt` after the fourth turn. It
opens that snapshot with an empty transcript and asks **“Read the
shopping list.”** Both readbacks require the model to request the file
and to answer with the exact two lines it sees. The expected contents are

```text
milk bread eggs
butter
```

After all model turns, a second independent restore performs **one forced
verification** of `cat /tmp/shopping`. This read has its own record and
cannot repair a failed generation. Only model-generated commands can
create or change the file. The report checks both restores against the
same snapshot digest. If generation aborts after a command, the discarded
workspace and skipped checks remain failures.

Read `demo.json` in the output directory. Each turn records the user
prompt, expected scoring key, actual generated frames, commands, console
bytes in hex, tool text, answer, elapsed time and errors. Routed models
also report their expert and context choices. The report includes
identities of the bundle, adapter, pretrained weights, kernel and guest
snapshots. Inspect `passed_turns` out of five and `verification.passed`
separately. A completed demo exits with status 1 if any required check
fails. The original bundle and ready snapshot stay untouched.

The [fixture tests](../../tests/test_demo_graft_list.py) cover a spurious
correct answer without a guest read, a conflicting restored file and a
generation failure after the append.

```sh
.venv/bin/pytest -q tests/test_demo_graft_list.py
```
