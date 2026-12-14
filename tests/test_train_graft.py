"""Tiny checks of corpus loading and training math without pretrained model files."""

import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

SPEC = importlib.util.spec_from_file_location(
    "train_graft", Path(__file__).resolve().parents[1] / "scripts/train_graft.py"
)
trainer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trainer)


@pytest.fixture()
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    metadata = {"format": "neural-vm.graft-data.v1"}
    for split in ("train", "validation"):
        lines = [
            json.dumps(dict(family=family, chat=[["user", f"{split} {i}"], ["assistant", "ok"]]))
            for i, family in enumerate(("ordinary_math", "read", "copy", "write"))
        ]
        payload = ("\n".join(lines) + "\n").encode()
        (root / f"{split}.jsonl").write_bytes(payload)
        metadata[split] = {"chats": len(lines), "sha256": hashlib.sha256(payload).hexdigest()}
    (root / "manifest.json").write_text(json.dumps(metadata))
    return root


@pytest.mark.parametrize("split", ["train", "validation"])
def test_validate_entire_corpus_before_sampling(corpus, split):
    train, check, report = trainer.load_corpus(corpus)
    assert len(train) == len(check) == 4
    assert report["manifest_sha256"] == trainer.digest(corpus / "manifest.json")
    (corpus / f"{split}.jsonl").write_text("{}")
    with pytest.raises(ValueError, match=split + " corpus digest"):
        trainer.load_corpus(corpus)


def test_repeat_shuffled_epochs_without_changing_global_rng():
    state = random.getstate()
    indices = trainer.sample_indices(11, 28, 987)
    assert len(indices) == 28 and indices == trainer.sample_indices(11, 28, 987)
    assert sorted(indices[:11]) == sorted(indices[11:22]) == list(range(11))
    assert len(set(indices[22:])) == 6 and indices[:11] != indices[11:22]
    assert trainer.sample_indices(11, 5, 987) != trainer.sample_indices(11, 5, 988)
    assert random.getstate() == state


def test_bucketing_preserves_sampled_indices_and_short_tail():
    order = [0, 1, 2, 1, 0, 2, 3, 0, 1, 2, 3, 0]
    sizes = [4, 90, 8, 92]
    actual = trainer.bucket_order(order, sizes, seed=5, batch_size=2, batches=4)
    assert actual == trainer.bucket_order(order, sizes, 5, 2, 4)
    assert sorted(actual[:8]) == sorted(order[:8])
    assert sorted(actual[8:]) == sorted(order[8:])

    def cost(idx):
        return sum(max(sizes[i], sizes[j]) for i, j in zip(idx[::2], idx[1::2], strict=True))

    assert cost(actual) < cost(order)


def test_chat_loss_weights_a_short_answer_as_much_as_a_long_one():
    logits = torch.tensor([[2.0, 0.0], [1.0, 2.0], [0.0, 2.0], [1.0, 2.0]], requires_grad=True)
    labels = torch.tensor([0, 0, 0, 0])
    rows = torch.tensor([0, 1, 1, 1])
    per_token = F.cross_entropy(logits, labels, reduction="none")
    flat = trainer.training_loss(logits, labels, rows, 2, "token")
    equal = trainer.training_loss(logits, labels, rows, 2, "chat")
    assert not torch.isclose(flat, equal)
    torch.testing.assert_close(flat, per_token.mean())
    target = (per_token[0] + per_token[1:].mean()) / 2
    torch.testing.assert_close(equal, target)
    torch.testing.assert_close(
        torch.autograd.grad(equal, logits)[0], torch.autograd.grad(target, logits)[0]
    )


def test_validation_weights_partial_batches_by_tokens():
    def predict(x, pos):
        assert not torch.is_grad_enabled()
        return torch.zeros(len(pos[0]), 2)

    short = torch.tensor([0, 1]), torch.tensor([-100, 1])
    long = torch.tensor([0, 0, 0, 1]), torch.tensor([-100, 0, 0, 1])
    check = [(True, short), (False, long), (False, long), (False, short)]
    result = trainer.validate(predict, check, "cpu", 2)
    assert (result["chats"], result["correct"], result["tokens"]) == (4, 4, 8)
    assert result["token_accuracy"] == 0.5
    assert result["loss"] == pytest.approx(0.693147)
    assert result["by_kind"]["ordinary"]["correct"] == 0
    assert result["by_kind"]["workspace"]["token_accuracy"] == pytest.approx(4 / 7)


def test_preservation_regularizes_only_ordinary_content():
    class Frozen:
        def __init__(self):
            self.language = SimpleNamespace(toggle=lambda value: setattr(self, "enabled", value))

        def __call__(self, x, positions):
            assert not self.enabled and not torch.is_grad_enabled()
            assert positions[0].tolist() == [1] and positions[1].tolist() == [3]
            return torch.tensor([[2.0, 0.0]])

    teacher = Frozen()
    logits = torch.zeros(4, 2, requires_grad=True)
    positions = torch.tensor([0, 0, 1, 1]), torch.tensor([8, 9, 3, 4])
    labels = torch.tensor([1, trainer.END, 0, trainer.END])
    args = teacher, None, positions, labels, logits
    assert trainer.preservation_loss(*args, [False, False]).item() == 0
    kl = trainer.preservation_loss(*args, [False, True])
    assert teacher.enabled and kl.item() > 0
    kl.backward()
    assert logits.grad[[0, 1, 3]].count_nonzero() == 0
    assert logits.grad[2, 0] < 0

    teacher.language.toggle(True)
    with pytest.raises(AssertionError):
        trainer.preservation_loss(*args, [True, False])
    assert teacher.enabled


def test_anchor_generation_cutoff_excludes_end_and_pins_teacher(tmp_path):
    examples = [
        {"family": "anchor", "chat": [["user", "question"], ["assistant", "a"]], "complete": c}
        for c in (False, True)
    ]
    path = tmp_path / "anchors.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in examples))
    data = {
        "format": "neural-vm.anchors.v1",
        "revision": trainer.REVISION,
        "base_sha256": "base",
        "count": len(examples),
        "sha256": trainer.digest(path),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(data))
    codec = SimpleNamespace(encode=lambda chat: ([1, 3, 2], [-100, 3, trainer.END]))
    samples, stats = trainer.anchor_examples(tmp_path, codec, "base", 4, 1018)
    assert (stats["prefixes"], stats["sampled"], stats["distinct_indices"]) == (2, 4, 2)
    _, positions, _ = trainer.batch(samples, "cpu")
    assert sorted(positions[1].tolist()) == [0, 0, 0, 0, 1, 1]
    with pytest.raises(ValueError, match="mismatch"):
        trainer.anchor_examples(tmp_path, codec, "other", 4, 1018)
    path.write_text("")
    with pytest.raises(ValueError, match="mismatch"):
        trainer.anchor_examples(tmp_path, codec, "base", 4, 1018)


def test_anchor_gradient_matches_base_to_student_kl():
    student = torch.tensor([[2.0, 3.0]], requires_grad=True)
    teacher = torch.tensor([[4.0, -1.0]], requires_grad=True)

    class Model:
        def __init__(self):
            self.language = SimpleNamespace(toggle=lambda x: setattr(self, "enabled", x))

        def __call__(self, x, positions):
            return student if self.enabled else teacher * 1.0

    model = Model()
    loss = trainer.forward_kl(model, None, None)
    loss.backward()
    torch.testing.assert_close(student.grad, student.softmax(-1) - teacher.softmax(-1))
    assert model.enabled and teacher.grad is None


def test_corpus_requires_new_output_directory(corpus, monkeypatch):
    def unreachable(*args, **kwargs):
        raise AssertionError("model should not be constructed")

    monkeypatch.setattr(trainer, "GraftedLinux", unreachable)
    for extra in ([], ["--out", str(corpus)]):
        monkeypatch.setattr(sys, "argv", ["train", "--data", str(corpus), *extra])
        with pytest.raises(SystemExit):
            trainer.main()


def test_adapter_only_report_without_a_guest(corpus, monkeypatch, tmp_path):
    weight = torch.nn.Parameter(torch.zeros(1, 2))
    language = SimpleNamespace(
        codec=SimpleNamespace(encode=lambda chat: ([1, 0], [-100, 0])),
        toggle=lambda enabled: None,
        parameters=lambda: [weight],
        base_digest=lambda: "base",
        rank=4,
        layers=3,
    )

    class Fake:
        def __init__(self, base, kernel, ready, *, device, rank, layers, use_qwen):
            assert not use_qwen
            assert (device, rank, layers) == ("cpu", 4, 3)
            self.language = language

        def parameters(self):
            return [weight]

        def __call__(self, inputs, positions):
            return weight.expand(len(positions[0]), -1)

        def check_vm(self):
            return "vm"

        def export_adapter(self):
            return {}

    out = tmp_path / "run"
    monkeypatch.setattr(trainer, "GraftedLinux", Fake)
    monkeypatch.setattr(trainer.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(trainer.torch, "manual_seed", lambda _: None)
    monkeypatch.setattr(
        trainer.torch.optim,
        "AdamW",
        lambda *args, **kwargs: SimpleNamespace(
            param_groups=[{}], zero_grad=lambda **kwargs: None, step=lambda: None
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--out",
            str(out),
            "--data",
            str(corpus),
            "--adapter-only",
            "--loss",
            "chat",
            "--device",
            "cpu",
            "--layers",
            "3",
            "--rank",
            "4",
            "--batch-size",
            "2",
            "--steps",
            "3",
        ],
    )
    trainer.main()
    result = json.loads((out / "training.json").read_text())
    assert result["adapter_sha256"] == trainer.digest(out / "adapter.pt")
    assert not (out / "linux-135m.nvm").exists() and result["adapter_only"]
    assert result["training_examples"] == 6 and result["corpus"]["distinct_indices"] == 4
    assert result["validation_probe"] == 2 and result["validation_full"]["chats"] == 4
