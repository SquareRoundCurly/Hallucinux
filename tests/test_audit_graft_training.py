"""Small synthetic integrity checks. No learned parameters or generated outputs."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("audit_graft_training")


def write(path, rows, audit):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [dict(chat=chat, family="tiny") for chat in rows]
    path.write_text("".join(json.dumps(item) + "\n" for item in data))
    return dict(sha256=audit.digest(path), chats=len(data))


def test_every_assistant_position_matters_even_after_an_observation(audit, tmp_path):
    query = (("user", "Read /tmp/other."), ("assistant", "linux\ncat /tmp/other"), ("tool", "A"))
    ref = audit.Reference([("chat", query)], ["Prose."])
    path = tmp_path / "train.jsonl"
    info = write(
        path,
        [(*query, ("assistant", "Prose.")), (*query[:-1], ("tool", "B"), ("assistant", "B"))],
        audit,
    )
    result = audit.scan(path, ref, info, "train", {})
    assert result["rows"] == 2 and result["assistant_prefixes"] == 4
    assert result["full_histories"] == {"chat": 1}
    assert result["prose_answers"] == 1
    assert result["final_utterances"] == {"chat": 2}
    with pytest.raises(ValueError, match="row count"):
        audit.scan(path, ref, dict(info, chats=3), "train", {})
    path.write_text(path.read_text().replace("Prose.", "Altered."))
    with pytest.raises(ValueError, match="digest"):
        audit.scan(path, ref, info, "train", {})


def test_current_turn_full_history_and_path_components_are_distinct(audit, tmp_path):
    name = sorted(audit.SCENARIO)[0]
    user = ("user", "What did I choose?")
    original = (("user", "Pick blue."), ("assistant", "OK."), user)
    ref = audit.Reference([("memory", original)], [])
    valid = {}
    for split in ("validation", "train"):
        path = tmp_path / f"{split}.jsonl"
        info = write(path, [[user, ("assistant", f"/tmp/inner/{name}. /tmp/{name}long")]], audit)
        result = audit.scan(path, ref, info, split, valid)
        assert not result["full_histories"]
        assert result["shortened_histories"] == {"memory": 1}
        assert result["scenario_paths"] == {name: 1}
    assert result["validation_histories"] == {str(tmp_path): 1}


def test_gate_compares_history_flags_and_ignores_current_turn_observation(audit):
    chat = (
        ("user", "What color?"),
        ("assistant", "Red."),
        ("user", "Read the note."),
        ("assistant", "linux\ncat /tmp/note"),
        ("tool", "green"),
    )
    codec = SimpleNamespace(tokens=lambda s: list(s.encode()))
    cases = [("chat", chat), ("legacy", chat[:-2])]
    wrong = [("Read the note.", (True, True), "workspace")]
    assert not audit.gate_matches(codec, cases, wrong)["matching_feature_keys"]
    matching = [("Read the note.", (True, False), "workspace")]
    hits = audit.gate_matches(codec, cases, wrong + matching * 2)
    assert hits["matching_feature_keys"] == 1
    assert hits["training_rows_by_label"] == {"workspace": 2}
    assert hits["assistant_positions"] == {"chat": 1, "legacy": 1}


def test_gate_reconstruction_pairs_even_contrasts_and_checks_ordered_hash(audit):
    original = ("memory", (True, False), "context")
    contrast = ("extra", (True, True), "context")
    pairs = [("memory", (False, False), "base"), ("extra", (False, False), "base")]
    expected = [original, contrast, *pairs]
    remaining = ("validation", (True, False), "workspace")

    def examples(pool, anchors, seed, *, count=None):
        if seed == 5:
            assert pool == "train" and anchors == ["anchor"] and count is None
            yield original
        else:
            assert seed == 6 and pool == "validation" and anchors == [] and count == 800
            yield pairs[1]
            yield remaining

    trainer = SimpleNamespace(examples=examples, contrasts=lambda seed: [contrast])
    report = dict(
        seed=5,
        history_pairs=True,
        contrasts=True,
        validation=1,
        training={"base": 2, "context": 2},
        training_sha256=audit.checksum(expected),
    )
    args = trainer, report, [("train", "validation")], ["anchor"]
    assert audit.gate_rows(*args) == (expected, [remaining])
    report["training_sha256"] = audit.checksum(list(reversed(expected)))
    with pytest.raises(ValueError, match="reconstructed gate"):
        audit.gate_rows(*args)


def test_manifest_and_fitting_record_checks_use_content_hashes(audit, tmp_path):
    current = tmp_path / "goal011"
    previous = tmp_path / "goal010"
    paths = [current / name for name in ("workflows", "tool", "shared", "context")]
    paths.extend(previous / name for name in ("data-expanded", "data-expanded-live"))
    for folder in paths:
        meta = {"format": "neural-vm.graft-data.v1"}
        for split in ("train", "validation"):
            chat = [("user", f"Test {folder.name} {split}"), ("assistant", "OK")]
            meta[split] = write(folder / f"{split}.jsonl", [chat], audit)
        (folder / "manifest.json").write_text(json.dumps(meta))
    anchors = previous / "anchors"
    info = write(anchors / "anchors.jsonl", [[("user", "Synthetic"), ("assistant", "OK")]], audit)
    (anchors / "manifest.json").write_text(
        json.dumps(dict(format="neural-vm.anchors.v1", sha256=info["sha256"], count=1))
    )
    corpus = dict(meta, manifest_sha256=audit.digest(paths[-1] / "manifest.json"))
    trial = current / "training.json"
    trial.write_text(json.dumps(dict(corpus=corpus)))
    report = audit.audit(tmp_path)
    assert report["counts"]["files"] == 13
    assert report["counts"]["full_histories"] == 0
    assert report["evaluation"]["chat.dev"] == report["evaluation"]["chat.test"] == 100
    assert report["evaluation"]["prose.dev"] == report["evaluation"]["prose.test"] == 16
    assert report["evaluation"]["scenario.test"] >= 100
    assert report["fits"][str(trial)]["corpus"] == str(paths[-1])
    corpus["validation"]["sha256"] = "altered"
    trial.write_text(json.dumps(dict(corpus=corpus)))
    with pytest.raises(ValueError, match="split metadata"):
        audit.audit(tmp_path)
