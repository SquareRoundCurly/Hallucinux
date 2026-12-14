"""Audit Goal 011 training inputs. No adapters, decoder weights or guest sessions."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from evaluate_graft_language import probes as legacy

from neural_vm.graft_chat_probes import SPLITS, passages, probes
from neural_vm.graft_curriculum import RESERVED_NAMES
from neural_vm.graft_language import ChatCodec, digest
from neural_vm.graft_language_audit import EXPLANATIONS, PASSAGES, RESERVED, ordinary, workspace
from neural_vm.graft_pins import FILES
from neural_vm.graft_probes import PATHS
from neural_vm.graft_probes import probes as skills
from neural_vm.graft_router import Router, question
from neural_vm.graft_scenarios import NAMES, scenarios

PATH = re.compile(r"/tmp/([a-zA-Z0-9_./-]+)")
SCENARIO = frozenset().union(*NAMES.values())
PRIOR = RESERVED | RESERVED_NAMES | frozenset().union(*PATHS.values())


def checksum(data):
    # Match the serialization in train_graft_router.py.
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def queries(seed):
    """Enumerate every *scored* input without disclosing test text in the report."""
    for split in SPLITS:
        for case in probes(split):
            yield f"chat.{split}", case.chat
        for _, prompt, _ in passages(split):
            yield f"prose.{split}", (("user", prompt),)
        for case in skills(split):
            yield f"skills.{split}", case.chat
    for split in NAMES:
        for scenario in scenarios(split, seed):
            chat = tuple(scenario.transcript())
            for i, (role, _) in enumerate(chat):
                if role == "assistant":
                    yield f"scenario.{split}", chat[:i]
    for case in (*ordinary(), *workspace()):
        yield "supplement", case.chat
    for prompt, _ in EXPLANATIONS:
        yield "supplement", (("user", f"{prompt} Use one short sentence."),)
    for _, prompt, _ in PASSAGES:
        yield "supplement", (("user", prompt),)
    for _, chat, _, _ in legacy():
        yield "legacy", tuple(chat)


class Reference:
    def __init__(self, examples, answers):
        self.examples = list(examples)
        self.answers = set(answers)
        self.histories = defaultdict(set)
        self.turns = defaultdict(set)
        self.prompts = defaultdict(set)
        for source, chat in self.examples:
            i = question(chat)
            self.histories[chat].add(source)
            self.prompts[chat[i][1]].add(source)
            if i:
                self.turns[chat[i:]].add(source)

    @classmethod
    def build(cls, seed):
        texts = (*PASSAGES, *(p for split in SPLITS for p in passages(split)))
        return cls(queries(seed), [text for _, _, text in texts])


def path_components(text):
    return {name for path in PATH.findall(text) for name in path.rstrip(".").split("/") if name}


def messages(row, anchor):
    chat = row.get("chat")
    if (
        not isinstance(chat, list)
        or not chat
        or not all(
            isinstance(item, list)
            and len(item) == 2
            and item[0] in ("user", "assistant", "tool")
            and isinstance(item[1], str)
            for item in chat
        )
        or chat[0][0] != "user"
        or chat[-1][0] != "assistant"
        or (not anchor and not isinstance(row.get("family"), str))
    ):
        raise ValueError("invalid training chat")
    return tuple(map(tuple, chat))


def scan(path, ref, expected, split, validation):
    """Stream JSONL. Match every history through the message before its assistant."""
    scenario, prior, full, turn, prompts, other = (Counter() for _ in range(6))
    sha = hashlib.sha256()
    rows = assistants = passages_seen = 0
    source = str(path.parent)
    anchor = split == "anchors"
    with path.open("rb") as stream:
        for line in stream:
            rows += 1
            sha.update(line)
            chat = messages(json.loads(line), anchor)
            for i, (role, value) in enumerate(chat):
                if "/tmp/" in value:
                    names = path_components(value)
                    scenario.update(names & SCENARIO)
                    prior.update(names & PRIOR)
                if role == "user":
                    prompts.update(ref.prompts.get(value, ()))
                if role != "assistant":
                    continue
                assistants += 1
                prefix = chat[:i]
                full.update(ref.histories.get(prefix, ()))
                turn.update(ref.turns.get(prefix, ()))
                passages_seen += value in ref.answers
                if split == "validation":
                    validation.setdefault(prefix, set()).add(source)
                else:
                    other.update(validation.get(prefix, ()))
    if not rows or rows != expected.get("count" if anchor else "chats"):
        raise ValueError(f"{path} row count mismatch")
    if sha.hexdigest() != expected.get("sha256"):
        raise ValueError(f"{path} digest mismatch")
    return dict(
        split=split,
        sha256=sha.hexdigest(),
        rows=rows,
        assistant_prefixes=assistants,
        full_histories=full,
        shortened_histories=turn,
        final_utterances=prompts,
        prose_answers=passages_seen,
        scenario_paths=scenario,
        old_paths=prior,
        validation_histories=other,
    )


def gate_matches(codec, examples, rows):
    """Compare actual token sequences and the two history flags, with no neural forward."""
    keys = defaultdict(list)
    for source, chat in examples:
        ids, flags = Router.inputs(codec, chat)
        keys[(tuple(ids), flags)].append(source)
    matched, labels, paths = set(), Counter(), Counter()
    for text, flags, label in rows:
        key = (tuple(codec.tokens(text)), flags)
        if key in keys:
            matched.add(key)
            labels[label] += 1
        if "/tmp/" in text:
            paths.update(path_components(text) & SCENARIO)
    return dict(
        rows=len(rows),
        sha256=checksum(rows),
        matching_feature_keys=len(matched),
        training_rows_by_label=labels,
        assistant_positions=Counter(group for key in matched for group in keys[key]),
        scenario_paths=paths,
    )


def gate_rows(trainer, report, pools, aux):
    seed = report["seed"]
    train = list(trainer.examples(*(c[0] for c in pools), aux, seed))
    if report.get("contrasts"):
        train.extend(trainer.contrasts(seed))
    if report.get("digressions"):
        train.extend(trainer.digressions(seed))
    if report.get("balanced_history"):
        train = list(trainer.balanced_history(train, seed))
    if report.get("history_pairs"):
        train += [(q, (False, False), "base") for q, _, label in train if label == "context"]
    seen = {text for text, _, _ in train}
    valid = [
        row
        for row in trainer.examples(*(c[1] for c in pools), [], seed + 1, count=800)
        if row[0] not in seen
    ]
    if (
        not valid
        or len(valid) != report["validation"]
        or Counter(row[2] for row in train) != report["training"]
        or checksum(train) != report["training_sha256"]
    ):
        raise ValueError("reconstructed gate rows differ from training record")
    return train, valid


def gate_inputs(root, ref, report, by_hash):
    import train_graft_router
    from train_graft import load_corpus

    tokenizer = root / "graft/base/tokenizer.json"
    if digest(tokenizer) != FILES["tokenizer.json"]:
        raise ValueError("gate tokenizer digest mismatch")
    codec = ChatCodec(tokenizer)
    pools = [load_corpus(by_hash[key]) for key in report["corpora"]]
    anchors = root / "goal010/anchors/anchors.jsonl"
    if digest(anchors) != report["anchors"]:
        raise ValueError("gate anchor digest mismatch")
    with anchors.open("rb") as stream:
        aux = [json.loads(line) for line in stream]
    train, valid = gate_rows(train_graft_router, report, pools, aux)
    return dict(
        train=gate_matches(codec, ref.examples, train),
        validation=gate_matches(codec, ref.examples, valid),
    )


def audit(root, seed=11011):
    current = root / "goal011"
    previous = root / "goal010"
    paths = {current / name for name in ("workflows", "tool", "shared", "context")}
    paths.update(previous / name for name in ("data-expanded", "data-expanded-live", "anchors"))
    paths.update(
        path.parent for path in current.rglob("*.jsonl") if path.stem in ("train", "validation")
    )
    ref = Reference.build(seed)
    records, by_hash, validation, manifests = {}, {}, {}, {}
    for folder in sorted(paths):
        path = folder / "manifest.json"
        sha = digest(path)
        manifest = json.loads(path.read_bytes())
        manifests[folder] = manifest
        by_hash[sha] = folder
        if manifest["format"] not in ("neural-vm.graft-data.v1", "neural-vm.anchors.v1"):
            raise ValueError(f"unknown corpus format in {path}")
        records[str(folder)] = dict(manifest_sha256=sha)
    for split in ("validation", "train", "anchors"):
        for folder, manifest in manifests.items():
            if (split == "anchors") != (manifest["format"] == "neural-vm.anchors.v1"):
                continue
            if set(manifest.get("input_manifests", ())) - by_hash.keys():
                raise ValueError(f"unknown input manifest for {folder}")
            info = manifest if split == "anchors" else manifest[split]
            records[str(folder)][split] = scan(
                folder / f"{split}.jsonl", ref, info, split, validation
            )

    gates, cache, fits = {}, {}, {}
    for path in sorted(current.rglob("training.json")):
        record = json.loads(path.read_text())
        if "training_sha256" in record and "routes" in record:
            key = checksum(
                [
                    record.get(k)
                    for k in (
                        "corpora",
                        "anchors",
                        "seed",
                        "contrasts",
                        "history_pairs",
                        "digressions",
                        "balanced_history",
                        "training_sha256",
                        "validation",
                        "training",
                    )
                ]
            )
            if key not in cache:
                cache[key] = gate_inputs(root, ref, record, by_hash)
            gates[str(path)] = dict(record_sha256=digest(path), **cache[key])
        elif corpus := record.get("corpus"):
            folder = by_hash[corpus["manifest_sha256"]]
            for split in ("train", "validation"):
                data = records[str(folder)][split]
                if (data["sha256"], data["rows"]) != (
                    corpus[split]["sha256"],
                    corpus[split]["chats"],
                ):
                    raise ValueError(f"mismatched split metadata in {path}")
            fits[str(path)] = dict(record_sha256=digest(path), corpus=str(folder))

    files = [
        (folder, data[split])
        for folder, data in records.items()
        for split in ("train", "validation", "anchors")
        if split in data
    ]
    counts = dict(
        files=len(files),
        chats=sum(r["rows"] for _, r in files),
        assistant_prefixes=sum(r["assistant_prefixes"] for _, r in files),
        full_histories=sum(sum(r["full_histories"].values()) for _, r in files),
        shortened_histories=sum(sum(r["shortened_histories"].values()) for _, r in files),
        prose_answers=sum(r["prose_answers"] for _, r in files),
        scenario_paths=sum(sum(r["scenario_paths"].values()) for _, r in files),
        old_paths=sum(sum(r["old_paths"].values()) for _, r in files),
        own_validation=sum(r["validation_histories"].get(k, 0) for k, r in files),
        other_validation=sum(
            n for folder, r in files for k, n in r["validation_histories"].items() if k != folder
        ),
        gate_scenario_paths=sum(
            sum(v[split]["scenario_paths"].values())
            for v in cache.values()
            for split in ("train", "validation")
        ),
    )
    return dict(
        seed=seed,
        evaluation=Counter(source for source, _ in ref.examples),
        evaluation_sha256=checksum([ref.examples, sorted(ref.answers)]),
        counts=counts,
        corpora=records,
        gates=gates,
        fits=fits,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=11011, help="scenario evaluation seed")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("choose a new report path")
    report = audit(args.root, args.seed)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    print(json.dumps(report["counts"]))
    if any(
        v for k, v in report["counts"].items() if k not in ("files", "chats", "assistant_prefixes")
    ):
        raise SystemExit("collision detected, inspect the saved report")


if __name__ == "__main__":
    main()
