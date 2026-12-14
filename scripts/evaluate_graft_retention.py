"""One supplemental offline test after final selection. Never used to rank candidates."""

import argparse
import hashlib
import json
import math
import re
import secrets
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from evaluate_graft_skills import GOAL_009, MAX_TOKENS, decoder, predict
from torch.nn import functional as F

from neural_vm.graft_curriculum import training_chats
from neural_vm.graft_language import CALL, END, SYSTEM, digest
from neural_vm.graft_language_audit import (
    EXPLANATIONS,
    PASSAGES,
    RESERVED,
    Question,
    ordinary,
    workspace,
)
from neural_vm.graft_pins import MODEL_ID, REVISION


def explanations():
    for prompt, criterion in EXPLANATIONS:
        # The criterion is for the reviewer only. predict() receives case.chat.
        yield Question("explanation", (("user", f"{prompt} Use one short sentence."),), criterion)


def audit(chats, cases):
    """Reject exact training prefixes, openings, reserved paths or full target paragraphs."""
    prompts = {text for c in cases for role, text in c.chat if role == "user"}
    prompts.update(prompt for _, prompt, _ in PASSAGES)
    answers = {text for _, _, text in PASSAGES}
    prefixes = {c.chat for c in cases}
    count = 0
    for count, turns in enumerate(chats, 1):
        chat = tuple(tuple(item) for item in turns)
        if not chat or chat[0][0] != "user" or chat[-1][0] != "assistant":
            raise ValueError(f"invalid conversation {count}")
        for i, (role, text) in enumerate(chat):
            if role == "user" and text in prompts:
                raise ValueError(f"prompt overlap in conversation {count}")
            if role == "assistant" and (chat[:i] in prefixes or text in answers):
                raise ValueError(f"prefix or passage overlap in conversation {count}")
            if RESERVED.intersection(re.findall(r"/tmp/([a-zA-Z0-9_]+)", text)):
                raise ValueError(f"reserved path in conversation {count}")
    if not count:
        raise ValueError("empty corpus")
    return count


def check_data(paths, cases, adapter_hash, selection=None):
    records = []
    for path in paths:
        with path.open(encoding="utf-8") as source:
            n = audit((json.loads(line)["chat"] for line in source), cases)
        records.append(dict(sha256=digest(path), rows=n))
    if selection:
        data = json.loads(selection.read_text())
        selected = [r for r in data["trials"] if r["name"] == data["selected"]]
        supplied = {r["sha256"] for r in records}
        if (
            len(selected) != 1
            or selected[0]["corpus_sha256"] not in supplied
            or selected[0].get("anchor_sha256") not in {None, *supplied}
            or adapter_hash != data["adapter_sha256"]
            or adapter_hash != selected[0]["adapter_sha256"]
        ):
            raise ValueError("selection does not match candidate adapter and training corpus")
    return dict(
        corpora=records,
        goal009_rows=audit(training_chats(9009, 4800), cases),
        selection_sha256=digest(selection) if selection else None,
        overlaps=0,
    )


@torch.no_grad()
def passage(model, prompt, answer):
    """Score only the assistant text after the normal generation prefix."""
    prefix = model.codec.prompt([("user", prompt)])
    content = model.codec.tokens(answer)
    if not prefix or not content:
        raise ValueError("both prefix and passage must contain tokens")
    device = model.embedding.device
    x = torch.tensor([prefix + content], device=device)
    y = torch.tensor(content + [getattr(model.codec, "end", END)], device=device)
    # The final header token predicts the first answer token. The final
    # answer token predicts END. Causal attention prevents look-ahead.
    positions = (torch.zeros_like(y), torch.arange(len(prefix) - 1, x.size(1), device=device))
    logits = model(x, positions).float()
    losses = F.cross_entropy(logits, y, reduction="none")
    if not torch.isfinite(losses).all():
        raise ValueError("nonfinite cross-entropy")
    return dict(
        content_ids=content,
        token_nll=losses[:-1].tolist(),
        end_nll=losses[-1].item(),
        top1_correct=int((logits[:-1].argmax(dim=-1) == y[:-1]).sum()),
    )


def likelihood(rows):
    losses = [v for row in rows for v in row["token_nll"]]
    tails = [v for row in rows for v in row["token_nll"][1:]]
    return dict(
        passages=len(rows),
        tokens=len(losses),
        content_nll=mean(losses),
        first_nll=mean(r["token_nll"][0] for r in rows),
        later_nll=mean(tails) if tails else None,
        end_nll=mean(r["end_nll"] for r in rows),
        top1=sum(r["top1_correct"] for r in rows) / len(losses),
    )


def evaluate(model, cases):
    start = perf_counter()
    rows, counts, pairs, free = [], {}, {}, []
    for case in cases:
        text, route, error = predict(model, case)
        row = dict(generated=text, route=route, error=error)
        rows.append(row)
        if case.group == "explanation":
            free.append(row)
            continue
        direct = case.group != "workspace"
        expected = "call" if case.target.startswith(CALL) else "answer"
        exact = text == case.target
        accepted = route == expected and case.accepts(text)
        row.update(exact=exact, accepted=accepted)
        for group in (case.group, "ordinary") if direct else ("workspace",):
            scores = counts.setdefault(group, dict(n=0, exact=0, accepted=0, route=0, calls=0))
            scores["n"] += 1
            scores["exact"] += int(exact)
            scores["accepted"] += int(accepted)
            scores["route"] += int(route == expected)
            scores["calls"] += int(route == "call")
        if case.pair:
            pairs.setdefault(case.pair, []).append(exact)
    passages = [passage(model, question, answer) for _, question, answer in PASSAGES]
    return dict(
        summary=dict(
            groups=counts,
            pairs=len(pairs),
            both_exact=sum(len(p) == 2 and all(p) for p in pairs.values()),
            errors=sum(row["error"] is not None for row in rows),
            truncated=sum(row["error"] == "unterminated generation" for row in rows),
            explanations=dict(
                n=len(free),
                direct=sum(row["route"] == "answer" for row in free),
                calls=sum(row["route"] == "call" for row in free),
                words=sum(
                    len(row["generated"].split()) for row in free if row["route"] == "answer"
                ),
            ),
            likelihood=likelihood(passages),
        ),
        rows=rows,
        passages=passages,
        seconds=perf_counter() - start,
    )


def blind_review(results, cases):
    """Randomize labels independently per question. Store the key outside the blind report."""
    rng = secrets.SystemRandom()
    review, key = [], {}
    for i, case in enumerate(cases):
        if case.group != "explanation":
            continue
        labels = list(results)
        rng.shuffle(labels)
        answers = {}
        for j, label in enumerate(labels):
            code = f"{i}-{j}"
            answers[code] = results[label]["rows"][i]
            key[code] = label
        review.append(dict(prompt=case.chat[0][1], criterion=case.target, answers=answers))
    return review, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("artifacts/graft/adapter.pt"))
    parser.add_argument("--base", type=Path, default=Path("artifacts/graft/base"))
    parser.add_argument(
        "--training", type=Path, action="append", required=True, help="repeatable JSONL"
    )
    parser.add_argument("--selection", type=Path, help="check the selection.json hashes")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True, help="new report file")
    parser.add_argument("--blind", type=Path, help="new anonymous explanation review file")
    args = parser.parse_args()
    outputs = [args.output] + ([args.blind] if args.blind else [])
    if len(set(p.resolve() for p in outputs)) != len(outputs) or any(
        p.exists() or p.is_symlink() for p in outputs
    ):
        parser.error("choose distinct unused files")
    torch.set_num_threads(1)
    cases = (*ordinary(), *workspace(), *explanations())
    corpus = dict(cases=[asdict(c) for c in cases], passages=PASSAGES)
    adapter = digest(args.adapter)
    reference = digest(args.reference)
    report = dict(
        complete=False,
        split="supplemental_test",
        scope="Offline greedy decoding and teacher-forced prose. No VM execution.",
        model=MODEL_ID,
        revision=REVISION,
        device=args.device,
        torch=str(torch.__version__),
        system=SYSTEM,
        max_tokens=MAX_TOKENS,
        adapter_sha256=adapter,
        reference_sha256=reference,
        original_goal009=reference == GOAL_009,
        audit=check_data(args.training, cases, adapter, args.selection),
        cases_sha256=hashlib.sha256(json.dumps(corpus, sort_keys=True).encode()).hexdigest(),
        **corpus,
    )
    for out in outputs:
        out.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:

        def save():
            stream.seek(0)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.truncate()
            stream.flush()

        def run(label, model):
            data = evaluate(model, cases)
            if label != "base":
                baseline = report["base"]
                if [r["content_ids"] for r in data["passages"]] != [
                    r["content_ids"] for r in baseline["passages"]
                ]:
                    raise ValueError("inconsistent teacher-forcing tokens")
                loss = data["summary"]["likelihood"]
                delta = loss["content_nll"] - baseline["summary"]["likelihood"]["content_nll"]
                loss.update(delta_nll_vs_base=delta, perplexity_ratio_vs_base=math.exp(delta))
            report[label] = data
            save()
            print(label, json.dumps(data["summary"]), flush=True)

        model = decoder(args.reference, args.base, args.device)
        model.toggle(False)
        run("base", model)
        model.toggle(True)
        run("reference", model)
        del model
        run("candidate", decoder(args.adapter, args.base, args.device))
        if args.blind:
            answers = {k: report[k] for k in ("base", "reference", "candidate")}
            review, report["review_key"] = blind_review(answers, cases)
            with args.blind.open("x", encoding="utf-8") as target:
                json.dump(review, target, indent=2)
                target.write("\n")
        report["complete"] = True
        save()


if __name__ == "__main__":
    main()
