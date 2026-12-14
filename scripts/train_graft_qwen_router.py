"""Fit an optional CPU gate between Qwen's frozen base and its full-history workspace LoRA."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import chain
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from generate_graft_reasoning import REGRESSION, _normalize
from torch.nn import functional as F
from train_graft import load_corpus

from neural_vm.graft_language import CALL, ChatCodec, digest
from neural_vm.graft_qwen_pins import FILES, MODEL_ID, REVISION
from neural_vm.graft_router import ROUTES, Router

ACTIVE = ("base", "workspace")


def supervised(rows):
    """Only gold supervision sees the next message. Features stop at the request."""
    for row in rows:
        chat = row["chat"]
        seen_tool = False
        for i, (role, text) in enumerate(chat):
            if role == "user":
                if i + 1 == len(chat) or chat[i + 1][0] != "assistant":
                    raise ValueError("missing gold assistant message")
                label = "workspace" if chat[i + 1][1].startswith(CALL) else "base"
                yield text, (i > 0, seen_tool), label
            seen_tool |= role == "tool"


def ordinary(seed, count):
    """Include file-related explanations, interruptions and no-tool recall."""
    from train_graft_router import contrasts, digressions, explanation_requests

    rng = Random(seed)
    for text in explanation_requests(rng, count):
        yield text, rng.choice(((True, True), (True, False), (False, False))), "base"
    for text, flags, route in chain(digressions(seed, count), contrasts(seed, count)):
        if route in ("base", "context"):
            yield text, flags, "base"


def paired_examples(seed, count):
    """Contrast supplied context and command explanations with requests for a guest action."""
    rng = Random(seed + 47)
    for _ in range(count):
        flags = rng.choice(((True, True), (True, False), (False, False)))
        position = rng.choice(("first", "last", "second", "third", "fourth", "next", "final"))
        detail = rng.choice(("", " Be concise.", " Briefly, please.", " Just a few words."))
        vehicle = rng.choice(("bus", "train", "plane", "boat", "ferry", "taxi", "coach"))
        times = sorted(rng.sample(range(6, 21), 4))
        timetable = ", ".join(f"{h}:00" for h in times)
        place = rng.choice(("Bath", "Berlin", "Osaka", "Lima", "Seoul", "Boston", "Madrid"))
        unit = rng.choice(("stop", "delivery", "shift", "visit", "break", "meeting", "class"))
        minutes = rng.choice((5, 10, 15, 20, 40, 50, 60))
        facts = rng.choice(
            (
                f"The {vehicle} to {place} leaves at {timetable}. When is the {position} trip?",
                f"The {vehicle} leaves hourly, starting at {times[0]}:00. When is trip two?",
                f"Each {unit} takes {minutes} minutes. How long do {times[0]} of them take?",
                f"One {unit} starts at {times[0]}:00 and another follows {minutes} minutes "
                f"later. When does the next {unit} start?",
                f"We went to {place} by {vehicle} after lunch. What did we do first?",
                f"My first {unit} is at {times[1]}:00 and my next is at {times[2]}:00. "
                "How many hours between them?",
            )
        )
        yield facts + detail, flags, "base"
        words = rng.sample(
            "rice milk wool flour soup peas ham chalk yarn pens dates plum".split(), 5
        )
        inline = rng.choice((" ", ", ", " / ", "\n")).join(words)
        lead = rng.choice(("I'm carrying", "We bought", "Consider these", "My list reads"))
        supplied = rng.choice(
            (
                f"{lead} {inline}. What comes {position}?",
                f"{lead} {inline}. Which item is {position}?",
                f"{lead} {inline}. How many items did I mention?",
                f"For the sequence '{inline}', name the {position} entry.",
                f"How many items are in this list? {inline}",
                f"I put {words[0]} before {words[1]}. Which is last?",
                f"When I said '{inline}', what was my {position} word?",
            )
        )
        yield supplied + detail, flags, "base"

        name = rng.choice(("parcel", "tackle", "uniform", "tools", "cabin", "nails", "seed"))
        path = "/tmp/" + name
        location = rng.choice(("/tmp", path, "/home", "/", "docs", "./box", "../inbox"))
        cmd = rng.choice(("mv", "cat", "ls", "cd", "pwd", "touch", "head", "cp", "rm", "mkdir"))
        line = rng.choice(
            (cmd, f"{cmd} {location}", f"echo {words[0]} > {path}", f"ls {location} | head")
        )
        issue = rng.choice(("edit anything", "overwrite data", "read a file", "show a list"))
        clue = rng.choice(("a guide", "my shell book", "the manual", "a script", "an article"))
        theory = rng.choice(
            (
                f"I saw '{line}' in {clue}. What's its purpose?",
                f"What would '{line}' do if typed into a shell?",
                f"Can '{line}' {issue}? Why?",
                f"Does the command {cmd} {issue} by default? How?",
                f"Why would {clue} use '{line}' here?",
                f"If I typed 'cd {location}' which folder would I end up in?",
                f"Is '{location}' an absolute or relative path?",
                f"In '{line}', what does {line.split()[0]} mean?",
                f"Can you explain '{line}' without executing it?",
            )
        )
        yield theory + detail, flags, "base"

        target = rng.choice((path, f"my {name} list", f"the file {path}"))
        action = rng.choice(
            (
                f"Please show the {position} item in {target}.",
                f"How many entries are saved in {target}?",
                f"Would you join the two lines in {target}?",
                f"Can you change {words[0]} to {words[2]} in {target}?",
                f"Read {target} for me and tell me what's there.",
                f"Check {target} once more. I don't think that was right.",
                f"Put {words[3]} at the end of {target}.",
                f"Which item is second from the back of {target}?",
            )
        )
        yield action + detail, flags, "workspace"
        retry = rng.choice(
            (
                f"What was the {position} item on it again?",
                f"Can you reread it? I think you skipped {words[2]}.",
                f"I see an extra line before {words[1]}!",
                f"Recheck our {name} list. That looks off.",
                f"Now change {words[0]} to {words[1]} and check it.",
                f"Check again and count the items on my {name} list.",
            )
        )
        yield retry, (True, True), "workspace"


def disjoint(training, validation, reserved):
    """Cap repeated rows and reject evaluation collisions across both corpora."""
    train, valid = [], []
    seen = Counter()
    openings = set()
    for row in training:
        key = _normalize(row[0])
        if key in reserved:
            raise ValueError("reserved shopping utterance in training")
        openings.add(key)
        seen[row] += 1
        if seen[row] <= 3:
            train.append(row)
    for row in validation:
        key = _normalize(row[0])
        if key in reserved:
            raise ValueError("reserved shopping utterance in validation")
        if key not in openings:
            valid.append(row)
    if any({label for _, _, label in split} != set(ACTIVE) for split in (train, valid)):
        raise ValueError("each split requires both gate labels")
    return train, valid


def binary_gate(width):
    """Keep the original checkpoint layout. The two unused logits stay inactive."""
    router = Router(input_width=width)
    inactive = [i for i, route in enumerate(ROUTES) if route not in ACTIVE]
    with torch.no_grad():
        router.classifier[-1].weight[inactive] = 0
        router.classifier[-1].bias[inactive] = -1e9
    return router


def fit(embedding, train, valid, *, epochs, batch_size, seed):
    from train_graft_router import score

    torch.manual_seed(seed)
    rng = Random(seed)
    router = binary_gate(embedding.shape[1])
    optimizer = torch.optim.AdamW(router.parameters(), lr=0.001)
    history = []
    started = perf_counter()
    for epoch in range(epochs):
        router.train()
        rng.shuffle(train)
        for i in range(0, len(train), batch_size):
            group = train[i : i + batch_size]
            inputs = router.batch([(ids, flags) for ids, flags, _ in group], "cpu")
            targets = torch.tensor([label for _, _, label in group])
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(router(embedding, *inputs), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(router.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        metric = score(router, embedding, valid, batch_size)
        metric.update(epoch=epoch + 1, seconds=perf_counter() - started)
        history.append(metric)
        print(json.dumps(metric), flush=True)
    return router, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("artifacts/goal012")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=root / "base")
    parser.add_argument("--reasoning", type=Path, default=root / "reasoning")
    parser.add_argument("--followups", type=Path, default=root / "followups")
    parser.add_argument(
        "--computation", type=Path, help="include Goal 013 arithmetic and file rehearsal"
    )
    parser.add_argument("--seed", type=int, default=12015)
    parser.add_argument("--contrasts", action="store_true", help="add paired routing examples")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.out.exists() or min(args.epochs, args.batch_size) <= 0:
        parser.error("use positive counts and a new output directory")

    from safetensors import safe_open
    from train_graft_router import contrasts, encode

    torch.set_num_threads(1)
    for name in ("model.safetensors", "tokenizer.json"):
        if digest(args.base / name) != FILES[name]:
            raise ValueError(f"Qwen file mismatch: {name}")
    codec = ChatCodec(args.base / "tokenizer.json", use_qwen=True)
    with safe_open(args.base / "model.safetensors", framework="pt", device="cpu") as source:
        embedding = source.get_tensor("model.embed_tokens.weight")
    paths = [args.reasoning, args.followups]
    if args.computation:
        # The Goal 013 mixture already includes the full follow-up corpus.
        paths = [args.reasoning, args.computation]
    files = [load_corpus(path) for path in paths]
    reserved = {_normalize(t["prompt"]) for t in json.loads(REGRESSION.read_bytes())["turns"]}

    def samples(corpora, index, count):
        for corpus in corpora:
            yield from supervised(corpus[index])
        yield from ordinary(args.seed + index, count)
        if args.computation:
            for text, flags, route in contrasts(args.seed + index, count):
                if route.startswith("workspace"):
                    yield text, flags, "workspace"
        if args.contrasts:
            yield from paired_examples(args.seed + index, count)

    train, valid = disjoint(samples(files, 0, 3000), samples(files, 1, 400), reserved)
    report = dict(
        mode="gated",
        model=MODEL_ID,
        revision=REVISION,
        input_width=embedding.shape[1],
        device="cpu",
        torch=str(torch.__version__),
        seed=args.seed,
        contrasts=args.contrasts,
        epochs=args.epochs,
        batch_size=args.batch_size,
        routes=ROUTES,
        active_routes=ACTIVE,
        corpora=[f[2] for f in files],
        regression_sha256=digest(REGRESSION),
        excluded_user_prompts=len(reserved),
        training=Counter(row[-1] for row in train),
        validation=Counter(row[-1] for row in valid),
        training_sha256=hashlib.sha256(json.dumps(train).encode()).hexdigest(),
        validation_sha256=hashlib.sha256(json.dumps(valid).encode()).hexdigest(),
    )
    del files
    router, history = fit(
        embedding,
        encode(codec, train),
        encode(codec, valid),
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    args.out.mkdir(exist_ok=False, parents=True)
    torch.save(dict(routes=ROUTES, weights=router.state_dict()), args.out / "router.pt")
    report.update(
        history=history,
        sha256=digest(args.out / "router.pt"),
        parameters=sum(t.numel() for t in router.parameters()),
    )
    (args.out / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
