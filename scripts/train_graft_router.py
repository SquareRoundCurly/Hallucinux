"""Fit the optional Goal 011 gate from earlier training chats and gold workspace turns."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from generate_graft_mixture import explicit, turns
from safetensors.torch import load_file
from torch.nn import functional as F
from train_graft import load_corpus

from neural_vm.graft_language import ChatCodec, digest
from neural_vm.graft_pins import FILES, REVISION
from neural_vm.graft_router import ROUTES, Router


def explanation_requests(rng, n):
    """Negative examples, including requests that mention files and commands."""
    actions = ("cat", "mv", "pwd", "mkdir", "ls", "cd", "echo", "cp", "rm", "touch", "head")
    topics = (
        "wildcards",
        "file extensions",
        "a folder",
        "the shell",
        "a link",
        "a path",
        "stdout",
        "a copy",
        "a pipe",
        "file names",
        "the terminal",
        "an argument",
    )
    for _ in range(n):
        cmd = rng.choice(actions)
        path = "/tmp/" + rng.choice(("alpha", "charlie", "bravo", "delta", "sum", "notes"))
        item = rng.choice(topics)
        yield rng.choice(
            (
                f"Explain {item} in simple terms.",
                f"What's the meaning of {item}?",
                f"How does {cmd} work under Linux?",
                f"What does {cmd} {path} mean? Explain only.",
                f"Suppose I typed {cmd} {path}. What would happen?",
                f"Show me an example using {cmd} without running anything.",
                f"Explain how you might read the file {path}.",
                f"Is '{cmd}' a command or a filename?",
                f"Don't run {cmd}. Explain it briefly.",
                f"How can I write to {path} myself?",
                f"Why would a programmer use {cmd}?",
                f"Describe the difference between {cmd} and {rng.choice(actions)}.",
                f"Explain how to keep a list of {item}.",
                f"Give me a list of three ideas about {item}.",
                f"Tell me about {item} in one sentence.",
            )
        )


def contrasts(seed, count=4500):
    """Match questions with and without a shell request across varied phrasings."""
    rng = Random(seed)
    for _ in range(count):
        flags = rng.choice(((True, True), (False, False), (True, False)))
        a, b = rng.sample(range(100, 999), 2)
        act = rng.choice((f"add {a} and {b}", f"sum {a} and {b}", f"calculate {a} + {b}"))
        prefix = rng.choice(("Please ", "Could you ", "Can you ", "I need you to ", "Just "))
        shell = rng.choice(
            (
                "in a shell",
                "using the terminal",
                "in Linux",
                "with Linux",
                "via the shell",
                "using the shell",
            )
        )
        yield f"{prefix}{act} {shell}.", flags, "workspace_turn"
        yield f"{prefix}{act} mentally.", flags, "base"
        path = "/tmp/" + rng.choice(
            ("document", "booklet", "pocket", "alpha", "sample", "test", "coffee", "blueprint")
        )
        read = rng.choice(
            (
                "tell me the contents of",
                "check what is inside",
                "show me what's in",
                "read out",
                "show the contents of",
                "show what's stored in",
                "show me the text inside",
            )
        )
        yield f"{prefix}{read} {path}?", flags, "workspace_turn"
        scene = rng.choice(
            (
                "our cafe",
                "the market",
                "your project",
                "their team",
                "the game",
                "the school",
                "a typical garden",
                "the island",
            )
        )
        request = rng.choice(
            (
                "Who started",
                "What is",
                "Where is",
                "Which country has",
                "What can I do in",
                "What do people do in",
                "When did they build",
            )
        )
        suffix = rng.choice(
            (
                "Just a word.",
                "Short answer please.",
                "One word.",
                "Give me a brief answer.",
                "Explain in a sentence.",
                "Answer in a few words.",
                "Just the answer.",
                "",
            )
        )
        yield f"{request} {scene}? {suffix}".strip(), flags, "base"
        thing = rng.choice(
            ("color", "book", "hotel", "day", "place", "number", "meal", "song", "pet", "name")
        )
        owner = rng.choice(
            (
                "you suggest",
                "I suggest",
                "I choose",
                "they mention",
                "we settle on",
                "I mention earlier",
                "you pick for me",
                "we decide on",
            )
        )
        yield (
            f"{rng.choice(('Which', 'What'))} {thing} did {owner}? {suffix}".strip(),
            (True, flags[1]),
            "context",
        )


def digressions(seed, count=4400):
    """Ordinary questions during tasks, plus references to prior replies and outputs."""
    rng = Random(seed + 18)
    for _ in range(count):
        topic = rng.choice(
            (
                "an island",
                "that planet",
                "a forest",
                "a peninsula",
                "an atlas",
                "a town",
                "a square",
                "a library",
                "our language",
                "this sport",
                "a currency",
                "a continent",
            )
        )
        city = rng.choice(
            (
                "Peru",
                "Uruguay",
                "Wales",
                "Scotland",
                "Bolivia",
                "Iceland",
                "Albania",
                "Estonia",
                "Algeria",
                "Colombia",
            )
        )
        prompt = rng.choice(
            (
                f"What's the capital of {city}?",
                f"What is the currency of {city}?",
                f"Name the capital city of {city}.",
                f"What is {topic}?",
                f"Tell me about {topic}.",
                f"What languages do people speak in {city}?",
                f"What is the population of {city}?",
            )
        )
        yield prompt, rng.choice(((True, True), (True, False), (False, False))), "base"
        feature = rng.choice(
            (
                "account",
                "hotel",
                "product",
                "fruit",
                "building",
                "color",
                "city",
                "office",
                "firm",
                "team",
                "restaurant",
                "appointment",
                "pet",
                "flight",
            )
        )
        prop = rng.choice(
            ("name", "time", "date", "color", "number", "code", "address", "location")
        )
        before = rng.choice(("Thanks. ", "Okay. ", "All right. ", "Fine. ", "I see. ", ""))
        follow = rng.choice(
            (
                f"What {feature} did you recommend?",
                f"Which {feature} did I propose?",
                f"Which {feature} did you pick?",
                f"What's my new {feature} {prop}?",
                f"Give the {feature} {prop} please.",
                f"What's the updated {feature} {prop}?",
                f"Remind me of that {prop}.",
                f"What was the {feature} {prop} again?",
                f"Who brought the {feature}?",
            )
        )
        yield before + follow, (True, rng.random() < 0.25), "context"
        item = rng.choice(
            (
                "file",
                "terminal",
                "console",
                "command",
                "last read",
                "program",
                "previous line",
                "tool",
                "workspace",
                "note",
            )
        )
        verb = rng.choice(("display", "report", "print", "say", "return", "show", "contain"))
        suffix = rng.choice(
            (
                " Use our chat only.",
                " Don't run that again.",
                " From memory please.",
                " Without another command.",
                " No more tools.",
                " Earlier in our chat.",
                "",
            )
        )
        yield (
            rng.choice(
                (
                    f"What was in that {item} before?",
                    f"What did that {item} {verb} last time?",
                    f"What did the {item} {verb} before?",
                    f"Do you recall the output from that {item}?",
                    f"Which number did the {item} {verb}?",
                )
            )
            + suffix,
            (True, True),
            "context",
        )


def balanced_history(data, seed):
    """Match the same remembered questions to empty sessions as negative examples.

    Direct first turns dominate the standalone pool. Teach interruptions in
    workspace dialogues and references with or without a tool in the history.
    """
    rng = Random(seed + 27)
    for text, flags, label in data:
        if label == "base" and flags == (True, False) and rng.random() < 0.97:
            flags = (False, False) if rng.getrandbits(1) else (True, True)
        yield text, flags, label
        if label == "context":
            yield text, (True, False), label
            yield text, (True, True), label


def examples(current, previous, context, anchors, seed, *, count=12000):
    """Yield (utterance, structural flags, class). Only training sees gold outputs."""
    rng = Random(seed)
    ordinary = [r for r in previous if r["family"].startswith("ordinary_")]
    workspace = [r for r in previous if not r["family"].startswith("ordinary_")]

    def random_flags():
        return rng.choice(((False, False), (True, True), (True, False)))

    for row in rng.choices(ordinary, k=count):
        yield row["chat"][0][1], random_flags(), "base"
    for row in anchors:
        yield row["chat"][0][1], random_flags(), "base"
    for text in explanation_requests(rng, count // 2):
        yield text, random_flags(), "base"
    for row in rng.choices(context, k=count):
        text = list(turns(row["chat"]))[-1][0][1]
        yield text, (True, rng.random() < 0.25), "context"
    for pool in (workspace, current):
        for row in rng.choices(pool, k=count):
            for i, t in enumerate(turns(row["chat"])):
                request = t[0][1]
                # Prior context is vital if earlier turns supplied a missing path.
                # Explicit paths and standalone requests are trained with unrelated
                # history flags too, as in a conversation switching back to tools.
                needs_tool = any(r == "tool" for r, _ in t)
                independent = not i or (not needs_tool) or explicit(t)
                if independent:
                    yield request, random_flags(), "workspace_turn"
                else:
                    yield request, (True, True), "workspace"


def encode(codec, data):
    return [(codec.tokens(text), flags, ROUTES.index(label)) for text, flags, label in data]


def score(router, embedding, data, batch_size):
    correct = Counter()
    totals = Counter()
    device = embedding.device
    router.eval()
    with torch.no_grad():
        for j in range(0, len(data), batch_size):
            group = data[j : j + batch_size]
            inputs = router.batch([(ids, flags) for ids, flags, _ in group], device)
            output = router(embedding, *inputs).argmax(1).tolist()
            for (_, _, label), pred in zip(group, output, strict=True):
                totals[ROUTES[label]] += 1
                correct[ROUTES[label]] += int(pred == label)
    return dict(correct=correct, totals=totals, accuracy=sum(correct.values()) / len(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("artifacts/graft/base"))
    parser.add_argument("--workflows", type=Path, default=Path("artifacts/goal011/workflows"))
    parser.add_argument("--previous", type=Path, default=Path("artifacts/goal010/data-expanded"))
    parser.add_argument("--context", type=Path, default=Path("artifacts/goal011/context"))
    parser.add_argument("--anchors", type=Path, default=Path("artifacts/goal010/anchors"))
    parser.add_argument("--seed", type=int, default=1131)
    parser.add_argument("--history-scale", type=float, default=1.0)
    parser.add_argument("--balanced-history", action="store_true")
    parser.add_argument("--digressions", action="store_true")
    parser.add_argument("--contrasts", action="store_true")
    parser.add_argument(
        "--history-pairs",
        action="store_true",
        help="also present recall questions without a remembered exchange",
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) <= 0 or args.out.exists():
        parser.error("use positive training counts and a new directory")
    if not math.isfinite(args.history_scale) or not 1 <= args.history_scale <= 100:
        parser.error("invalid history scale")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    for name in ("model.safetensors", "tokenizer.json"):
        if digest(args.base / name) != FILES[name]:
            raise ValueError("base file mismatch")
    codec = ChatCodec(args.base / "tokenizer.json")
    embedding = (
        load_file(args.base / "model.safetensors")["model.embed_tokens.weight"]
        .float()
        .to(args.device)
    )
    files = [load_corpus(src) for src in (args.workflows, args.previous, args.context)]
    anchors = json.loads((args.anchors / "manifest.json").read_bytes())
    if anchors["sha256"] != digest(args.anchors / "anchors.jsonl"):
        raise ValueError("anchor digest mismatch")
    aux = [json.loads(line) for line in (args.anchors / "anchors.jsonl").read_bytes().splitlines()]
    train = list(examples(*(c[0] for c in files), aux, args.seed))
    if args.contrasts:
        train.extend(contrasts(args.seed))
    if args.digressions:
        train.extend(digressions(args.seed))
    if args.balanced_history:
        train = list(balanced_history(train, args.seed))
    if args.history_pairs:
        train += [(text, (False, False), "base") for text, _, label in train if label == "context"]
    train_text = {text for text, _, _ in train}
    validation = [
        x
        for x in examples(*(c[1] for c in files), [], args.seed + 1, count=800)
        if x[0] not in train_text
    ]
    if not validation:
        raise ValueError("no independent validation utterances")
    report = dict(
        seed=args.seed,
        contrasts=args.contrasts,
        history_pairs=args.history_pairs,
        digressions=args.digressions,
        balanced_history=args.balanced_history,
        history_scale=args.history_scale,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        revision=REVISION,
        torch=str(torch.__version__),
        routes=ROUTES,
        corpora=[x[2]["manifest_sha256"] for x in files],
        anchors=anchors["sha256"],
        training=Counter(x[-1] for x in train),
        validation=len(validation),
        training_sha256=hashlib.sha256(json.dumps(train).encode()).hexdigest(),
        history=[],
    )
    train = encode(codec, train)
    validation = encode(codec, validation)
    del files
    args.out.mkdir(exist_ok=False, parents=True)
    router = Router().to(args.device)

    # Boost the gradient on the two structural flags relative to the 288
    # lexical features. Fold the scale into the saved weights for inference.
    def scale_history(module, inputs):
        (features,) = inputs
        return (torch.cat([features[:, :-2], features[:, -2:] * args.history_scale], dim=1),)

    hook = router.classifier[0].register_forward_pre_hook(scale_history)
    optimizer = torch.optim.AdamW(router.parameters(), lr=0.001)
    rng = Random(args.seed)
    started = perf_counter()
    for epoch in range(args.epochs):
        router.train()
        rng.shuffle(train)
        for i in range(0, len(train), args.batch_size):
            group = train[i : i + args.batch_size]
            x = router.batch([(ids, flags) for ids, flags, _ in group], args.device)
            target = torch.tensor([v for _, _, v in group], device=args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(router(embedding, *x), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(router.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        metric = score(router, embedding, validation, args.batch_size)
        metric.update(epoch=epoch + 1, seconds=perf_counter() - started)
        print(json.dumps(metric), flush=True)
        report["history"].append(metric)
    hook.remove()
    with torch.no_grad():
        router.classifier[0].weight[:, -2:].mul_(args.history_scale)
    final = score(router, embedding, validation, args.batch_size)
    if final["correct"] != report["history"][-1]["correct"]:
        raise RuntimeError("gate changed after folding the flag normalization")
    torch.save(dict(routes=ROUTES, weights=router.cpu().state_dict()), args.out / "router.pt")
    report.update(
        sha256=digest(args.out / "router.pt"),
        parameters=sum(t.numel() for t in router.parameters()),
    )
    (args.out / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
