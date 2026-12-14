"""Sample ordinary language prefixes for a separate, teacher-KL-only experiment."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from random import Random

import torch

from neural_vm.graft_language import CONTEXT, END, SYSTEM, Language
from neural_vm.graft_pins import FILES, MODEL_ID, REVISION

_NAMES = (
    "Alma Ezra Mo Nadia Devin Grace Talia Rico Milo Beck Rosa Jun Flora Vic Francis "
    "Emil Mina Ali Leon Cleo Nell Eden Arlo Joy Carmen Sage Kit Jules Connie Drew Dana Zara"
).split()
_TONES = (
    "gentle cheerful tactful wry warm playful curious thoughtful formal calm sincere casual".split()
)
_ACTIVITIES = (
    "baking bread|sketching portraits|making pottery|designing puzzles|playing chess|"
    "making puppets|learning calligraphy|sewing costumes|telling jokes|drawing comics|"
    "creating collages|making soap|painting with oils|taking portraits|learning to juggle|"
    "dancing salsa|making candles|folding origami|baking pastries|weaving baskets|"
    "knitting scarves|collecting stamps|writing poetry|blending spices|learning improv|"
    "building kites|making jewelry|designing board games|taking landscape photos|"
    "sculpting with clay|baking cookies|drawing cartoons"
).split("|")
_EVENTS = (
    "a flea market|a craft fair|a puppet show|a costume party|a comedy night|a chess meetup|"
    "a puzzle contest|a pottery workshop|a poetry reading|a charity auction|a dance class|"
    "a harvest festival|a cooking contest|a fashion show|a talent show|a science fair|"
    "a comic convention|a cultural festival|a film screening|a bake sale|a photo exhibition|"
    "a storytelling contest|a kite festival|a robotics workshop|a sports festival|a magic show"
).split("|")
_ITEMS = (
    "a striped scarf|a tiny vase|a wax seal|an old key|a lucky coin|a carved mask|a silk ribbon|"
    "a glass marble|a toy dragon|a leather wallet|a silver ring|a wool hat|a face mask|"
    "a sketch pad|a mirror|a funny hat|a button|a striped cap|a toy block|a chess piece|"
    "a paper crane|an empty jar|a small compass|a miniature boat|a painted rock|a dried flower"
).split("|")
_SITUATIONS = (
    "I don't know how to start.|I finally did it!|I almost gave up.|I wish you had been there.|"
    "Can I bring a friend?|I thought it would be easier.|Do you want to join me?|"
    "I'm worried I'll make a mistake.|I had an amazing time.|I can't wait to try it again.|"
    "I could use a little help.|Everyone else seems so confident.|I have my doubts."
).split("|")
_TEMPLATES = (
    "My friend {a} just took up {activity}. Suggest a {tone} question to ask about it.",
    "Give {a} a beginner tip for {activity}. Keep the tone {tone}.",
    "What's a {tone} way for {a} to describe {activity} in a personal profile?",
    "Suggest a club name for {a} and {b}. They enjoy {activity}.",
    "How could {a} help {b} feel more confident about {activity}?",
    "I tried {activity} with {a}. Help me start a {tone} journal entry about it.",
    "Write a {tone} title for a blog post by {a} about {activity}.",
    "I mentioned {activity} to {a}. They said, '{quote}' How can I respond?",
    "{a} is taking {b} to {event}. What could they talk about on the way?",
    "Suggest a {tone} opening line for {a}, who is hosting {event}.",
    "Pretend you met {a} at {event}. Write a {tone} greeting.",
    "At {event}, {a} tells {b}, '{quote}' What might {b} say next?",
    "What would be a {tone} caption for a photo of {a} at {event}?",
    "Describe {event} from the perspective of {a} in a {tone} voice.",
    "{a} and {b} are planning {event}. Suggest a decision they should make early.",
    "Rewrite '{quote}' as a {tone} text from {a} to {b}.",
    "Help {a} ask {b} for advice about {activity} in a {tone} way.",
    "{a} left {item} at {event}. Draft a message asking if anyone found it.",
    "Make up a {tone} story title involving {a} and {item}.",
    "{a} notices {item} at {event}. Give me a surprising detail about it.",
    "How could {a} use {item} as a prop in a short scene with {b}?",
    "Write a {tone} line of dialogue where {a} offers {b} a gift of {item}.",
    "Imagine {item} could speak to {a}. What might it say in a {tone} voice?",
    "Start a fictional scene with {a} giving {item} to {b} at {event}.",
    "{a} and {b} have different tastes. Why might they both like {activity}?",
    "{a} loves {activity}. Explain how this hobby could help someone prepare for {event}.",
    "Is {item} a useful thing for {a} to bring to {event}? Give a reason.",
    "What detail could I mention to make a review of {event} sound {tone}?",
    "Suggest a small challenge for {a}, who has just started {activity}. Make it {tone}.",
    "Can you think of a {tone} analogy between {activity} and going to {event}?",
)


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def prompts(seed):
    """Local prompt sampler. The benchmark can veto a sample only after it is drawn."""
    rng = Random(seed)
    seen = set()
    while True:
        for _ in range(100):
            a, b = rng.sample(_NAMES, 2)
            prompt = rng.choice(_TEMPLATES).format(
                a=a,
                b=b,
                tone=rng.choice(_TONES),
                activity=rng.choice(_ACTIVITIES),
                event=rng.choice(_EVENTS),
                item=rng.choice(_ITEMS),
                quote=rng.choice(_SITUATIONS),
            )
            key = normalize(prompt)
            if key not in seen:
                seen.add(key)
                yield prompt
                break
        else:
            raise ValueError("ran out of distinct prompts")


def exclusions():
    from generate_graft_retention import evaluation_guard

    from neural_vm.graft_language_audit import EXPLANATIONS, PASSAGES, ordinary, workspace
    from neural_vm.graft_probes import probes

    histories, terms = evaluation_guard()
    blocked = {normalize(text) for chat in histories for role, text in chat if role == "user"}
    for case in (*ordinary(), *workspace(), *probes("dev"), *probes("test")):
        blocked.update(normalize(text) for role, text in case.chat if role == "user")
        blocked.update(normalize(t) for t in (case.target, *case.alternatives))
    for question, criterion in EXPLANATIONS:
        blocked.update(map(normalize, (question, question + " Use one short sentence.", criterion)))
    for _, question, paragraph in PASSAGES:
        blocked.update(map(normalize, (question, paragraph)))
    topics = (
        "swans quartet ferry plums train choir pears vans hamlet shakespeare mona lisa whale "
        "galaxy solar photosynthesis dioxide portuguese everest piano tram rehearsal mango mint "
        "bronze suitcase suitcases gate rain raining cyclist tire shadow towel spoon sunlight "
        "assignment parcel elevator footprints snow curtain feathers puddles calendar picnic "
        "garden postcards trees neighborhood music borrowed multiply subtract arithmetic"
    )
    return blocked, terms.union(topics.split())


def reject(text, guard):
    if not text.strip() or "\ufffd" in text or any(not c.isprintable() and c != "\n" for c in text):
        return "invalid_text"
    if re.search(
        r"(?im)\b(?:linux|shell|bash)\b|/tmp/|[<>$`]|^\s*(?:cat|pwd|expr|uname|echo|sh|ls|cd)\b",
        text,
    ):
        return "command_or_marker"
    blocked, terms = guard
    key = normalize(text)
    if not key:
        return "invalid_text"
    if key in blocked or terms.intersection(key.split()):
        return "held_out"
    return None


@torch.inference_mode()
def greedy(model, prompts, device, max_tokens):
    """Causal right padding. Select the last real position independently in each row."""
    heads = [model.codec.prompt([("user", text)]) for text in prompts]
    width = max(map(len, heads))
    capacity = width + max_tokens
    if capacity > CONTEXT:
        raise ValueError("anchor exceeds decoder context")
    ids = torch.tensor([h + [END] * (capacity - len(h)) for h in heads], device=device)
    rows = torch.arange(len(heads), device=device)
    starts = torch.tensor(list(map(len, heads)), device=device)
    done = torch.zeros_like(rows, dtype=torch.bool)
    finite = torch.ones_like(done)
    for step in range(max_tokens):
        last = starts + step - 1
        logits = model(ids[:, : width + step], (rows, last))
        scores, tokens = logits.max(-1)
        finite &= done | torch.isfinite(scores)
        ids[rows, last + 1] = tokens.masked_fill(done, END)
        done |= tokens == END
    if not finite.all():
        raise ValueError("nonfinite teacher logits")
    columns = starts[:, None] + torch.arange(max_tokens, device=device)
    return ids.gather(1, columns).tolist()


def continuation(codec, tokens, guard):
    complete = END in tokens
    content = tokens[: tokens.index(END)] if complete else tokens
    try:
        text = codec.render(content)
        if codec.tokens(text) != content:
            return None, "roundtrip"
    except ValueError:
        return None, "invalid_tokens"
    problem = reject(text, guard)
    if problem:
        return None, problem
    return (text, complete), None


def generate(out, base, *, count=12_000, seed=1016, batch_size=48, max_tokens=32, device="cuda"):
    if out.exists():
        raise FileExistsError("choose a new output directory")
    if min(batch_size, count) < 1 or not 1 <= max_tokens <= 32:
        raise ValueError("expected positive batch size and count, and 1-32 tokens")
    guard = exclusions()
    stream = prompts(seed)
    torch.manual_seed(seed)
    model = Language(base, device=device).eval()
    model.toggle(False)
    accepted, reasons = [], Counter()
    attempts = 0
    while len(accepted) < count:
        size = min(batch_size, count - len(accepted), 4 * count - attempts)
        if size == 0:
            raise ValueError(f"too many rejected continuations: {dict(reasons)}")
        batch = [next(stream) for _ in range(size)]
        if any(reject(prompt, guard) for prompt in batch):
            raise ValueError("prompt failed the exclusion audit")
        tokens = greedy(model, batch, device, max_tokens)
        attempts += size
        for prompt, ids in zip(batch, tokens, strict=True):
            result, reason = continuation(model.codec, ids, guard)
            if reason:
                reasons[reason] += 1
                continue
            text, complete = result
            chat = [("user", prompt), ("assistant", text)]
            accepted.append(dict(family="anchor", chat=chat, complete=complete))
        if attempts % 1000 < size:
            print(f"{len(accepted)} accepted from {attempts} prompts", flush=True)

    payload = b"".join(
        (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode() for row in accepted
    )
    complete = sum(row["complete"] for row in accepted)
    report = dict(
        format="neural-vm.anchors.v1",
        source="Frozen base continuations for teacher KL only. Unverified text.",
        sha256=hashlib.sha256(payload).hexdigest(),
        count=len(accepted),
        complete=complete,
        truncated=len(accepted) - complete,
        attempts=attempts,
        rejected=dict(reasons),
        seed=seed,
        batch_size=batch_size,
        max_tokens=max_tokens,
        sampling="right-padded greedy through END or token limit",
        model=MODEL_ID,
        revision=REVISION,
        files=FILES,
        adapters=False,
        system=SYSTEM,
        base_sha256=model.base_digest(),
        device=device,
        dtype=str(model.embedding.dtype),
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
        torch=str(torch.__version__),
        audit="Goal 009, Goal 010 dev/test and supplemental",
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "anchors.jsonl").write_bytes(payload)
    (out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for KL prefixes")
    parser.add_argument("--base", type=Path, default=Path("artifacts/graft/base"))
    parser.add_argument("--count", type=int, default=12_000)
    parser.add_argument("--seed", type=int, default=1016)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        result = generate(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
