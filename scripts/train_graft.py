"""Supervised LoRA training on recorded conversations. No guest calls during fitting."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from neural_vm import graft_qwen_pins as qwen
from neural_vm.graft import FORMAT, SPACED, VM, GraftedLinux, check_identity
from neural_vm.graft_bundle import write_bundle
from neural_vm.graft_curriculum import training_chats
from neural_vm.graft_language import END, digest
from neural_vm.graft_pins import MODEL_ID, REVISION


def batch(samples, device):
    # Right padding cannot enter the causal prefix for any target position.
    ids, targets = zip(*samples, strict=True)
    inputs = pad_sequence(ids, batch_first=True, padding_value=END)[:, :-1]
    labels = pad_sequence(targets, batch_first=True, padding_value=-100)[:, 1:]
    positions = torch.where(labels != -100)
    return inputs.to(device), tuple(p.to(device) for p in positions), labels[positions].to(device)


def examples(codec, seed, n):
    return [tuple(torch.tensor(x) for x in codec.encode(chat)) for chat in training_chats(seed, n)]


def initialize_head(language, trial, base_sha):
    """Continue a verified single adapter, starting a fresh optimizer schedule."""
    meta = json.loads((trial / "training.json").read_bytes())
    path = trial / "adapter.pt"
    sha = digest(path)
    use_qwen = getattr(language, "use_qwen", False)
    if (
        meta["adapter_sha256"] != sha
        or meta["revision"] != (qwen.REVISION if use_qwen else REVISION)
        or not meta["base_before"] == base_sha == meta["base_after"]
        or not meta["vm_before"] == VM == meta["vm_after"]
    ):
        raise ValueError("parent training identity mismatch")
    adapter = torch.load(path, weights_only=True, map_location="cpu")
    check_identity(adapter)
    expected = SPACED if getattr(language, "separate_spaces", False) else FORMAT
    if use_qwen:
        expected = qwen.FORMAT
    if (adapter["format"], adapter["rank"], adapter["layers"]) != (
        expected,
        language.rank,
        language.layers,
    ):
        raise ValueError("parent architecture mismatch")
    language.restore(adapter["weights"])
    return dict(
        adapter_sha256=sha, training_sha256=digest(trial / "training.json"), optimizer="fresh"
    )


def load_corpus(directory):
    """Verify both splits before sampling or constructing the model."""
    manifest = (directory / "manifest.json").read_bytes()
    metadata = json.loads(manifest)
    if not isinstance(metadata, dict) or metadata.get("format") != "neural-vm.graft-data.v1":
        raise ValueError("unexpected corpus format")
    report = {
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "source": metadata.get("source"),
    }
    if "authentic" in metadata:
        report["authentic"] = metadata["authentic"]
    splits = {}
    for split in ("train", "validation"):
        payload = (directory / f"{split}.jsonl").read_bytes()
        checksum = hashlib.sha256(payload).hexdigest()
        info = metadata.get(split)
        if not isinstance(info, dict) or checksum != info.get("sha256"):
            raise ValueError(f"{split} corpus digest mismatch")
        records = [json.loads(line) for line in payload.splitlines()]
        if not records or len(records) != info.get("chats"):
            raise ValueError(f"{split} corpus size mismatch")
        for i, record in enumerate(records, 1):
            chat = record.get("chat") if isinstance(record, dict) else None
            if (
                not isinstance(chat, list)
                or not chat
                or not isinstance(record.get("family"), str)
                or not all(
                    isinstance(item, list)
                    and len(item) == 2
                    and item[0] in ("user", "assistant", "tool")
                    and isinstance(item[1], str)
                    for item in chat
                )
                or chat[0][0] != "user"
                or chat[-1][0] != "assistant"
            ):
                raise ValueError(f"invalid {split} row {i}")
        splits[split] = records
        report[split] = {"sha256": checksum, "chats": len(records)}
    if {r["chat"][0][1] for r in splits["train"]}.intersection(
        r["chat"][0][1] for r in splits["validation"]
    ):
        raise ValueError("training and validation share an opening prompt")
    return splits["train"], splits["validation"], report


def sample_indices(size, count, seed):
    """Choose rows without replacement until each shuffled epoch is exhausted."""
    if size < 1 or count < 1:
        raise ValueError("cannot sample empty epochs")
    rng = random.Random(seed)
    order = []
    while len(order) < count:
        order.extend(rng.sample(range(size), min(size, count - len(order))))
    return order


def bucket_order(order, lengths, seed, batch_size, batches):
    """Keep the sampled rows, shrink padding by grouping similar sequence lengths."""
    rng = random.Random(seed)
    window = batch_size * batches
    result = []
    for start in range(0, len(order), window):
        block = sorted(order[start : start + window], key=lengths.__getitem__)
        groups = [block[i : i + batch_size] for i in range(0, len(block), batch_size)]
        rng.shuffle(groups)
        for group in groups:
            result.extend(group)
    return result


def corpus_examples(codec, corpus, count, seed, batch_size, bucket_batches, *, last_reply=False):
    training, validation, report = corpus
    order = sample_indices(len(training), count, seed)

    def encode(row):
        ids, labels = codec.encode(row["chat"])
        if last_reply:
            if row["chat"][-1][0] != "assistant":
                raise ValueError("final reply supervision requires an assistant answer")
            # Keep all earlier exchanges visible, including commands and tool output.
            start = len(codec.prompt(row["chat"][:-1]))
            labels[:start] = [-100] * start
        return torch.tensor(ids), torch.tensor(labels)

    # Encode repeated rows once. Each pass still has an independent permutation.
    encoded = {i: encode(training[i]) for i in dict.fromkeys(order)}
    lengths = {i: len(x) - 1 for i, (x, _) in encoded.items()}
    if bucket_batches:
        order = bucket_order(order, lengths, seed, batch_size, bucket_batches)
    samples = [encoded[i] for i in order]
    check = [(row["family"].startswith("ordinary_"), encode(row)) for row in validation]
    ordinary = [i for i in order if training[i]["family"].startswith("ordinary_")]
    live = [i for i in order if training[i]["family"].startswith("live_")]
    counts = {i: int((labels != -100).sum()) for i, (_, labels) in encoded.items()}
    report.update(
        input_tokens=sum(lengths[i] for i in order),
        padded_input_tokens=sum(
            max(lengths[i] for i in order[k : k + batch_size]) * batch_size
            for k in range(0, count, batch_size)
        ),
        sampled_indices_sha256=hashlib.sha256(
            json.dumps(order, separators=(",", ":")).encode()
        ).hexdigest(),
        distinct_indices=len(encoded),
        sampled_ordinary_chats=len(ordinary),
        sampled_tokens=sum(counts[i] for i in order),
        sampled_ordinary_tokens=sum(counts[i] for i in ordinary),
        sampled_live_chats=len(live),
        sampled_live_tokens=sum(counts[i] for i in live),
    )
    flags = [training[i]["family"].startswith("ordinary_") for i in order]
    return samples, check, flags


def anchor_examples(directory, codec, base_sha, count, seed):
    """Prepare prefixes for a separate forward KL term, with no hard targets."""
    manifest = json.loads((directory / "manifest.json").read_bytes())
    raw = (directory / "anchors.jsonl").read_bytes()
    if (
        manifest["format"] != "neural-vm.anchors.v1"
        or manifest["revision"] != REVISION
        or manifest["base_sha256"] != base_sha
        or manifest["sha256"] != hashlib.sha256(raw).hexdigest()
    ):
        raise ValueError("anchor teacher or file mismatch")
    encoded = []
    for line in raw.splitlines():
        record = json.loads(line)
        chat = record["chat"]
        if (
            record["family"] != "anchor"
            or type(record["complete"]) is not bool
            or [item[0] for item in chat] != ["user", "assistant"]
            or not chat[1][1].strip()
            or chat[1][1].lstrip().startswith("linux\n")
        ):
            raise ValueError("invalid preservation prefix")
        ids, labels = codec.encode(chat)
        # batch() uses these positions as a mask. Do not teach the model to
        # stop at a length limit, or force the sampled token at any position.
        if not record["complete"]:
            labels = [-100 if value == END else value for value in labels]
        encoded.append((torch.tensor(ids), torch.tensor(labels)))
    if len(encoded) != manifest["count"]:
        raise ValueError("anchor count mismatch")
    order = sample_indices(len(encoded), count, seed)
    return [encoded[i] for i in order], {
        "sha256": manifest["sha256"],
        "manifest_sha256": digest(directory / "manifest.json"),
        "prefixes": len(encoded),
        "sampled": count,
        "distinct_indices": len(set(order)),
    }


def forward_kl(model, inputs, positions, student=None):
    """Compare next-token distributions with and without the adapter."""
    with torch.no_grad():
        try:
            model.language.toggle(False)
            teacher = model(inputs, positions)
        finally:
            model.language.toggle(True)
    if student is None:
        student = model(inputs, positions)
    return F.kl_div(
        student.log_softmax(-1),
        teacher.log_softmax(-1),
        reduction="batchmean",
        log_target=True,
    )


def preservation_loss(model, inputs, positions, labels, logits, ordinary, *, end=END):
    """Keep the original next-token distribution on ordinary answer content.

    Supervise END and tool routing only with the labels. The frozen teacher
    sees exactly the same prefix at each selected target as the student.
    """
    flags = torch.tensor(ordinary, dtype=torch.bool, device=labels.device)
    selected = (flags[positions[0]] & (labels != end)).nonzero().flatten()
    if not selected.numel():
        return logits.new_zeros(())
    return forward_kl(model, inputs, tuple(p[selected] for p in positions), logits[selected])


def training_loss(logits, labels, rows, chat_count, mode):
    if mode == "token":
        return F.cross_entropy(logits, labels)
    if mode != "chat":
        raise ValueError("invalid loss weighting")
    losses = F.cross_entropy(logits, labels, reduction="none")
    counts = losses.new_zeros(chat_count).scatter_add_(0, rows, torch.ones_like(losses))
    return (losses / counts[rows]).sum() / chat_count


@torch.no_grad()
def validate(model, examples, device, batch_size):
    """Report teacher-forced per-token metrics, including the final partial batch."""
    groups = {}
    for ordinary, sample in examples:
        groups.setdefault("ordinary" if ordinary else "workspace", []).append(sample)
    totals = dict(chats=0, tokens=0, correct=0, nll=0.0)
    breakdown = {}
    for name, samples in groups.items():
        counts = dict(chats=len(samples), tokens=0, correct=0, nll=0.0)
        for i in range(0, len(samples), batch_size):
            x, pos, y = batch(samples[i : i + batch_size], device)
            logits = model(x, pos)
            counts["tokens"] += y.numel()
            counts["correct"] += int((logits.argmax(-1) == y).sum())
            counts["nll"] += F.cross_entropy(logits, y, reduction="sum").item()
        for key in totals:
            totals[key] += counts[key]
        breakdown[name] = counts
    for counts in [totals, *breakdown.values()]:
        counts["token_accuracy"] = counts["correct"] / counts["tokens"]
        counts["loss"] = counts.pop("nll") / counts["tokens"]
    return dict(**totals, by_kind=breakdown)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--qwen", action="store_true", help="use the pinned Goal 012 backbone")
    parser.add_argument(
        "--kernel", type=Path, default=Path("artifacts/unkernel/full-model/compact.pt")
    )
    parser.add_argument("--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt"))
    parser.add_argument("--out", type=Path, help="new directory for each corpus experiment")
    parser.add_argument("--data", type=Path, help="directory produced by generate_graft_data.py")
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--loss", choices=("token", "chat"), default="token")
    parser.add_argument(
        "--bucket-batches",
        type=int,
        default=0,
        help="group similar length examples within this many batches (requires --data)",
    )
    parser.add_argument(
        "--preserve", type=float, default=0.0, help="ordinary answer KL weight (requires --data)"
    )
    parser.add_argument("--anchors", type=Path, help="optional frozen decoder prefix corpus")
    parser.add_argument("--anchor-weight", type=float, default=0.0)
    parser.add_argument("--anchor-batch", type=int, default=4)
    parser.add_argument("--adapter-only", action="store_true", help="skip bundle creation")
    parser.add_argument(
        "--init-from", type=Path, help="load a parent trial before a fresh schedule"
    )
    parser.add_argument(
        "--separate-spaces",
        action="store_true",
        help="isolate whitespace uniformly before BPE for a copying trial",
    )
    parser.add_argument(
        "--last-reply", action="store_true", help="supervise only the final answer and END"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=9009)
    parser.add_argument("--lr", type=float, default=0.0007)
    args = parser.parse_args()
    args.base = args.base or Path("artifacts/goal012/base" if args.qwen else "artifacts/graft/base")
    if args.qwen and (not args.data or args.separate_spaces or args.anchors or args.layers > 24):
        parser.error("--qwen requires a corpus, native tokenizer, no legacy anchors and ≤24 layers")
    if min(args.steps, args.batch_size) <= 0 or not 0 < args.lr <= 0.01:
        parser.error("invalid training schedule")
    if not math.isfinite(args.preserve) or args.preserve < 0 or (args.preserve and not args.data):
        parser.error("--preserve must be nonnegative and requires a corpus when positive")
    if args.bucket_batches < 0 or (args.bucket_batches and not args.data):
        parser.error("--bucket-batches must be nonnegative and requires a corpus when positive")
    if (
        not math.isfinite(args.anchor_weight)
        or args.anchor_weight < 0
        or bool(args.anchors) != bool(args.anchor_weight)
        or args.anchor_batch < 1
        or (args.anchors and not args.data)
    ):
        parser.error("use --anchors with --data, a positive --anchor-weight and --anchor-batch")
    if (args.last_reply or args.separate_spaces or args.init_from) and not args.data:
        parser.error("--last-reply, --init-from and --separate-spaces require a corpus")
    if not 1 <= args.layers <= 30 or not 1 <= args.rank <= 64:
        parser.error("layers must be in [1, 30] and rank in [1, 64]")
    trial = (
        args.data is not None
        or args.adapter_only
        or (args.layers, args.rank, args.loss) != (16, 16, "token")
    )
    if trial and (args.out is None or args.out.exists()):
        parser.error("choose a new --out directory for each experiment")
    args.out = args.out or Path("artifacts/graft")
    try:
        corpus = load_corpus(args.data) if args.data else None
        args.out.mkdir(exist_ok=not trial, parents=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    torch.set_num_threads(1 if args.device == "cuda" else 4)
    torch.manual_seed(args.seed)
    model = GraftedLinux(
        args.base,
        args.kernel,
        args.ready,
        device=args.device,
        layers=args.layers,
        rank=args.rank,
        use_qwen=args.qwen,
    )
    language = model.language
    if args.separate_spaces:
        language.codec = language.codec.spaced()
        language.separate_spaces = True
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=args.lr, weight_decay=0.01, fused=args.device == "cuda"
    )
    base_sha = language.base_digest()
    count = args.steps * args.batch_size
    if corpus:
        # Mix short direct answers and longer workspace exchanges in each batch.
        samples, check, flags = corpus_examples(
            language.codec,
            corpus,
            count,
            args.seed,
            args.batch_size,
            args.bucket_batches,
            last_reply=args.last_reply,
        )
        probe = [sample for _, sample in check[: min(args.batch_size, 16)]]
    else:
        # Preserve Goal 009's curriculum and length-bucketed training order.
        samples = examples(language.codec, args.seed, count)
        samples.sort(key=lambda s: len(s[0]))
        probe = examples(language.codec, args.seed + 1, 16)
    groups = [samples[k : k + args.batch_size] for k in range(0, len(samples), args.batch_size)]
    if not corpus:
        random.Random(args.seed).shuffle(groups)
    validation = batch(probe, args.device)
    with torch.no_grad():
        x, pos, y = validation
        initial = model(x, pos)
        language.toggle(False)
        torch.testing.assert_close(initial, model(x, pos), rtol=0, atol=0)
        language.toggle(True)
        baseline = F.cross_entropy(initial, y).item()
    report = dict(
        model=qwen.MODEL_ID if args.qwen else MODEL_ID,
        revision=qwen.REVISION if args.qwen else REVISION,
        device=args.device,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
        vm_before=model.check_vm(),
        base_before=base_sha,
        zero_adapter_exact=True,
        frozen_language=sum(p.numel() for p in language.parameters() if not p.requires_grad),
        trainable=sum(p.numel() for p in parameters),
        rank=language.rank,
        layers=language.layers,
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        training_examples=len(samples),
        supervision="synthetic, assistant text and END only",
        validation_loss_before=baseline,
    )
    if trial:
        report.update(loss=args.loss, adapter_only=args.adapter_only, validation_probe=len(probe))
    if args.init_from:
        report["parent"] = initialize_head(language, args.init_from, base_sha)
        report["base_validation_loss"] = baseline
        with torch.no_grad():
            report["validation_loss_before"] = F.cross_entropy(model(x, pos), y).item()
    if args.anchors:
        anchors, metadata = anchor_examples(
            args.anchors, language.codec, base_sha, args.steps * args.anchor_batch, args.seed + 1
        )
        report["anchors"] = dict(**metadata, weight=args.anchor_weight, batch=args.anchor_batch)
    if corpus:
        report["corpus"] = corpus[2]
        report["preserve"] = args.preserve
        report["bucket_batches"] = args.bucket_batches
        if args.separate_spaces:
            report["separate_spaces"] = True
        if corpus[2]["sampled_live_chats"]:
            report["supervision"] = "synthetic and forced guest examples, assistant and END only"
        if args.last_reply:
            report["supervision"] = "final assistant reply and END only"
    print(json.dumps(report), flush=True)
    history = []
    warm = min(15, args.steps)
    started = time.perf_counter()
    for i, group in enumerate(groups, 1):
        ids, positions, labels = batch(group, args.device)
        decay = (i - warm) / max(1, args.steps - warm)
        lr = args.lr * (
            i / warm if i <= warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * decay))
        )
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        logits = model(ids, positions)
        loss = training_loss(logits, labels, positions[0], len(group), args.loss)
        if args.preserve:
            start = (i - 1) * args.batch_size
            kl = preservation_loss(
                model,
                ids,
                positions,
                labels,
                logits,
                flags[start : start + len(group)],
                end=language.codec.end,
            )
            loss = loss + args.preserve * kl
        loss.backward()
        if args.anchors:
            start = (i - 1) * args.anchor_batch
            aid, apos, _ = batch(anchors[start : start + args.anchor_batch], args.device)
            anchor_kl = forward_kl(model, aid, apos)
            # Accumulate gradients separately to bound peak memory on long chats.
            (args.anchor_weight * anchor_kl).backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if i == 1 or i % 25 == 0 or i == args.steps:
            with torch.no_grad():
                logits = model(x, pos)
                metric = dict(
                    step=i,
                    train_loss=loss.item(),
                    validation_loss=F.cross_entropy(logits, y).item(),
                    validation_token_accuracy=(logits.argmax(-1) == y).float().mean().item(),
                    elapsed_seconds=time.perf_counter() - started,
                )
                if args.preserve:
                    metric["ordinary_kl"] = kl.item()
                if args.anchors:
                    metric["anchor_kl"] = anchor_kl.item()
                    metric["train_loss"] += args.anchor_weight * anchor_kl.item()
            history.append(metric)
            print(json.dumps(metric), flush=True)
    train_seconds = time.perf_counter() - started
    if corpus:
        report["validation_full"] = validate(model, check, args.device, min(16, args.batch_size))
    report.update(
        history=history,
        train_seconds=train_seconds,
        base_after=language.base_digest(),
        vm_after=model.check_vm(),
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
    )
    if report["base_after"] != base_sha or not any(p.grad is not None for p in parameters):
        raise RuntimeError("expected only adapter updates")
    adapter = model.export_adapter()
    torch.save(adapter, args.out / "adapter.pt")
    report["adapter_sha256"] = digest(args.out / "adapter.pt")
    if not args.adapter_only:
        bundle = args.out / ("linux-0.5b.nvm" if args.qwen else "linux-135m.nvm")
        write_bundle(bundle, args.base, args.kernel, adapter)
        report.update(bundle_bytes=bundle.stat().st_size, bundle_sha256=digest(bundle))
    (args.out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
