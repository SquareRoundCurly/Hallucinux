"""Supervised LoRA training on synthetic conversations. No guest calls during fitting."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from neural_vm.graft import GraftedLinux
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("artifacts/graft/base"))
    parser.add_argument(
        "--kernel", type=Path, default=Path("artifacts/unkernel/full-model/compact.pt")
    )
    parser.add_argument("--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/graft"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=9009)
    parser.add_argument("--lr", type=float, default=0.0007)
    args = parser.parse_args()
    if min(args.steps, args.batch_size) <= 0 or not 0 < args.lr <= 0.01:
        parser.error("invalid training schedule")
    torch.set_num_threads(1 if args.device == "cuda" else 4)
    torch.manual_seed(args.seed)
    args.out.mkdir(exist_ok=True, parents=True)
    model = GraftedLinux(args.base, args.kernel, args.ready, device=args.device)
    language = model.language
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=args.lr, weight_decay=0.01, fused=args.device == "cuda"
    )
    base_sha = language.base_digest()
    samples = examples(language.codec, args.seed, args.steps * args.batch_size)
    # Bucket by length to limit padding, then shuffle the batches.
    samples.sort(key=lambda s: len(s[0]))
    groups = [samples[k : k + args.batch_size] for k in range(0, len(samples), args.batch_size)]
    random.Random(args.seed).shuffle(groups)
    validation = batch(examples(language.codec, args.seed + 1, 16), args.device)
    with torch.no_grad():
        x, pos, y = validation
        initial = model(x, pos)
        language.toggle(False)
        torch.testing.assert_close(initial, model(x, pos), rtol=0, atol=0)
        language.toggle(True)
        baseline = F.cross_entropy(initial, y).item()
    report = dict(
        model=MODEL_ID,
        revision=REVISION,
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
        loss = F.cross_entropy(logits, labels)
        loss.backward()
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
            history.append(metric)
            print(json.dumps(metric), flush=True)
    report.update(
        history=history,
        train_seconds=time.perf_counter() - started,
        base_after=language.base_digest(),
        vm_after=model.check_vm(),
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
    )
    if report["base_after"] != base_sha or not any(p.grad is not None for p in parameters):
        raise RuntimeError("expected only adapter updates")
    adapter = model.export_adapter()
    torch.save(adapter, args.out / "adapter.pt")
    bundle = args.out / "linux-135m.nvm"
    write_bundle(bundle, args.base, args.kernel, adapter)
    report.update(
        bundle_bytes=bundle.stat().st_size,
        bundle_sha256=digest(bundle),
        adapter_sha256=digest(args.out / "adapter.pt"),
    )
    (args.out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
