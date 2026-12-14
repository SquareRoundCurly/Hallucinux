"""Recheck the three Goal 010 warm targets on one deployed Linux bundle."""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import benchmark_graft_latency as bench

EVIDENCE = bench.ROOT / "examples/graft/goal-010.json"
WARMUP = "Save 12345 in /tmp/orbit"


def call_record(call):
    result = call.result
    return dict(
        command=call.command,
        text=result.text,
        status=result.status,
        steps=result.steps,
        host_calls=result.host_calls,
        stdout_hex=result.stdout.hex(),
    )


def measure(model, prompt, start, save, prelude=None):
    """Use Goal 010 timing boundaries while retaining a different natural prelude."""
    begin = time.perf_counter()
    session = model.open(start)
    row = dict(prompt=prompt, restore_s=time.perf_counter() - begin, prelude_s=0.0)
    if session.chat:
        raise RuntimeError("expected an empty transcript on restore")
    driver = session.workspace._driver
    row["initial"] = bench.state_digest(driver)
    if prelude:
        try:
            prior = model.turn(session, prelude)
        except (ValueError, RuntimeError) as exc:
            return dict(row, error=str(exc), stage="prelude")
        row.update(
            prelude_s=prior.seconds,
            prelude=dict(
                prompt=prelude, answer=prior.answer, calls=list(map(call_record, prior.calls))
            ),
        )
    prior_count = len(session.chat)
    events, frames, lengths = [], [], []
    run = driver.run
    language = model.language
    generate = language.generate

    def capture(stage, state, request, reply):
        if stage == "after_host":
            events.append(
                (state.guest_transitions, request, reply, bytes(state.runtime.host.stdout))
            )

    def observed(*args, **kwargs):
        return run(*args, observer=capture, **kwargs)

    def decode(*args, **kwargs):
        begin = time.perf_counter()
        text = generate(*args, **kwargs)
        frames.append((text, time.perf_counter() - begin))
        return text

    def tally(render):
        def count(tokens):
            # The decoder calls render once on EOS, with the payload IDs only.
            lengths.append(len(tokens) + 1)
            return render(tokens)

        return count

    with (
        patch.object(driver, "run", observed),
        patch.object(language, "generate", decode),
        ExitStack() as counters,
    ):
        codecs = [language.codec]
        if hasattr(language, "workspace") and language.workspace.codec is not language.codec:
            codecs.append(language.workspace.codec)
        for codec in codecs:
            counters.enter_context(patch.object(codec, "render", tally(codec.render)))
        begin = time.perf_counter()
        try:
            turn = model.turn(session, prompt)
        except (ValueError, RuntimeError) as exc:
            return dict(
                row,
                stage="turn",
                error=str(exc),
                elapsed_s=time.perf_counter() - begin,
                completed_generations=frames,
                imports=len(events),
            )
        turn_s = time.perf_counter() - begin

    predicted = [text for role, text in session.chat[prior_count:] if role == "assistant"]
    if not frames or [text for text, _ in frames] != predicted or len(lengths) != len(frames):
        raise RuntimeError("timed generations, token counts and assistant transcript disagree")
    calls = list(map(call_record, turn.calls))
    imports = sum(c["host_calls"] for c in calls)
    decoder_s = sum(seconds for _, seconds in frames)
    row.update(
        transcript=session.chat,
        calls=calls,
        answer=turn.answer,
        turn_s=turn_s,
        guest_s=sum(c.result.seconds for c in turn.calls),
        decoder_s=decoder_s,
        generated_tokens=sum(lengths),
        decoder_ms_per_token=1000 * decoder_s / sum(lengths),
        generations=[
            dict(text=text, seconds=seconds, tokens=n, ms_per_token=1000 * seconds / n)
            for (text, seconds), n in zip(frames, lengths, strict=True)
        ],
        boundaries=bench.boundary_hash(events, imports, save.with_suffix(".jsonl")),
        final=bench.state_digest(driver),
    )
    begin = time.perf_counter()
    session.workspace.save(save)
    row.update(
        save_s=time.perf_counter() - begin,
        snapshot_sha256=bench.digest(save),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return row


def compare(row, old):
    """Check all published execution fields after timing. No reference data enters inference."""
    expected = old["matched"]
    actual = {field: row.get(field) for field in ("initial", "final", "boundaries", "answer")}
    if len(row.get("calls", [])) == 1:
        actual.update(row["calls"][0])
    different = [k for k, v in expected.items() if actual.get(k) != v]
    if row["prompt"] != old["prompt"]:
        different.append("prompt")
    row["guest_exact"] = not set(different).difference({"answer"})
    if old["kind"] == "arithmetic":
        prior = row.get("prelude", {})
        if prior.get("calls") != [] or prior.get("answer") != "Paris":
            different.append("prelude")
    row["differences"] = different
    row["protocol_exact"] = not different


def summarize(rows, warmup_exact):
    result = {}
    for kind, (metric, target) in bench.WORK.items():
        subset = [r for r in rows if r["kind"] == kind]
        valid = [r for r in subset if r["guest_exact"]]
        strict = sum(r["protocol_exact"] for r in subset)
        stats = {}
        if valid:
            for field in (
                "turn_s",
                "guest_s",
                "decoder_s",
                "decoder_ms_per_token",
                "restore_s",
                "save_s",
            ):
                stats[field] = bench.stats([r[field] for r in valid])
        # Do not silently drop bad inputs when comparing against a target.
        within = stats[metric]["median"] <= target if valid and len(valid) == len(subset) else None
        result[kind] = dict(
            attempts=len(subset),
            matched_guest=len(valid),
            matched_protocol=strict,
            metric=metric,
            target_s=target,
            measured_within_target=within,
            target_met=within if warmup_exact and strict == len(subset) == 5 else None,
            measurements=stats,
        )
    return result


def trials(model, out, rounds, prior, report, persist):
    warm = report["warmup"] = measure(model, WARMUP, None, out / "warm.pt")
    warm["exact"] = (
        warm.get("answer") == "Saved."
        and len(warm.get("calls", [])) == 1
        and warm["calls"][0]["command"] == "echo 12345 > /tmp/orbit"
        and warm["calls"][0]["status"] == "console"
        and not warm["calls"][0]["text"]
        and warm["calls"][0]["steps"] > 0
        and warm["calls"][0]["host_calls"] > 0
    )
    persist()
    rows = report["turns"] = []
    for i in range(rounds):
        write = out / f"{i}-write.pt"
        for kind in bench.WORK:
            prompt = bench.case(kind, i)[0]
            print(i + 1, kind, prompt, flush=True)
            if kind == "read" and not write.exists():
                row = dict(prompt=prompt, skipped="preceding write produced no snapshot")
            else:
                row = measure(
                    model,
                    prompt,
                    write if kind == "read" else None,
                    out / f"{i}-{kind}.pt",
                    bench.PRELUDE if kind == "arithmetic" else None,
                )
            row.update(kind=kind, index=i)
            compare(row, prior[i, kind])
            rows.append(row)
            report["summary"] = summarize(rows, warm["exact"])
            persist()
            print(row.get("answer"), row.get("turn_s"), row["differences"], flush=True)


def language_digest(language):
    """Include all heads, learned routing tensors and fixed parameters."""
    result = hashlib.sha256()
    for name, value in sorted(language.state_dict().items()):
        result.update(bench.encode([name, str(value.dtype), list(value.shape)]))
        result.update(value.detach().cpu().contiguous().numpy())
    return result.hexdigest()


def run(args, report, persist):
    import torch

    import neural_vm
    from neural_vm.graft import GraftedLinux

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = Path(neural_vm.__file__).resolve().parents[1]
    prior = json.loads(EVIDENCE.read_text())["performance"]

    def inputs():
        return dict(
            source_sha256=bench.source_digest(source),
            bundle_sha256=bench.digest(args.bundle),
            ready_sha256=bench.digest(args.ready),
            benchmark_sha256=bench.digest(Path(__file__)),
            helpers_sha256=bench.digest(Path(bench.__file__)),
            evidence_sha256=bench.digest(EVIDENCE),
        )

    hashes = inputs()
    if hashes["ready_sha256"] != prior["ready_sha256"]:
        raise ValueError("use the original Goal 010 prompt checkpoint")
    report.update(
        **hashes,
        affinity=sorted(os.sched_getaffinity(0)),
        python=sys.version,
        platform=platform.platform(),
        compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        device="cpu",
        rounds=args.rounds,
    )
    begin = time.perf_counter()
    model = GraftedLinux.load(args.bundle, args.ready, device="cpu")
    report["load_s"] = time.perf_counter() - begin
    with ZipFile(args.bundle) as archive:
        report["adapter_sha256"] = json.loads(archive.read("manifest.json"))["adapter_sha256"]
    report["dtype"] = str(model.language.embedding.dtype)

    def identity():
        return dict(
            kernel=model.check_vm(),
            base=model.language.base_digest(),
            language_sha256=language_digest(model.language),
        )

    report["before"] = identity()
    control = prior["workers"]["candidate"]
    if (
        any(report["before"][k] != control[k] for k in ("kernel", "base"))
        or report["dtype"] != control["dtype"]
    ):
        raise RuntimeError("frozen kernel, decoder or precision differs from Goal 010")
    lookup = {(p["index"], p["kind"]): p for p in prior["pairs"]}
    with (
        patch.object(subprocess, "Popen", bench.blocked),
        patch.object(os, "system", bench.blocked),
    ):
        trials(model, args.out, args.rounds, lookup, report, persist)
    report["after"] = identity()
    if inputs() != hashes or report["before"] != report["after"]:
        raise RuntimeError("source, artifacts or weights changed during measurement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="new directory for the report and snapshots"
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt"))
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--rounds", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    if args.cpu not in os.sched_getaffinity(0):
        parser.error("unavailable CPU")
    os.sched_setaffinity(0, {args.cpu})
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(
        complete=False, scope="One deployed bundle, serial warm turns, no paired speedup."
    )

    def persist():
        scratch = args.out / "report.tmp"
        scratch.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        scratch.replace(args.out / "report.json")

    try:
        run(args, report, persist)
        report["complete"] = True
        print(json.dumps(report["summary"], indent=2))
    except BaseException as exc:
        report["error"] = repr(exc)
        raise
    finally:
        persist()


if __name__ == "__main__":
    main()
