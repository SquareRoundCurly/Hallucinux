"""Collect forced neural Linux observations for training. No decoder or evaluation."""

import argparse
import hashlib
import json
import math
import os
import random
import re
from pathlib import Path
from typing import NamedTuple

import torch

from neural_vm.graft import VM
from neural_vm.graft_bundle import KERNEL_SHA256
from neural_vm.graft_data import _TRAIN_NAMES, HELD_OUT_NAMES, _pair_pools, _sum_allowed
from neural_vm.graft_language import CALL, digest
from neural_vm.graft_workspace import WorkspaceEngine, _response
from neural_vm.kernel_checkpoint import load_kernel_model, model_fingerprint

READY_SHA256 = "3bc9ed702776271edc598b9126a1994f3b2f856bcda46ba5555af55d47a61588"
MAX_STEPS = 30_000_000
TASKS = (
    "save",
    "overwrite",
    "changed",
    "read_hidden",
    "conditional_missing",
    "conditional_present",
    "copy",
    "copy_changed",
    "read_add",
    "read_add_changed",
    "copy_missing",
    "read_add_missing",
)


class Step(NamedTuple):
    command: str
    expected: str
    # None hides a setup or intervening write. Empty continues the current turn.
    prompt: str | None
    # None leaves the turn open. Empty uses the actual observed text.
    answer: str | None


def paths(rng):
    source, dest = rng.sample(_TRAIN_NAMES, 2)
    if any(
        name in HELD_OUT_NAMES or not re.fullmatch("[a-z]{1,16}", name) for name in (source, dest)
    ):
        raise ValueError("unexpected training filename")
    return "/tmp/" + source, "/tmp/" + dest


def task_name(index, dialogue):
    if dialogue:
        return "dialogue_present" if index % 2 else "dialogue_missing"
    return TASKS[index % len(TASKS)]


def dialogue_steps(seed, index):
    """Keep both files in one Linux session for six related user turns."""
    rng = random.Random(f"neural-vm.010/dialogue/{seed}/{index}")
    path, other = paths(rng)
    original, second, fallback, changed, edit = rng.sample(range(1000, 100000), 5)
    delta = rng.randrange(1, 100)
    steps = [
        Step(f"echo {original} > {path}", "", f"Save {original} in {path}", "Saved."),
    ]
    prompt = f"Read {other}. If it doesn't exist, write {fallback} there."
    if index % 2:
        steps.append(Step(f"echo {second} > {other}", "", None, None))
        steps.append(Step(f"cat {other}", str(second), prompt, ""))
    else:
        missing = f"cat: can't open '{other}': No such file or directory"
        steps.append(Step(f"cat {other}", missing, prompt, None))
        steps.append(Step(f"echo {fallback} > {other}", "", "", "Saved."))
    # Intervene on half of both the present and missing episodes.
    value = original
    if index % 4 >= 2:
        steps.append(Step(f"echo {changed} > {path}", "", None, None))
        value = changed
    steps.extend(
        [
            Step(
                f"cat {path}", str(value), f"Read {path}, then write its number to {other}.", None
            ),
            Step(f"echo {value} > {other}", "", "", "Saved."),
            Step(f"echo {edit} > {path}", "", f"Set {path} to {edit}", "Saved."),
            Step(f"cat {other}", str(value), f"Read the copy and add {delta} using expr.", None),
            Step(f"expr {value} + {delta}", str(value + delta), "", ""),
            Step(f"cat {path}", str(edit), "Read the original file again.", ""),
        ]
    )
    return steps


def episode(seed, index, dialogue=False):
    """Only these generated literals may reach the shell. Never execute log contents."""
    if dialogue:
        return dialogue_steps(seed, index)
    rng = random.Random(f"neural-vm.010/{seed}/{index}")
    task = task_name(index, False)
    path, other = paths(rng)
    width = rng.randrange(2, 7)
    original, value = rng.sample(range(10 ** (width - 1), 10**width), 2)
    delta = rng.randrange(1, 100)
    while not _sum_allowed(value, delta):
        delta = rng.randrange(1, 100)
    save = f"Save {original} in {path}"
    initial = Step(f"echo {original} > {path}", "", save, "Saved.")
    setup = Step(initial.command, "", None, None)
    write = f"echo {value} > {path}"
    change = Step(write, "", None, None)
    read = f"cat {path}"
    missing = f"cat: can't open '{path}': No such file or directory"
    again = Step(read, str(value), "Read it back.", "")

    if task == "save":
        return [initial, again._replace(expected=str(original))]
    if task == "overwrite":
        replace = Step(write, "", f"Overwrite it with {value}.", "Saved.")
        return [initial, replace, again]
    if task == "changed":
        return [initial, change, again]
    if task == "read_hidden":
        return [change, Step(read, str(value), f"Read {path}", "")]
    if task.startswith("conditional"):
        prompt = f"If {path} is missing, save {value} there. Otherwise read it."
        if task == "conditional_present":
            return [setup, Step(read, str(original), prompt, "")]
        return [Step(read, missing, prompt, None), Step(write, "", "", "Saved."), again]

    if task.startswith("copy"):
        prompt = f"Copy the number from {path} to {other}."
        tail = [
            Step(f"echo {value} > {other}", "", "", "Saved."),
            Step(f"cat {other}", str(value), "Read the copy.", ""),
        ]
    else:
        prompt = f"Read {path} and add {delta} in the shell."
        tail = [Step(f"expr {value} + {delta}", str(value + delta), "", "")]
    if task.endswith("_missing"):
        return [
            Step(read, missing, prompt, "Missing."),
            Step(write, "", f"Save {value} in {path}", "Saved."),
            again,
        ]
    prefix = [initial, change] if task.endswith("_changed") else [change]
    return [*prefix, Step(read, str(value), prompt, None), *tail]


def encoded(value):
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def manifest(seed, count, dialogue=False):
    if type(seed) is not int or type(count) is not int or count < 1:
        raise ValueError("expected an integer seed and positive episode count")
    plan = hashlib.sha256()
    for i in range(count):
        plan.update(encoded((task_name(i, dialogue), episode(seed, i, dialogue))))
    header = dict(
        format="neural-vm.forced-linux.v1",
        seed=seed,
        episodes=count,
        plan_sha256=plan.hexdigest(),
        kernel_sha256=KERNEL_SHA256,
        model_sha256=VM,
        ready_sha256=READY_SHA256,
        max_steps=MAX_STEPS,
    )
    if dialogue:
        header["dialogue"] = True
    return header


def schedule(header):
    for i in range(header["episodes"]):
        for j, step in enumerate(episode(header["seed"], i, header.get("dialogue", False))):
            yield i, j, step


def record(i, j, step, result, dialogue=False):
    item = dict(
        episode=i,
        position=j,
        task=task_name(i, dialogue),
        hidden=step.prompt is None,
        command=step.command,
        model_sha256=VM,
        text=result.text,
        status=result.status,
        steps=result.steps,
        seconds=result.seconds,
        host_calls=result.host_calls,
        stdout_hex=result.stdout.hex(),
    )
    return dict(**item, sha256=hashlib.sha256(encoded(item)).hexdigest())


def check(item, i, j, step, dialogue=False):
    payload = {key: value for key, value in item.items() if key != "sha256"}
    if item.get("sha256") != hashlib.sha256(encoded(payload)).hexdigest():
        raise ValueError(f"trace digest mismatch at episode {i} call {j}")
    if (
        (item["episode"], item["position"], item["command"]) != (i, j, step.command)
        or item["task"] != task_name(i, dialogue)
        or item["hidden"] != (step.prompt is None)
        or item["model_sha256"] != VM
        or item["status"] != "console"
        or not 0 < item["steps"] <= MAX_STEPS
        or not item["host_calls"] > 0
        or not (math.isfinite(item["seconds"]) and item["seconds"] >= 0)
        or item["text"] != step.expected
        or _response(bytes.fromhex(item["stdout_hex"]), step.command.encode()) != item["text"]
    ):
        raise ValueError(f"unexpected neural Linux result at episode {i} call {j}")


def read_log(out, header):
    if (out / "manifest.json").read_bytes() != encoded(header):
        raise ValueError("trace manifest or schedule mismatch")
    records = []
    planned = schedule(header)
    with (out / "calls.jsonl").open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            expected = next(planned, None)
            if expected is None or encoded(row) != line:
                raise ValueError("invalid or extra trace line")
            check(row, *expected, dialogue=header.get("dialogue", False))
            records.append(row)
    return records


def summary(out, header, records):
    if len(records) != sum(1 for _ in schedule(header)):
        raise ValueError("incomplete trace")
    return dict(
        manifest_sha256=digest(out / "manifest.json"),
        trace_sha256=digest(out / "calls.jsonl"),
        episodes=header["episodes"],
        model_sha256=header["model_sha256"],
        calls=len(records),
        hidden_calls=sum(r["hidden"] for r in records),
        steps=sum(r["steps"] for r in records),
        host_calls=sum(r["host_calls"] for r in records),
        guest_seconds=sum(r["seconds"] for r in records),
    )


def append(stream, row):
    stream.write(encoded(row))
    stream.flush()
    os.fsync(stream.fileno())


def run(engine, out, header, resume, limit=None):
    """Durably append one record per call. Check and physically rebuild a partial prefix."""
    import fcntl

    if limit is None:
        limit = header["episodes"]
    if not 1 <= limit <= header["episodes"]:
        raise ValueError("limit must be within the planned episode count")
    if engine.model_sha256 != header["model_sha256"]:
        raise ValueError("unexpected kernel fingerprint")
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
        (out / "manifest.json").write_bytes(encoded(header))
        (out / "calls.jsonl").touch(exist_ok=False)
    fd = os.open(out / "calls.jsonl", os.O_WRONLY | os.O_APPEND)
    with os.fdopen(fd, "ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = read_log(out, header)
        if prior and prior[-1]["episode"] >= limit:
            raise ValueError("limit precedes existing trace")
        final = out / "summary.json"
        if final.exists():
            result = summary(out, header, prior)
            if final.read_bytes() != encoded(result):
                raise ValueError("trace summary mismatch")
            return result
        cursor = 0
        dialogue = header.get("dialogue", False)
        for i in range(limit):
            steps = episode(header["seed"], i, dialogue)
            if cursor + len(steps) <= len(prior):
                cursor += len(steps)
                continue
            workspace = engine.open()
            for j, step in enumerate(steps):
                result = engine.execute(workspace, step.command, max_steps=MAX_STEPS)
                row = record(i, j, step, result, dialogue)
                if cursor < len(prior):
                    with (out / "rechecks.jsonl").open("ab") as rechecks:
                        append(rechecks, row)
                    if any(
                        prior[cursor][key] != value
                        for key, value in row.items()
                        if key not in {"seconds", "sha256"}
                    ):
                        raise ValueError("partial episode diverged on fresh execution")
                else:
                    append(stream, row)
                check(row, i, j, step, dialogue)
                cursor += 1
                print(
                    f"episode {i + 1} call {j + 1} {step.command!r} {result.seconds:.2f}s",
                    flush=True,
                )
            del workspace
        verify(engine)
        if limit < header["episodes"]:
            return {"completed_through": limit, "planned": header["episodes"]}
        result = summary(out, header, read_log(out, header))
        with final.open("xb") as target:
            append(target, result)
        return result


def verify(engine):
    if model_fingerprint(engine.kernel) != VM or digest(engine.ready_path) != READY_SHA256:
        raise ValueError("kernel or clean snapshot changed during collection")


def collect(args):
    if digest(args.kernel) != KERNEL_SHA256 or digest(args.ready) != READY_SHA256:
        raise ValueError("expected the pinned compact Linux weights and clean ready.pt")
    torch.set_num_threads(1)
    kernel = load_kernel_model(args.kernel)
    engine = WorkspaceEngine(kernel, args.ready)
    header = manifest(args.seed, args.episodes, args.dialogue)
    return run(engine, args.out, header, args.resume, args.limit)


def authentic(traces):
    settings = json.loads((traces / "manifest.json").read_bytes())
    header = manifest(settings["seed"], settings["episodes"], settings.get("dialogue", False))
    records = read_log(traces, header)
    result = summary(traces, header, records)
    if (traces / "summary.json").read_bytes() != encoded(result):
        raise ValueError("trace summary mismatch")
    output = []
    for row, (i, j, step) in zip(records, schedule(header), strict=True):
        if j == 0:
            chat = []
            output.append(dict(family="live_" + row["task"], episode=i, chat=chat))
        if step.prompt is None:
            continue
        if step.prompt:
            chat.append(("user", step.prompt))
        chat.extend([("assistant", CALL + step.command), ("tool", row["text"])])
        if step.answer is not None:
            chat.append(("assistant", step.answer or row["text"]))
    return output, result


def partition_live(live):
    """Keep the retention corpus arithmetic partition, including reversed operands."""
    pools = _pair_pools(False)
    allowed = set(pools["add_plain"]) | set(pools["add_carry"])
    accepted, excluded = [], []
    for row in live:
        for role, message in row["chat"]:
            match = re.fullmatch(r"linux\nexpr (\d\d) \+ (\d\d)", message)
            if role == "assistant" and match:
                pair = tuple(sorted(map(int, match.groups()), reverse=True))
                if pair not in allowed:
                    excluded.append(row["episode"])
                    break
        else:
            accepted.append(row)
    return accepted, excluded


def mix(args):
    # These are sibling CLI modules. No model is constructed while assembling data.
    from generate_graft_data import describe
    from train_graft import load_corpus

    if args.copies < 1:
        raise ValueError("copies must be positive")
    train, valid, source = load_corpus(args.data)
    if any(r["family"].startswith("live_") for r in train + valid):
        raise ValueError("expected the original synthetic dataset")
    live, stats = authentic(args.traces)
    manifest = json.loads((args.data / "manifest.json").read_bytes())
    reserved = set(manifest.get("held_out_basenames", ())) | HELD_OUT_NAMES
    if "two_digit_pairs" in manifest["train"].get("audit", {}):
        live, excluded = partition_live(live)
        stats.update(excluded_episodes=excluded, retained_episodes=len(live))
        if not live:
            raise ValueError("no episodes remain after enforcing the arithmetic partition")
    for row in train + valid:
        row["chat"] = list(map(tuple, row["chat"]))
    train.extend(live * args.copies)
    random.Random(args.seed).shuffle(train)
    train_stats, openings = describe(train)
    valid_stats, other = describe(valid)
    names = set(train_stats["basenames"])
    valid_names = set(valid_stats["basenames"])
    if names & valid_names or reserved & (names | valid_names) or openings & other:
        raise ValueError("trial split overlap")
    args.out.mkdir(parents=True, exist_ok=False)
    train_file = args.out / "train.jsonl"
    with train_file.open("xb") as target:
        for row in train:
            target.write(encoded(row))
    train_stats["sha256"] = digest(train_file)
    valid_file = args.out / "validation.jsonl"
    valid_file.write_bytes((args.data / valid_file.name).read_bytes())
    valid_stats["sha256"] = digest(valid_file)
    if valid_stats["sha256"] != source["validation"]["sha256"]:
        raise ValueError("validation changed during mixing")
    report = dict(
        format="neural-vm.graft-data.v1",
        seed=args.seed,
        source="Synthetic chats plus forced neural Linux observations. Synthetic validation.",
        synthetic=source,
        authentic=dict(**stats, copies=args.copies, sampled_chats=args.copies * len(live)),
        train=train_stats,
        validation=valid_stats,
        held_out_basenames=sorted(reserved),
    )
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report["authentic"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run_parser = actions.add_parser("collect", help="run teacher commands on the frozen VM")
    run_parser.add_argument(
        "--kernel", type=Path, default=Path("artifacts/unkernel/full-model/compact.pt")
    )
    run_parser.add_argument(
        "--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt")
    )
    run_parser.add_argument("--episodes", type=int, default=48)
    run_parser.add_argument("--dialogue", action="store_true", help="six user turns and two files")
    run_parser.add_argument("--limit", type=int, help="stop after this many total episodes")
    run_parser.add_argument("--resume", action="store_true")
    build = actions.add_parser("mix", help="add completed episodes to a synthetic training split")
    build.add_argument("--data", type=Path, default=Path("artifacts/goal010/data"))
    build.add_argument("--traces", type=Path, required=True)
    build.add_argument("--copies", type=int, default=20, help="copies of each completed episode")
    for action in (run_parser, build):
        action.add_argument("--out", type=Path, required=True)
        action.add_argument("--seed", type=int, default=7010)
    args = parser.parse_args()
    try:
        result = collect(args) if args.action == "collect" else mix(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
