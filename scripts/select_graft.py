"""Rank held-out development runs and package a separate Goal 010 model."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import torch

from neural_vm.graft import FORMAT, VM
from neural_vm.graft_bundle import write_bundle
from neural_vm.graft_language import digest
from neural_vm.graft_pins import REVISION


def trial(path):
    report = json.loads((path / "dev.json").read_text())
    fit = json.loads((path / "training.json").read_text())
    if not report["complete"] or report["split"] != "dev":
        raise ValueError(f"{path} requires a completed development evaluation")
    if not (
        fit["revision"] == report["revision"] == REVISION
        and fit["vm_before"] == fit["vm_after"] == VM
        and fit["base_before"] == fit["base_after"]
        and fit["adapter_sha256"] == digest(path / "adapter.pt") == report["adapter_sha256"]
        and fit["corpus"]["train"]["sha256"] == report["training"]["sha256"]
        and report["training"]["prefix_hits"] == report["training"]["reserved_path_hits"] == 0
    ):
        raise ValueError(f"mismatched training or evaluation evidence for {path}")
    summary = report["candidate"]["summary"]
    work, direct = (summary["groups"][name] for name in ("workspace", "ordinary"))
    if (work["n"], direct["n"], summary["pairs"]) != (128, 32, 24):
        raise ValueError("unexpected development split")
    return dict(
        name=path.name,
        adapter_sha256=fit["adapter_sha256"],
        corpus_sha256=fit["corpus"]["train"]["sha256"],
        anchor_sha256=fit.get("anchors", {}).get("sha256"),
        device=report["device"],
        cases=report["cases_sha256"],
        workspace=work["exact"],
        ordinary=direct["correct"],
        paired=summary["both_exact"],
        unwanted=summary["unnecessary_calls"],
        errors=summary["errors"],
        trainable=fit["trainable"],
        steps=fit["steps"],
        seed=fit["seed"],
        loss=fit["loss"],
    )


def eligible(row):
    return row["workspace"] >= 122 and row["paired"] >= 22 and row["unwanted"] == 0


def score(row):
    return (
        2 * Fraction(row["workspace"], 128)
        + Fraction(row["paired"], 24)
        + Fraction(row["ordinary"], 32)
    ) / 4


def rank(rows):
    if not rows or len(set(r["name"] for r in rows)) != len(rows):
        raise ValueError("choose distinct trial names")
    if len({(r["device"], r["cases"]) for r in rows}) != 1:
        raise ValueError("development trials require the same device and cases")
    return sorted(
        rows, key=lambda r: (not eligible(r), -score(r), -r["ordinary"], r["trainable"], r["name"])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trials",
        nargs="+",
        type=Path,
        help="directories with adapter.pt, training.json and dev.json",
    )
    parser.add_argument("--out", type=Path, help="omit to print rankings without packaging")
    parser.add_argument("--base", type=Path, default=Path("artifacts/graft/base"))
    parser.add_argument(
        "--kernel", type=Path, default=Path("artifacts/unkernel/full-model/compact.pt")
    )
    args = parser.parse_args()
    ranked = rank([trial(p) for p in args.trials])
    for row in ranked:
        row.update(eligible=eligible(row), score=float(score(row)))
        print(json.dumps(row), flush=True)
    if not args.out:
        return
    selected = ranked[0]
    path = next(p for p in args.trials if p.name == selected["name"])
    adapter = torch.load(path / "adapter.pt", map_location="cpu", weights_only=True)
    if (adapter.get("format"), adapter.get("revision"), adapter.get("kernel")) != (
        FORMAT,
        REVISION,
        VM,
    ):
        parser.error("adapter identity mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    bundle = args.out / "linux-135m.nvm"
    write_bundle(bundle, args.base, args.kernel, adapter)
    with ZipFile(bundle) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["adapter_sha256"] != selected["adapter_sha256"]:
            raise ValueError("adapter bytes changed during packaging")
    report = dict(
        selected=selected["name"],
        eligible=selected["eligible"],
        bundle_sha256=digest(bundle),
        adapter_sha256=selected["adapter_sha256"],
        trials=ranked,
    )
    (args.out / "selection.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
