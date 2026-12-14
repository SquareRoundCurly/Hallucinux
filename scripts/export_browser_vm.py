"""Export validated Goal 014 tensors and a clean, already booted console for the browser."""

import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch

from neural_vm import graft_python_pins as pins
from neural_vm.kernel_checkpoint import load_kernel_model
from neural_vm.kernel_driver import KernelDriver
from neural_vm.kernel_fused import _Plan

OUTPUT = Path("artifacts/goal015/dist/vm.bin.gz")


def plan_bytes(plan):
    """Replace Python pointers with offsets into a packed, little-endian array image."""
    arrays = {a.ctypes.data: a for a in plan.buffers if isinstance(a, np.ndarray)}
    w = plan.weights
    words = [w.depth, w.stack, w.locals, w.globals, w.rows, w.columns, w.pages, w.scratch]
    pointers = {}

    def reference(address):
        pointers[len(words)] = arrays[address]
        words.append(0)

    def graph(g):
        words.extend((g.inputs, g.nodes, g.outputs))
        for ptr in (g.offsets, g.indices, g.weights, g.bias):
            reference(ptr)

    for t in (w.program, w.functions, w.indirect, w.branch):
        words.extend((t.bits, t.width, t.prefix, t.field))
        reference(t.values)
    for g in (w.transition, w.request, w.route):
        graph(g)
    for bank in (w.floating, w.integer):
        words.extend((bank.count, bank.size))
        for i in range(bank.count):
            expert = bank.experts[i]
            graph(expert.network)
            if not expert.key.is_integer():
                raise ValueError("nonintegral expert key")
            words.extend((int(expert.key), expert.binary, expert.width))
    reference(w.binary)
    if len(pointers) != len(arrays):
        raise ValueError("unexpected fused plan layout")

    image = bytearray((1 + len(words)) * 4)
    for index, array in pointers.items():
        image.extend(bytes(-len(image) % 8))
        words[index] = len(image)
        image.extend(memoryview(array.astype(array.dtype.newbyteorder("<"), copy=False)).cast("B"))
    image.extend(bytes(-len(image) % 8))
    struct.pack_into(f"<I{len(words)}I", image, 0, len(words), *words)
    return image


def sparse(tensors):
    """All private task tensors have a common fixed layout and mostly zero slots."""
    values = np.concatenate([t.numpy().reshape(-1) for t in tensors])
    indices = np.flatnonzero(values.view(np.uint64))
    return np.column_stack((indices, values[indices])).reshape(-1).tolist()


def triplets(tensor):
    coalesced = tensor.coalesce()
    return list(zip(*coalesced.indices().tolist(), coalesced.values().tolist(), strict=True))


def host_return(block):
    circuit = block.control
    return {
        "width": circuit.residual_width,
        "layers": [
            {
                "incoming": triplets(layer.incoming),
                "bias": layer.bias.tolist(),
                "outgoing": triplets(layer.outgoing),
            }
            for layer in circuit.layers
        ],
        "readout": triplets(circuit.readout),
        "positions": block.address.positions.tolist(),
    }


def export(model, driver, output):
    if (
        driver.phase != "entry"
        or driver.pending_input
        or driver.terminal_status
        or (driver.guest_transitions, driver.host_calls) != (218_887_773, 840)
    ):
        raise ValueError("expected an untouched Goal 014 first prompt")
    runtime = driver.runtime.payload()
    tasks = runtime["tasks"]
    if tasks["model"] != pins.VM:
        raise ValueError("workspace model mismatch")
    host = runtime["host"]["state"]
    for field in ("epoch_ns", "monotonic_ns", "quantum_ns"):
        host[field] = str(host[field])
    fork = model.exports["ret_from_fork"]
    plan = _Plan(model)
    w = plan.weights
    image = plan_bytes(plan)
    meta = {
        "model": tasks["model"],
        "plan_bytes": len(image),
        "layout": {
            "depth": w.depth,
            "stack": w.stack,
            "max_locals": w.locals,
            "globals": w.globals,
            "rows": w.rows,
            "columns": w.columns,
            "pages": w.pages,
            "word_width": 66,
            "frame_width": 3,
        },
        "imports": {
            i: dict(index=i, module=module, name=name, **model.function_metadata[i])
            for i, (module, name) in model.host_imports.items()
        },
        "ret_from_fork": dict(index=fork, **model.function_metadata[fork]),
        "returns": host_return(model.host_return),
        "host": host,
        "irq_address": runtime["irq_address"],
        "guest_transitions": driver.guest_transitions,
        "initialization_steps": driver.initialization_steps,
        "host_calls": driver.host_calls,
        "active_task": tasks["active_task"],
        "capacity": tasks["capacity"],
        "fresh_entry": tasks["fresh_entry"],
        "state": sparse(tasks["state"]),
        "globals": sparse([tasks["globals"]]),
        "parked": {
            task: {"fresh_entry": item["fresh_entry"], "state": sparse(item["tensors"])}
            for task, item in tasks["parked"].items()
        },
    }
    # Packed RAM cells are exact u32 values. Restore to FP64 on the client.
    ram = tasks["memory"].numpy()
    packed = ram.astype("<u4")
    if not np.array_equal(packed.astype(np.float64).view(np.uint64), ram.view(np.uint64)):
        raise ValueError("RAM cannot be exported losslessly")
    header = json.dumps(meta, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    header += b" " * (-len(header) % 8)
    output.parent.mkdir(exist_ok=True, parents=True)
    checksum = hashlib.sha256()
    with gzip.GzipFile(output, "wb", compresslevel=6, mtime=0) as stream:
        for part in (struct.pack("<4sI", b"HVM1", len(header)), header, image, packed):
            stream.write(part)
            checksum.update(part)
    print(f"{output}: {output.stat().st_size} bytes, uncompressed SHA-256 {checksum.hexdigest()}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with pins.KERNEL.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != pins.KERNEL_SHA256:
            raise ValueError("expected the pinned Goal 014 compact checkpoint")
    kernel = load_kernel_model(pins.KERNEL)
    export(kernel, KernelDriver.load(kernel, pins.READY), OUTPUT)
