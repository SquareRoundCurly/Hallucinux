"""Batch-one sparse memory contractions against the frozen PyTorch model."""

import ctypes
import random
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from neural_vm.fused_memory import validate_packed_memory
from neural_vm.kernel_packed_memory import PackedKernelMemory


@pytest.fixture(scope="module")
def fused(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("the optional fused backend requires g++")
    path = tmp_path_factory.mktemp("fused-memory") / "memory.so"
    include = Path(__file__).resolve().parents[1] / "src/neural_vm"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            "-I",
            str(include),
            "-x",
            "c++",
            "-",
            "-o",
            str(path),
        ],
        check=True,
        input=b"""#include "fused_memory.h"
        extern "C" void apply(double* t, int r, int c, int m, const double* q, double* o, bool b) {
            memory_response(t, r, c, m, q, o, b);
        }
        """,
    )
    op = ctypes.CDLL(str(path)).apply
    pointer = ctypes.c_void_p
    op.argtypes = [
        pointer,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        pointer,
        pointer,
        ctypes.c_bool,
    ]
    op.restype = None
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield op
    torch.set_num_threads(previous)


def bits(value, width=32):
    return [(value >> i) & 1 for i in range(width)]


def compare(fused, module, state, request):
    """Verify all 129 output lanes and the entire raw table for both commit gates."""
    layout = module.layout
    response = torch.zeros((1, 129), dtype=torch.float64)
    response[:, 65:97] = module.size(state)
    proposal = state
    q = torch.tensor([request], dtype=torch.float64)
    if request[137]:
        read, fault, proposal = module(
            state, q[:, :32], q[:, 32:64], q[:, 64:128], q[:, 128:136], q[:, 136:137], q[:, 137:138]
        )
        response[:, :64] = read
        response[:, 64:65] = fault
    if request[236]:
        fault, proposal = module.bulk(
            state, q[:, 139:171], q[:, 171:203], q[:, 203:235], q[:, 235:236], q[:, 236:237]
        )
        response[:, 64:65] = fault
    if request[138]:
        response[:, 97:], proposal = module.grow(state, q[:, 203:235], q[:, 138:139])
    actual = state.clone()
    for commit in (False, True):
        observed = torch.full_like(response, float("nan"))
        fused(
            actual.data_ptr(),
            layout.rows,
            layout.columns,
            layout.maximum_pages,
            q.data_ptr(),
            observed.data_ptr(),
            commit,
        )
        assert torch.equal(response, observed)
        assert torch.equal(actual, proposal if commit else state)
    return proposal


@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_fused_scalar_lanes_and_nonwrapping_bounds(fused, width):
    model = PackedKernelMemory(1, 2)
    validate_packed_memory(model)
    rng = random.Random(89021 + width)
    state = model.encode(rng.randbytes(65536))
    for pos in [0, 1, 2, 3, 509, 511, 65536 - width, 65537 - width, 65536, 2**32 - 1]:
        for offset in (0, 1, 2**32 - 1):
            for write in (0, 1):
                req = bits(pos) + bits(offset) + bits(rng.getrandbits(64), 64)
                req += [int(lane < width) for lane in range(8)] + [write, 1] + [0] * 99
                state = compare(fused, model, state, req)
    req[137] = 0
    compare(fused, model, state, req)


@pytest.mark.parametrize("copy", [0, 1])
def test_fused_bulk_rolls_alignment_overlap_faults_and_partial_blocks(fused, copy):
    model = PackedKernelMemory(1)
    state = model.encode(random.Random(8008).randbytes(65536))
    cases = [(d, s, 9) for d in range(4) for s in range(4)] + [
        (15, 13, 33),
        (9, 15, 35),
        (512, 11, 1241),
        (2, 65521, 15),
        (65535, 2**32 - 1, 1),
        (65531, 5, 5),
        (65531, 5, 6),
        (0, 0, 65536),
        (65536, 65536, 0),
        (65537, 0, 0),
        (65536, 65537, 0),
        (1, 2, 2**32 - 1),
    ]
    for destination, source, length in cases:
        req = [0] * 139 + bits(destination) + bits(source) + bits(length) + [copy, 1]
        state = compare(fused, model, state, req)
    req[236] = 0
    compare(fused, model, state, req)


def test_fused_grow_preserves_page_header_and_inaccessible_cells(fused):
    model = PackedKernelMemory(0, 3)
    state = model.encode()
    for delta in (0, 1, 3, 2, 1, 2**32 - 1):
        req = [0] * 138 + [1] + [0] * 64 + bits(delta) + [0, 0]
        state = compare(fused, model, state, req)


def test_fused_validation_binds_every_specialized_memory_coefficient():
    model = PackedKernelMemory(2)
    validate_packed_memory(model)
    for parameter in model.parameters():
        old = parameter.flatten()[0].item()
        parameter.flatten()[0] += 1
        with pytest.raises(ValueError, match="unsupported fused packed memory coefficient"):
            validate_packed_memory(model)
        parameter.flatten()[0] = old
