"""Grouped memory routes exact tensor requests without inactive RAM copies."""

import itertools

import pytest
import torch
from torch import nn

from neural_vm.kernel_packed_memory import PackedKernelMemory
from neural_vm.kernel_scheduling import ConditionalKernelMemory, KernelMemorySchedule


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def put_bits(request, start, value, width=32):
    request[:, start : start + width] = torch.tensor(
        [(value >> bit) & 1 for bit in range(width)], dtype=torch.float64
    )


def make_request(kind, *, address=0, source=0, length=8, value=0, write=False):
    result = torch.zeros((1, 237), dtype=torch.float64)
    if kind == "scalar":
        put_bits(result, 0, address)
        put_bits(result, 64, value, 64)
        result[:, 128:136] = 1
        result[:, 136:138] = torch.tensor([write, True])
    elif kind in ("fill", "copy"):
        put_bits(result, 139, address)
        put_bits(result, 171, source if kind == "copy" else value)
        put_bits(result, 203, length)
        result[:, 235:237] = torch.tensor([kind == "copy", True])
    elif kind == "grow":
        put_bits(result, 203, length)
        result[:, 138] = 1
    return result


def assert_equal(actual, expected):
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


@pytest.mark.parametrize("constructor", (ConditionalKernelMemory, PackedKernelMemory))
def test_grouped_batch_one_paths_preserve_faults_bounds_overlap_and_growth(constructor):
    module = constructor(1, 2)
    memory = module.encode(b"abcdefghijklmnopqrstuvwxyz")
    schedules = [
        KernelMemorySchedule(mode, scalar=True, bulk=True, grow=True)
        for mode in ("conditional", "conditional-grouped")
    ]
    requests = [
        make_request("inactive"),
        make_request("scalar", address=3, value=2**63 + 2**53 + 1, write=True),
        make_request("scalar", address=3),
        make_request("scalar", address=65530, write=True),
        make_request("scalar", address=2**32 - 1),
        make_request("copy", address=4, source=1, length=20),
        make_request("copy", address=1, source=4, length=20),
        make_request("fill", address=65530, value=0x141, length=6),
        make_request("copy", address=65536, source=65536, length=0),
        make_request("fill", address=65537, length=0),
        make_request("copy", address=0, source=65530, length=8),
        make_request("grow", length=0),
        make_request("grow", length=2),
        make_request("grow", length=1),
        make_request("scalar", address=65536),
        make_request("inactive"),
    ]
    with torch.inference_mode():
        for request in requests:
            before = memory.clone()
            expected = schedules[0](module, memory, request)
            actual = schedules[1](module, memory, request)
            assert_equal(actual, expected)
            assert torch.equal(memory, before)
            memory = actual[-1]


@pytest.mark.parametrize("constructor", (ConditionalKernelMemory, PackedKernelMemory))
def test_grouped_mixed_batch_uses_original_sequential_schedule(constructor):
    module = constructor(1, 2)
    requests = [
        make_request("scalar", address=3, value=2**63 + 1, write=True),
        make_request("fill", address=12, value=321, length=5),
        make_request("copy", address=2, source=0, length=12),
        make_request("grow", length=1),
        make_request("scalar", address=65535),
        make_request("inactive"),
    ]
    # A larger batch retains even the original sequential multi-flag behavior.
    combined = make_request("scalar", address=100, value=123, write=True)
    combined[:, 138] = 1
    put_bits(combined, 203, 1)
    requests.append(combined)
    request = torch.cat(requests)
    memory = module.encode(b"abcdefghijklmnop").repeat(len(requests), 1, 1)
    original = KernelMemorySchedule("conditional", scalar=True, bulk=True, grow=True)
    grouped = KernelMemorySchedule("conditional-grouped", scalar=True, bulk=True, grow=True)
    with torch.inference_mode():
        assert_equal(grouped(module, memory, request), original(module, memory, request))


@pytest.mark.parametrize("retained", tuple(itertools.product((False, True), repeat=3)))
def test_grouped_excludes_absent_components(retained):
    scalar, bulk, grow = retained
    module = PackedKernelMemory(1)
    memory = module.encode(b"abc")
    original = KernelMemorySchedule("conditional", scalar=scalar, bulk=bulk, grow=grow)
    grouped = KernelMemorySchedule("conditional-grouped", scalar=scalar, bulk=bulk, grow=grow)
    kinds = ["inactive"]
    kinds += [
        kind for enabled, kind in zip(retained, ("scalar", "fill", "grow"), strict=True) if enabled
    ]
    with torch.inference_mode():
        for kind in kinds:
            request = make_request(kind, length=0)
            assert_equal(grouped(module, memory, request), original(module, memory, request))


class GroupedGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory = PackedKernelMemory(1)
        self.schedule = KernelMemorySchedule(
            "conditional-grouped", scalar=True, bulk=True, grow=True
        )

    def forward(self, memory, request):
        return self.schedule(self.memory, memory, request)


def test_grouped_export_restores_and_executes_all_tensor_selected_paths(tmp_path):
    model = GroupedGraph()
    memory = model.memory.encode(b"abcdefghijklmnop")
    request = make_request("inactive")
    exported = torch.export.export(model, (memory, request))
    path = tmp_path / "grouped.pt2"
    torch.export.save(exported, path)
    restored = torch.export.load(path).module()
    graphs = [str(m.graph) for m in exported.graph_module.modules() if hasattr(m, "graph")]
    assert any("higher_order.cond" in graph for graph in graphs)
    with torch.inference_mode():
        for kind in ("inactive", "scalar", "fill", "copy", "grow"):
            request = make_request(kind, address=2, source=0, value=321, length=3)
            assert_equal(restored(memory, request), model(memory, request))


def test_grouped_scalar_eliminates_two_inactive_full_memory_clones():
    module = PackedKernelMemory(1)
    memory = module.encode()
    request = make_request("scalar")
    clone_counts = {}
    with torch.inference_mode():
        for mode in ("conditional", "conditional-grouped"):
            schedule = KernelMemorySchedule(mode, scalar=True, bulk=True, grow=True)
            schedule(module, memory, request)
            with torch.profiler.profile(record_shapes=True) as profile:
                schedule(module, memory, request)
            clone_counts[mode] = sum(
                event.name == "aten::clone" and event.input_shapes[0] == list(memory.shape)
                for event in profile.events()
            )
    assert clone_counts == {"conditional": 2, "conditional-grouped": 0}
