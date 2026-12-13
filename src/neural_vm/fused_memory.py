"""Verify the frozen topology required by the packed sparse memory kernel."""

import torch

from neural_vm.kernel_packed_memory import PackedKernelMemory, PackedMemoryLayout


def validate_packed_memory(module):
    """Certify the algebraic identities used to specialize batch-one memory.

    Check actual loaded parameters, including apparently redundant alignment
    and position tables. This needs neither the Wasm compiler nor a network
    constructor. Different learned coefficients cannot silently use this path.
    """
    if type(module) is not PackedKernelMemory or type(module.layout) is not PackedMemoryLayout:
        raise ValueError("fused memory requires packed kernel memory")
    layout = module.layout
    state = module.state_dict()

    def check(name, expected):
        weight = state.pop(name, None)
        if (
            weight is None
            or weight.dtype != torch.float64
            or weight.device.type != "cpu"
            or not torch.equal(weight, expected.to(torch.float64))
        ):
            raise ValueError(f"unsupported fused packed memory coefficient: {name}")

    for name, width in (("address", 34), ("word", 32), ("byte", 8)):
        if getattr(module, name).width != width:
            raise ValueError("invalid packed memory codec width")
        check(f"{name}.powers", 1 << torch.arange(width))
    if module.decoder.layout != layout:
        raise ValueError("packed memory decoder layout mismatch")
    for name, count in (
        ("decoder.low", layout.columns),
        ("decoder.high", layout.rows),
        ("offset", 4),
    ):
        patterns = (torch.arange(count)[:, None] >> torch.arange(count.bit_length() - 1)) & 1
        check(f"{name}_weight", 2 * patterns - 1)
        check(f"{name}_bias", 1 - patterns.sum(dim=1))
    check("lanes", torch.arange(3))
    check("byte_lanes", torch.arange(8))
    check("row_positions", torch.arange(layout.rows) * layout.columns)
    check("column_positions", torch.arange(layout.columns))
    check("header_position", torch.arange(layout.columns) == 0)
    offsets = torch.arange(4)[:, None, None] + torch.arange(8)[None, :, None]
    check("alignment", offsets == torch.arange(12))
    if state:
        raise ValueError("unrecognized packed memory weights")
