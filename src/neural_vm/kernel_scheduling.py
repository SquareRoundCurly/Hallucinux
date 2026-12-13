"""Optional conditional neural computation for retained memory components.

``dense`` evaluates every retained component; ``conditional`` uses ``torch.cond``
with tensor predicates. Neither mode decodes an opcode/address or runs a host
interpreter. Conditional mode is a conditional neural architecture, not an
ordinary dense transformer. A mixed batch evaluates a needed component once,
and its existing tensor gates preserve the inactive lanes.

``conditional-grouped`` specializes the batch-one controller invariant that
scalar, bulk and growth request flags are mutually exclusive. It returns the
selected component's state directly, avoiding full-memory copies for the two
inactive components. Larger batches use the original conditional schedule.
"""

import torch
from torch import nn

from neural_vm.kernel_memory import KernelMemory

SCHEDULES = ("dense", "conditional", "conditional-grouped")


class ConditionalKernelMemory(KernelMemory):
    """Keep exact bulk semantics while avoiding copy permutations for fills."""

    def _bulk_replacement(self, table, destination, source, source_or_value_bits, copy_flag):
        def copy_or_mixed(table, destination, source, source_or_value_bits, copy_flag):
            return super(ConditionalKernelMemory, self)._bulk_replacement(
                table, destination, source, source_or_value_bits, copy_flag
            )

        def fill_only(table, destination, source, source_or_value_bits, copy_flag):
            fill = self.byte.pack(source_or_value_bits[:, :8]).unsqueeze(-1)
            return fill.expand_as(table.flatten(start_dim=1)).clone()

        return torch.cond(
            torch.any(copy_flag > 0),
            copy_or_mixed,
            fill_only,
            (table, destination, source, source_or_value_bits, copy_flag),
        )


class KernelMemorySchedule(nn.Module):
    """Schedule static model components using tensor-active request flags."""

    def __init__(self, mode, *, scalar, bulk, grow):
        super().__init__()
        if mode not in SCHEDULES:
            raise ValueError(f"memory_schedule must be one of {SCHEDULES}")
        self.mode, self.scalar, self.bulk, self.grow = mode, scalar, bulk, grow
        if mode == "conditional-grouped":
            self.grouped_fallback = KernelMemorySchedule(
                "conditional", scalar=scalar, bulk=bulk, grow=grow
            )

    def _grouped_single(self, module, memory, request):
        """Select one retained component for a batch-one controller request.

        Request flags 137, 138 and 236 must be mutually exclusive, as emitted
        by the frozen controller. Shape specialization is static; the selected
        component still depends entirely on tensor predicates.
        """

        def scalar(memory, request):
            read, fault, updated = module(
                memory,
                request[:, :32],
                request[:, 32:64],
                request[:, 64:128],
                request[:, 128:136],
                request[:, 136:137],
                request[:, 137:138],
            )
            return read, fault, memory.new_zeros((1, 32)), updated

        def bulk(memory, request):
            fault, updated = module.bulk(
                memory,
                request[:, 139:171],
                request[:, 171:203],
                request[:, 203:235],
                request[:, 235:236],
                request[:, 236:237],
            )
            return memory.new_zeros((1, 64)), fault, memory.new_zeros((1, 32)), updated

        def grow(memory, request):
            result, updated = module.grow(memory, request[:, 203:235], request[:, 138:139])
            return memory.new_zeros((1, 64)), memory.new_zeros((1, 1)), result, updated

        def no_memory(memory, request):
            return (
                memory.new_zeros((1, 64)),
                memory.new_zeros((1, 1)),
                memory.new_zeros((1, 32)),
                memory.clone(memory_format=torch.contiguous_format),
            )

        def grow_or_none(memory, request):
            if self.grow:
                return torch.cond(
                    torch.any(request[:, 138] > 0), grow, no_memory, (memory, request)
                )
            return no_memory(memory, request)

        def bulk_or_later(memory, request):
            if self.bulk:
                return torch.cond(
                    torch.any(request[:, 236] > 0), bulk, grow_or_none, (memory, request)
                )
            return grow_or_none(memory, request)

        if self.scalar:
            return torch.cond(
                torch.any(request[:, 137] > 0), scalar, bulk_or_later, (memory, request)
            )
        return bulk_or_later(memory, request)

    def forward(self, module, memory, request):
        """Return 64 read bits, fault, 32 grow bits and the new raw memory."""

        if self.mode == "conditional-grouped":
            if memory.shape[0] == 1:
                return self._grouped_single(module, memory, request)
            return self.grouped_fallback(module, memory, request)

        def active_paths(memory, request):
            read = memory.new_zeros((memory.shape[0], 64))
            fault = memory.new_zeros((memory.shape[0], 1))
            grow_result = memory.new_zeros((memory.shape[0], 32))
            next_memory = memory
            if self.scalar:
                operands = (
                    next_memory,
                    request[:, :32],
                    request[:, 32:64],
                    request[:, 64:128],
                    request[:, 128:136],
                    request[:, 136:137],
                    request[:, 137:138],
                )

                def no_scalar(memory, address, offset, value, lanes, write, active):
                    return (
                        memory.new_zeros((memory.shape[0], 64)),
                        memory.new_zeros((memory.shape[0], 1)),
                        memory.clone(memory_format=torch.contiguous_format),
                    )

                if self.mode == "conditional":
                    # Request fields are disjoint views of one tensor. Higher
                    # order graph export forbids input aliases, including those
                    # disjoint views; only the small request fields are copied.
                    operands = (operands[0], *(value.clone() for value in operands[1:]))
                    read, fault, next_memory = torch.cond(
                        torch.any(request[:, 137] > 0), module, no_scalar, operands
                    )
                else:
                    read, fault, next_memory = module(*operands)
            if self.bulk:
                operands = (
                    next_memory,
                    request[:, 139:171],
                    request[:, 171:203],
                    request[:, 203:235],
                    request[:, 235:236],
                    request[:, 236:237],
                )

                def no_bulk(memory, destination, source, length, copy, active):
                    return memory.new_zeros((memory.shape[0], 1)), memory.clone(
                        memory_format=torch.contiguous_format
                    )

                if self.mode == "conditional":
                    operands = (operands[0], *(value.clone() for value in operands[1:]))
                    bulk_fault, next_memory = torch.cond(
                        torch.any(request[:, 236] > 0), module.bulk, no_bulk, operands
                    )
                else:
                    bulk_fault, next_memory = module.bulk(*operands)
                fault = fault + bulk_fault
            if self.grow:
                # The request carries the top i32 word in its length-bit slot.
                operands = (next_memory, request[:, 203:235], request[:, 138:139])

                def no_grow(memory, delta, active):
                    return memory.new_zeros((memory.shape[0], 32)), memory.clone(
                        memory_format=torch.contiguous_format
                    )

                if self.mode == "conditional":
                    operands = (operands[0], *(value.clone() for value in operands[1:]))
                    grow_result, next_memory = torch.cond(
                        torch.any(request[:, 138] > 0), module.grow, no_grow, operands
                    )
                else:
                    grow_result, next_memory = module.grow(*operands)
            return read, fault, grow_result, next_memory

        def no_memory(memory, request):
            return (
                memory.new_zeros((memory.shape[0], 64)),
                memory.new_zeros((memory.shape[0], 1)),
                memory.new_zeros((memory.shape[0], 32)),
                memory.clone(memory_format=torch.contiguous_format),
            )

        if self.mode == "conditional" and (self.scalar or self.bulk or self.grow):
            active = (request[:, 137] + request[:, 138] + request[:, 236]) > 0
            return torch.cond(torch.any(active), active_paths, no_memory, (memory, request))
        if self.scalar or self.bulk or self.grow:
            return active_paths(memory, request)
        return no_memory(memory, request)
