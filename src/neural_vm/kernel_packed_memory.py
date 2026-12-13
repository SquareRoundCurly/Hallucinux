"""Four-byte FP64 cells and three-word neural access for bounded Wasm memory.

A cell is an unsigned 32-bit integer, exactly representable in FP64. Arbitrary
i64 values are never packed into one scalar. An unaligned eight-byte operation
touches at most three cells. Frozen tensor routing chooses the byte alignment;
addresses never leave the neural path. The backing table is still scanned, so
this is a constant-factor experiment, not a sublinear memory claim.

This component has the KernelMemory scalar-access/size/grow/bulk contract.
Bulk copy uses a fixed word-permutation network and exact byte decomposition;
its cost remains proportional to the whole backing table, even when inactive.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from neural_vm.kernel_memory import (
    PAGE_BYTES,
    KernelMemory,
    MemoryLayout,
    _AddressDecoder,
    _bit,
    _Codec,
    _frozen,
)


@dataclass(frozen=True)
class PackedMemoryLayout(MemoryLayout):
    @property
    def cell_bytes(self):
        return 4

    @property
    def address_bits(self):
        return self.backing_bytes.bit_length() - 3


class PackedKernelMemory(KernelMemory):
    FORMAT = "neural-vm-packed-kernel-memory-v1"

    def __init__(self, initial_pages, maximum_pages=None, backing_bytes=None):
        nn.Module.__init__(self)
        maximum_pages = initial_pages if maximum_pages is None else maximum_pages
        if backing_bytes is None:
            if type(maximum_pages) is not int or not 0 <= maximum_pages <= 1024:
                raise ValueError("maximum memory pages must be in 0..1024")
            backing_bytes = 1 << max(16, (maximum_pages * PAGE_BYTES - 1).bit_length())
        self.layout = PackedMemoryLayout(initial_pages, maximum_pages, backing_bytes)
        self.word, self.address, self.byte = _Codec(32), _Codec(34), _Codec(8)
        self.decoder = _AddressDecoder(self.layout)
        self.lanes = _frozen([0, 1, 2])
        self.byte_lanes = _frozen(list(range(8)))
        self.header_position = _frozen([1] + [0] * (self.layout.columns - 1))
        patterns = torch.tensor(
            [[offset & 1, offset >> 1] for offset in range(4)], dtype=torch.float64
        )
        self.offset_weight = _frozen(2 * patterns - 1)
        self.offset_bias = _frozen(1 - patterns.sum(dim=-1))
        routing = torch.zeros((4, 8, 12), dtype=torch.float64)
        for offset in range(4):
            for byte in range(8):
                routing[offset, byte, offset + byte] = 1
        self.alignment = _frozen(routing)
        self.row_positions = _frozen(
            torch.arange(self.layout.rows, dtype=torch.float64) * self.layout.columns
        )
        self.column_positions = _frozen(torch.arange(self.layout.columns, dtype=torch.float64))

    def forward(
        self, memory, address_bits, offset_bits, value_bits, lane_mask, write_flag, active_flag
    ):
        effective = self.word.pack(address_bits) + self.word.pack(offset_bits)
        effective_bits = self.address.unpack(effective)
        word_address = self.word.pack(effective_bits[:, 2:])
        addresses = word_address.unsqueeze(-1) + self.lanes
        limit = memory[:, self.layout.rows, :1] * PAGE_BYTES
        bad = _bit(effective.unsqueeze(-1) + self.byte_lanes - limit + 1)
        enabled = F.relu(lane_mask + active_flag - 1)
        fault = _bit(F.relu(bad + enabled - 1).sum(dim=-1, keepdim=True))
        allowed = F.relu(enabled - fault)
        high, low = self.decoder(self.word.unpack(addresses))
        access = F.relu(active_flag - fault)
        low = F.relu(low + access.unsqueeze(-1) - 1)
        table = memory[:, : self.layout.rows]
        columns = torch.bmm(table, low.transpose(1, 2))
        read_words = (columns.transpose(1, 2) * high).sum(dim=-1)
        read_bytes = self.word.unpack(read_words).reshape(-1, 12, 8)
        offsets = F.relu(F.linear(effective_bits[:, :2], self.offset_weight, self.offset_bias))
        routing = F.linear(offsets, self.alignment.flatten(start_dim=1).T).reshape(-1, 8, 12)
        result = torch.bmm(routing, read_bytes) * allowed.unsqueeze(-1)
        touched = torch.bmm(allowed.unsqueeze(1), routing).squeeze(1)
        replacements = torch.bmm(
            routing.transpose(1, 2), value_bits.reshape(-1, 8, 8) * allowed.unsqueeze(-1)
        )
        replaced = read_bytes * (1 - touched.unsqueeze(-1)) + replacements
        words = self.word.pack(replaced.reshape(-1, 3, 32))
        write_low = F.relu(low + write_flag.unsqueeze(-1) - 1)
        delta = high * (words - read_words).unsqueeze(-1)
        updated = torch.baddbmm(table, delta.transpose(1, 2), write_low)
        return (
            result.flatten(start_dim=1),
            fault,
            torch.cat((updated, memory[:, self.layout.rows :]), dim=1),
        )

    def encode(self, data=b""):
        if not isinstance(data, bytes) or len(data) > self.layout.initial_pages * PAGE_BYTES:
            raise ValueError("initial image must fit the declared initial pages")
        memory = torch.zeros((1, *self.layout.state_shape), dtype=torch.float64)
        if data:
            padded = data + bytes((-len(data)) % 4)
            values = (
                torch.frombuffer(bytearray(padded), dtype=torch.uint8)
                .to(torch.float64)
                .reshape(-1, 4)
            )
            words = values @ torch.tensor([1, 256, 65536, 16777216], dtype=torch.float64)
            memory[0, : self.layout.rows].reshape(-1)[: len(words)] = words
        memory[0, self.layout.rows, 0] = self.layout.initial_pages
        return memory

    def decode(self, memory):
        results = []
        for state in memory:
            count = int(state[self.layout.rows, 0]) * PAGE_BYTES // 4
            words = state[: self.layout.rows].reshape(-1)[:count]
            if not bool(torch.all((words >= 0) & (words <= 2**32 - 1) & (words == words.round()))):
                raise ValueError("noncanonical packed memory word")
            results.append(words.detach().numpy().astype("<u4").tobytes())
        return results

    def _bytes(self, words):
        """Four byte planes without allocating 32 bit planes for the whole RAM."""
        remaining = words
        result = [None] * 4
        for lane in (3, 2, 1):
            byte = torch.zeros_like(words)
            for bit in reversed(range(8)):
                power = self.word.powers[lane * 8 + bit]
                present = F.relu(remaining - power + 1) - F.relu(remaining - power)
                remaining = remaining - present * power
                byte = byte + present * self.byte.powers[bit]
            result[lane] = byte
        result[0] = remaining
        return result

    def bulk(
        self, memory, destination_bits, source_or_value_bits, length_bits, copy_flag, active_flag
    ):
        destination = self.word.pack(destination_bits).unsqueeze(-1)
        source = self.word.pack(source_or_value_bits).unsqueeze(-1)
        length = self.word.pack(length_bits).unsqueeze(-1)
        limit = memory[:, self.layout.rows, :1] * PAGE_BYTES
        bad_destination = _bit(destination + length - limit)
        bad_source = F.relu(_bit(source + length - limit) + copy_flag - 1)
        fault = F.relu(_bit(bad_destination + bad_source) + active_flag - 1)
        allowed = F.relu(active_flag - fault)
        shift_bits = self.address.unpack((source - destination + 2**32).squeeze(-1))
        table = memory[:, : self.layout.rows]
        copied = table.flatten(start_dim=1)
        for bit in range(self.layout.address_bits):
            selected = shift_bits[:, bit + 2 : bit + 3]
            permuted = torch.roll(copied, shifts=-(1 << bit), dims=1)
            copied = F.relu(copied - 2**32 * selected) + F.relu(permuted - 2**32 * (1 - selected))
        copied_bytes = self._bytes(copied)
        original_bytes = self._bytes(table.flatten(start_dim=1))
        offsets = F.relu(F.linear(shift_bits[:, :2], self.offset_weight, self.offset_bias))
        fill = self.byte.pack(source_or_value_bits[:, :8]).unsqueeze(-1)
        positions = (
            self.row_positions.reshape(-1, 1) + self.column_positions.reshape(1, -1)
        ).reshape(1, -1) * 4
        updated = torch.zeros_like(copied)
        for lane in range(4):
            replacement = torch.zeros_like(copied)
            for offset in range(4):
                byte = copied_bytes[(lane + offset) % 4]
                if lane + offset >= 4:  # fixed routing at model construction/trace time
                    byte = torch.roll(byte, shifts=-1, dims=1)
                replacement = replacement + F.relu(
                    byte - 256 * (1 - offsets[:, offset : offset + 1])
                )
            replacement = F.relu(replacement - 256 * (1 - copy_flag)) + F.relu(
                fill - 256 * copy_flag
            )
            distance = positions + lane - destination
            selected = _bit(distance + 1) - _bit(distance - length + 1)
            writes = F.relu(selected + allowed - 1)
            byte = F.relu(original_bytes[lane] - 256 * writes) + F.relu(
                replacement - 256 * (1 - writes)
            )
            updated = updated + byte * self.word.powers[lane * 8]
        return fault, torch.cat((updated.reshape_as(table), memory[:, self.layout.rows :]), dim=1)

    @classmethod
    def from_payload(cls, payload):
        if payload.get("format") != cls.FORMAT:
            raise ValueError("unsupported packed kernel memory format")
        layout = PackedMemoryLayout(
            payload["initial_pages"], payload["maximum_pages"], payload["backing_bytes"]
        )
        expected = {
            "word.powers": (32,),
            "address.powers": (34,),
            "byte.powers": (8,),
            "decoder.low_weight": (layout.columns, layout.low_bits),
            "decoder.low_bias": (layout.columns,),
            "decoder.high_weight": (layout.rows, layout.address_bits - layout.low_bits),
            "decoder.high_bias": (layout.rows,),
            "lanes": (3,),
            "byte_lanes": (8,),
            "header_position": (layout.columns,),
            "offset_weight": (4, 2),
            "offset_bias": (4,),
            "alignment": (4, 8, 12),
            "row_positions": (layout.rows,),
            "column_positions": (layout.columns,),
        }
        weights = payload["weights"]
        if set(weights) != set(expected):
            raise ValueError("invalid packed memory weight names")
        for name, shape in expected.items():
            tensor = weights[name]
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != shape
                or tensor.dtype != torch.float64
                or tensor.device.type != "cpu"
                or tensor.layout != torch.strided
                or not bool(torch.isfinite(tensor).all())
            ):
                raise ValueError("invalid packed memory weight tensor")
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.layout = layout
        for name, width in (("word", 32), ("address", 34), ("byte", 8)):
            codec = _Codec.__new__(_Codec)
            nn.Module.__init__(codec)
            codec.width, codec.powers = width, _frozen(weights[name + ".powers"])
            setattr(model, name, codec)
        model.decoder = _AddressDecoder.__new__(_AddressDecoder)
        nn.Module.__init__(model.decoder)
        model.decoder.layout = layout
        for name in ("low_weight", "low_bias", "high_weight", "high_bias"):
            setattr(model.decoder, name, _frozen(weights["decoder." + name]))
        for name in (
            "lanes",
            "byte_lanes",
            "header_position",
            "offset_weight",
            "offset_bias",
            "alignment",
            "row_positions",
            "column_positions",
        ):
            setattr(model, name, _frozen(weights[name]))
        return model.eval()
