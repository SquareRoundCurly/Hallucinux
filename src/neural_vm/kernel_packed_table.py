"""Compact immutable instruction/type tables with exact 32-bit FP64 cells.

A declared contiguous bit field is packed at construction and unpacked only
after neural address attention reads a row. Bounded scalar metadata is retained
unchanged. This reduces immutable table storage and scan work; lookup remains
O(number of packed coefficients). It does not interpret any instruction.
"""

import torch
from torch import nn

from neural_vm.scaling import BinaryCodec, FactorizedAddress


class PackedFrozenTable(nn.Module):
    FORMAT = "neural-vm-packed-frozen-table-v1"

    def __init__(self, rows, bit_start, bit_count):
        super().__init__()
        from neural_vm.kernel_neural import FrozenTable

        values = torch.as_tensor(rows, dtype=torch.float64)
        if (
            values.ndim != 2
            or not len(values)
            or type(bit_start) is not int
            or type(bit_count) is not int
            or bit_start < 0
            or bit_count < 1
            or bit_start + bit_count > values.shape[1]
        ):
            raise ValueError("invalid packed table bit field")
        selected = values[:, bit_start : bit_start + bit_count]
        if not bool(torch.all((selected == 0) | (selected == 1))):
            raise ValueError("packed table field must contain exact bits")
        if (
            not bool(torch.isfinite(values).all())
            or not bool(torch.all(values == values.round()))
            or bool(torch.any(values < 0))
            or bool(torch.any(values > 2**32))
        ):
            raise ValueError("table metadata must be bounded exact nonnegative integers")
        self.bit_start, self.bit_count, self.original_width = bit_start, bit_count, values.shape[1]
        self.word = BinaryCodec(32)
        padding = values.new_zeros((len(values), (-bit_count) % 32))
        words = self.word.pack(torch.cat((selected, padding), dim=-1).reshape(len(values), -1, 32))
        packed = torch.cat(
            (values[:, :bit_start], words, values[:, bit_start + bit_count :]), dim=-1
        )
        self.table = FrozenTable(packed)

    @property
    def decoder(self):
        return self.table.decoder

    def forward(self, address):
        packed = self.table(address)
        stop = self.bit_start + (self.bit_count + 31) // 32
        bits = self.word.unpack(packed[:, self.bit_start : stop]).flatten(start_dim=1)[
            :, : self.bit_count
        ]
        return torch.cat((packed[:, : self.bit_start], bits, packed[:, stop:]), dim=-1)

    def tensor_payload(self):
        return {
            "format": self.FORMAT,
            "address_bits": self.decoder.bits,
            "bit_start": self.bit_start,
            "bit_count": self.bit_count,
            "original_width": self.original_width,
            "state": self.state_dict(),
        }

    @classmethod
    def from_payload(cls, payload):
        from neural_vm.kernel_neural import FrozenTable, _frozen

        if payload.get("format") != cls.FORMAT:
            raise ValueError("unsupported packed table format")
        start, count, width, address_bits = (
            payload[key] for key in ("bit_start", "bit_count", "original_width", "address_bits")
        )
        if (
            any(type(value) is not int for value in (start, count, width, address_bits))
            or not 0 <= start < start + count <= width
            or not 2 <= address_bits <= 24
        ):
            raise ValueError("invalid packed table architecture")
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.bit_start, model.bit_count, model.original_width = start, count, width
        model.word = BinaryCodec(32)
        model.table = FrozenTable.__new__(FrozenTable)
        nn.Module.__init__(model.table)
        model.table.decoder = FactorizedAddress(1 << address_bits)
        model.table.codec = BinaryCodec(address_bits)
        values = payload["state"]["table.values"]
        if values.shape != (
            model.decoder.columns,
            model.decoder.rows,
            width - count + (count + 31) // 32,
        ):
            raise ValueError("invalid packed table coefficient shape")
        for value in payload["state"].values():
            if (
                not isinstance(value, torch.Tensor)
                or value.dtype != torch.float64
                or value.device.type != "cpu"
                or value.layout != torch.strided
                or not bool(torch.isfinite(value).all())
            ):
                raise ValueError("invalid packed table coefficients")
        model.table.values = _frozen(values)
        model.load_state_dict(payload["state"], strict=True)
        return model.eval()
