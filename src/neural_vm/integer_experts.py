"""Optional tensor-routed frozen experts for expensive integer instructions.

Opcode IDs are positions in the complete operation tuple plus one. Inputs are
opcode[batch], left[batch,64], right[batch,64]. Results contain a zero-padded
64-bit word and two bits: divide-by-zero, signed-division overflow. Faulted
division results are zero. Signed remainder MIN/-1 is legal.

The default selected full operation names are multiply/divide/remainder at
i32/i64 widths. Other supported word operations can be explicitly selected.
Unary operations consume right. Conditional scheduling uses torch.cond and
frozen tensor opcode flags, never Python opcode extraction or dispatch. The
FixedWireCircuit topology buffers are model state and require fingerprinting.
An outer group gate defaults to conditional scheduling and reuses the existing
opcode parameters. Legacy payloads without outer_gate restore it as False.
"""

from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional as F

from neural_vm.compact_circuit import CompactCircuit
from neural_vm.float_experts import FixedWireCircuit
from neural_vm.word_circuits import (
    BINARY_OPERATIONS,
    DIVISION_OPERATIONS,
    build_word_circuit,
    word_signature,
)

DEFAULT_OPERATIONS = frozenset(
    f"i{width}.{operation}"
    for width in (32, 64)
    for operation in ("mul", "div_u", "div_s", "rem_u", "rem_s")
)


def _frozen(tensor):
    return nn.Parameter(tensor.detach(), requires_grad=False)


def _spec(operation):
    if not isinstance(operation, str):
        raise ValueError("integer expert operation names must be strings")
    parts = operation.split(".", 1)
    if len(parts) != 2 or parts[0] not in ("i32", "i64"):
        raise ValueError("selected integer experts require full i32/i64 operation names")
    width = int(parts[0][1:])
    name = parts[1]
    incoming, outgoing = word_signature(name, width)
    return name, width, incoming, outgoing, name in BINARY_OPERATIONS, name in DIVISION_OPERATIONS


class _IntegerExpert(nn.Module):
    def __init__(self, operation, opcode, conditional, circuit_backend):
        super().__init__()
        name, width, incoming, _, binary, faults = _spec(operation)
        self.operation = operation
        self.width = width
        self.input_width = incoming
        self.binary = binary
        self.faults = faults
        self.conditional = conditional
        self.circuit_backend = circuit_backend
        self.opcode = _frozen(torch.tensor(float(opcode), dtype=torch.float64))
        network_type = CompactCircuit if circuit_backend == "compact" else FixedWireCircuit
        self.network = network_type(build_word_circuit(name, width))

    def _evaluate(self, left, right):
        if self.binary:
            inputs = torch.cat((left[:, : self.width], right[:, : self.width]), dim=1)
        else:
            inputs = right[:, : self.input_width]
        output = self.network(inputs)
        padding = output.new_zeros((output.shape[0], 64 - self.width))
        faults = output[:, self.width :] if self.faults else output.new_zeros((output.shape[0], 2))
        return torch.cat((output[:, : self.width], padding, faults), dim=1)

    @staticmethod
    def _empty(left, right):
        return right.new_zeros((right.shape[0], 66))

    def forward(self, opcode, left, right):
        distance = F.relu(opcode - self.opcode) + F.relu(self.opcode - opcode)
        flag = F.relu(1 - distance)
        if self.conditional:
            result = torch.cond(torch.any(flag > 0.5), self._evaluate, self._empty, (left, right))
        else:
            result = self._evaluate(left, right)
        return result * flag.unsqueeze(-1)


class IntegerExperts(nn.Module):
    FORMAT: ClassVar[str] = "neural-vm-integer-experts-v1"

    def __init__(
        self,
        operations,
        conditional=True,
        select_operations=DEFAULT_OPERATIONS,
        circuit_backend="fixed",
        outer_gate=None,
    ):
        super().__init__()
        if type(conditional) is not bool:
            raise ValueError("conditional scheduling must be Boolean")
        if circuit_backend not in ("fixed", "compact"):
            raise ValueError("integer expert circuit backend must be fixed or compact")
        outer_gate = conditional if outer_gate is None else outer_gate
        if type(outer_gate) is not bool:
            raise ValueError("outer expert gate must be Boolean")
        self.operations = tuple(operations)
        if any(not isinstance(operation, str) for operation in self.operations):
            raise ValueError("integer expert operation names must be strings")
        self.select_operations = frozenset(select_operations)
        for operation in self.select_operations:
            _spec(operation)
        self.conditional = conditional
        self.circuit_backend = circuit_backend
        self.outer_gate = outer_gate
        self.experts = nn.ModuleList(
            _IntegerExpert(operation, index + 1, conditional, circuit_backend)
            for index, operation in enumerate(self.operations)
            if operation in self.select_operations
        )

    def _forward_all(self, opcode, left, right):
        result = right.new_zeros((right.shape[0], 66))
        for expert in self.experts:
            result = result + expert(opcode, left, right)
        return result

    @staticmethod
    def _empty(opcode, left, right):
        return right.new_zeros((right.shape[0], 66))

    def forward(self, opcode, left, right):
        if self.outer_gate and len(self.experts):
            keys = torch.stack([expert.opcode for expert in self.experts])
            distance = F.relu(opcode[:, None] - keys[None, :]) + F.relu(
                keys[None, :] - opcode[:, None]
            )
            selected = F.relu(1 - distance)
            return torch.cond(
                torch.any(selected > 0.5), self._forward_all, self._empty, (opcode, left, right)
            )
        return self._forward_all(opcode, left, right)

    def tensor_payload(self):
        return {
            "format": self.FORMAT,
            "operations": list(self.operations),
            "conditional": self.conditional,
            "circuit_backend": self.circuit_backend,
            "outer_gate": self.outer_gate,
            "select_operations": sorted(self.select_operations),
            "experts": [
                {
                    "operation": expert.operation,
                    "opcode": expert.opcode.detach(),
                    "network": expert.network.tensor_payload(),
                }
                for expert in self.experts
            ],
        }

    @classmethod
    def from_payload(cls, payload):
        if payload.get("format") != cls.FORMAT or type(payload.get("conditional")) is not bool:
            raise ValueError("unsupported integer-experts format")
        circuit_backend = payload.get("circuit_backend", "fixed")
        if circuit_backend not in ("fixed", "compact"):
            raise ValueError("unsupported integer expert circuit backend")
        outer_gate = payload.get("outer_gate", False)
        if type(outer_gate) is not bool:
            raise ValueError("unsupported outer expert gate")
        operations = tuple(payload["operations"])
        if any(not isinstance(operation, str) for operation in operations):
            raise ValueError("integer expert operation names must be strings")
        selected = frozenset(payload["select_operations"])
        for operation in selected:
            _spec(operation)
        expected = [(index + 1, op) for index, op in enumerate(operations) if op in selected]
        if len(payload["experts"]) != len(expected):
            raise ValueError("integer expert list does not match operations")
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.operations = operations
        model.conditional = payload["conditional"]
        model.circuit_backend = circuit_backend
        model.outer_gate = outer_gate
        model.select_operations = selected
        experts = []
        for item, (opcode, operation) in zip(payload["experts"], expected, strict=True):
            encoded = item["opcode"]
            if (
                item["operation"] != operation
                or not isinstance(encoded, torch.Tensor)
                or encoded.dtype != torch.float64
                or encoded.device.type != "cpu"
                or encoded.layout != torch.strided
                or encoded.ndim != 0
                or not torch.equal(encoded, torch.tensor(float(opcode), dtype=torch.float64))
            ):
                raise ValueError("integer expert opcode metadata does not match")
            _, width, incoming, outgoing, binary, faults = _spec(operation)
            network_type = CompactCircuit if circuit_backend == "compact" else FixedWireCircuit
            network = network_type.from_payload(item["network"])
            if network.input_width != incoming or network.output_width != outgoing:
                raise ValueError("integer expert network dimensions do not match")
            expert = _IntegerExpert.__new__(_IntegerExpert)
            nn.Module.__init__(expert)
            expert.operation = operation
            expert.width = width
            expert.input_width = incoming
            expert.binary = binary
            expert.faults = faults
            expert.conditional = model.conditional
            expert.circuit_backend = circuit_backend
            expert.opcode = _frozen(encoded)
            expert.network = network
            experts.append(expert)
        model.experts = nn.ModuleList(experts)
        return model.eval()
