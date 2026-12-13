"""Conditionally scheduled frozen float circuits with fixed wire topology.

PyTorch cannot capture sparse tensors inside torch.cond. This module expresses
the same affine/ReLU circuits using dense coefficient vectors and index buffers
for construction-fixed circuit wires. index_select/scatter_add do not address
guest memory or choose guest operations. Topology buffers are part of the model
and MUST be hashed alongside parameters in checkpoint identity checks.

FloatExperts receives the complete CPU operation tuple: opcode IDs are tuple
positions plus one. Runtime inputs are opcode[batch] and left/right[batch,64].
Unary operations consume right. Frozen tensor flags select results; optional
torch.cond skips an expert when no batch row requests it. A mixed batch still
evaluates that expert for every row, then gates its output. Reinterpretation is
identity transport in the controller and is intentionally excluded.

New conditional models also use an outer tensor gate to skip the entire group
when no opcode selects any expert. It stacks existing opcode parameters and
adds no weights. Set outer_gate=False for the per-expert-only baseline; legacy
payloads without the field restore that baseline.
"""

from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional as F

from neural_vm.circuit import CompiledCircuit
from neural_vm.compact_circuit import CompactCircuit
from neural_vm.float_circuits import (
    BINARY_ARITHMETIC,
    COMPARISONS,
    IDENTITIES,
    OPERATIONS,
    build_float_circuit,
    float_signature,
)


def _frozen(tensor):
    return nn.Parameter(tensor.detach(), requires_grad=False)


class FixedWireCircuit(nn.Module):
    """The compiled sparse network, using static wire gathers/scatters instead."""

    FORMAT: ClassVar[str] = "neural-vm-fixed-wire-circuit-v1"

    def __init__(self, compiled: CompiledCircuit):
        super().__init__()
        self.input_width = compiled.input_width
        self.residual_width = compiled.residual_width
        self.output_width = compiled.readout.shape[0]
        coefficients, biases, sources, destinations, writes, sizes = [], [], [], [], [], []
        for layer in compiled.layers:
            incoming = layer.incoming.detach().coalesce()
            outgoing = layer.outgoing.detach().coalesce()
            hidden = layer.bias.numel()
            if outgoing._nnz() != hidden or not torch.equal(
                outgoing.values(), torch.ones(hidden, dtype=torch.float64)
            ):
                raise ValueError("fixed-wire conversion requires identity neuron insertion")
            if not torch.equal(outgoing.indices()[1].sort().values, torch.arange(hidden)):
                raise ValueError("each hidden neuron must have one insertion wire")
            target = torch.empty(hidden, dtype=torch.long)
            target.scatter_(0, outgoing.indices()[1], outgoing.indices()[0])
            coefficients.append(incoming.values())
            biases.append(layer.bias.detach())
            sources.append(incoming.indices()[1])
            destinations.append(incoming.indices()[0])
            writes.append(target)
            sizes.append((incoming._nnz(), hidden))
        readout = compiled.readout.detach().coalesce()
        self.coefficients = _frozen(torch.cat(coefficients))
        self.biases = _frozen(torch.cat(biases))
        self.read_coefficients = _frozen(readout.values().clone())
        self.register_buffer("sources", torch.cat(sources))
        self.register_buffer("destinations", torch.cat(destinations))
        self.register_buffer("write_wires", torch.cat(writes))
        self.register_buffer("layer_sizes", torch.tensor(sizes, dtype=torch.long))
        self.register_buffer("read_sources", readout.indices()[1].clone())
        self.register_buffer("read_destinations", readout.indices()[0].clone())
        self._set_bounds()

    def _set_bounds(self):
        edge, node = 0, 0
        bounds = []
        for edges, nodes in self.layer_sizes.tolist():
            bounds.append((edge, edge + edges, node, node + nodes))
            edge += edges
            node += nodes
        self.bounds = tuple(bounds)

    def forward(self, inputs):
        batch = inputs.shape[0]
        residual = torch.cat(
            (inputs, inputs.new_zeros((batch, self.residual_width - self.input_width))), dim=1
        )
        for edge_start, edge_stop, node_start, node_stop in self.bounds:
            source = self.sources[edge_start:edge_stop]
            destination = self.destinations[edge_start:edge_stop]
            coefficients = self.coefficients[edge_start:edge_stop]
            terms = residual.index_select(1, source) * coefficients
            hidden = self.biases[node_start:node_stop].unsqueeze(0).expand(batch, -1)
            hidden = F.relu(hidden.scatter_add(1, destination.expand(batch, -1), terms))
            residual = residual.scatter_add(
                1, self.write_wires[node_start:node_stop].expand(batch, -1), hidden
            )
        terms = residual.index_select(1, self.read_sources) * self.read_coefficients
        return inputs.new_zeros((batch, self.output_width)).scatter_add(
            1, self.read_destinations.expand(batch, -1), terms
        )

    def tensor_payload(self):
        return {
            "format": self.FORMAT,
            "input_width": self.input_width,
            "residual_width": self.residual_width,
            "output_width": self.output_width,
            "tensors": {name: tensor.detach() for name, tensor in self.state_dict().items()},
        }

    @classmethod
    def from_payload(cls, payload):
        if payload.get("format") != cls.FORMAT:
            raise ValueError("unsupported fixed-wire circuit format")
        dimensions = tuple(
            payload[name] for name in ("input_width", "residual_width", "output_width")
        )
        if (
            any(type(size) is not int or size < 1 for size in dimensions)
            or dimensions[0] > dimensions[1]
        ):
            raise ValueError("invalid fixed-wire dimensions")
        incoming, residual, outgoing = dimensions
        tensors = payload["tensors"]
        parameters = ("coefficients", "biases", "read_coefficients")
        buffers = (
            "sources",
            "destinations",
            "write_wires",
            "layer_sizes",
            "read_sources",
            "read_destinations",
        )
        if set(tensors) != set(parameters + buffers):
            raise ValueError("invalid fixed-wire tensor names")
        for name, tensor in tensors.items():
            dtype = torch.float64 if name in parameters else torch.long
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.device.type != "cpu"
                or tensor.layout != torch.strided
                or tensor.dtype != dtype
                or tensor.ndim != (2 if name == "layer_sizes" else 1)
                or not bool(torch.isfinite(tensor).all())
            ):
                raise ValueError("invalid fixed-wire tensor")
        sizes = tensors["layer_sizes"]
        if (
            sizes.shape[1] != 2
            or sizes.shape[0] == 0
            or bool((sizes[:, 0] < 0).any())
            or bool((sizes[:, 1] < 1).any())
        ):
            raise ValueError("invalid fixed-wire layer sizes")
        edge_count, node_count = sizes.sum(dim=0).tolist()
        if (
            len(tensors["coefficients"]) != edge_count
            or len(tensors["sources"]) != edge_count
            or len(tensors["destinations"]) != edge_count
            or len(tensors["biases"]) != node_count
            or len(tensors["write_wires"]) != node_count
            or node_count != residual - incoming
            or len(tensors["read_coefficients"]) != len(tensors["read_sources"])
            or len(tensors["read_sources"]) != len(tensors["read_destinations"])
        ):
            raise ValueError("fixed-wire tensor sizes do not match topology")
        for name, lower, upper in (
            ("sources", 0, residual),
            ("write_wires", incoming, residual),
            ("read_sources", 0, residual),
            ("read_destinations", 0, outgoing),
        ):
            if bool(((tensors[name] < lower) | (tensors[name] >= upper)).any()):
                raise ValueError("fixed-wire index out of bounds")
        if torch.unique(tensors["write_wires"]).numel() != node_count:
            raise ValueError("fixed-wire insertion wires must be unique")
        edge = 0
        for edges, nodes in sizes.tolist():
            indices = tensors["destinations"][edge : edge + edges]
            if bool(((indices < 0) | (indices >= nodes)).any()):
                raise ValueError("fixed-wire hidden index out of bounds")
            edge += edges
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.input_width, model.residual_width, model.output_width = dimensions
        for name in parameters:
            setattr(model, name, _frozen(tensors[name]))
        for name in buffers:
            model.register_buffer(name, tensors[name])
        model._set_bounds()
        return model.eval()


def _expert_spec(operation):
    if not isinstance(operation, str):
        raise ValueError("float expert operation names must be strings")
    parts = operation.split(".", 1)
    if len(parts) != 2 or parts[0] not in ("f32", "f64"):
        return None
    name = parts[1]
    if name not in OPERATIONS or name in IDENTITIES:
        return None
    width = int(parts[0][1:])
    incoming, outgoing = float_signature(name, width)
    binary = name in BINARY_ARITHMETIC | COMPARISONS or name == "copysign"
    return name, width, incoming, outgoing, binary


class _Expert(nn.Module):
    def __init__(self, operation, opcode, conditional, circuit_backend):
        super().__init__()
        name, width, incoming, outgoing, binary = _expert_spec(operation)
        self.operation = operation
        self.binary = binary
        self.input_width = incoming
        self.output_width = outgoing
        self.conditional = conditional
        self.circuit_backend = circuit_backend
        self.opcode = _frozen(torch.tensor(float(opcode), dtype=torch.float64))
        network_type = CompactCircuit if circuit_backend == "compact" else FixedWireCircuit
        self.network = network_type(build_float_circuit(name, width))

    def _evaluate(self, left, right):
        if self.binary:
            half = self.input_width // 2
            inputs = torch.cat((left[:, :half], right[:, :half]), dim=1)
        else:
            inputs = right[:, : self.input_width]
        result = self.network(inputs)
        return torch.cat(
            (result, result.new_zeros((result.shape[0], 64 - self.output_width))), dim=1
        )

    @staticmethod
    def _empty(left, right):
        return torch.zeros_like(right)

    def forward(self, opcode, left, right):
        distance = F.relu(opcode - self.opcode) + F.relu(self.opcode - opcode)
        flag = F.relu(1 - distance)
        if self.conditional:
            result = torch.cond(torch.any(flag > 0.5), self._evaluate, self._empty, (left, right))
        else:
            result = self._evaluate(left, right)
        return result * flag.unsqueeze(-1)


class FloatExperts(nn.Module):
    FORMAT: ClassVar[str] = "neural-vm-float-experts-v1"

    def __init__(self, operations, conditional=True, circuit_backend="fixed", outer_gate=None):
        super().__init__()
        if type(conditional) is not bool:
            raise ValueError("conditional scheduling must be Boolean")
        if circuit_backend not in ("fixed", "compact"):
            raise ValueError("float expert circuit backend must be fixed or compact")
        outer_gate = conditional if outer_gate is None else outer_gate
        if type(outer_gate) is not bool:
            raise ValueError("outer expert gate must be Boolean")
        self.operations = tuple(operations)
        self.conditional = bool(conditional)
        self.circuit_backend = circuit_backend
        self.outer_gate = outer_gate
        self.experts = nn.ModuleList(
            _Expert(operation, index + 1, self.conditional, circuit_backend)
            for index, operation in enumerate(self.operations)
            if _expert_spec(operation) is not None
        )

    def _forward_all(self, opcode, left, right):
        result = torch.zeros_like(right)
        for expert in self.experts:
            result = result + expert(opcode, left, right)
        return result

    @staticmethod
    def _empty(opcode, left, right):
        return torch.zeros_like(right)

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
            raise ValueError("unsupported float-experts format")
        circuit_backend = payload.get("circuit_backend", "fixed")
        if circuit_backend not in ("fixed", "compact"):
            raise ValueError("unsupported float expert circuit backend")
        outer_gate = payload.get("outer_gate", False)
        if type(outer_gate) is not bool:
            raise ValueError("unsupported outer expert gate")
        operations = tuple(payload["operations"])
        expected = [
            (index + 1, op) for index, op in enumerate(operations) if _expert_spec(op) is not None
        ]
        if len(payload["experts"]) != len(expected):
            raise ValueError("float expert list does not match operations")
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.operations = operations
        model.conditional = payload["conditional"]
        model.circuit_backend = circuit_backend
        model.outer_gate = outer_gate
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
                raise ValueError("float expert opcode metadata does not match")
            _, _, incoming, outgoing, binary = _expert_spec(operation)
            network_type = CompactCircuit if circuit_backend == "compact" else FixedWireCircuit
            network = network_type.from_payload(item["network"])
            if network.input_width != incoming or network.output_width != outgoing:
                raise ValueError("float expert network dimensions do not match")
            expert = _Expert.__new__(_Expert)
            nn.Module.__init__(expert)
            expert.operation = operation
            expert.binary = binary
            expert.input_width = incoming
            expert.output_width = outgoing
            expert.conditional = model.conditional
            expert.circuit_backend = circuit_backend
            expert.opcode = _frozen(item["opcode"])
            expert.network = network
            experts.append(expert)
        model.experts = nn.ModuleList(experts)
        return model.eval()
