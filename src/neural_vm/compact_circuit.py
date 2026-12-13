"""Frozen affine/ReLU circuits with dead-neuron pruning and live-wire storage.

Construction traces dependencies backward from the compiled readout, removes
unused neurons, and computes each remaining wire's last consumer. A layer sees
only live earlier wires. After its affine/ReLU evaluation, the next state joins
surviving earlier wires with the new neurons. Inference never reconstructs that
schedule: coefficients, fixed local wire indices and layer sizes are saved.

The gather/scatter indices are neural circuit topology, not guest addresses or
opcodes. Every topology/shape tensor is a registered buffer and must be hashed
alongside the frozen Parameters. Runtime is tensor-only and torch.cond friendly.
Only the standard identity neuron insertion used by CompiledCircuit is accepted
at construction; arbitrary readout coefficients are preserved.
"""

from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional as F

from neural_vm.circuit import CompiledCircuit


def _frozen(tensor):
    return nn.Parameter(tensor.detach(), requires_grad=False)


def _cat(tensors, dtype):
    return torch.cat(tensors) if tensors else torch.empty(0, dtype=dtype)


class CompactCircuit(nn.Module):
    FORMAT: ClassVar[str] = "neural-vm-compact-live-circuit-v1"

    def __init__(self, compiled: CompiledCircuit):
        super().__init__()
        total = compiled.residual_width
        parents = [None] * total
        layers = []
        for depth, layer in enumerate(compiled.layers):
            incoming = layer.incoming.detach().coalesce()
            outgoing = layer.outgoing.detach().coalesce()
            count = layer.bias.numel()
            if outgoing._nnz() != count or not torch.equal(
                outgoing.values(), torch.ones(count, dtype=torch.float64)
            ):
                raise ValueError("compaction requires identity neuron insertion")
            if not torch.equal(outgoing.indices()[1].sort().values, torch.arange(count)):
                raise ValueError("each hidden neuron must have one insertion wire")
            targets = torch.empty(count, dtype=torch.long)
            targets.scatter_(0, outgoing.indices()[1], outgoing.indices()[0])
            wires = targets.tolist()
            for wire in wires:
                if wire < compiled.input_width or wire >= total or parents[wire] is not None:
                    raise ValueError("invalid or repeated neuron insertion wire")
                parents[wire] = []
            for row, source in zip(
                incoming.indices()[0].tolist(), incoming.indices()[1].tolist(), strict=True
            ):
                parents[wires[row]].append(source)
            layers.append((depth, wires, incoming, layer.bias.detach()))
        readout = compiled.readout.detach().coalesce()
        roots = readout.indices()[1].tolist()
        needed = [False] * total
        pending = list(roots)
        while pending:
            wire = pending.pop()
            if needed[wire]:
                continue
            needed[wire] = True
            if wire >= compiled.input_width:
                if parents[wire] is None:
                    raise ValueError("readout depends on an undefined neuron")
                pending.extend(parents[wire])
        final_depth = max(
            (depth for depth, wires, _, _ in layers if any(needed[w] for w in wires)), default=-1
        )
        last_use = [-1] * total
        for depth, wires, _, _ in layers:
            for wire in wires:
                if needed[wire]:
                    for source in parents[wire]:
                        last_use[source] = max(last_use[source], depth)
        for wire in roots:
            last_use[wire] = final_depth + 1
        inputs = [wire for wire in range(compiled.input_width) if needed[wire]]
        live = inputs.copy()
        coefficients, biases, sources, destinations, keep_sources, sizes = [], [], [], [], [], []
        for depth, wires, incoming, bias in layers:
            selected = [index for index, wire in enumerate(wires) if needed[wire]]
            if not selected:
                continue
            positions = {wire: index for index, wire in enumerate(live)}
            hidden_positions = {row: index for index, row in enumerate(selected)}
            incoming_rows, incoming_sources = incoming.indices()
            mask = torch.tensor(
                [needed[wires[row]] for row in incoming_rows.tolist()], dtype=torch.bool
            )
            selected_sources = incoming_sources[mask].tolist()
            if any(wire not in positions for wire in selected_sources):
                raise ValueError("circuit dependency is not available before its layer")
            coefficients.append(incoming.values()[mask])
            biases.append(bias[torch.tensor(selected, dtype=torch.long)])
            sources.append(
                torch.tensor([positions[wire] for wire in selected_sources], dtype=torch.long)
            )
            destinations.append(
                torch.tensor(
                    [hidden_positions[row] for row in incoming_rows[mask].tolist()],
                    dtype=torch.long,
                )
            )
            keep = [index for index, wire in enumerate(live) if last_use[wire] > depth]
            keep_sources.append(torch.tensor(keep, dtype=torch.long))
            sizes.append((len(selected_sources), len(selected), len(keep), len(live)))
            live = [live[index] for index in keep] + [wires[index] for index in selected]
        final_positions = {wire: index for index, wire in enumerate(live)}
        self.coefficients = _frozen(_cat(coefficients, torch.float64))
        self.biases = _frozen(_cat(biases, torch.float64))
        self.read_coefficients = _frozen(readout.values().clone())
        self.register_buffer(
            "shape_metadata",
            torch.tensor([compiled.input_width, readout.shape[0], total], dtype=torch.long),
        )
        self.register_buffer("input_wires", torch.tensor(inputs, dtype=torch.long))
        self.register_buffer("sources", _cat(sources, torch.long))
        self.register_buffer("destinations", _cat(destinations, torch.long))
        self.register_buffer("keep_sources", _cat(keep_sources, torch.long))
        self.register_buffer("layer_sizes", torch.tensor(sizes, dtype=torch.long).reshape(-1, 4))
        self.register_buffer(
            "read_sources",
            torch.tensor([final_positions[wire] for wire in roots], dtype=torch.long),
        )
        self.register_buffer("read_destinations", readout.indices()[0].clone())
        self._set_bounds()

    def _set_bounds(self):
        self.input_width, self.output_width, self.source_residual_width = (
            self.shape_metadata.tolist()
        )
        edge, node, keep = 0, 0, 0
        bounds = []
        live_widths = [self.input_wires.numel()]
        for edges, nodes, keeps, _incoming in self.layer_sizes.tolist():
            bounds.append((edge, edge + edges, node, node + nodes, keep, keep + keeps))
            edge += edges
            node += nodes
            keep += keeps
            live_widths.append(keeps + nodes)
        self.bounds = tuple(bounds)
        self.residual_width = max(live_widths)
        self.final_live_width = live_widths[-1]

    def forward(self, inputs):
        batch = inputs.shape[0]
        live = inputs.index_select(1, self.input_wires)
        for edge_start, edge_stop, node_start, node_stop, keep_start, keep_stop in self.bounds:
            terms = (
                live.index_select(1, self.sources[edge_start:edge_stop])
                * self.coefficients[edge_start:edge_stop]
            )
            hidden = self.biases[node_start:node_stop].unsqueeze(0).expand(batch, -1)
            hidden = F.relu(
                hidden.scatter_add(
                    1, self.destinations[edge_start:edge_stop].expand(batch, -1), terms
                )
            )
            survivors = live.index_select(1, self.keep_sources[keep_start:keep_stop])
            live = torch.cat((survivors, hidden), dim=1)
        terms = live.index_select(1, self.read_sources) * self.read_coefficients
        return inputs.new_zeros((batch, self.output_width)).scatter_add(
            1, self.read_destinations.expand(batch, -1), terms
        )

    def statistics(self):
        return {
            "input_wires": self.input_width,
            "retained_input_wires": self.input_wires.numel(),
            "source_residual_wires": self.source_residual_width,
            "retained_neurons": self.biases.numel(),
            "pruned_neurons": self.source_residual_width - self.input_width - self.biases.numel(),
            "layers": len(self.bounds),
            "peak_live_wires": self.residual_width,
            "final_live_wires": self.final_live_width,
            "live_wire_layer_sum": int(self.layer_sizes[:, 3].sum()),
        }

    def tensor_payload(self):
        return {
            "format": self.FORMAT,
            "tensors": {name: tensor.detach() for name, tensor in self.state_dict().items()},
        }

    @classmethod
    def from_payload(cls, payload):
        if payload.get("format") != cls.FORMAT:
            raise ValueError("unsupported compact circuit format")
        tensors = payload["tensors"]
        parameters = ("coefficients", "biases", "read_coefficients")
        buffers = (
            "shape_metadata",
            "input_wires",
            "sources",
            "destinations",
            "keep_sources",
            "layer_sizes",
            "read_sources",
            "read_destinations",
        )
        if set(tensors) != set(parameters + buffers):
            raise ValueError("invalid compact tensor names")
        for name, tensor in tensors.items():
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.device.type != "cpu"
                or tensor.layout != torch.strided
                or tensor.dtype != (torch.float64 if name in parameters else torch.long)
                or tensor.ndim != (2 if name == "layer_sizes" else 1)
                or not bool(torch.isfinite(tensor).all())
            ):
                raise ValueError("invalid compact tensor")
        metadata = tensors["shape_metadata"]
        if metadata.shape != (3,) or bool((metadata < 1).any()):
            raise ValueError("invalid compact shape metadata")
        incoming, outgoing, original = metadata.tolist()
        if incoming > original:
            raise ValueError("invalid compact original width")
        sizes = tensors["layer_sizes"]
        if sizes.shape[1] != 4 or bool((sizes < 0).any()) or bool((sizes[:, 1] < 1).any()):
            raise ValueError("invalid compact layer sizes")
        edges, nodes, keeps = sizes[:, :3].sum(dim=0).tolist()
        if (
            len(tensors["coefficients"]) != edges
            or len(tensors["sources"]) != edges
            or len(tensors["destinations"]) != edges
            or len(tensors["biases"]) != nodes
            or len(tensors["keep_sources"]) != keeps
            or nodes > original - incoming
            or len(tensors["read_coefficients"]) != len(tensors["read_sources"])
            or len(tensors["read_sources"]) != len(tensors["read_destinations"])
        ):
            raise ValueError("compact tensor sizes do not match topology")

        def indices_in_range(indices, size):
            return not bool(((indices < 0) | (indices >= size)).any())

        if (
            not indices_in_range(tensors["input_wires"], incoming)
            or torch.unique(tensors["input_wires"]).numel() != tensors["input_wires"].numel()
        ):
            raise ValueError("invalid compact input mapping")
        live = tensors["input_wires"].numel()
        edge_start, keep_start = 0, 0
        for count, hidden, retained, live_in in sizes.tolist():
            if (
                live_in != live
                or not indices_in_range(tensors["sources"][edge_start : edge_start + count], live)
                or not indices_in_range(
                    tensors["destinations"][edge_start : edge_start + count], hidden
                )
            ):
                raise ValueError("invalid compact layer input topology")
            kept = tensors["keep_sources"][keep_start : keep_start + retained]
            if not indices_in_range(kept, live) or torch.unique(kept).numel() != retained:
                raise ValueError("invalid compact survivor mapping")
            live = retained + hidden
            edge_start += count
            keep_start += retained
        if not indices_in_range(tensors["read_sources"], live) or not indices_in_range(
            tensors["read_destinations"], outgoing
        ):
            raise ValueError("invalid compact readout mapping")
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        for name in parameters:
            setattr(model, name, _frozen(tensors[name]))
        for name in buffers:
            model.register_buffer(name, tensors[name])
        model._set_bounds()
        return model.eval()
