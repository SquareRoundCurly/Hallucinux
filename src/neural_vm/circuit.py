"""Compile an acyclic scalar circuit into fixed affine/ReLU residual layers.

This small compiler is deliberately inspectable: each expression is a ReLU of
an affine combination of earlier wires. Compilation schedules wires by depth;
execution only evaluates sparse matrix products and activations.
"""

from collections import defaultdict

import torch
from torch import nn


def sparse_matrix(rows: int, columns: int, entries: list[tuple[int, int, float]]) -> torch.Tensor:
    indices = (
        torch.tensor([[r, c] for r, c, _ in entries], dtype=torch.long).T
        if entries
        else torch.empty((2, 0), dtype=torch.long)
    )
    values = torch.tensor([v for _, _, v in entries], dtype=torch.float64)
    return torch.sparse_coo_tensor(
        indices, values, (rows, columns), check_invariants=True
    ).coalesce()


class Circuit:
    """Construction-time wire graph; it is not consulted during inference."""

    def __init__(self, inputs: int):
        self.inputs = inputs
        self.nodes: list[tuple[dict[int, float], float]] = []
        self.depths = [0] * inputs
        self.cache: dict[tuple, int] = {}
        self.zero = self.linear()
        self.one = self.linear(bias=1)

    def linear(self, *terms: tuple[int, float], bias: float = 0) -> int:
        coefficients: dict[int, float] = defaultdict(float)
        for wire, coefficient in terms:
            coefficients[wire] += coefficient
        coefficients = {wire: c for wire, c in coefficients.items() if c}
        key = (tuple(sorted(coefficients.items())), bias)
        if key in self.cache:
            return self.cache[key]
        wire = self.inputs + len(self.nodes)
        self.nodes.append((coefficients, bias))
        self.depths.append(1 + max((self.depths[i] for i in coefficients), default=0))
        self.cache[key] = wire
        return wire

    def total(self, wires: list[int]) -> int:
        return self.linear(*[(wire, 1) for wire in wires])

    def not_(self, wire: int) -> int:
        return self.linear((wire, -1), bias=1)

    def and_(self, *wires: int) -> int:
        return self.linear(*[(wire, 1) for wire in wires], bias=1 - len(wires))

    def or_(self, *wires: int) -> int:
        value = self.total(list(wires))
        excess = self.linear((value, 1), bias=-1)
        return self.linear((value, 1), (excess, -1))

    def select(self, flag: int, yes: int, no: int) -> int:
        return self.total([self.and_(flag, yes), self.and_(self.not_(flag), no)])

    def constant(self, value: int, width: int) -> list[int]:
        return [self.one if value & (1 << bit) else self.zero for bit in range(width)]

    def equal(self, bits: list[int], value: int) -> int:
        return self.linear(
            *[(wire, 1 if value & (1 << bit) else -1) for bit, wire in enumerate(bits)],
            bias=1 - value.bit_count(),
        )

    def add(self, left: list[int], right: list[int], carry: int | None = None) -> list[int]:
        carry = self.zero if carry is None else carry
        result = []
        for a, b in zip(left, right, strict=True):
            total = self.total([a, b, carry])
            h1 = self.linear((total, 1), bias=-1)
            h2 = self.linear((total, 1), bias=-2)
            result.append(self.linear((total, 1), (h1, -2), (h2, 2)))
            carry = self.linear((h1, 1), (h2, -1))
        return result

    def mux(self, flags: list[int], rows: list[list[int]]) -> list[int]:
        return [
            self.total([self.and_(flag, row[bit]) for flag, row in zip(flags, rows, strict=True)])
            for bit in range(len(rows[0]))
        ]

    def snap(self, wire: int) -> int:
        low = self.linear((wire, 2), bias=-0.5)
        high = self.linear((wire, 2), bias=-1.5)
        return self.linear((low, 1), (high, -1))

    def compile(self, outputs: list[int]) -> CompiledCircuit:
        return CompiledCircuit(self, outputs)


class ResidualLayer(nn.Module):
    def __init__(self, incoming: torch.Tensor, bias: torch.Tensor, outgoing: torch.Tensor):
        super().__init__()
        self.incoming = nn.Parameter(incoming, requires_grad=False)
        self.bias = nn.Parameter(bias, requires_grad=False)
        self.outgoing = nn.Parameter(outgoing, requires_grad=False)

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(torch.sparse.mm(self.incoming, residual.T).T + self.bias)
        return residual + torch.sparse.mm(self.outgoing, hidden.T).T


class CompiledCircuit(nn.Module):
    def __init__(self, graph: Circuit, outputs: list[int]):
        super().__init__()
        self.input_width = graph.inputs
        self.residual_width = len(graph.depths)
        layers = []
        by_depth = defaultdict(list)
        for wire in range(graph.inputs, self.residual_width):
            by_depth[graph.depths[wire]].append(wire)
        for depth in range(1, max(graph.depths) + 1):
            wires = by_depth[depth]
            entries = []
            bias = []
            for row, wire in enumerate(wires):
                coefficients, offset = graph.nodes[wire - graph.inputs]
                entries.extend((row, column, value) for column, value in coefficients.items())
                bias.append(offset)
            layers.append(
                ResidualLayer(
                    sparse_matrix(len(wires), self.residual_width, entries),
                    torch.tensor(bias, dtype=torch.float64),
                    sparse_matrix(
                        self.residual_width, len(wires), [(w, r, 1) for r, w in enumerate(wires)]
                    ),
                )
            )
        self.layers = nn.ModuleList(layers)
        self.readout = nn.Parameter(
            sparse_matrix(
                len(outputs), self.residual_width, [(r, w, 1) for r, w in enumerate(outputs)]
            ),
            requires_grad=False,
        )

    @classmethod
    def from_tensors(
        cls,
        input_width: int,
        layers: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        readout: torch.Tensor,
    ) -> CompiledCircuit:
        """Restore an already compiled network without reconstructing a wire graph.

        Tensor shapes supply the architecture. This path evaluates no machine
        semantics and requires neither source instructions nor a circuit compiler.
        """
        if not isinstance(input_width, int) or input_width < 1:
            raise ValueError("Circuit input width must be a positive integer")
        if not layers or not isinstance(readout, torch.Tensor) or readout.ndim != 2:
            raise ValueError("A compiled circuit requires layers and a matrix readout")
        residual_width = readout.shape[1]
        if residual_width < input_width or readout.shape[0] < 1:
            raise ValueError("Invalid circuit readout dimensions")

        def validate(tensor: torch.Tensor, shape: tuple[int, ...], sparse: bool) -> None:
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
                raise ValueError("Invalid circuit tensor dimensions")
            if tensor.dtype != torch.float64 or tensor.device.type != "cpu":
                raise ValueError("Compiled circuits require CPU float64 weights")
            layout = torch.sparse_coo if sparse else torch.strided
            if tensor.layout != layout:
                raise ValueError("Invalid circuit tensor layout")
            values = tensor.coalesce().values() if sparse else tensor
            if not bool(torch.isfinite(values).all()):
                raise ValueError("Circuit weights must be finite")

        validate(readout, tuple(readout.shape), True)
        restored_layers = []
        for incoming, bias, outgoing in layers:
            if not isinstance(bias, torch.Tensor) or bias.ndim != 1 or bias.numel() < 1:
                raise ValueError("Invalid circuit layer bias")
            width = bias.numel()
            validate(incoming, (width, residual_width), True)
            validate(bias, (width,), False)
            validate(outgoing, (residual_width, width), True)
            restored_layers.append(ResidualLayer(incoming, bias, outgoing))
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.input_width = input_width
        model.residual_width = residual_width
        model.layers = nn.ModuleList(restored_layers)
        model.readout = nn.Parameter(readout, requires_grad=False)
        return model

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        padding = inputs.new_zeros((inputs.shape[0], self.residual_width - self.input_width))
        residual = torch.cat((inputs, padding), dim=-1)
        for layer in self.layers:
            residual = layer(residual)
        return torch.sparse.mm(self.readout, residual.T).T


def weight_statistics(model: nn.Module) -> dict[str, int]:
    parameters = list(model.parameters())
    values = [p.coalesce().values() if p.is_sparse else p for p in parameters]
    return {
        "logical_dense_coefficients": sum(p.numel() for p in parameters),
        "stored_coefficients": sum(v.numel() for v in values),
        "nonzero_coefficients": sum(int(torch.count_nonzero(v)) for v in values),
        "trainable_coefficients": sum(p.numel() for p in parameters if p.requires_grad),
    }
