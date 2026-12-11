"""An eight-bit ripple-carry adder constructed from fixed affine/ReLU circuits.

This is an arithmetic network, not yet a transformer or a CPU. Integer operations
in the codecs only change representation; integer addition appears in the verifier
as an independent oracle, never in the network's answer-producing path.
"""

from time import perf_counter

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


class _FullAdder(nn.Module):
    """Map three Boolean inputs (a, b, carry) to (sum, carry) with fixed weights."""

    def __init__(self) -> None:
        super().__init__()
        self.threshold_weight = nn.Parameter(
            torch.ones((3, 3), dtype=torch.float64), requires_grad=False
        )
        self.threshold_bias = nn.Parameter(
            torch.tensor([0.0, -1.0, -2.0], dtype=torch.float64), requires_grad=False
        )
        self.readout_weight = nn.Parameter(
            torch.tensor([[1.0, -2.0, 2.0], [0.0, 1.0, -1.0]], dtype=torch.float64),
            requires_grad=False,
        )

    def forward(self, inputs: Tensor) -> Tensor:
        thresholds = F.relu(F.linear(inputs, self.threshold_weight, self.threshold_bias))
        return F.linear(thresholds, self.readout_weight)


class WeightAdder8(nn.Module):
    """Add two unsigned bytes represented as LSB-first Boolean FP64 tensors.

    Input shape: ``(..., 16)`` with ``[a0..a7, b0..b7]``.
    Output shape: ``(..., 9)`` with ``[sum0..sum7, carry_out]``.
    The byte result wraps modulo 256; carry_out records unsigned overflow.

    The Python loop wires eight identical cells into a fixed-depth network. Each
    cell computes its sum and carry only through fixed affine maps and ReLU.
    """

    def __init__(self) -> None:
        super().__init__()
        self.cells = nn.ModuleList(_FullAdder() for _ in range(8))

    def forward(self, bits: Tensor) -> Tensor:
        _check_tensor(bits, 16)
        if not bool(torch.all((bits == 0) | (bits == 1))):
            raise ValueError("Adder inputs must be Boolean bits: exactly 0 or 1")

        carry = torch.zeros_like(bits[..., :1])
        result_bits = []
        for index, cell in enumerate(self.cells):
            inputs = torch.cat(
                (bits[..., index : index + 1], bits[..., index + 8 : index + 9], carry),
                dim=-1,
            )
            result = cell(inputs)
            result_bits.append(result[..., :1])
            carry = result[..., 1:2]
        return torch.cat((*result_bits, carry), dim=-1)


def _check_tensor(tensor: Tensor, width: int) -> None:
    if not isinstance(tensor, Tensor):
        raise TypeError("Expected a torch.Tensor")
    if tensor.ndim < 1 or tensor.shape[-1] != width:
        raise ValueError(f"Expected a tensor of shape (..., {width})")
    if tensor.dtype != torch.float64 or tensor.device.type != "cpu":
        raise TypeError("This baseline requires CPU torch.float64 tensors")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("Tensor values must be finite")


def _byte_tensor(value: int | Tensor) -> Tensor:
    tensor = torch.as_tensor(value, device="cpu")
    if tensor.dtype not in _INTEGER_DTYPES:
        raise TypeError("Operands must be integers")
    if bool(torch.any((tensor < 0) | (tensor > 255))):
        raise ValueError("Operands must be in the unsigned-byte range 0..255")
    return tensor.to(torch.int64)


def encode_operands(a: int | Tensor, b: int | Tensor) -> Tensor:
    """Encode integer operands as bits without computing their sum."""
    left, right = torch.broadcast_tensors(_byte_tensor(a), _byte_tensor(b))
    shifts = torch.arange(8, dtype=torch.int64)
    left_bits = (left[..., None] >> shifts) & 1
    right_bits = (right[..., None] >> shifts) & 1
    return torch.cat((left_bits, right_bits), dim=-1).to(torch.float64)


def decode_result(outputs: Tensor) -> tuple[Tensor, Tensor]:
    """Decode the nine output coordinates using a fixed threshold of 0.5."""
    _check_tensor(outputs, 9)
    bits = (outputs >= 0.5).to(torch.int64)
    place_values = 1 << torch.arange(8, dtype=torch.int64)
    return (bits[..., :8] * place_values).sum(dim=-1), bits[..., 8]


def verify_adder(model: WeightAdder8 | None = None) -> dict[str, object]:
    """Exhaustively compare all 65,536 operand pairs with ordinary integer addition.

    Verification uses one CPU thread for these small matrices and restores the
    caller's thread setting afterward. Times are observations, not speed targets.
    """
    model = WeightAdder8() if model is None else model
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    started = perf_counter()
    inference_seconds = 0.0
    decoded_mismatches = 0
    bit_mismatches = 0
    max_bit_error = 0.0
    min_decision_margin = float("inf")
    first_mismatch = None
    shifts = torch.arange(9, dtype=torch.int64)
    try:
        with torch.inference_mode():
            for start in range(0, 65536, 4096):
                pair_ids = torch.arange(start, start + 4096, dtype=torch.int64)
                a, b = pair_ids // 256, pair_ids % 256
                encoded = encode_operands(a, b)
                before_inference = perf_counter()
                actual = model(encoded)
                inference_seconds += perf_counter() - before_inference

                # This is the independent conventional oracle, outside the network.
                expected_total = a + b
                expected_bits = ((expected_total[..., None] >> shifts) & 1).to(torch.float64)
                sum_byte, carry = decode_result(actual)
                wrong_decoded = (sum_byte != expected_total % 256) | (
                    carry != expected_total // 256
                )
                wrong_bits = torch.any(actual != expected_bits, dim=-1)
                decoded_mismatches += int(wrong_decoded.sum())
                bit_mismatches += int(wrong_bits.sum())
                max_bit_error = max(max_bit_error, float((actual - expected_bits).abs().max()))
                min_decision_margin = min(min_decision_margin, float((actual - 0.5).abs().min()))
                if first_mismatch is None and bool(wrong_bits.any()):
                    index = int(torch.nonzero(wrong_bits)[0, 0])
                    first_mismatch = {
                        "a": int(a[index]),
                        "b": int(b[index]),
                        "expected_total": int(expected_total[index]),
                        "actual_bits": actual[index].tolist(),
                    }
        elapsed = perf_counter() - started
    finally:
        torch.set_num_threads(previous_threads)

    parameters = tuple(model.parameters())
    return {
        "status": "passed" if bit_mismatches == 0 else "failed",
        "check": "Exhaustive fixed-weight 8-bit adder with unsigned overflow carry",
        "operand_pairs": 65536,
        "decoded_mismatches": decoded_mismatches,
        "bit_exact_mismatches": bit_mismatches,
        "max_bit_error": max_bit_error,
        "min_decision_margin": min_decision_margin,
        "parameters": sum(parameter.numel() for parameter in parameters),
        "nonzero_parameters": sum(int(parameter.count_nonzero()) for parameter in parameters),
        "trainable_parameters": sum(
            parameter.numel() for parameter in parameters if parameter.requires_grad
        ),
        "dtype": "torch.float64",
        "device": "cpu",
        "threads": 1,
        "pytorch": str(torch.__version__),
        "inference_seconds": inference_seconds,
        "verification_seconds": elapsed,
        "first_mismatch": first_mismatch,
    }
