"""A backend smoke check, not a VM implementation or correctness benchmark."""

import platform


def check_environment() -> dict[str, object]:
    """Check actual FP64 CPU computation without changing global tensor defaults."""
    import torch

    with torch.inference_mode():
        left = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64, device="cpu")
        right = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float64, device="cpu")
        expected = torch.tensor([[19.0, 22.0], [43.0, 50.0]], dtype=torch.float64, device="cpu")
        actual = left @ right
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_dtype=True)

    return {
        "status": "passed",
        "check": "CPU FP64 matrix multiplication (environment check only)",
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "selected_device": "cpu",
        "dtype": str(actual.dtype),
        "torch_cuda_build": torch.version.cuda,
        "cuda_available_to_this_build_and_session": torch.cuda.is_available(),
        "result": actual.tolist(),
    }
