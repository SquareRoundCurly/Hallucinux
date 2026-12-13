"""Optional device execution of unchanged frozen weights and raw neural state.

Sessions retain canonical CPU boundary/snapshot tensors. A budgeted run copies
those raw tensors to its device once, executes only neural forwards, and copies
them back at the boundary. Guest values are never decoded/re-encoded for this
transfer. Both copies of model coefficients and wiring have the same canonical
fingerprint; mutation of either model is rejected before a run.
"""

from copy import deepcopy
from dataclasses import replace

import torch

from neural_vm.kernel_checkpoint import model_fingerprint
from neural_vm.kernel_execution import run_kernel_state
from neural_vm.kernel_neural import NeuralState


class DeviceRunner:
    def __init__(self, model, device="cpu", *, compiled=False):
        if device not in ("cpu", "cuda") or type(compiled) is not bool:
            raise ValueError("device must be cpu/cuda and compiled must be Boolean")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; no fallback is permitted")
        self.model_sha256 = model_fingerprint(model)
        self.device = torch.device(device)
        # PyTorch Parameter.__deepcopy__ requests preserve_format, which sparse
        # parameters do not support. Clone all registered tensors explicitly;
        # deepcopy then preserves module structure and shared tensor identities.
        memo = {
            id(parameter): torch.nn.Parameter(parameter.detach().clone(), requires_grad=False)
            for parameter in model.parameters()
        }
        memo.update({id(buffer): buffer.detach().clone() for buffer in model.buffers()})
        self.model = deepcopy(model, memo).to(self.device).eval()
        if model_fingerprint(self.model) != self.model_sha256:
            raise ValueError("device transfer changed the frozen model")
        self.compiled = compiled
        self.step_model = (
            torch.compile(self.model, backend="inductor", fullgraph=True, dynamic=False)
            if compiled
            else self.model
        )

    @torch.inference_mode()
    def __call__(self, model, state, max_steps):
        if (
            model_fingerprint(model) != self.model_sha256
            or model_fingerprint(self.model) != self.model_sha256
        ):
            raise ValueError("device runner model weights or metadata changed")
        if type(max_steps) is not int or max_steps < 0:
            raise ValueError("max_steps must be a nonnegative integer")
        incoming = NeuralState(*(tensor.to(self.device) for tensor in state.tensors()))
        result = run_kernel_state(self.model, incoming, max_steps, step_model=self.step_model)
        outgoing = NeuralState(*(tensor.cpu() for tensor in result.state.tensors()))
        return replace(result, state=outgoing)
