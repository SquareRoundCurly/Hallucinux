"""One causal decoder with a frozen Linux submodule and per-session mutable state."""

import time
from dataclasses import dataclass, field

import torch
from torch import nn

from neural_vm.graft_bundle import KERNEL_SHA256, open_bundle
from neural_vm.graft_language import CALL, Language, digest
from neural_vm.graft_pins import REVISION
from neural_vm.graft_workspace import Workspace, WorkspaceEngine, WorkspaceResult
from neural_vm.kernel_checkpoint import load_kernel_model, model_fingerprint

VM = "78b96a029f81f6eb64a85ad4d91ca5f0aeae1223e698b1e8d18d1c60c86e0f5b"
FORMAT = "neural-vm.linux-lora.v1"


@dataclass
class Session:
    workspace: Workspace
    chat: list[tuple[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class Invocation:
    command: str
    result: WorkspaceResult


@dataclass(frozen=True)
class Turn:
    answer: str
    calls: tuple[Invocation, ...]
    seconds: float


def parse_call(text):
    """Recognize the protocol only. Never infer, rewrite or complete a command."""
    if not text.startswith(CALL):
        return None
    line = text[len(CALL) :]
    if not line.isprintable() or not line.strip() or len(line.encode()) > 160:
        raise ValueError("malformed generated command")
    return line


class GraftedLinux(nn.Module):
    """Exact CPU guest plus a separately placed, trainable causal decoder."""

    def __init__(self, base, kernel_path, ready_path, *, device="cpu", rank=16, layers=16):
        super().__init__()
        if digest(kernel_path) != KERNEL_SHA256:
            raise ValueError("expected the pinned Goal 008 checkpoint")
        self.kernel = load_kernel_model(kernel_path)
        self.engine = WorkspaceEngine(self.kernel, ready_path)
        self.check_vm()
        self.language = Language(base, device=device, rank=rank, layers=layers)

    def check_vm(self):
        if model_fingerprint(self.kernel) != VM or any(
            p.requires_grad for p in self.kernel.parameters()
        ):
            raise ValueError("frozen Linux identity changed")
        return VM

    def export_adapter(self):
        return dict(
            format=FORMAT,
            revision=REVISION,
            kernel=self.check_vm(),
            rank=self.language.rank,
            layers=self.language.layers,
            weights=self.language.adapter(),
        )

    @classmethod
    def load(cls, path, ready_path, *, device="cpu"):
        with open_bundle(path) as (base, kernel, adapter):
            if (adapter.get("format"), adapter.get("revision"), adapter.get("kernel")) != (
                FORMAT,
                REVISION,
                VM,
            ):
                raise ValueError("adapter identity mismatch")
            model = cls(
                base,
                kernel,
                ready_path,
                device=device,
                rank=adapter["rank"],
                layers=adapter["layers"],
            )
            model.language.restore(adapter["weights"])
        return model.eval()

    def open(self, path=None):
        """Restore the guest and start with no textual hints from earlier calls."""
        return Session(self.engine.open(path))

    def forward(self, ids, positions=None):
        """Token logits for supervised learning, with no mutable execution."""
        return self.language(ids, positions)

    def invoke(self, session, frame, *, max_steps=30_000_000):
        """Run an explicit assistant frame. Also used for forced transport tests."""
        command = parse_call(frame)
        if command is None:
            raise ValueError("not a command frame")
        result = self.engine.execute(session.workspace, command, max_steps=max_steps)
        if result.status != "console":
            raise RuntimeError(
                f"VM stopped at {result.status} after {result.steps} steps. Restore a saved prompt."
            )
        return Invocation(command, result)

    @torch.no_grad()
    def turn(self, session, prompt, *, max_steps=30_000_000, max_calls=2, observe=None):
        """Generate, possibly run the embedded guest, condition on its bytes, repeat."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("empty user request")
        if type(max_calls) is not int or not 0 <= max_calls <= 8:
            raise ValueError("invalid invocation limit")
        if session.workspace._engine is not self.engine:
            raise ValueError("session belongs to a different graft")
        session.workspace._check()
        started = time.perf_counter()
        history = session.chat + [("user", prompt)]
        calls = []
        try:
            while True:
                text = self.language.generate(history)
                history.append(("assistant", text))
                command = parse_call(text)
                if command is None:
                    if not text.strip():
                        raise ValueError("empty generated response")
                    session.chat = history
                    return Turn(text, tuple(calls), time.perf_counter() - started)
                if len(calls) >= max_calls:
                    raise RuntimeError("generated invocation exceeds the turn limit")
                if observe:
                    observe(command)
                call = self.invoke(session, text, max_steps=max_steps)
                calls.append(call)
                history.append(("tool", call.result.text))
        except BaseException:
            # A completed command can mutate the guest even if the answer
            # then fails to fit the context. Never save it with stale chat.
            if calls:
                session.workspace.discard()
            raise
