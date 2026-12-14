"""One causal decoder with a frozen Linux submodule and per-session mutable state."""

import time
from dataclasses import dataclass, field

import torch
from torch import nn

from neural_vm import graft_python_pins as micro
from neural_vm import graft_qwen_pins as qwen
from neural_vm.graft_bundle import VM, kernel_spec, open_bundle
from neural_vm.graft_language import CALL, Language, digest
from neural_vm.graft_pins import REVISION
from neural_vm.graft_router import ROUTED, ROUTES, RoutedLanguage
from neural_vm.graft_workspace import Workspace, WorkspaceEngine, WorkspaceResult
from neural_vm.kernel_checkpoint import load_kernel_model, model_fingerprint

FORMAT = "neural-vm.linux-lora.v1"
SPACED = "neural-vm.linux-lora-spaced.v1"
MAX_CALLS = 16
DEFAULT_MAX_STEPS = 30_000_000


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


def check_identity(adapter, *, vm=VM):
    """Keep earlier training tied to Goal 008. Loaders accept either pinned VM."""
    if (
        not isinstance(adapter, dict)
        or adapter.get("format") not in (FORMAT, SPACED, ROUTED, *qwen.FORMATS)
        or adapter.get("revision")
        != (qwen.REVISION if adapter.get("format") in qwen.FORMATS else REVISION)
        or (
            adapter.get("format") == qwen.ROUTED
            and (adapter.get("mode") != "gated" or adapter.get("separate_spaces", False))
        )
        or (vm is not None and adapter.get("kernel") != vm)
    ):
        raise ValueError("adapter identity mismatch")
    kernel_spec(adapter.get("kernel"), use_qwen=adapter["format"] in qwen.FORMATS)


def restore_language(language, adapter):
    language.restore(adapter["weights"])
    if adapter["format"] in (ROUTED, qwen.ROUTED):
        return RoutedLanguage(language, adapter)
    if adapter["format"] == SPACED:
        language.codec = language.codec.spaced()
        language.separate_spaces = True
    return language


def load_decoder(path, base, device):
    """Decoder-only evaluation. No guest or mutable session."""
    adapter = torch.load(path, weights_only=True, map_location="cpu")
    check_identity(adapter, vm=None)
    model = Language(
        base,
        device=device,
        rank=adapter["rank"],
        layers=adapter["layers"],
        use_qwen=adapter["format"] in qwen.FORMATS,
    )
    return restore_language(model, adapter).eval()


def expert_weights(language):
    return dict(rank=language.rank, layers=language.layers, weights=language.adapter())


def uses_qwen(language):
    """Resolve the decoder family even behind a learned gate."""
    return getattr(getattr(language, "workspace", language), "use_qwen", False)


class GraftedLinux(nn.Module):
    """Exact CPU guest plus a separately placed, trainable causal decoder."""

    def __init__(
        self,
        base,
        kernel_path,
        ready_path,
        *,
        device="cpu",
        rank=16,
        layers=16,
        use_qwen=False,
        vm=VM,
    ):
        super().__init__()
        _, expected, ready = kernel_spec(vm, use_qwen=use_qwen)
        if digest(kernel_path) != expected:
            raise ValueError("expected the pinned Linux checkpoint for this adapter")
        self._vm = vm
        self.kernel = load_kernel_model(kernel_path)
        self.engine = WorkspaceEngine(self.kernel, ready if ready_path is None else ready_path)
        self.check_vm()
        self.language = Language(base, device=device, rank=rank, layers=layers, use_qwen=use_qwen)

    def check_vm(self):
        if model_fingerprint(self.kernel) != self._vm or any(
            p.requires_grad for p in self.kernel.parameters()
        ):
            raise ValueError("frozen Linux identity changed")
        return self._vm

    def export_adapter(self):
        language = self.language
        data = dict(format=FORMAT, revision=REVISION, kernel=self.check_vm())
        if isinstance(language, RoutedLanguage):
            data.update(
                format=ROUTED,
                mode=language.mode,
                routes=ROUTES,
                router={
                    k: v.detach().cpu().clone() for k, v in language.router.state_dict().items()
                },
                context=expert_weights(language.context) if language.mode == "experts" else None,
            )
            language = language.workspace
            data["separate_spaces"] = getattr(language, "separate_spaces", False)
        elif getattr(language, "separate_spaces", False):
            data["format"] = SPACED
        if getattr(language, "use_qwen", False):
            data.update(
                format=qwen.ROUTED if "router" in data else qwen.FORMAT, revision=qwen.REVISION
            )
        return dict(**data, **expert_weights(language))

    @classmethod
    def load(cls, path, ready_path=None, *, device="cpu"):
        with open_bundle(path) as (base, kernel, adapter):
            check_identity(adapter, vm=None)
            model = cls(
                base,
                kernel,
                ready_path,
                device=device,
                rank=adapter["rank"],
                layers=adapter["layers"],
                use_qwen=adapter["format"] in qwen.FORMATS,
                vm=adapter["kernel"],
            )
            model.language = restore_language(model.language, adapter)
        return model.eval()

    def open(self, path=None):
        """Restore the guest and start with no textual hints from earlier calls."""
        return Session(self.engine.open(path))

    def forward(self, ids, positions=None):
        """Token logits for supervised learning, with no mutable execution."""
        return self.language(ids, positions)

    def invoke(self, session, frame, *, max_steps=None):
        """Run an explicit assistant frame. Also used for forced transport tests."""
        command = parse_call(frame)
        if command is None:
            raise ValueError("not a command frame")
        if max_steps is None:
            max_steps = (
                micro.DEFAULT_MAX_STEPS
                if getattr(self, "_vm", VM) == micro.VM
                else DEFAULT_MAX_STEPS
            )
        result = self.engine.execute(session.workspace, command, max_steps=max_steps)
        if result.status != "console":
            raise RuntimeError(
                f"VM stopped at {result.status} after {result.steps} steps. Restore a saved prompt."
            )
        return Invocation(command, result)

    @torch.no_grad()
    def turn(
        self, session, prompt, *, max_steps=None, max_calls=None, observe=None, on_result=None
    ):
        """Decode against full tool replies until an answer or a hard limit.

        The budget counts invocations, so one final decode is still possible
        after the last reply. Observers receive each admitted command and its
        completed console result in order, even if a later decode fails.
        Each command uses the kernel's default step limit unless overridden.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("empty user request")
        if max_calls is None:
            max_calls = MAX_CALLS if uses_qwen(self.language) else 2
        if type(max_calls) is not int or not 0 <= max_calls <= MAX_CALLS:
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
                if on_result is not None:
                    on_result(call.result)
        except BaseException:
            # A completed command can mutate the guest even if the answer
            # then fails to fit the context. Never save it with stale chat.
            if calls:
                session.workspace.discard()
            raise
