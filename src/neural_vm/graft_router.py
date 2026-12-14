"""Learned routing over a shared pretrained backbone and private LoRA heads."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from neural_vm.graft_language import CONTEXT, Projection

ROUTED = "neural-vm.linux-routing.v1"
# Labels provide both an expert and an attention window. A turn always
# includes all assistant commands and tool results since its user message.
ROUTES = ("base", "context", "workspace", "workspace_turn")
MODES = ("gated", "experts")


def question(chat):
    """Return the last user boundary, including when a guest has just replied."""
    for i in range(len(chat) - 1, -1, -1):
        if chat[i][0] == "user":
            return i
    raise ValueError("routing requires a user message")


class Router(nn.Module):
    """A small temporal convolution over frozen pretrained subword embeddings."""

    def __init__(self, input_width=576):
        super().__init__()
        self.project = nn.Linear(input_width, 96)
        self.conv = nn.Conv1d(96, 96, 3, padding=1)
        self.classifier = nn.Sequential(
            nn.Linear(96 * 3 + 2, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, len(ROUTES)),
        )

    def forward(self, embedding, ids, mask, flags):
        x = F.embedding(ids, embedding).float()
        x = F.rms_norm(x, (self.project.in_features,), eps=1e-5)
        x = F.gelu(self.project(x)).masked_fill(~mask[:, :, None], 0)
        local = F.gelu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        peak = local.masked_fill(~mask[:, :, None], -torch.inf).amax(1)
        start = x[:, 0]
        mean = x.sum(1) / mask.sum(1, keepdim=True)
        return self.classifier(torch.cat((peak, start, mean, flags), dim=1))

    @staticmethod
    def inputs(codec, chat):
        # The gate sees the user utterance plus two structural history bits.
        # It never observes a target, a decoded command or a future outcome.
        i = question(chat)
        tokens = codec.tokens(chat[i][1])
        if not tokens or len(tokens) > CONTEXT:
            raise ValueError("invalid routing input length")
        return tokens, (i > 0, any(role == "tool" for role, _ in chat[:i]))

    @staticmethod
    def batch(samples, device):
        length = max(len(ids) for ids, _ in samples)
        pad = [ids + [0] * (length - len(ids)) for ids, _ in samples]
        lengths = torch.tensor([len(ids) for ids, _ in samples], device=device)
        flags = torch.tensor([v for _, v in samples], dtype=torch.float32, device=device)
        mask = torch.arange(length, device=device) < lengths[:, None]
        return torch.tensor(pad, device=device), mask, flags

    def restore(self, state):
        params = self.state_dict()
        if not isinstance(state, dict) or params.keys() != state.keys():
            raise ValueError("invalid router parameters")
        for key, dst in params.items():
            value = state[key]
            if (
                type(value) is not torch.Tensor
                or value.dtype != dst.dtype
                or value.shape != dst.shape
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"invalid router tensor {key}")
        self.load_state_dict(state)


def branch(language, spec=None):
    """Separate immutable decoder views with aliases only to fixed parameters."""
    memo = {id(x): x for x in language.parameters() if not x.requires_grad}
    memo[id(language.codec)] = language.codec
    view = deepcopy(language, memo)
    rank, layers = (0, 0) if spec is None else (spec["rank"], spec["layers"])
    if spec is not None and (
        type(rank) is not int
        or not 1 <= rank <= 64
        or type(layers) is not int
        or not 1 <= layers <= len(view.blocks)
    ):
        raise ValueError("invalid expert dimensions")
    for i, block in enumerate(view.blocks):
        for name in ("qkv", "out", "down"):
            original = getattr(block, name)
            new = Projection(original.weight, rank if i >= len(view.blocks) - layers else 0)
            new.weight = original.weight
            new.bias = original.bias
            setattr(block, name, new)
    view.rank, view.layers = rank, layers
    if spec is not None:
        view.restore(spec["weights"])
    return view


class RoutedLanguage(nn.Module):
    """Inference-only gate. No global toggles or mutation of chat transcripts."""

    def __init__(self, language, adapter):
        super().__init__()
        self.mode = adapter.get("mode")
        if self.mode not in MODES or adapter.get("routes") != ROUTES:
            raise ValueError("unknown routing architecture")
        self.workspace = language
        self.base = branch(language)
        if self.mode == "experts":
            spec = adapter.get("context")
            if (
                not isinstance(spec, dict)
                or set(spec) != {"rank", "layers", "weights"}
                or not isinstance(spec["weights"], dict)
            ):
                raise ValueError("invalid context expert")
            self.context = branch(language, spec)
        elif adapter.get("context") is not None:
            raise ValueError("gated adapter requires one shared head")
        if type(adapter.get("separate_spaces", False)) is not bool:
            raise ValueError("invalid expert tokenization")
        if adapter.get("separate_spaces"):
            self.workspace.codec = self.workspace.codec.spaced()
            self.workspace.separate_spaces = True
        self.router = Router(input_width=language.embedding.shape[1])
        self.router.restore(adapter.get("router"))
        self.router.to(language.embedding.device)
        self.eval()

    @property
    def embedding(self):
        return self.base.embedding

    @property
    def codec(self):
        return self.base.codec

    def base_digest(self):
        return self.workspace.base_digest()

    @torch.no_grad()
    def decision(self, chat):
        ids = self.router.inputs(self.codec, chat)
        batch = self.router.batch([ids], self.embedding.device)
        logits = self.router(self.embedding, *batch)
        route = ROUTES[int(logits[0].argmax().item())]
        expert = route.removesuffix("_turn")
        if self.mode == "gated" and expert != "base":
            expert = "workspace"
        return expert, route.endswith("_turn")

    def route(self, chat):
        return self.decision(chat)[0]

    def for_chat(self, chat):
        return getattr(self, self.route(chat))

    @torch.no_grad()
    def generate(self, chat, *, max_tokens=48):
        expert, current = self.decision(chat)
        visible = chat[question(chat) :] if current else chat
        return getattr(self, expert).generate(visible, max_tokens=max_tokens)

    def forward(self, ids, positions=None):
        raise RuntimeError("select the decoder with for_chat(chat) before scoring a prefix")
