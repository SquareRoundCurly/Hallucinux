"""Small pretrained causal decoder and chat framing for the Linux graft.

No command vocabulary or semantic decoder. A command and an ordinary reply
are both sequences of ordinary BPE tokens predicted by the same output head.
"""

import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from neural_vm import graft_qwen_pins as qwen
from neural_vm.graft_pins import FILES

SYSTEM = (
    "You have a persistent Linux workspace. To use it reply with linux, a newline, "
    "and one command. Answer from the tool result. For other questions answer directly."
)
QWEN_SYSTEM = (
    "You are a helpful assistant. "
    + SYSTEM
    + " Read the current file before editing and verify changes by reading it again."
)
CALL = "linux\n"
START, END = 1, 2
CONTEXT = 1024


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class ChatCodec:
    end = END
    system = SYSTEM

    def __init__(self, path, *, use_qwen=False):
        from tokenizers import Tokenizer

        self.bpe = Tokenizer.from_file(str(path))
        self.special = frozenset(self.bpe.get_added_tokens_decoder())
        start = START
        if use_qwen:
            start = self.bpe.token_to_id("<|im_start|>")
            self.end = self.bpe.token_to_id("<|im_end|>")
            if (start, self.end) != (151644, 151645):
                raise ValueError("unexpected Qwen chat tokens")
            self.system = QWEN_SYSTEM
        self.prefix = {
            r: [start, *self.tokens(r + "\n")] for r in ("user", "system", "assistant", "tool")
        }
        self.newline = self.tokens("\n")

    def spaced(self):
        """A private variant with the same vocabulary and reversible space boundaries.

        Byte-level BPE can represent a word after a space very differently from the
        same word after punctuation. Isolate whitespace uniformly across every role
        so a decoder learning to copy unfamiliar words can reuse their token IDs.
        """
        from copy import deepcopy

        from tokenizers import Regex
        from tokenizers.pre_tokenizers import Sequence, Split

        other = deepcopy(self)
        other.bpe.pre_tokenizer = Sequence(
            [Split(Regex(r"\s+"), behavior="isolated"), other.bpe.pre_tokenizer]
        )
        return other

    def tokens(self, text):
        ids = self.bpe.encode(text, add_special_tokens=False).ids
        if self.special.intersection(ids):
            raise ValueError("reserved control token in message")
        return ids

    def encode(self, chat, *, generation=False):
        ids, labels = [], []
        for role, value in [("system", self.system), *chat]:
            if role not in self.prefix:
                raise ValueError("invalid role")
            header = self.prefix[role]
            payload = self.tokens(value) + [self.end]
            ids.extend(header + payload + self.newline)
            labels.extend([-100] * len(header))
            labels.extend(payload if role == "assistant" else [-100] * len(payload))
            labels.extend([-100] * len(self.newline))
        if generation:
            ids.extend(self.prefix["assistant"])
        if len(ids) > CONTEXT:
            raise ValueError("conversation exceeds the trial context limit")
        return ids, labels

    def prompt(self, chat):
        return self.encode(chat, generation=True)[0]

    def render(self, tokens):
        if self.special.intersection(tokens):
            raise ValueError("unexpected control token in generated text")
        return self.bpe.decode(tokens, skip_special_tokens=False)


class Projection(nn.Module):
    """Fixed pretrained projection with an optional low rank update."""

    def __init__(self, weight, rank, bias=None):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = nn.Parameter(bias, requires_grad=False) if bias is not None else None
        self.rank = rank
        self.enabled = True
        if rank:
            self.a = nn.Parameter(
                torch.empty(rank, weight.size(1), device=weight.device, dtype=torch.float32)
            )
            self.b = nn.Parameter(
                torch.zeros(weight.size(0), rank, device=weight.device, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        if self.rank and self.enabled:
            out = out + F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * 2.0
        return out


class Block(nn.Module):
    """Grouped-query attention with 64-wide heads, SwiGLU and split-half RoPE."""

    def __init__(self, weights, rank, *, use_qwen=False):
        super().__init__()
        self.eps = 1e-6 if use_qwen else 1e-5
        self.widths = [weights[f"self_attn.{k}_proj.weight"].shape[0] for k in "qkv"]
        self.pre = nn.Parameter(weights["input_layernorm.weight"], requires_grad=False)
        self.post = nn.Parameter(weights["post_attention_layernorm.weight"], requires_grad=False)
        self.qkv = Projection(
            torch.cat([weights[f"self_attn.{k}_proj.weight"] for k in "qkv"]),
            rank,
            torch.cat([weights[f"self_attn.{k}_proj.bias"] for k in "qkv"]) if use_qwen else None,
        )
        self.out = Projection(weights["self_attn.o_proj.weight"], rank)
        self.up = Projection(
            torch.cat([weights["mlp.gate_proj.weight"], weights["mlp.up_proj.weight"]]), 0
        )
        self.down = Projection(weights["mlp.down_proj.weight"], rank)

    @staticmethod
    def norm(x, weight, eps=1e-5):
        return F.rms_norm(x.float(), weight.shape, eps=eps).to(x.dtype) * weight

    def forward(self, x, cos, sin, *, cache=None, index=0):
        b, t, _ = x.shape

        def heads(v):
            return v.view(b, t, -1, 64).transpose(1, 2)

        def rotate(x):
            a, b = x.chunk(2, -1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)

        q, k, v = self.qkv(self.norm(x, self.pre, self.eps)).split(self.widths, -1)
        q, k, v = rotate(heads(q)), rotate(heads(k)), heads(v)
        causal = True
        if cache is not None:
            if index in cache:
                # Only a single query follows the causal prefill. All keys are visible.
                if t != 1:
                    raise ValueError("expected one new token after prefill")
                pk, pv = cache[index]
                k, v = torch.cat((pk, k), 2), torch.cat((pv, v), 2)
                causal = False
            cache[index] = k, v
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
        x = x + self.out(attn.transpose(1, 2).reshape(b, t, self.widths[0]))
        gate, up = self.up(self.norm(x, self.post, self.eps)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class Language(nn.Module):
    """Pinned decoder. Update only adapter parameters in its upper blocks."""

    use_qwen = False

    def __init__(self, base, *, device="cpu", rank=16, layers=16, use_qwen=False):
        super().__init__()
        from safetensors.torch import load_file

        self.use_qwen = use_qwen
        depth = 24 if use_qwen else 30
        if (
            type(rank) is not int
            or not 1 <= rank <= 64
            or type(layers) is not int
            or not 1 <= layers <= depth
        ):
            raise ValueError("invalid adapter dimensions")
        base = Path(base)
        for file, expected in (qwen.FILES if use_qwen else FILES).items():
            if digest(base / file) != expected:
                raise ValueError(f"pretrained input digest mismatch: {file}")
        self.codec = ChatCodec(base / "tokenizer.json", use_qwen=use_qwen)
        self.rank, self.layers = rank, layers
        device = torch.device(device)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        raw = load_file(base / "model.safetensors")

        def take(name):
            return raw.pop("model." + name).to(device=device, dtype=dtype, copy=True)

        self.embedding = nn.Parameter(take("embed_tokens.weight"), requires_grad=False)
        self.norm = nn.Parameter(take("norm.weight"), requires_grad=False)
        self.blocks = nn.ModuleList()
        for i in range(depth):
            prefix = f"layers.{i}."
            weights = {
                key[len("model." + prefix) :]: take(key[6:])
                for key in list(raw)
                if key.startswith("model." + prefix)
            }
            self.blocks.append(
                Block(weights, rank if i >= depth - layers else 0, use_qwen=use_qwen)
            )
        if raw:
            raise ValueError("unconsumed base tensors")
        rope_theta = 1_000_000.0 if use_qwen else 100_000.0
        frequencies = rope_theta ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64)
        theta = torch.outer(torch.arange(CONTEXT, dtype=torch.float32), frequencies)
        self.register_buffer("cos", theta.cos().to(device=device, dtype=dtype), persistent=False)
        self.register_buffer("sin", theta.sin().to(device=device, dtype=dtype), persistent=False)

    def toggle(self, enabled):
        for module in self.modules():
            if isinstance(module, Projection):
                module.enabled = enabled

    def adapter(self):
        return {
            name: t.detach().cpu().clone() for name, t in self.named_parameters() if t.requires_grad
        }

    @torch.no_grad()
    def restore(self, weights):
        parameters = {k: v for k, v in self.named_parameters() if v.requires_grad}
        if parameters.keys() != weights.keys():
            raise ValueError("adapter parameter names differ")
        for key, dst in parameters.items():
            src = weights[key]
            if src.shape != dst.shape or src.dtype != dst.dtype or not torch.isfinite(src).all():
                raise ValueError(f"invalid adapter tensor {key}")
        for key, dst in parameters.items():
            dst.copy_(weights[key])

    def base_digest(self):
        h = hashlib.sha256()
        for name, value in self.named_parameters():
            if not value.requires_grad:
                h.update(name.encode())
                h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy())
        return h.hexdigest()

    def forward(self, ids, positions=None, *, cache=None):
        length = ids.size(1)
        start = cache[0][0].size(2) if cache else 0
        if not 0 < length <= CONTEXT - start:
            raise ValueError("invalid sequence length")
        x = F.embedding(ids, self.embedding)
        cos, sin = self.cos[start : start + length], self.sin[start : start + length]
        for index, layer in enumerate(self.blocks):
            x = layer(x, cos, sin, cache=cache, index=index)
        x = x[:, -1] if positions is None else x[positions]
        return F.linear(Block.norm(x, self.norm, self.blocks[0].eps), self.embedding).float()

    @torch.no_grad()
    def generate(self, chat, *, max_tokens=48):
        ids = self.codec.prompt(chat)
        if len(ids) + max_tokens > CONTEXT:
            raise ValueError("insufficient remaining context")
        result = []
        cache = {}
        for _ in range(max_tokens):
            prefix = result[-1:] if cache else ids + result
            x = torch.tensor([prefix], device=self.embedding.device)
            logits = self(x, cache=cache) if self.use_qwen else self(x)
            token = int(logits.argmax(-1).item())
            if token == self.codec.end:
                return self.codec.render(result)
            result.append(token)
        raise ValueError("unterminated generation")
