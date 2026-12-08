"""Qwen-image 2.1 base loading, its sampling schedule, the lora modules and the batched reference encoder."""
from __future__ import annotations

import math
import pathlib as pl
import typing as tp

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from chameleon.qport import model as qm
from chameleon.v5.common import BASE, say

BLOCK_TARGETS: tuple[str, ...] = (
    "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "img_mlp.proj", "img_mlp.gate_layer", "img_mlp.out")
TEXT_TARGETS: tuple[str, ...] = ("txt_in.in_layer", "txt_in.out_layer")
SCHED: dict[str, float] = dict(base_len=256, max_len=8192, base_shift=0.5, max_shift=0.9, terminal=0.02)  # base scheduler


# ---- schedule ----------------------------------------------------------------------------------------------------


def shift_mu(tokens: int) -> float:
    """The base scheduler's dynamic exponential shift for an image of this many latent tokens."""
    m = (SCHED["max_shift"] - SCHED["base_shift"]) / (SCHED["max_len"] - SCHED["base_len"])
    return tokens * m + SCHED["base_shift"] - m * SCHED["base_len"]


def shift_time(t: Tensor, mu: float) -> Tensor:
    """e^mu t / (e^mu t + 1 - t)."""
    return math.exp(mu) * t / (math.exp(mu) * t + 1 - t)


def base_sigmas(steps: int, tokens: int) -> list[float]:
    """The base pipeline's sigma grid without the terminal 0: linspace(1, 1/steps), shifted by mu(tokens), then
    stretched so the last sigma is `terminal`."""
    raw = torch.linspace(1.0, 1 / steps, steps, dtype=torch.float64)
    shifted = math.exp(shift_mu(tokens)) / (math.exp(shift_mu(tokens)) + (1 / raw - 1))
    one = 1 - shifted
    return [float(s) for s in 1 - one / (one[-1] / (1 - SCHED["terminal"]))]


def level(t: Tensor) -> Tensor:
    """The timestep the dit sees: sigma * 1000 rounded to bf16, back to [0, 1]."""
    return (t * 1000).to(torch.bfloat16) / 1000


# ---- lora --------------------------------------------------------------------------------------------------------


class LoraLinear(nn.Module):
    """A frozen linear plus a trainable fp32 low-rank delta: y = base(x) + scale * B(A(x))."""

    def __init__(self, base: nn.Linear, rank: int, alpha: int, gen: torch.Generator) -> None:
        """A ~ U(+-1/sqrt(in)), B = 0, so the delta starts at exactly 0."""
        super().__init__()
        self.base, self.scale = base, alpha / rank
        dev = base.weight.device
        a = (torch.rand(rank, base.in_features, generator=gen) * 2 - 1).div_(math.sqrt(base.in_features))
        self.A = nn.Parameter(a.to(dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev))

    def forward(self, x: Tensor) -> Tensor:
        """Base output plus the delta, computed in the activation dtype from the fp32 weights."""
        return self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale


def lora_names(n_blocks: int) -> list[str]:
    """Module paths of every v5 lora target: 7 linears per block plus the text entrance mlp."""
    return [f"transformer_blocks.{i}.{t}" for i in range(n_blocks) for t in BLOCK_TARGETS] + list(TEXT_TARGETS)


def _set(parent: nn.Module, leaf: str, value: nn.Module) -> None:
    """Replace a child by attribute name or list index."""
    if leaf.isdigit():
        parent[int(leaf)] = value
    else:
        setattr(parent, leaf, value)


def attach(dit: nn.Module, names: list[str], rank: int, alpha: int, seed: int) -> dict[str, LoraLinear]:
    """Freeze the dit and wrap the named linears."""
    dit.requires_grad_(False)
    gen = torch.Generator().manual_seed(seed)
    out: dict[str, LoraLinear] = {}
    for name in names:
        parent_path, _, leaf = name.rpartition(".")
        parent = dit.get_submodule(parent_path)
        out[name] = LoraLinear(parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf), rank, alpha, gen)
        _set(parent, leaf, out[name])
    return out


def detach(dit: nn.Module, mods: dict[str, LoraLinear]) -> None:
    """Put the plain base linears back."""
    for name, m in mods.items():
        parent_path, _, leaf = name.rpartition(".")
        _set(dit.get_submodule(parent_path), leaf, m.base)


def lora_state(mods: dict[str, LoraLinear], dtype: torch.dtype = torch.float32) -> dict[str, Tensor]:
    """Diffusers / peft key layout: transformer.<module>.lora_A.weight and lora_B.weight."""
    return {f"transformer.{n}.lora_{k}.weight": p.detach().to("cpu", dtype).contiguous()
            for n, m in mods.items() for k, p in (("A", m.A), ("B", m.B))}


def load_lora(mods: dict[str, LoraLinear], state: dict[str, Tensor]) -> None:
    """Copy a `lora_state` into the modules (keys and shapes are checked)."""
    if len(state) != 2 * len(mods):
        raise ValueError(f"adapter holds {len(state)} tensors, expected {2 * len(mods)}")
    for name, m in mods.items():
        for key, p in ((f"transformer.{name}.lora_A.weight", m.A), (f"transformer.{name}.lora_B.weight", m.B)):
            if state[key].shape != p.shape:
                raise ValueError(f"{key}: {tuple(state[key].shape)} != {tuple(p.shape)}")
            p.data.copy_(state[key].to(p.device, p.dtype))


def load_adapter(dit: nn.Module, path: pl.Path | str) -> dict[str, LoraLinear]:
    """Attach an adapter file: targets and rank are read from its keys, alpha = rank."""
    from safetensors.torch import load_file

    state = load_file(str(path))
    names = sorted({k.removeprefix("transformer.").rsplit(".lora_", 1)[0] for k in state})
    rank = state[f"transformer.{names[0]}.lora_A.weight"].shape[0]
    mods = attach(dit, names, rank, rank, 0)
    load_lora(mods, state)
    say(f"adapter: {len(mods)} modules, rank {rank}")
    return mods


# ---- base model --------------------------------------------------------------------------------------------------


def fast_patch_embed(enc: tp.Any) -> None:
    """Replace qwen3-vl's stride == kernel conv3d patch embed with a linear (torch 2.9 falls back to a slow conv)."""
    vis = getattr(enc, "visual", None) or getattr(getattr(enc, "model", None), "visual", None)
    conv = getattr(getattr(vis, "patch_embed", None), "proj", None)
    if not isinstance(conv, nn.Conv3d):
        return
    if (tuple(conv.kernel_size) != tuple(conv.stride) or any(conv.padding) or conv.groups != 1
            or any(d != 1 for d in conv.dilation)):
        return

    class _FlatLinear(nn.Linear):
        def forward(self, x: Tensor) -> Tensor:
            return super().forward(x.flatten(1))[:, :, None, None, None]

    lin = _FlatLinear(conv.weight.shape[1:].numel(), conv.out_channels, bias=conv.bias is not None,
                      device=conv.weight.device, dtype=conv.weight.dtype)
    with torch.no_grad():
        lin.weight.copy_(conv.weight.flatten(1))
        if conv.bias is not None:
            lin.bias.copy_(conv.bias)
    vis.patch_embed.proj = lin


def load_models() -> tuple[tp.Any, tp.Any, tp.Any]:
    """(dit + vae, qwen3-vl encoder without lm head, processor) of the undistilled base, on the gpu."""
    core = qm.load_core(BASE)
    enc, proc = qm.load_encoder(BASE)
    fast_patch_embed(enc)
    say(f"loaded {BASE} @ {qm.snapshot(('vae',), BASE).name[:8]}")
    return core, enc, proc


def slot_ids(proc: tp.Any) -> tuple[int, int]:
    """(number of system-prompt tokens to drop, image pad token id)."""
    system = [{"role": "system", "content": [{"type": "text", "text": qm.SYSTEM}]}]
    return (len(proc.apply_chat_template(system, tokenize=True, return_dict=False)[0]),
            proc.tokenizer.encode("<|image_pad|>")[0])


def encode_batch(enc: tp.Any, proc: tp.Any, prompts: list[str], ims: list[tp.Any] | None,
                 ids: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """Batched qwen3-vl states, right padded so the image slots align across the batch, and the slot mask."""
    drop, pad_id = ids
    texts = [qm.template(p, 0 if ims is None else 1) for p in prompts]
    side = getattr(proc.tokenizer, "padding_side", "right")
    proc.tokenizer.padding_side = "right"
    try:
        kw: dict[str, tp.Any] = {} if ims is None else {"images": [im.convert("RGB") for im in ims]}
        inputs = proc(text=texts, return_tensors="pt", padding=True, **kw).to(qm.DEV)
    finally:
        proc.tokenizer.padding_side = side
    lm = getattr(enc.model, "language_model", enc.model)
    hook = lm.norm.register_forward_hook(lambda m, a, o: a[0])
    try:
        hidden = enc.model(**inputs, use_cache=False).last_hidden_state
    finally:
        hook.remove()
    return hidden[:, drop:].to(torch.bfloat16), inputs.input_ids[0, drop:] == pad_id
