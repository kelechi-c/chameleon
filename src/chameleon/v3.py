"""Chameleon v3: Qwen-Image 2.1 native style-reference LoRA + Latent AdaIN.

Undistilled Qwen/Qwen-Image-2.1 (7B single-stream DiT, width 4096) with a rank-32 Style LoRA trained with
flow-matching MSE + spatially-agnostic Latent AdaIN on Qwen-Image 2.1's native image-conditioning stream
(Qwen3-VL image slots + packed VAE reference latents). Default inference: cfg=1.0, 20-step Euler, ref_px=384.
"""
from __future__ import annotations

import dataclasses as dc
import math
import pathlib as pl
import time
import typing as tp

if tp.TYPE_CHECKING:
    from torch import Tensor

BASE: str = "Qwen/Qwen-Image-2.1"
LORA_REPO: str = "tensorkelechi/qwen-image-2.1-styleref-lora"
LORA_FILE: str = "qwen_image21_style_lora_v1.safetensors"
TRIGGER: str = "Use image 1 as the exact style reference. "
TARGETS: tuple[str, ...] = (
    "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
    "img_mlp.proj", "img_mlp.gate_layer", "img_mlp.out",
)
REF_PX: int = 384


@dc.dataclass(frozen=True)
class V3Config:
    """Default Chameleon v3 configuration for Qwen/Qwen-Image-2.1."""

    rank: int = 32
    alpha: int = 32
    adain_weight: float = 0.08
    adain_t_max: float = 0.6
    ref_px: int = REF_PX
    steps: int = 20
    cfg: float = 1.0


# ---- scheduler math (matches Qwen-Image 2.1 base scheduler) ------------------------------------------------------


def shift_mu(tokens: int) -> float:
    """Dynamic exponential time-shift mu of the Qwen-Image 2.1 base scheduler (linear in latent token count)."""
    slope = (0.9 - 0.5) / (8192 - 256)
    return slope * tokens + (0.5 - slope * 256)


def shift_time(t: float, mu: float) -> float:
    """Exponential time shift t -> e^mu / (e^mu + 1/t - 1), mapping (0, 1] -> (0, 1]."""
    return 0.0 if t <= 0.0 else math.exp(mu) / (math.exp(mu) + 1.0 / t - 1.0)


def base_sigmas(steps: int, tokens: int) -> tuple[float, ...]:
    """Qwen-Image 2.1 base sigma grid: linear [1..1/steps], dynamic exponential shift, stretched to terminal 0.02."""
    mu = shift_mu(tokens)
    raw = [shift_time(1.0 - i / steps, mu) for i in range(steps)]
    scale = (1.0 - raw[-1]) / (1.0 - 0.02)
    return tuple(1.0 - (1.0 - s) / scale for s in raw)


def fit(im: tp.Any, px: int = REF_PX) -> tp.Any:
    """Center-fit RGB square of side px (Lanczos)."""
    from PIL import Image, ImageOps

    return ImageOps.fit(im.convert("RGB"), (px, px), method=Image.Resampling.LANCZOS)


# ---- Latent AdaIN loss & LoRA primitives -------------------------------------------------------------------------


def adain_loss(x0_hat: Tensor, ref: Tensor) -> Tensor:
    """Spatially-agnostic latent style alignment: MSE of per-channel mean + std in fp32, (B, N, C) vs (B, M, C)."""
    import torch.nn.functional as F

    a, b = x0_hat.float(), ref.float()
    return (
        F.mse_loss(a.mean(1), b.mean(1))
        + F.mse_loss(a.std(1).clamp_min(1e-4), b.std(1).clamp_min(1e-4))
    )


def fast_patch_embed(enc: tp.Any) -> None:
    """Swap Qwen3-VL's stride==kernel Conv3d patch_embed for an equivalent Linear (avoids slow_conv_dilated3d)."""
    import torch
    from torch import nn

    vis = getattr(getattr(enc, "model", enc), "visual", None)
    pe = getattr(vis, "patch_embed", None)
    proj = getattr(pe, "proj", None)
    if not isinstance(proj, nn.Conv3d) or proj.kernel_size != proj.stride or proj.padding != (0, 0, 0):
        return
    out_c, in_c, kt, kh, kw = proj.weight.shape

    class _FlatLinear(nn.Linear):
        def forward(self, x: Tensor) -> Tensor:
            return super().forward(x.reshape(x.shape[0], -1))

    lin = _FlatLinear(in_c * kt * kh * kw, out_c, bias=proj.bias is not None,
                      device=proj.weight.device, dtype=proj.weight.dtype)
    with torch.no_grad():
        lin.weight.copy_(proj.weight.reshape(out_c, -1))
        if proj.bias is not None:
            lin.bias.copy_(proj.bias)
    pe.proj = lin


def lora_names(dit: tp.Any) -> list[str]:
    """Module paths of every LoRA target, e.g. transformer_blocks.0.attn.to_q (v1 checkpoint layout)."""
    return [f"transformer_blocks.{i}.{t}" for i in range(len(dit.transformer_blocks)) for t in TARGETS]


def attach_lora(dit: tp.Any, rank: int = 32, alpha: int = 32) -> list[tp.Any]:
    """Wrap every target Linear of Qwen-Image 2.1's DiT with a zero-init fp32 LoRA (switchable via set_lora)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class LoraLinear(nn.Module):
        """Frozen Linear + fp32 low-rank bypass (A Kaiming, B zero -> exact identity at init)."""

        def __init__(self, base: nn.Linear, r: int, a: int) -> None:
            super().__init__()
            self.base = base
            self.scale = a / r
            self.enabled = True
            dev = base.weight.device
            self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x: Tensor) -> Tensor:
            y = self.base(x)
            if not self.enabled:
                return y
            return y + F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scale

    dit.requires_grad_(False)
    params: list[tp.Any] = []
    for name in lora_names(dit):
        parent_path, _, leaf = name.rpartition(".")
        parent = dit.get_submodule(parent_path)
        wrap = LoraLinear(parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf), rank, alpha)
        if leaf.isdigit():
            parent[int(leaf)] = wrap
        else:
            setattr(parent, leaf, wrap)
        params.extend([wrap.lora_A, wrap.lora_B])
    return params


def set_lora(dit: tp.Any, on: bool) -> int:
    """Enable / disable every attached LoRA bypass (off = exact base model); returns module count."""
    n = 0
    for m in dit.modules():
        if hasattr(m, "lora_A") and hasattr(m, "lora_B"):
            m.enabled = on
            n += 1
    return n


def lora_state(dit: tp.Any) -> dict[str, Tensor]:
    """LoRA A/B weights in bf16 on CPU, keyed transformer.<module>.lora_{A,B}.weight."""
    import torch

    out: dict[str, Tensor] = {}
    for n, m in dit.named_modules():
        if hasattr(m, "lora_A") and hasattr(m, "lora_B"):
            out[f"transformer.{n}.lora_A.weight"] = m.lora_A.detach().to(torch.bfloat16).cpu()
            out[f"transformer.{n}.lora_B.weight"] = m.lora_B.detach().to(torch.bfloat16).cpu()
    return out


def load_lora(dit: tp.Any, path: str | pl.Path) -> None:
    """Load LoRA A/B tensors (with or without `transformer.` prefix) from safetensors into an attached DiT."""
    import torch
    from safetensors.torch import load_file

    state = {k.removeprefix("transformer."): v for k, v in load_file(str(path)).items()}
    loaded = 0
    for n, m in dit.named_modules():
        if hasattr(m, "lora_A") and hasattr(m, "lora_B"):
            for key, p in ((f"{n}.lora_A.weight", m.lora_A), (f"{n}.lora_B.weight", m.lora_B)):
                if state[key].shape != p.shape:
                    raise ValueError(f"{key}: {tuple(state[key].shape)} != {tuple(p.shape)}")
                with torch.no_grad():
                    p.copy_(state[key].to(p.device, p.dtype))
            loaded += 1
    if loaded == 0:
        raise RuntimeError("no LoraLinear layers found; call attach_lora(dit) first")


def load_v3(base: str = BASE, lora_path: str | pl.Path | None = None,
            rank: int = 32, alpha: int = 32) -> tuple[tp.Any, tp.Any, tp.Any, str]:
    """Load Qwen/Qwen-Image-2.1 core + Qwen3-VL encoder (with fast_patch_embed) and optional Style LoRA."""
    from chameleon.qport import model as qm

    core = qm.load_core(base)
    enc, proc = qm.load_encoder(base)
    fast_patch_embed(enc)
    core.dit.eval()
    if lora_path is not None:
        attach_lora(core.dit, rank=rank, alpha=alpha)
        load_lora(core.dit, lora_path)
    rev = qm.snapshot(("vae",), base).name
    return core, enc, proc, rev


# ---- native reference rendering ----------------------------------------------------------------------------------


def render_ref(core: tp.Any, enc: tp.Any, proc: tp.Any, ref_im: tp.Any, prompt: str, seed: int,
               res: int = 512, cfg: float = 1.0, steps: int = 20, ref_px: int = REF_PX) -> tuple[tp.Any, float, float]:
    """Chameleon v3 native reference render: Qwen-Image 2.1 + Style LoRA, 20-step Euler (default cfg=1.0).
    Returns (image, latency_s, text_s)."""
    import torch
    from chameleon.qport import model as qm

    ref = fit(ref_im, ref_px)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    texts = [qm.encode(enc, proc, TRIGGER + prompt, [ref])]
    if cfg != 1.0:
        texts = [qm.encode(enc, proc, TRIGGER.strip(), [ref])] + texts
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    side = res // 16
    z = qm.to_latents(core, [ref])
    weights = [1.0] if cfg == 1.0 else [1.0 - cfg, cfg]
    im = qm.edit_mix(core, texts, weights, z, (ref_px // 16,) * 2, seed, out_shape=(side, side),
                     sigmas=base_sigmas(steps, side * side))
    torch.cuda.synchronize()
    return im, time.perf_counter() - t1, t1 - t0
