"""tiny dit and fake encoder / vae for the v5 cpu tests (no weights, no network)."""
import pathlib as pl
import sys

import torch
from PIL import Image
from torch import nn

sys.path.insert(0, str(pl.Path(__file__).resolve().parent.parent / "src"))

from chameleon.qport import model as qm  # noqa: E402
from chameleon.qport.dit import Dit, DitConfig  # noqa: E402

CFG = DitConfig(width=64, heads=4, layers=32, context_dim=32, rope_axes=(4, 6, 6))


def tiny_dit(dtype: torch.dtype = torch.float32) -> Dit:
    torch.manual_seed(0)
    dit = Dit(CFG).to(dtype)
    for p in dit.parameters():
        nn.init.normal_(p, std=0.05)
    return dit


def slots(n_ref: int, tail: int = 5) -> torch.Tensor:
    return torch.cat([torch.zeros(2, dtype=torch.bool), torch.ones(n_ref, dtype=torch.bool), torch.zeros(tail, dtype=torch.bool)])


def image_slots(ims) -> int:
    return sum((im.width // 16) * (im.height // 16) for im in ims) // 4


def fake_encode(enc, proc, prompt, ims):
    s = slots(image_slots(ims))
    return torch.randn(1, len(s), 32, dtype=torch.bfloat16), s


def fake_latents(core, ims):
    return torch.randn(len(ims), ims[0].height // 16 * (ims[0].width // 16), 64, dtype=torch.bfloat16)


def fake_image(core, lat, shape):
    return Image.new("RGB", (shape[1] * 16, shape[0] * 16), (int(lat.float().abs().mean() * 90) % 255, 90, 90))


def patch_qm(monkeypatch) -> None:
    """cpu device, fake text encoder and vae."""
    monkeypatch.setattr(qm, "DEV", "cpu")
    monkeypatch.setattr(qm, "encode", fake_encode)
    monkeypatch.setattr(qm, "to_latents", fake_latents)
    monkeypatch.setattr(qm, "to_image", fake_image)


class FakeJudges:
    def __init__(self, dev: str = "cpu") -> None:
        pass

    def embed(self, name, ims, bs=8):
        mean = torch.tensor([[*im.resize((1, 1)).getpixel((0, 0)), 50 + len(name)] for im in ims], dtype=torch.float32)
        return nn.functional.normalize(mean, dim=-1)

    def text(self, prompts):
        g = torch.Generator().manual_seed(len(prompts[0]))
        return nn.functional.normalize(torch.randn(len(prompts), 4, generator=g), dim=-1)
