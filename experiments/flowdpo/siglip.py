"""SigLIP-2 scorer in fp32: prompt alignment and the stylized-vs-photo margin of a face crop."""
from __future__ import annotations

import typing as tp

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

from experiments.flowdpo.config import SIGLIP

FACE_STYLIZED: tuple[str, ...] = (
    "a drawing of a face", "a painting of a face", "an illustrated cartoon face", "a stylized artistic face")
FACE_PHOTOREAL: tuple[str, ...] = (
    "a photorealistic stock photo of a face", "a photograph of a real person's face", "a realistic 3d render of a face")


def _tensor(x: tp.Any) -> Tensor:
    """get_*_features returns a tensor or a model output depending on the transformers version."""
    return x if isinstance(x, torch.Tensor) else x.pooler_output


def margin(image: Tensor, stylized: Tensor, photo: Tensor) -> float:
    """Best stylized-prompt similarity minus best photo-prompt similarity; positive = reads as drawn / painted."""
    return float((stylized @ image).max() - (photo @ image).max())


class SigLip:
    """Lazy SigLIP-2 image / text embedder."""

    def __init__(self, repo: str = SIGLIP, dev: str = "cuda") -> None:
        self.repo, self.dev = repo, dev
        self._m: tuple[tp.Any, tp.Any] | None = None
        self._face: tuple[Tensor, Tensor] | None = None

    def _get(self) -> tuple[tp.Any, tp.Any]:
        if self._m is None:
            from transformers import AutoModel, AutoProcessor

            model = AutoModel.from_pretrained(self.repo, dtype=torch.float32).to(self.dev).eval()
            self._m = model, AutoProcessor.from_pretrained(self.repo)
        return self._m

    @torch.no_grad()
    def image(self, im: Image.Image) -> Tensor:
        """(d,) normalised image embedding."""
        model, proc = self._get()
        px = proc(images=[im.convert("RGB")], return_tensors="pt")["pixel_values"].to(self.dev, torch.float32)
        return F.normalize(_tensor(model.get_image_features(pixel_values=px)).float(), dim=-1)[0].cpu()

    @torch.no_grad()
    def text(self, prompts: tp.Sequence[str]) -> Tensor:
        """(n, d) normalised text embeddings (lowercased, padded to 64 tokens as siglip was trained)."""
        model, proc = self._get()
        t = proc(text=[p.lower() for p in prompts], padding="max_length", max_length=64, truncation=True,
                 return_tensors="pt").to(self.dev)
        return F.normalize(_tensor(model.get_text_features(**t)).float(), dim=-1).cpu()

    def prompt_score(self, img: Image.Image, caption: str) -> float:
        """Cosine similarity of an image and its caption."""
        return float(self.image(img) @ self.text([caption])[0])

    def face_stylization_margin(self, face_crop: Image.Image) -> float:
        """Stylized minus photorealistic similarity of a face crop (positive = stylized)."""
        if self._face is None:
            self._face = self.text(FACE_STYLIZED), self.text(FACE_PHOTOREAL)
        return margin(self.image(face_crop), *self._face)
