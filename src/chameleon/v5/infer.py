"""Chameleon v5 inference: text-to-image with a style reference, or restyle one image in the style of another.

    python -m chameleon.v5.infer --ref style.png --prompt "a red fox on a stone bridge" --out fox.png
    python -m chameleon.v5.infer --ref style.png --source panel.png --out restyled.png
    python -m chameleon.v5.infer --backend sparrow --sparrow ../sparrow --vram 6 --ref style.png --prompt "..."
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import pathlib as pl
import typing as tp

import torch
from PIL import Image

from chameleon.qport import model as qm
from chameleon.v5 import model, sparrow
from chameleon.v5.common import EDIT_PROMPT, LORA_FILE, LORA_REPO, TRIGGER, fit, say


@dc.dataclass(frozen=True)
class Settings:
    """The release sampling settings: base, 20 euler steps, no cfg."""

    steps: int = 20
    res: int = 768  # text-to-image side
    ref_px: int = 512  # style reference side, center-fit
    long_side: int = 832  # edit output long side


@dc.dataclass(frozen=True)
class Models:
    """The loaded base."""

    core: tp.Any
    enc: tp.Any
    proc: tp.Any


def adapter_path(lora: str | None = None) -> pl.Path:
    """A local adapter file, or the published v5 file from the hub."""
    if lora is not None:
        return pl.Path(lora)
    from huggingface_hub import hf_hub_download

    return pl.Path(hf_hub_download(LORA_REPO, LORA_FILE))


def load(lora: str | None = None, backend: str = "diffusers", sparrow_dir: str | None = None,
         base: str | None = None, vram: float | None = None) -> Models | sparrow.SparrowModels:
    """Base model with the v5 adapter attached. backend "sparrow" streams the base from disk instead of keeping it on
    the gpu (sparrow_dir: its checkout, base: local weights dir, vram: gib budget)."""
    path = adapter_path(lora)
    if backend == "sparrow":
        return sparrow.load(path, sparrow_dir, base, vram)
    core, enc, proc = model.load_models()
    model.load_adapter(core.dit, path)
    core.dit.eval()
    return Models(core, enc, proc)


def photo_size(w: int, h: int, long_side: int = Settings.long_side) -> tuple[int, int]:
    """Aspect-preserving (width, height) in multiples of 32."""
    s = long_side / max(w, h)
    return max(32, round(w * s / 32) * 32), max(32, round(h * s / 32) * 32)


@torch.inference_mode()
def sample(m: Models | sparrow.SparrowModels, prompt: str, images: list[Image.Image], seed: int, size: tuple[int, int],
           steps: int) -> Image.Image:
    """One cfg-1 render of `prompt` (as given) with condition images at their own sizes; size = output (width, height)."""
    if isinstance(m, sparrow.SparrowModels):
        im, stats = sparrow.sample(m, prompt, images, seed, size, steps)
        say(f"sparrow: {stats['total_s']} s, peak {stats['peak_mib']} mib, {stats['step_s']} s/step")
        return im
    shape = (size[1] // 16, size[0] // 16)
    text = qm.encode(m.enc, m.proc, prompt, images)
    if images:
        refs = torch.cat([qm.to_latents(m.core, [im]) for im in images], dim=1)
    else:
        refs = torch.zeros((1, 0, 64), device=qm.DEV, dtype=torch.bfloat16)
    shapes = [(im.height // 16, im.width // 16) for im in images]
    return qm.edit_mix(m.core, [text], [1.0], refs, shapes, seed, out_shape=shape,
                       sigmas=model.base_sigmas(steps, shape[0] * shape[1]))


def generate(m: Models | sparrow.SparrowModels, ref: Image.Image, content: str, seed: int = 1234, cfg: Settings = Settings()) -> Image.Image:
    """Text-to-image in the style of `ref`. `content` names the content only: no style, medium or lighting words."""
    return sample(m, TRIGGER + content, [fit(ref, (cfg.ref_px,) * 2)], seed, (cfg.res,) * 2, cfg.steps)


def restyle(m: Models | sparrow.SparrowModels, source: Image.Image, ref: Image.Image, seed: int = 1234,
            keep: str = "its subject, pose and composition", cfg: Settings = Settings()) -> Image.Image:
    """Redraw `source` in the style of `ref` (condition images [source, ref]). not a trained mode: the seed decides how
    much of the source layout survives."""
    photo = fit(source, photo_size(*source.size, cfg.long_side))
    images = [photo, fit(ref, (cfg.ref_px,) * 2)]
    return sample(m, EDIT_PROMPT.format(keep=keep), images, seed, photo.size, cfg.steps)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", required=True, help="style reference image")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt", help="text-to-image: the content to draw")
    mode.add_argument("--source", help="edit: the image to restyle")
    ap.add_argument("--keep", default="its subject, pose and composition", help="edit: what the prompt asks to preserve")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="out.png")
    ap.add_argument("--lora", help="local adapter file (default: the published v5 adapter)")
    ap.add_argument("--backend", choices=("diffusers", "sparrow"), default="diffusers",
                    help="sparrow: stream the base from disk for small gpus (6 gb and up)")
    ap.add_argument("--sparrow", help="sparrow checkout (default: $SPARROW_DIR)")
    ap.add_argument("--base", help="sparrow: local Qwen-Image-2.1 dir (default: $SPARROW_MODEL or the hub download)")
    ap.add_argument("--vram", type=float, help="sparrow: gib of vram to use (default: all free vram)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load once, render one image."""
    args = parse_args(argv)
    ref = Image.open(args.ref).convert("RGB")
    source = None if args.source is None else Image.open(args.source).convert("RGB")
    m = load(args.lora, args.backend, args.sparrow, args.base, args.vram)
    im = (generate(m, ref, args.prompt, args.seed) if source is None
          else restyle(m, source, ref, args.seed, args.keep))
    pl.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    im.save(args.out)
    say(f"wrote {args.out} ({im.width}x{im.height}, seed {args.seed})")


if __name__ == "__main__":
    main()
