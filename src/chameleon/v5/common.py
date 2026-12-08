"""Release constants and small helpers shared by every v5 entry point."""
from __future__ import annotations

import json
import pathlib as pl
import time
import typing as tp

from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE: str = "Qwen/Qwen-Image-2.1"  # undistilled; the adapter was never evaluated on turbo
BASE_REV: str = "d26bb61231c349cf6b7896fa83353113880e1ba3"  # the revision the release was trained on
LORA_REPO: str = "tensorkelechi/qwen-image-2.1-styleref-lora"
LORA_FILE: str = "qwen_image21_style_lora_v5_step800.safetensors"
TRIGGER: str = "qwen_styleref_transfer, Use image 1 as the exact style reference. "
EDIT_PROMPT: str = ("qwen_styleref_transfer, Use image 2 as the exact style reference. Restyle image 1 in the exact artistic "
                    "style of image 2 while preserving {keep}.")
CACHE_REPO: str = "tensorkelechi/chameleon-krea2-cache"  # public dataset repo: published pair set and benchmark refs
START: float = time.time()


def say(message: str) -> None:
    """Lowercase timestamped log line."""
    print(f"[{time.time() - START:7.1f}s] {message}", flush=True)


def write_json(path: pl.Path, value: tp.Any) -> pl.Path:
    """Write json atomically and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    tmp.replace(path)
    return path


def fit(im: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Center-fit rgb to (width, height) with lanczos."""
    return ImageOps.fit(im.convert("RGB"), size, Image.Resampling.LANCZOS)


def sheet(rows: list[tuple[str, list[Image.Image]]], headers: list[str], tile: int = 320) -> Image.Image:
    """Warm-paper grid with a label column and one header row."""
    font = ImageFont.load_default(size=18)
    label_w, head_h, gap = 190, 40, 8
    out = Image.new("RGB", (label_w + len(headers) * (tile + gap), head_h + len(rows) * (tile + gap)), (247, 245, 240))
    draw = ImageDraw.Draw(out)
    for x, h in enumerate(headers):
        draw.text((label_w + x * (tile + gap) + 4, 12), h, fill=(60, 50, 45), font=font)
    for y, (label, ims) in enumerate(rows):
        top = head_h + y * (tile + gap)
        draw.text((10, top + tile // 2 - 10), label[:18], fill=(60, 50, 45), font=font)
        for x, im in enumerate(ims):
            out.paste(ImageOps.pad(im.convert("RGB"), (tile, tile), Image.Resampling.LANCZOS, color=(236, 232, 224)),
                      (label_w + x * (tile + gap), top))
    return out
