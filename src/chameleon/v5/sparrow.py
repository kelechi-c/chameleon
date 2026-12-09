"""Sparrow backend: v5 inference on small gpus (6 gb and up) by streaming the bf16 base from disk.

Sparrow (https://github.com/kelechi-c/sparrow) runs stock diffusers Qwen-Image 2.1 with its blocks streamed from
nvme; it is not a package, so its checkout goes on `sys.path` (`--sparrow DIR` or `SPARROW_DIR`).
"""
from __future__ import annotations

import dataclasses as dc
import os
import pathlib as pl
import sys
import typing as tp

from PIL import Image

from chameleon.v5.common import BASE, BASE_REV, say


@dc.dataclass(frozen=True)
class SparrowModels:
    """A loaded sparrow engine with the adapter attached."""

    engine: tp.Any


def weights_dir(model: str | None = None) -> pl.Path:
    """A local Qwen-Image 2.1 directory (sparrow reads files with o_direct): `model`, `SPARROW_MODEL`, or the release
    revision from the hub."""
    path = model or os.environ.get("SPARROW_MODEL")
    if path:
        return pl.Path(path)
    from huggingface_hub import snapshot_download

    return pl.Path(snapshot_download(BASE, revision=BASE_REV))


def import_engine(sparrow: str | None = None) -> tp.Any:
    """Sparrow's `engine` module from its checkout."""
    root = sparrow or os.environ.get("SPARROW_DIR")
    if root is None:
        raise SystemExit("sparrow backend: pass --sparrow /path/to/sparrow or set SPARROW_DIR")
    if not (pl.Path(root) / "engine.py").is_file():
        raise SystemExit(f"sparrow backend: no engine.py in {root}")
    sys.path.insert(0, str(pl.Path(root).resolve()))
    import engine  # noqa: PLC0415  (sparrow's module, found through sys.path)

    return engine


def load(adapter: pl.Path, sparrow: str | None = None, model: str | None = None,
         vram: float | None = None) -> SparrowModels:
    """Sparrow engine over the base weights with the v5 adapter; vram = gib budget (None = all free vram)."""
    eng = import_engine(sparrow)
    root = weights_dir(model)
    say(f"sparrow: base {root}, vram {'auto' if vram is None else f'{vram:g} gib'}")
    e = eng.Engine(root, eng.Options(vram=vram))
    e.load_lora(adapter, 1.0)  # v5: alpha == rank, so the trained scale is 1
    return SparrowModels(e)


def sample(m: SparrowModels, prompt: str, images: list[Image.Image], seed: int, size: tuple[int, int],
           steps: int) -> tuple[Image.Image, dict]:
    """One cfg-1 render through sparrow: same prompt, condition images and size as the diffusers path; returns the
    image and sparrow's stats (timings, peak vram, plan)."""
    return m.engine.generate(prompt, "", size[0], size[1], steps, 1.0, seed, images)
