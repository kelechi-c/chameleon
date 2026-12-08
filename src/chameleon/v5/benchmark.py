"""The held-out benchmark: 12 locked cases and 14 handpicked references. none of it may enter training."""
from __future__ import annotations

import dataclasses as dc
import json
import pathlib as pl

from PIL import Image

from chameleon.v5.common import CACHE_REPO

DATA: str = "tensorkelechi/krea2-style-refs"
DATA_REV: str = "989934cee637f39dfd7be5107a691be408327a71"  # metadata and images_v3/
OLD_DATA_REV: str = "92f770d82c446be254329bb402a151de94db5fad"  # images/
HANDPICKED_DIR: str = "showcase_handpicked_v2/inputs"
HP_PROMPTS: tuple[tuple[str, str], ...] = (
    ("woman", "A medium shot of a woman with long flowing hair wearing a draped scarf standing outdoors with a calm expression"),
    ("river", "A wide panoramic view of a winding river cutting through a wooded valley toward distant mountain ridges"),
    ("car", "A three-quarter view of a classic vintage sports car parked along a narrow cobblestone street lined with old storefronts"),
    ("owl", "A barn owl perched upright on top of a weathered wooden fence post overlooking an open meadow"),
)
H03_PROMPTS: tuple[tuple[str, str], ...] = (  # two extra woman prompts on h03, used by the face metric
    ("medium", "A medium shot of a woman with long flowing hair wearing a layered coat with a draped scarf standing "
               "outdoors with a calm expression"),
    ("closeup", "A close-up portrait of a woman with long flowing hair wearing a draped scarf, looking at the viewer "
                "with a calm expression"),
)
HP_SEED: int = 1234


@dc.dataclass(frozen=True)
class Case:
    """One locked evaluation case: seed, caption and where its reference image lives."""

    style: str
    seed: int
    caption: str
    rev: str
    file: str


def _rows(name: str) -> list[dict]:
    """A jsonl file of the benchmark metadata."""
    from huggingface_hub import hf_hub_download

    path = pl.Path(hf_hub_download(DATA, name, revision=DATA_REV, repo_type="dataset"))
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def locked_cases() -> list[Case]:
    """The 12 locked styles: dataset eval reference, seed, and the caption of the paired target."""
    meta = {r["image_id"]: r for r in _rows("metadata_v3.jsonl")}
    out = []
    for p in _rows("pairs_eval_v3.jsonl"):
        if p["eval_group"] != "v1_locked_12":
            continue
        ref = meta[p["ref_image_id"]]
        rev = DATA_REV if ref["file_name"].startswith("images_v3/") else OLD_DATA_REV
        out.append(Case(p["style_id"], p["seed"], meta[p["target_image_id"]]["caption_qwen3vl"], rev, ref["file_name"]))
    if len(out) != 12:
        raise ValueError(f"expected 12 locked cases, found {len(out)}")
    return out


def _image(repo: str, name: str, rev: str | None = None) -> Image.Image:
    """An rgb image of a dataset repo."""
    from huggingface_hub import hf_hub_download

    with Image.open(hf_hub_download(repo, name, revision=rev, repo_type="dataset")) as im:
        return im.convert("RGB")


def locked_refs(cases: list[Case]) -> dict[str, Image.Image]:
    """Reference images of the locked cases, by style."""
    return {c.style: _image(DATA, c.file, c.rev) for c in cases}


def handpicked_refs() -> dict[str, Image.Image]:
    """The 14 held-out out-of-distribution references h01..h14."""
    return {f"h{n:02d}": _image(CACHE_REPO, f"{HANDPICKED_DIR}/h{n:02d}.png") for n in range(1, 15)}


def held_refs() -> dict[str, Image.Image]:
    """All 26 held-out references, for the leakage gates."""
    return handpicked_refs() | {f"l_{k}": v for k, v in locked_refs(locked_cases()).items()}
