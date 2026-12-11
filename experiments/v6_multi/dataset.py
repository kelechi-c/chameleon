"""The v6-multi data: the v5 release pairs plus the curated 640_n style groups, which references a target may take, how
many it takes, and how large each one is.

    python -m experiments.v6_multi.dataset                # build out/extra_640n from the laptop's audit file
    python -m experiments.v6_multi.dataset --push         # and publish it to the public model repo
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import math
import pathlib as pl
import random
import typing as tp

from PIL import Image

from experiments.v6_multi import config as c

MANIFEST: str = "manifest.json"
CAPTIONS: str = "captions.json"


# ---- sampler -----------------------------------------------------------------------------------------------------


def ref_side(k: int) -> int:
    """Square side of each of k references: area 512^2 / k, snapped to a qwen3-vl slot (32 px)."""
    return round(c.REF_PX / math.sqrt(k) / c.SIDE_STEP) * c.SIDE_STEP


def draw_k(n_refs: int, rng: random.Random) -> int:
    """Number of references: 1 unless two or more are eligible, then 1 w.p. P_SINGLE, else uniform in 2..min(4, n)."""
    if n_refs < 2 or rng.random() < c.P_SINGLE:
        return 1
    return rng.randint(2, min(c.K_MAX, n_refs))


def pick_refs(pair_ref: str, partners: tp.Sequence[str], rng: random.Random) -> list[str]:
    """The references of one sample: the pair's own reference alone (as v5), or it and k - 1 others of the unit."""
    others = [r for r in partners if r != pair_ref]
    k = draw_k(len(others) + 1, rng)
    if k == 1:
        return [pair_ref]
    refs = [pair_ref, *rng.sample(others, k - 1)]
    rng.shuffle(refs)  # no slot is reserved for the pair's reference
    return refs


def k_rng(seed: int, step: int, slot: int) -> random.Random:
    """The reference draw of one training sample (independent of the augmentation draws)."""
    return random.Random(f"{seed}:k:{step}:{slot}")


def unit_images(pairs: list[dict]) -> dict[str, list[str]]:
    """Image ids of every style unit, over its pairs."""
    units: dict[str, set[str]] = collections.defaultdict(set)
    for p in pairs:
        units[p["style"]] |= {p["ref"], p["target"]}
    return {u: sorted(ids) for u, ids in units.items()}


def partner_map(release: list[dict], extra: list[dict], dino: tp.Mapping[str, tp.Any], csd: tp.Mapping[str, tp.Any],
                floors: tp.Mapping[str, float], dino_max: float) -> dict[str, list[str]]:
    """target -> eligible references. release units: every other image of the unit that is a release pair with the
    target, or passes v5's two pair gates (dino <= dino_max, csd >= the source's floor). extra units are curated by
    hand: every other image of the group."""
    kept = {(p["ref"], p["target"]) for p in release}
    source = {p["style"]: p["source"] for p in release}
    out: dict[str, list[str]] = {}
    for unit, ids in unit_images(release).items():
        floor = floors[source[unit]]
        for t in ids:
            out[t] = [r for r in ids if r != t and (
                (r, t) in kept or (float(dino[r] @ dino[t]) <= dino_max and float(csd[r] @ csd[t]) >= floor))]
    for ids in unit_images(extra).values():
        for t in ids:
            out[t] = [r for r in ids if r != t]
    return out


# ---- extra_640n ----------------------------------------------------------------------------------------------------


def stage_extra(groups_json: pl.Path, out: pl.Path) -> list[dict]:
    """Copy the curated images as metadata-free pngs (same pixels) and write a manifest with relative paths only."""
    groups = json.loads(groups_json.read_text())["groups"]
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in groups:
        for n, src in enumerate(g["files"]):
            with Image.open(src) as im:
                clean = Image.frombytes("RGB", im.size, im.convert("RGB").tobytes())
            name = f"n640_{g['group_id'].lower()}_{n}"
            clean.save(out / f"{name}.png")
            rows.append(dict(id=name, group=g["group_id"], style_summary=g["style_summary"],
                             subject=pl.Path(src).name.split("_640_")[0], file=f"{name}.png", width=clean.width,
                             height=clean.height,
                             sha256=hashlib.sha256((out / f"{name}.png").read_bytes()).hexdigest()))
    note = "ai-generated images (iptc trainedAlgorithmicMedia), curated into style groups by hand"
    (out / MANIFEST).write_text(json.dumps(dict(note=note, groups=len(groups), images=rows), indent=1))
    return rows


def load_extra(root: pl.Path) -> list[dict]:
    """The image rows of a staged extra_640n folder; every file must be there and every group needs two images."""
    rows = json.loads((root / MANIFEST).read_text())["images"]
    missing = [r["file"] for r in rows if not (root / r["file"]).exists()]
    if missing:
        raise FileNotFoundError(f"extra_640n lacks {missing[:3]}")
    alone = [g for g, n in collections.Counter(r["group"] for r in rows).items() if n < 2]
    if alone or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"bad extra_640n manifest: single-image groups {alone}")
    return rows


def extra_images(rows: list[dict]) -> dict[str, dict]:
    """Rows in the shape of the v5 manifest's images (part b: trained at their native size when it fits)."""
    return {r["id"]: dict(id=r["id"], style=f"{c.EXTRA_SOURCE}_{r['group']}", source=c.EXTRA_SOURCE,
                          family=c.EXTRA_SOURCE, part="b", width=r["width"], height=r["height"], repo=None,
                          file=r["file"], figure=False) for r in rows}


def extra_pairs(rows: list[dict]) -> list[dict]:
    """Every directed pair inside every group."""
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r["id"])
    return [dict(style=f"{c.EXTRA_SOURCE}_{g}", ref=a, target=b, source=c.EXTRA_SOURCE, family=c.EXTRA_SOURCE)
            for g, ids in groups.items() for a, b in itertools.permutations(ids, 2)]


def main(argv: list[str] | None = None) -> None:
    """Stage, and optionally publish."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--groups", type=pl.Path, default=c.GROUPS_JSON)
    ap.add_argument("--out", type=pl.Path, default=c.OUT / c.EXTRA_DIR)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args(argv)
    rows = stage_extra(args.groups, args.out)
    print(f"staged {len(rows)} images in {len({r['group'] for r in rows})} groups to {args.out}")
    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(c.PUBLIC_REPO, private=False, exist_ok=True)
        api.upload_folder(repo_id=c.PUBLIC_REPO, folder_path=str(args.out), path_in_repo=c.EXTRA_DIR,
                          allow_patterns=["*.png", MANIFEST], commit_message="v6-multi extra_640n")
        print(f"pushed to {c.PUBLIC_REPO}/{c.EXTRA_DIR}")


if __name__ == "__main__":
    main()
