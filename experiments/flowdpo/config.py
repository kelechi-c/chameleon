"""Frozen settings of the Flow-DPO selection, dataset build and training."""
from __future__ import annotations

import dataclasses as dc
import pathlib as pl

from chameleon.v5.common import BASE, BASE_REV, CACHE_REPO, LORA_FILE, LORA_REPO

ROOT: pl.Path = pl.Path(__file__).resolve().parents[2]
DATA_REPO: str = "tensorkelechi/chameleon-flowdpo-data"  # public dataset repo of this experiment
SIGLIP: str = "google/siglip2-so400m-patch14-384"
CACHE_DATA: str = "qwen_v5/dataset"  # folder of manifest.json and captions.json in CACHE_REPO


@dc.dataclass(frozen=True)
class SelectConfig:
    """Stratified pilot selection over the v5 pairs."""

    manifest: str = str(ROOT / "runs/qwen_v5/dataset/manifest.json")
    captions: str = str(ROOT / "runs/qwen_v5/dataset/captions.json")
    gates: str = str(ROOT / "runs/qwen_v5/gates.json")  # train-time gates: only the pairs v5 really trained on
    seed: int = 12101
    sources: tuple[str, ...] = ("mj", "wikiart", "comix", "oldbook")
    per_source: int = 6
    women_close: int = 3  # taken first in every source, as far as the source has them
    figures: int = 2  # then pairs with a figure; the rest is drawn from what is left


@dc.dataclass(frozen=True)
class BuildConfig:
    """Loser renders and their upload."""

    base: str = BASE
    base_rev: str = BASE_REV
    lora_repo: str = LORA_REPO
    lora_file: str = LORA_FILE
    cache_repo: str = CACHE_REPO
    hf_repo: str = DATA_REPO
    hf_folder: str = "m1"
    siglip: str = SIGLIP
    seed: int = 12102
    steps: int = 20
    area: int = 768  # loser renders have area**2 pixels at the winner's training aspect
    ref_px: int = 512
    probe_scales: tuple[float, float] = (0.0, 0.25)  # lora scales tried for the face-contrast loser, preferred first
    probe_n: int = 2
    upload_every: int = 100


@dc.dataclass(frozen=True)
class CurateConfig:
    """M1 gates: which winners are rendered and which pairs are kept. style = mean(oneig, csd) to the reference."""

    # stage 1: the winner alone
    min_style: float = 0.60
    min_siglip_t: float = 0.08
    max_dino: float = 0.65
    held_csd_max: float = 0.70  # csd of ref or winner to any held-out reference
    tiers: tuple[tuple[str, ...], ...] = (("mj", "comix"), ("oldbook", "wikiart"), ("k1",))  # render priority
    private_sources: tuple[str, ...] = ("moodboard",)  # pixels live in a private repo; the output repo is public
    max_pairs: int = 420
    face_slice: int = 50
    portrait_margin: float = 0.03  # winner face margin that makes any pair a portrait
    # stage 3: winner against loser
    loser_style_slack: float = 0.02  # a loser this much closer to the reference is never punished
    style_gap: float = 0.08
    style_floor: float = -0.02  # the other signals only count while the loser is not clearly better in style
    face_gap: float = 0.03
    winner_face_min: float = 0.025
    leak_gap: float = 0.08
    siglip_gap: float = 0.04
    clip_gap: float = 0.05
    blur_ratio: float = 0.35  # loser laplacian variance below this share of the winner's
    sharp_px: int = 512


@dc.dataclass(frozen=True)
class DpoTrainConfig:
    """Flow-DPO training (milestone m2)."""

    seed: int = 12103
    steps: int = 300
    eff_batch: int = 8
    micro_bs: int = 1
    grad_checkpoint: bool = True  # winner and loser graphs are alive at once
    lr: float = 1.5e-5
    lr_final: float = 3e-6
    warmup: int = 20
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    rank: int = 16
    alpha: int = 16
    beta: float = 200.0
    sft_weight: float = 0.05
    ref_px: int = 512
    ref_scale: tuple[float, float] = (0.85, 1.0)
    tiers: tuple[int, ...] = (768, 640, 512)  # as v5: both latents use the winner's v5 training bucket
    logit_mean: float = 0.15
    logit_std: float = 1.0
    save_every: int = 100
