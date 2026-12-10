"""Frozen settings of captioning, loser rendering, training and eval."""
from __future__ import annotations

import dataclasses as dc

from chameleon.v5.common import BASE, BASE_REV

HF_REPO: str = "tensorkelechi/chameleon-taste-dpo"  # public dataset repo: winners, captions, losers, runs, eval
SIGLIP: str = "google/siglip2-so400m-patch14-384"
DPO_FOLDER: str = "runs/dpo"  # folders of the two training runs inside HF_REPO; they must never share one
SFT_FOLDER: str = "runs/sft"
DPO_ADAPTER: str = "taste_dpo_r16.safetensors"  # step n is exported as <stem>_step<n>.safetensors
SFT_ADAPTER: str = "taste_sft_r16.safetensors"
DPO_SAVES: tuple[int, ...] = (25, 50, 75, 100, 150)  # early ones to catch the sweet spot before over-polish
SFT_SAVES: tuple[int, ...] = (100, 200, 300, 400)
TIER: int = 768  # winners, losers and latents have about TIER**2 pixels


@dc.dataclass(frozen=True)
class CaptionConfig:
    """Neutral content-only captions."""

    repo: str = HF_REPO
    base: str = BASE
    base_rev: str = BASE_REV
    bs: int = 16
    side: int = 448
    retries: int = 2
    push_every: int = 100


@dc.dataclass(frozen=True)
class LoserConfig:
    """Base renders of the winners' captions and their gate."""

    repo: str = HF_REPO
    base: str = BASE
    base_rev: str = BASE_REV
    seed: int = 12201
    steps: int = 20
    bs: int = 8
    siglip: str = SIGLIP
    siglip_gap: float = 0.04  # a loser must score at least the winner's caption similarity minus this
    retries: int = 2
    push_every: int = 100
    stat_px: int = 512
    grid_n: int = 30


@dc.dataclass(frozen=True)
class TasteDpoConfig:
    """Flow-DPO training of the taste lora."""

    repo: str = HF_REPO
    base: str = BASE
    base_rev: str = BASE_REV
    push_folder: str = DPO_FOLDER
    seed: int = 12202
    steps: int = 150  # the cosine ends here
    eff_batch: int = 8  # pairs per optimizer step
    micro_bs: int = 0  # pairs per forward; 0 = 4 on 100 gib or more (h200), else 2
    grad_checkpoint: bool = True
    compile: bool = False
    lr: float = 1.5e-5
    lr_final: float = 2e-6
    warmup: int = 20
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    rank: int = 16
    alpha: int = 16
    beta: float = 200.0
    sft_weight: float = 0.05
    logit_mean: float = 0.15
    logit_std: float = 1.0
    window: int = 64  # draws regrouped by latent shape, so micro-batches fill up
    save_steps: tuple[int, ...] = DPO_SAVES  # adapter export + hub push, also at the last step
    local_every: int = 25  # resume state on the local disk


@dc.dataclass(frozen=True)
class TasteSftConfig:
    """Plain flow-matching lora on the winners alone, the control of the dpo run."""

    repo: str = HF_REPO
    base: str = BASE
    base_rev: str = BASE_REV
    push_folder: str = SFT_FOLDER
    seed: int = 12204
    steps: int = 400
    eff_batch: int = 8  # images per optimizer step
    micro_bs: int = 0  # images per forward; 0 = 4 on 100 gib or more (h200), else 2
    grad_checkpoint: bool = True
    compile: bool = False
    lr: float = 1e-4
    lr_final: float = 1e-5
    warmup: int = 20
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    rank: int = 16
    alpha: int = 16
    logit_mean: float = 0.15
    logit_std: float = 1.0
    window: int = 64  # draws regrouped by latent shape, so micro-batches fill up
    save_steps: tuple[int, ...] = SFT_SAVES  # adapter export + hub push, also at the last step
    local_every: int = 25  # resume state on the local disk


@dc.dataclass(frozen=True)
class EvalConfig:
    """Every checkpoint on the fixed 16-prompt benchmark, then the best two composed with the v5 style reference."""

    repo: str = HF_REPO
    base: str = BASE
    base_rev: str = BASE_REV
    seed: int = 12203
    steps: int = 20
    res: int = 768
    ref_px: int = 512
    alpha: float = 1.0  # strength of the checkpoint sweep
    sft_steps: tuple[int, ...] = SFT_SAVES
    dpo_steps: tuple[int, ...] = DPO_SAVES
    ref_alpha: float = 0.6  # strength under the style reference
    ref_seed: int = 1234  # the v5 showcase seed, so the v5-only column matches its renders
    sft_best: int = 200  # checkpoints composed with v5: priors, rerun with --sft-best / --dpo-best after a look
    dpo_best: int = 50
    # private (needs HF_TOKEN). the refs are read from it and every output that shows them is pushed back to it
    refs_repo: str = "tensorkelechi/chameleon-private-eval"
    refs_dir: str = "qwen_v5_showcase/inputs/refs"  # the updated handpicked_v2 set of 2026-12-08 (it has no h05)
    styles: tuple[str, ...] = ("h01", "h02", "h03", "h09", "h11", "h13", "k087", "k207", "k354", "k37b", "k6f6",
                               "k9f6", "kdba")
    old_repo: str = "tensorkelechi/chameleon-krea2-cache"  # public: the previous set, for the extra refs
    old_dir: str = "showcase_handpicked_v2/inputs"
    old_styles: tuple[str, ...] = ("h05",)  # a face failure case the updated set dropped; labelled <name>_old
    portraits: tuple[str, ...] = ("h03", "h05_old", "k354", "k9f6")  # also get a close-up face prompt
