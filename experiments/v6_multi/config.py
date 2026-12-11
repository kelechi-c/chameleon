"""Constants of the v6-multi run: hub places, the sampler, the eval arms."""
from __future__ import annotations

import pathlib as pl

ROOT: pl.Path = pl.Path(__file__).resolve().parent
OUT: pl.Path = ROOT / "out"

PUBLIC_REPO: str = "tensorkelechi/chameleon-v6-multi"  # public model repo: extra_640n, adapters, public eval
PRIVATE_REPO: str = "tensorkelechi/chameleon-private-eval"  # private dataset repo: resume state, renders, h03
TASTE_REPO: str = "tensorkelechi/chameleon-taste-dpo"  # public dataset repo: base and taste-dpo v2 renders
M2_REPO: str = "tensorkelechi/chameleon-flowdpo-data"
M2_FILE: str = "runs/m2/merged_r48_step100.safetensors"

TRAIN_DIR: str = "v6_multi/train"  # inside PRIVATE_REPO and under OUT
EVAL_DIR: str = "v6_multi/eval"
EXTRA_DIR: str = "extra_640n"  # inside PUBLIC_REPO and under OUT
EXTRA_SOURCE: str = "n640"
GROUPS_JSON: pl.Path = pl.Path("/tmp/mj_640_audit/style_groups_clean.json")  # staging input, laptop only

STEPS: tuple[int, ...] = (600, 800)  # published checkpoints
UPSTREAM_ADAPTER: str = "qwen_image21_style_lora_v5_step{step}.safetensors"  # the name upstream train.train writes
ADAPTER: str = "v6_multi_r32_step{step}.safetensors"

P_SINGLE: float = 0.40  # k = 1 share when a target has two or more eligible references
K_MAX: int = 4
REF_PX: int = 512  # side of a single reference
SIDE_STEP: int = 32  # one qwen3-vl image slot covers 32 px (patch 16 x merge 2)

ANCHOR: str = "v5_s800"
ARMS: tuple[str, ...] = ("v5_s800", "m2_s100", "v6_multi_s600", "v6_multi_s800")
EVAL_KS: tuple[int, ...] = (1, 2, 3)
H03_ARMS: tuple[str, ...] = ("v5_s800", "v6_multi_s800")
TASTE_STEPS: tuple[int, ...] = (50, 75, 100)
