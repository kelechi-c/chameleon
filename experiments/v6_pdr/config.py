"""Constants of the v6-pdr run: hub places, the pinned inputs, the eval arms and the rules that pick between them."""
from __future__ import annotations

import pathlib as pl

ROOT: pl.Path = pl.Path(__file__).resolve().parent
OUT: pl.Path = ROOT / "out"

PUBLIC_REPO: str = "tensorkelechi/chameleon-v6-pdr"  # public model repo: adapters, history, config, public eval only
PRIVATE_REPO: str = "tensorkelechi/chameleon-private-eval"  # private dataset repo: resume state, renders, ref sheets
TRAIN_DIR: str = "v6_pdr/train"  # inside PRIVATE_REPO and under OUT
EVAL_DIR: str = "v6_pdr/eval"
RELEASE_GATES: str = "qwen_v5_train/gates.json"  # in PRIVATE_REPO: the pairs the v5 release trained on
PAIRS_FETCHED: int = 945
PAIRS_KEPT: int = 786
STEPS: tuple[int, ...] = (600, 800)  # published checkpoints
UPSTREAM_ADAPTER: str = "qwen_image21_style_lora_v5_step{step}.safetensors"  # the name upstream train.train writes
ADAPTER: str = "v6_pdr_r32_step{step}.safetensors"

ANCHOR: str = "v5_s800"  # re-rendered next to v6, with pdr off
TASTE_ALPHAS: tuple[float, ...] = (0.5, 1.0)
TASTE_STEP: int = 100  # composed unless the caller passes another step
# handpicked_v2 rows of the composition sheet, as eval_taste.style_jobs names them
COMPOSE_ROWS: tuple[str, ...] = ("h03_a", "h03_f", "h05_old_a", "h05_old_f", "h01_a", "h09_a", "h11_b", "h13_a",
                                 "k087_a", "k354_f", "k37b_a", "kdba_a")
