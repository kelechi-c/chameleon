"""the v2 recipe of taste-dpo reaches the shared trainer under its own adapter name and hub folder."""
from __future__ import annotations

import pathlib as pl

import pytest

import test_tastedpo  # noqa: F401, I001 - sets the paths

from experiments.tastedpo import dpo_v2
from experiments.tastedpo import train_taste_dpo as taste
from experiments.tastedpo.config import DPO_ADAPTER


def test_taste_v2_trains_under_its_own_name(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}
    monkeypatch.setattr(taste, "run", lambda cfg, data, out, repo: seen.update(
        cfg=cfg, out=out, adapter=taste.DPO_ADAPTER, pushed=taste.pushed_files(taste.DPO_ADAPTER)))
    dpo_v2.train(dpo_v2.V2, tmp_path, None)
    cfg = seen["cfg"]
    assert (cfg.rank, cfg.alpha, cfg.lr, cfg.lr_final, cfg.warmup, cfg.steps) == (8, 8, 6e-5, 8e-6, 15, 100)
    assert (cfg.eff_batch, cfg.beta, cfg.sft_weight, cfg.logit_mean, cfg.save_steps) == (8, 200.0, 0.05, 0.15, (50, 75, 100))
    assert cfg.push_folder == "runs/dpo_v2" and seen["adapter"] == "taste_dpo_v2_r8.safetensors"
    assert "taste_dpo_v2_r8*.safetensors" in seen["pushed"] and taste.DPO_ADAPTER == DPO_ADAPTER
