"""cpu smoke of the rank 4 / rank 8 runs and their eval on a tiny fake dit."""
from __future__ import annotations

import json
import pathlib as pl

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from test_tastedpo import COUNTS  # noqa: I001 - sets the paths
from test_pipeline import FakeSigLip, fake_batch, fake_core
from test_probe import fake_encode_fp32
from v5_fakes import FakeJudges, patch_qm, tiny_dit

from chameleon.qport import model as qm
from chameleon.v5 import infer, model
from experiments.flowdpo import siglip
from experiments.tastedpo import eval_taste, rank_taste
from experiments.tastedpo import train_taste_dpo as taste
from experiments.tastedpo.common import write_jsonl
from experiments.tastedpo.config import SFT_ADAPTER, SFT_FOLDER, EvalConfig


def test_rank16_names_are_those_of_the_finished_run() -> None:
    assert (rank_taste.folder(16), rank_taste.adapter(16)) == (SFT_FOLDER, SFT_ADAPTER)
    cfg = rank_taste.train_config(4, rank_taste.RankConfig())
    assert (cfg.push_folder, cfg.rank, cfg.alpha, cfg.lr, cfg.lr_final) == ("runs/sft_r4", 4, 4, 5e-5, 5e-6)


def test_weight_norm_matches_the_dense_product() -> None:
    a, b = torch.randn(3, 6), torch.randn(5, 3)
    state = {"transformer.x.lora_A.weight": a, "transformer.x.lora_B.weight": b}
    assert rank_taste.weight_norm(state) == pytest.approx(float((b @ a).norm()), abs=1e-3)


def test_ranks_train_apart_and_eval(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_qm(monkeypatch)
    monkeypatch.setattr(qm, "load_encoder", lambda repo="": (object(), object()))
    monkeypatch.setattr(qm, "load_core", fake_core)
    monkeypatch.setattr(qm, "to_latents",
                        lambda core, ims: torch.randn(len(ims), ims[0].width * ims[0].height // 256, 64))
    monkeypatch.setattr(qm, "noise", lambda shape, seed: torch.randn(1, shape[0] * shape[1], 64))
    monkeypatch.setattr(qm, "encode", fake_encode_fp32)
    monkeypatch.setattr(model, "encode_batch", fake_batch)
    monkeypatch.setattr(model, "slot_ids", lambda proc: (0, 0))
    monkeypatch.setattr(model, "fast_patch_embed", lambda enc: None)
    core = fake_core()
    monkeypatch.setattr(model, "load_models", lambda: (core, object(), object()))
    monkeypatch.setattr(siglip, "SigLip", FakeSigLip)
    monkeypatch.setattr(rank_taste, "Judges", FakeJudges)
    pulls: list[str] = []
    pushes: list[tuple[str | None, str, str]] = []

    def fake_push(repo, folder, patterns, message, path_in_repo="", required=False) -> None:
        pushes.extend((repo, path_in_repo, p) for p in patterns)

    for mod in (rank_taste, rank_taste.sft):
        monkeypatch.setattr(mod, "pin", lambda base, rev: None)
        monkeypatch.setattr(mod, "check_base", lambda dit, base, rev: None)
    for mod in (rank_taste, taste, eval_taste):
        monkeypatch.setattr(mod, "pull", lambda repo, patterns, dest: pulls.extend(patterns))
        monkeypatch.setattr(mod, "push", fake_push)

    groups = [g for g in COUNTS for _ in range(2)]
    images = [dict(id=f"taste_{i:04d}", hf_path=f"winners/taste_{i:04d}.png", width=768, height=768, subject_group=g,
                   sampling_weight=1.0) for i, g in enumerate(groups)]
    (tmp_path / "winners").mkdir()
    for r in images:
        Image.new("RGB", (128, 128), (90, 40, 40)).save(tmp_path / r["hf_path"])
    (tmp_path / "winners_manifest.json").write_text(json.dumps(dict(images=images)))
    write_jsonl(tmp_path / "captions.jsonl", [dict(id=r["id"], caption="close-up of a fox") for r in images])

    rank = rank_taste.RankConfig(steps=2, saves=(1, 2), compare=((4, 2), (8, 2), (16, 1)), compose=((4, 2, 0.4),))
    cfgs = [rank_taste.train_config(r, rank) for r in rank.ranks]
    rank_taste.train(cfgs, tmp_path, "repo")
    for r in rank.ranks:
        state = load_file(str(tmp_path / f"runs/sft_r{r}" / f"taste_sft_r{r}_step2.safetensors"))
        assert state["transformer.transformer_blocks.0.attn.to_q.lora_A.weight"].shape[0] == r
    assert not (tmp_path / SFT_FOLDER).exists()
    assert {p for _, p, _ in pushes} == {"runs/sft_r4", "runs/sft_r8"}
    assert not any(p.startswith(f"{SFT_FOLDER}/") for p in pulls)
    rank_taste.train(cfgs, tmp_path, "repo")  # finished: nothing is encoded or trained again

    (tmp_path / SFT_FOLDER).mkdir(parents=True)
    r16 = model.lora_state(model.attach(tiny_dit(), model.lora_names(32), 16, 16, 7))
    save_file(r16, str(tmp_path / SFT_FOLDER / "taste_sft_r16_step1.safetensors"))
    v5 = tmp_path / "v5.safetensors"
    save_file(model.lora_state(model.attach(tiny_dit(), model.lora_names(32), 32, 32, 5)), str(v5))
    monkeypatch.setattr(infer, "adapter_path", lambda lora=None: v5)
    ecfg = EvalConfig(steps=2, res=128, ref_px=64)
    (tmp_path / ecfg.refs_dir).mkdir(parents=True)
    (tmp_path / ecfg.old_dir).mkdir(parents=True)
    for s in ecfg.styles:
        Image.new("RGB", (64, 64), (10, 80, 120)).save(tmp_path / ecfg.refs_dir / f"{s}.png")
    Image.new("RGB", (64, 64), (200, 80, 20)).save(tmp_path / ecfg.old_dir / "h05.png")

    pushes.clear()
    before = {k: v.clone() for k, v in core.dit.state_dict().items()}
    rank_taste.evaluate(ecfg, rank, tmp_path, ecfg.repo)
    after = core.dit.state_dict()
    assert after.keys() == before.keys() and all(torch.equal(after[k], v) for k, v in before.items())
    out, styled = tmp_path / "eval/rank48", tmp_path / "taste_eval/rank48"
    for name in ("sft_r4_grid", "sft_r8_grid", "rank_compare_grid"):
        assert (out / f"{name}.jpg").exists()
    assert (styled / "v5_rank_compose_grid.jpg").exists() and not (out / "v5_rank_compose_grid.jpg").exists()
    summary = json.loads((out / "rank48_summary.json").read_text())
    assert list(summary["benchmark"]) == ["base", "r4 1", "r4 2", "r8 1", "r8 2", "r16 1"]
    assert summary["train_loss"]["r4"] and "nn_winner_max" in summary["benchmark"]["r4 2"]
    assert len(summary["style"]) == 2 and all({"oneig", "csd", "siglip_ref"} <= set(r) for r in summary["style"].values())
    assert not any("style" in p or "compose" in p for repo, _, p in pushes if repo == ecfg.repo)
    assert any(path == "taste_eval" and "rank48" in p for repo, path, p in pushes if repo == ecfg.refs_repo)
