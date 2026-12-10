"""cpu smoke of all five stages on a tiny fake dit: caption -> sft -> losers -> dpo (both with a resume) -> eval."""
from __future__ import annotations

import dataclasses as dc
import json
import pathlib as pl

import pytest
import torch
from PIL import Image

from test_tastedpo import COUNTS  # noqa: I001 - sets the paths
from v5_fakes import fake_image, patch_qm, tiny_dit

from chameleon.qport import model as qm
from chameleon.v5 import benchmark, captions, infer, model
from experiments.flowdpo import siglip
from experiments.tastedpo import build_losers, caption, eval_taste
from experiments.tastedpo import train_taste_dpo as taste
from experiments.tastedpo import train_taste_sft as sft
from experiments.tastedpo.common import bucket, read_jsonl, write_jsonl
from experiments.tastedpo.config import (DPO_ADAPTER, SFT_ADAPTER, CaptionConfig, EvalConfig, LoserConfig,
                                          TasteDpoConfig, TasteSftConfig)


class FakeSigLip:
    def __init__(self, repo: str = "", dev: str = "cpu") -> None:
        pass

    def prompt_score(self, im: Image.Image, text: str) -> float:
        return 0.2

    def image(self, im: Image.Image) -> torch.Tensor:
        return torch.ones(4) / 2


def fake_batch(enc, proc, prompts, ims, ids):
    n = 3 + len(prompts[0]) % 5
    return torch.randn(1, n, 32), torch.zeros(n, dtype=torch.bool)


def fake_core(repo: str = "") -> qm.Core:
    return qm.Core(tiny_dit(), None, torch.zeros(1), torch.ones(1))


def test_all_stages_run(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_qm(monkeypatch)
    monkeypatch.setattr(qm, "load_encoder", lambda repo="": (object(), object()))
    monkeypatch.setattr(qm, "load_core", fake_core)
    monkeypatch.setattr(qm, "to_latents", lambda core, ims: torch.randn(len(ims), ims[0].width * ims[0].height // 256, 64))
    monkeypatch.setattr(qm, "to_image", fake_image)
    monkeypatch.setattr(qm, "noise", lambda shape, seed: torch.randn(1, shape[0] * shape[1], 64))
    monkeypatch.setattr(model, "encode_batch", fake_batch)
    monkeypatch.setattr(model, "slot_ids", lambda proc: (0, 0))
    monkeypatch.setattr(model, "fast_patch_embed", lambda enc: None)
    eval_core = fake_core()
    monkeypatch.setattr(model, "load_models", lambda: (eval_core, object(), object()))
    monkeypatch.setattr(captions, "load_captioner", lambda: (object(), object()))
    monkeypatch.setattr(captions, "generate", lambda enc, proc, ims, ins, sample: ["close-up of a fox in the snow"] * len(ims))
    monkeypatch.setattr(siglip, "SigLip", FakeSigLip)
    monkeypatch.setattr(build_losers, "bucket", lambda w, h: bucket(w, h, 128))
    for mod in (caption, build_losers, taste, sft, eval_taste):
        monkeypatch.setattr(mod, "pull", lambda repo, patterns, dest: dest)
    for mod in (build_losers, taste, sft, eval_taste):
        monkeypatch.setattr(mod, "pin", lambda base, rev: None)
        monkeypatch.setattr(mod, "check_base", lambda dit, base, rev: None)

    groups = [g for g in COUNTS for _ in range(2)]
    images = [dict(id=f"taste_{i:04d}", hf_path=f"winners/taste_{i:04d}.png", width=768, height=768, subject_group=g,
                   sampling_weight=1.0) for i, g in enumerate(groups)]
    (tmp_path / "winners").mkdir()
    for r in images:
        Image.new("RGB", (128, 128), (90, 40, 40)).save(tmp_path / r["hf_path"])
    (tmp_path / "winners_manifest.json").write_text(json.dumps(dict(images=images)))

    rows = caption.run(CaptionConfig(bs=4), tmp_path, None)
    assert len(rows) == len(images) and not any(r["scrubbed"] for r in rows)

    sft_out = tmp_path / "runs/sft"
    sft_out.mkdir(parents=True)
    sft_cfg = TasteSftConfig(steps=2, save_steps=(1,), local_every=1, micro_bs=2)
    sft.run(sft_cfg, tmp_path, sft_out, None)  # needs captions, not losers
    assert (sft_out / SFT_ADAPTER).exists() and (sft_out / "taste_sft_r16_step1.safetensors").exists()
    sft.run(dc.replace(sft_cfg, steps=3), tmp_path, sft_out, None)  # resumes at step 2
    assert [h["step"] for h in json.loads((sft_out / "train_history.json").read_text())] == [1, 2, 3]

    cfg = LoserConfig(steps=2, bs=4)
    losers = build_losers.run(cfg, tmp_path, None, False)
    assert all(r["keep"] for r in losers) and (tmp_path / "taste_pairs_grid.jpg").exists()
    losers[0]["keep"] = False
    write_jsonl(tmp_path / "taste_pairs.jsonl", losers)
    assert len(build_losers.run(cfg, tmp_path, None, False)) == len(images)  # all done: nothing is rendered again

    out = tmp_path / "runs/dpo"
    out.mkdir(parents=True)
    train_cfg = TasteDpoConfig(steps=2, save_steps=(1,), local_every=1, micro_bs=2)
    write_jsonl(tmp_path / "taste_pairs.jsonl", [dict(r, keep=i > 0) for i, r in enumerate(read_jsonl(tmp_path / "taste_pairs.jsonl"))])
    taste.run(train_cfg, tmp_path, out, None)
    assert (out / DPO_ADAPTER).exists() and (out / "taste_dpo_r16_step1.safetensors").exists()
    taste.run(dc.replace(train_cfg, steps=3), tmp_path, out, None)  # resumes at step 2
    assert [h["step"] for h in json.loads((out / "train_history.json").read_text())] == [1, 2, 3]

    from safetensors.torch import save_file

    v5 = tmp_path / "v5.safetensors"
    save_file(model.lora_state(model.attach(tiny_dit(), model.lora_names(32), 32, 32, 5)), str(v5))
    monkeypatch.setattr(infer, "adapter_path", lambda lora=None: v5)
    monkeypatch.setattr(qm, "encode", lambda enc, proc, prompt, ims: (
        torch.randn(1, 4 + sum(i.width * i.height for i in ims) // 1024, 32),
        torch.cat([torch.zeros(2, dtype=torch.bool),
                   torch.ones(sum(i.width * i.height for i in ims) // 1024, dtype=torch.bool),
                   torch.zeros(2, dtype=torch.bool)])))
    ecfg = EvalConfig(steps=2, res=128, ref_px=64, sft_steps=(1, 2), dpo_steps=(1,), sft_best=3, dpo_best=1)
    (tmp_path / ecfg.refs_dir).mkdir(parents=True)
    (tmp_path / ecfg.old_dir).mkdir(parents=True)
    for s in ecfg.styles:
        Image.new("RGB", (64, 64), (10, 80, 120)).save(tmp_path / ecfg.refs_dir / f"{s}.png")
    Image.new("RGB", (64, 64), (200, 80, 20)).save(tmp_path / ecfg.old_dir / "h05.png")
    save_file(model.lora_state(model.attach(tiny_dit(), model.lora_names(32), 16, 16, 7)),
              str(sft_out / "taste_sft_r16_step2.safetensors"))
    before = {k: v.clone() for k, v in eval_core.dit.state_dict().items()}
    eval_taste.run(ecfg, tmp_path, None)
    after = eval_core.dit.state_dict()
    assert all(torch.equal(after[k.replace(".weight", ".base.weight") if k.replace(".weight", ".base.weight") in after else k], v)
               for k, v in before.items())  # the merged taste weights were put back bit for bit
    ev, styled = tmp_path / "eval", tmp_path / "taste_eval"
    assert (ev / "sft_grid.jpg").exists() and (ev / "dpo_grid.jpg").exists() and (styled / "style_compose_grid.jpg").exists()
    assert (ev / "eval_summary.json").exists() and (styled / "style_summary.json").exists()
    assert len(list((ev / "bench").iterdir())) == 4 and len(list((styled / "style").iterdir())) == 3  # base + 3, v5 + 2
    assert not (ev / "style").exists() and not (ev / "style_compose_grid.jpg").exists()
    pngs = lambda: {p: p.stat().st_mtime_ns for d in (ev, styled) for p in d.rglob("*.png")}  # noqa: E731
    rendered = pngs()
    assert len(rendered) == 4 * 16 + 3 * 32
    pushes: list[tuple[str | None, str, str]] = []
    monkeypatch.setattr(eval_taste, "push", lambda repo, folder, patterns, message, path_in_repo="", required=False:
                        pushes.extend((repo, path_in_repo, p) for p in patterns))
    eval_taste.run(ecfg, tmp_path, ecfg.repo)  # everything is on disk: nothing is rendered again
    assert pngs() == rendered
    public = {p for repo, _, p in pushes if repo == ecfg.repo}
    assert public and not any("style" in p for p in public)  # nothing that shows a ref reaches the public repo
    assert {(repo, prefix) for repo, prefix, p in pushes if "style" in p} == {(ecfg.refs_repo, "taste_eval")}
    with pytest.raises(FileNotFoundError):
        eval_taste.run(dc.replace(ecfg, dpo_best=999), tmp_path, None)
