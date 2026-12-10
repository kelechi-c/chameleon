"""cpu checks of m2: the batched pair forward, the training loop's checkpoints, the top-up and the eval, with fake models."""
from __future__ import annotations

import concurrent.futures as cf
import dataclasses as dc
import hashlib
import json
import pathlib as pl

import pytest
import torch
from PIL import Image

from test_flowdpo_math import (CFG_DPO, NAMES, FakeJudges, FakeSigLip, batch, score, v5_file)  # noqa: I001 - sets the paths
from v5_fakes import patch_qm, slots, tiny_dit

from chameleon.qport.dit import layout
from chameleon.v5 import benchmark, infer, model
from experiments.flowdpo import build_pairs as bp
from experiments.flowdpo import dpo_train as dpo
from experiments.flowdpo import m2_eval, topup
from experiments.flowdpo.config import BuildConfig, CurateConfig

M1 = pl.Path(__file__).resolve().parents[1] / "out/m1"


def test_batched_pair_forward_equals_two_single_forwards(tmp_path: pl.Path) -> None:
    dit = tiny_dit()
    dpo.merge_adapter(dit, v5_file(tmp_path))
    mods = model.attach(dit, NAMES, 16, 16, 3)
    gen = torch.Generator().manual_seed(4)
    for m in mods.values():
        m.B.data = torch.randn(m.B.shape, generator=gen) * 0.01
    x = batch()
    losses = dpo.dpo_forward(dit, mods, **x, cfg=CFG_DPO)
    states, mask = x["text"]
    lay = layout(mask, [x["ref_shape"], x["shape"]], dit.cfg)
    for scale, got in ((0.0, (losses.ref_w, losses.ref_l)), (1.0, (losses.pol_w, losses.pol_l))):
        dpo.set_delta(mods, scale)
        for latents, value in zip((x["winner"], x["loser"]), got, strict=True):
            one = dpo.fm_loss(dit, states, lay, x["ref"], latents, x["noise"], x["t"], False)
            assert torch.allclose(one, value, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(losses.pol_w, losses.ref_w)


def items(n: int = 4) -> list[dpo.Item]:
    torch.manual_seed(2)
    return [dpo.Item(f"p{i}", f"fox {i}", Image.new("RGB", (64, 64), (40 * i, 90, 90)), torch.randn(24, 64),
                     torch.randn(24, 64), (4, 6)) for i in range(n)]


def fake_encode_batch(enc: object, proc: object, prompts: list, ims: list, ids: tuple) -> tuple:
    mask = slots(4)
    return torch.randn(len(prompts), len(mask), 32), mask


def trainer(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    patch_qm(monkeypatch)
    monkeypatch.setattr(dpo.qm, "to_latents", lambda core, ims: torch.randn(len(ims), 16, 64))
    monkeypatch.setattr(dpo.model, "encode_batch", fake_encode_batch)
    monkeypatch.setattr(dpo.model, "slot_ids", lambda proc: (0, 0))
    dit = tiny_dit()
    v5_state = dpo.merge_adapter(dit, v5_file(tmp_path))
    mods = model.attach(dit, NAMES, 16, 16, 3)
    return type("C", (), dict(dit=dit))(), mods, v5_state


def test_training_writes_one_pair_of_adapters_per_save(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    core, mods, v5_state = trainer(tmp_path, monkeypatch)
    cfg = dc.replace(CFG_DPO, steps=4, save_every=2, eff_batch=2, ref_px=64, warmup=1, grad_checkpoint=True)
    chosen = dpo.choose_checkpointing(core, None, None, mods, items(), cfg)
    assert chosen.grad_checkpoint is False and all(m.B.grad is None for m in mods.values())
    out = tmp_path / "run"
    out.mkdir()
    history = dpo.fit_delta(core, None, None, mods, v5_state, items(), chosen, out)
    assert [h["step"] for h in history] == [1, 2, 3, 4]
    assert all(k in history[-1] for k in ("dpo_acc", "margin", "loss_pol_w", "peak_gib"))
    assert history[-1]["margin"] == pytest.approx(-history[-1]["delta"], abs=1e-6)
    for step in (2, 4):
        assert (out / f"delta_r16_step{step}.safetensors").exists()
        assert (out / f"merged_r48_step{step}.safetensors").exists()
    assert list(m2_eval.checkpoints(out)) == ["m2_s2", "m2_s4"]


def test_training_deadline_saves_the_current_step(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    core, mods, v5_state = trainer(tmp_path, monkeypatch)
    (tmp_path / "deadline").write_text("0")
    monkeypatch.setenv("RENDER_DEADLINE_FILE", str(tmp_path / "deadline"))
    cfg = dc.replace(CFG_DPO, steps=50, save_every=10, eff_batch=2, ref_px=64)
    out = tmp_path / "run"
    out.mkdir()
    assert len(dpo.fit_delta(core, None, None, mods, v5_state, items(), cfg, out)) == 1
    assert (out / "merged_r48_step1.safetensors").exists()


def pair(i: int, **kw: object) -> dict:
    return dict(pair_id=f"p{i}", source="k1", loser_kind="v5", keep=True, winner=score(), loser=score()) | kw


def test_train_filter_drops_face_contrast_rejects_and_better_captioned_losers() -> None:
    rows = [pair(0), pair(1, loser_kind="face_contrast"), pair(2, keep=False),
            pair(3, loser=score(siglip_t=0.195)), pair(4, loser=score(clip_t=0.301)),
            pair(5, loser=score(siglip_t=0.19, clip_t=0.299))]
    assert [r["pair_id"] for r in topup.train_rows(rows)] == ["p0", "p5"]


@pytest.mark.skipif(not (M1 / "m1_winners_scored.jsonl").exists(), reason="no local m1 outputs")
def test_topup_selects_the_102_cut_k1_winners_of_the_real_m1_run() -> None:
    pool = topup.read_rows(M1 / "m1_winners_scored.jsonl")
    rows = topup.topup_rows(pool, json.loads((M1 / "m1_candidates.json").read_text())["candidates"])
    assert len(rows) == topup.N_TOPUP == 102 and {r["source"] for r in rows} == {"k1"}
    job = topup.render_jobs(rows)[0]
    assert job["loser_path"] == f"images/loser_{job['pair_id']}.png" and "winner" not in job
    assert {"seed", "render_size", "train_size", "caption", "ref_path", "winner_path"} <= set(job)
    config = json.loads((M1 / "config.json").read_text())
    assert topup.same_gates(config["curate"], CurateConfig())
    assert len(topup.train_rows(topup.read_rows(M1 / "m1_all_scored.jsonl"))) == 272


def test_topup_runs_end_to_end_with_fake_models(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import chameleon.v5.judges

    out = tmp_path / "m1"
    (out / "images").mkdir(parents=True)
    files = {}
    for k in ("r0", "t0", "r1", "t1"):
        files[k] = str(tmp_path / f"{k}.png")
        Image.new("RGB", (64, 64), (200, 20, 0)).save(files[k])
    lora = tmp_path / "v5.safetensors"
    lora.write_bytes(b"x")
    winner = score(oneig=1.0, csd=1.0, clip_t=0.9, face_margin=None)  # the fake loser scores high on clip-t
    pool = [dict(pair_id=f"r{i}__t{i}", source="k1", caption=f"fox {i}", seed=i, render_size=[64, 64], ref=f"r{i}",
                 target=f"t{i}", ref_path=f"images/r{i}.png", winner_path=f"images/t{i}.png", winner=winner,
                 rejects=[]) for i in range(2)]
    topup.write_rows(out / "m1_winners_scored.jsonl", pool)
    (out / "m1_candidates.json").write_text(json.dumps(dict(candidates=["r0__t0"])))
    old = dict(pool[0], loser_kind="v5", keep=True, loser=score())
    topup.write_rows(out / "m1_all_scored.jsonl", [old])
    (out / "config.json").write_text(json.dumps(dict(curate=dc.asdict(CurateConfig()),
                                                     lora_sha256=hashlib.sha256(b"x").hexdigest())))
    dit = tiny_dit(torch.bfloat16)
    model.attach(dit, NAMES, 32, 32, 0)
    done: cf.Future = cf.Future()
    done.set_result(str(lora))
    monkeypatch.setattr(topup, "N_TOPUP", 1)
    monkeypatch.setattr(bp, "pin_base", lambda cfg: None)
    monkeypatch.setattr(bp, "prefetch_base", lambda cfg: done)
    monkeypatch.setattr(bp, "fetch", lambda rows: files)
    monkeypatch.setattr(bp, "versions", dict)
    monkeypatch.setattr(bp, "SigLip", FakeSigLip)
    monkeypatch.setattr(bp, "Faces", lambda: lambda im: [])
    monkeypatch.setattr(chameleon.v5.judges, "Judges", FakeJudges)
    monkeypatch.setattr(topup.infer, "load", lambda path: infer.Models(type("C", (), dict(dit=dit))(), None, None))
    monkeypatch.setattr(topup.infer, "sample", lambda m, p, ims, seed, size, steps: Image.new("RGB", size, (0, 20, 200)))
    monkeypatch.setattr(topup.qm, "snapshot", lambda *a: pl.Path(BuildConfig.base_rev))
    monkeypatch.setattr(topup.qm, "DEV", "cpu")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    summary = topup.run(out, False)
    assert summary["topup"] == dict(rendered=1, kept=1, train=1) and summary["train_total"] == 2
    assert [r["pair_id"] for r in dpo.load_rows(out, topup.TRAIN_FILE)] == ["r0__t0", "r1__t1"]
    assert (out / "images/r1.png").exists() and (out / "images/loser_r1__t1.png").exists()
    assert topup.read_rows(out / "m1_all_scored.jsonl") == [old]  # m1's own file is untouched


def test_best_checkpoint_rule() -> None:
    def means(oneig: float, leak: float, clip: float = 0.24) -> dict:
        return dict(oneig=oneig, csd=oneig, dino_leakage=leak, clip_t=clip)

    base = means(0.54, 0.097)
    assert m2_eval.pick_best(dict(v5_s800=base, a=means(0.6, 0.1), b=means(0.7, 0.15), c=means(0.65, 0.09, 0.2))) == "a"
    assert m2_eval.pick_best(dict(v5_s800=base, a=means(0.6, 0.2), b=means(0.61, 0.12))) == "b"


def test_eval_runs_end_to_end_with_fake_models(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_qm(monkeypatch)
    red = Image.new("RGB", (32, 32), (200, 20, 20))
    cases = [benchmark.Case(f"s{i}", i, f"locked {i}", "r", "f") for i in range(12)]
    monkeypatch.setattr(benchmark, "locked_cases", lambda: cases)
    monkeypatch.setattr(benchmark, "locked_refs", lambda c: {x.style: red for x in c})
    monkeypatch.setattr(benchmark, "handpicked_refs", lambda: {f"h{n:02d}": red for n in range(1, 15)})
    calls = []

    def render(m: object, prompt: str, ims: list, seed: int, size: tuple, steps: int) -> Image.Image:
        calls.append(prompt)
        return Image.new("RGB", (32, 32), (20, 200, 90))

    monkeypatch.setattr(infer, "sample", render)
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    red.save(base_dir / "base_00.png")
    (base_dir / "index.json").write_text(json.dumps([dict(file="base_00.png", caption="locked 0", seed=0,
                                                          box=[0, 0, 8, 8])]))
    dit = tiny_dit()
    lora = v5_file(tmp_path)
    out = tmp_path / "eval"
    summary = m2_eval.run(infer.Models(type("C", (), dict(dit=dit))(), None, None), FakeJudges(),
                          lambda im: [(0, 0, 8, 8)], dict(v5_s800=lora, m2_s100=lora), base_dir, out)
    assert summary["best"] == "m2_s100"
    full = summary["arms"]["m2_s100"]["means"]
    assert full["locked12"]["n"] == 12 and full["handpicked"]["n"] == 56 and full["h03"]["n"] == 2
    assert summary["arms"]["m2_s100"]["face"]["n"] == 12 + 14 + 2
    assert summary["arms"]["v5_s800"]["means"]["locked12"]["n"] == 12 and summary["published_v5"]["face"]["n"] == 17
    assert not any(isinstance(m, model.LoraLinear) for m in dit.modules())
    assert len(list((out / "renders/m2_s100").glob("*.png"))) == 70
    assert len(calls) == 14 + 28 + 42 + 12  # base faces (one reused), the checkpoint, its other prompts, v5 locked12


def test_real_stored_base_renders_cover_the_face_prompts() -> None:
    folder = pl.Path(__file__).resolve().parents[3] / "runs/qwen_v5/eval/base"
    if not (folder / "index.json").exists():
        pytest.skip("no local v5 eval")
    ims, boxes = m2_eval.stored_base(folder)
    assert len(ims) == len(boxes) == len(json.loads((folder / "index.json").read_text()))
    wanted = {(p, benchmark.HP_SEED) for k, p in benchmark.HP_PROMPTS if k == "woman"}
    wanted |= {(p, benchmark.HP_SEED) for _, p in benchmark.H03_PROMPTS}
    assert wanted <= set(ims)
