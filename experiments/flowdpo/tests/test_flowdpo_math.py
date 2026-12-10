"""cpu checks of the flow-dpo experiment: exact rank-48 export, loss and gradient signs, selectors, curation gates."""
from __future__ import annotations

import collections
import dataclasses as dc
import json
import math
import pathlib as pl
import random
import sys

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

ROOT = pl.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests")]

from v5_fakes import CFG, slots, tiny_dit  # noqa: E402

from chameleon.qport.dit import layout  # noqa: E402
from chameleon.v5 import model  # noqa: E402
from experiments.flowdpo import build_pairs as bp  # noqa: E402
from experiments.flowdpo import curate, report  # noqa: E402
from experiments.flowdpo import dpo_train as dpo  # noqa: E402
from experiments.flowdpo.config import CurateConfig, DpoTrainConfig, SelectConfig  # noqa: E402
from experiments.flowdpo.select import HANDPICKED_IDS, eligible, load_pool, load_selection, select_pairs  # noqa: E402

NAMES = model.lora_names(32)
CFG_DPO = DpoTrainConfig(grad_checkpoint=False)
REF, TGT = (4, 4), (4, 6)


def v5_file(tmp_path: pl.Path, seed: int = 5, dtype: torch.dtype = torch.float32) -> pl.Path:
    """A rank-32 adapter with random non-zero factors, saved like the release file."""
    from safetensors.torch import save_file

    mods = model.attach(tiny_dit(), NAMES, 32, 32, seed)
    gen = torch.Generator().manual_seed(seed)
    for m in mods.values():
        m.B.data = torch.randn(m.B.shape, generator=gen) * 0.01
    path = tmp_path / "v5.safetensors"
    save_file(model.lora_state(mods, dtype), str(path))
    return path


def random_delta(mods: dict, seed: int = 9) -> None:
    gen = torch.Generator().manual_seed(seed)
    for m in mods.values():
        m.B.data = torch.randn(m.B.shape, generator=gen) * 0.01


def batch(dtype: torch.dtype = torch.float32) -> dict:
    torch.manual_seed(1)
    mask = slots(4)
    return dict(text=(torch.randn(1, len(mask), 32, dtype=dtype), mask), ref=torch.randn(1, 16, 64),
                winner=torch.randn(1, 24, 64), loser=torch.randn(1, 24, 64), noise=torch.randn(1, 24, 64),
                t=torch.tensor([0.6]).view(1, 1, 1), ref_shape=REF, shape=TGT)


def forward(dit: nn.Module, inputs: dict) -> torch.Tensor:
    states, mask = inputs["text"]
    lat = torch.cat([inputs["ref"], inputs["winner"]], dim=1).to(states.dtype)
    with torch.no_grad():
        return dit.prefill(lat, states, torch.tensor([0.6], dtype=states.dtype), layout(mask, [REF, TGT], CFG))[0].float()


def test_merged_rank48_equals_v5_plus_delta(tmp_path: pl.Path) -> None:
    path = v5_file(tmp_path)
    dit = tiny_dit()
    v5_state = dpo.merge_adapter(dit, path)
    mods = model.attach(dit, NAMES, 16, 16, 3)
    random_delta(mods)
    dpo.export(mods, v5_state, CFG_DPO, tmp_path)
    want = forward(dit, batch())

    merged = tiny_dit()
    loaded = model.load_adapter(merged, tmp_path / dpo.MERGED_FILE)
    assert len(loaded) == len(NAMES) and all(m.A.shape[0] == 48 and m.scale == 1.0 for m in loaded.values())
    got = forward(merged, batch())
    assert float((got - want).abs().max()) < 1e-5

    # and the delta is not a no-op, so the comparison above means something
    model.detach(merged, loaded)
    model.load_adapter(merged, path)
    assert float((forward(merged, batch()) - want).abs().max()) > 1e-3
    from safetensors.torch import load_file

    delta = load_file(str(tmp_path / dpo.DELTA_FILE))
    assert delta["transformer.txt_in.in_layer.lora_A.weight"].shape[0] == 16


def test_bf16_merge_drift_is_small(tmp_path: pl.Path) -> None:
    """The reference policy is v5 merged in bf16, not v5 applied at run time; measure the difference."""
    path = v5_file(tmp_path, dtype=torch.bfloat16)
    applied, merged = tiny_dit(torch.bfloat16), tiny_dit(torch.bfloat16)
    model.load_adapter(applied, path)
    dpo.merge_adapter(merged, path)
    a, b = forward(applied, batch(torch.bfloat16)), forward(merged, batch(torch.bfloat16))
    drift = float((a - b).norm() / a.norm())
    print(f"bf16 merge drift (relative l2): {drift:.4f}")
    assert drift < 0.05


def test_loss_value_gradients_and_sft_anchor() -> None:
    def run(pw: float, pl_: float, rw: float = 0.5, rl: float = 0.5, sft: float = 0.05, beta: float = 200.0):
        a = torch.tensor([pw], requires_grad=True)
        b = torch.tensor([pl_], requires_grad=True)
        loss, delta = dpo.flow_dpo_loss(dpo.Losses(a, b, torch.tensor([rw]), torch.tensor([rl])), beta, sft)
        loss.sum().backward()
        return float(loss), float(delta), float(a.grad), float(b.grad)

    loss, delta, gw, gl = run(0.5, 0.5)
    assert delta == 0 and loss == pytest.approx(math.log(2) + 0.05 * 0.5, rel=1e-6)
    assert gw == pytest.approx(200 / 4 + 0.05) and gl == pytest.approx(-200 / 4)  # winner loss down, loser loss up
    better, worse = run(0.45, 0.55), run(0.55, 0.45)
    assert better[1] < 0 < worse[1] and better[0] < loss < worse[0]
    # far past the margin only the anchor still pulls the winner, so both velocities cannot degrade together
    _, _, gw, gl = run(0.1, 0.9)
    assert gw == pytest.approx(0.05, abs=1e-6) and gl == pytest.approx(0.0, abs=1e-6)
    assert math.isfinite(run(100.0, 0.0)[0])


def step_grads(checkpointed: bool, tmp_path: pl.Path) -> tuple[dpo.Losses, dict]:
    cfg = dc.replace(CFG_DPO, grad_checkpoint=checkpointed)
    dit = tiny_dit()
    dpo.merge_adapter(dit, v5_file(tmp_path))
    mods = model.attach(dit, NAMES, 16, 16, 3)
    losses = dpo.dpo_forward(dit, mods, **batch(), cfg=cfg)
    dpo.flow_dpo_loss(losses, cfg.beta, cfg.sft_weight)[0].sum().backward()
    assert all(p.grad is None for p in dit.parameters() if not p.requires_grad)
    return losses, {k: m.B.grad.clone() for k, m in mods.items()}


def test_zero_delta_matches_reference_and_checkpointing(tmp_path: pl.Path) -> None:
    losses, plain = step_grads(False, tmp_path)
    assert torch.equal(losses.pol_w, losses.ref_w) and torch.equal(losses.pol_l, losses.ref_l)
    assert losses.pol_w.dtype == torch.float32
    assert all(float(g.norm()) > 0 for g in plain.values())
    _, ckpt = step_grads(True, tmp_path)
    assert all(torch.allclose(plain[k], ckpt[k], rtol=1e-4, atol=1e-7) for k in plain)


def test_optimizer_steps_move_the_preference(tmp_path: pl.Path) -> None:
    dit = tiny_dit()
    dpo.merge_adapter(dit, v5_file(tmp_path))
    mods = model.attach(dit, NAMES, 16, 16, 3)
    frozen = {n: p.detach().clone() for n, p in dit.named_parameters() if not n.endswith((".A", ".B"))}
    opt = torch.optim.AdamW([p for m in mods.values() for p in (m.A, m.B)], lr=1e-4, weight_decay=0.0)
    seen = []
    for _ in range(4):
        losses = dpo.dpo_forward(dit, mods, **batch(), cfg=CFG_DPO)
        loss, delta = dpo.flow_dpo_loss(losses, CFG_DPO.beta, CFG_DPO.sft_weight)
        seen.append(float(delta))
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
    assert seen[0] == 0 and seen[-1] < 0
    assert all(torch.equal(p, frozen[n]) for n, p in dit.named_parameters() if n in frozen)


def test_schedule_is_deterministic_and_bucketed() -> None:
    cfg = dc.replace(CFG_DPO, steps=5, eff_batch=8, micro_bs=2)
    shapes = [(4, 4), (4, 6)] * 6
    plan = dpo.schedule(shapes, cfg)
    assert plan == dpo.schedule(shapes, cfg) and len(plan) == 5
    assert all(sum(map(len, s)) == 8 and all(len({shapes[i] for i in mb}) == 1 for mb in s) for s in plan)


def fake_set() -> tuple[list[dict], dict, dict]:
    rng = random.Random(0)
    pairs, images, caps = [], {}, {}
    for source in ("mj", "wikiart", "comix", "oldbook", "k1"):
        for u in range(10):
            for k in range(3):
                ref, tgt = f"{source}_{u}_{k}r", f"{source}_{u}_{k}t"
                for i in (ref, tgt):
                    images[i] = dict(id=i, figure=rng.random() < 0.6, woman=u < 4, close=u < 4)
                pairs.append(dict(style=f"{source}_{u}", ref=ref, target=tgt, source=source, family=source))
                caps[tgt] = {"caption": f"thing {u} {k}"}
    return pairs, images, caps


def test_selector_is_deterministic_stratified_and_disjoint() -> None:
    pairs, images, caps = fake_set()
    cfg = SelectConfig()
    caps["mj_0_0t"] = {"caption": " "}
    held = {"wikiart_1", "comix_2_0r", "h03"}
    kept = {(p["ref"], p["target"]) for p in pairs if p["ref"] != "oldbook_3_1r"}
    pool = eligible(pairs, caps, kept, {"oldbook_5"}, held)
    assert not any({p["style"], p["ref"], p["target"]} & held for p in pool)
    assert not any(p["target"] == "mj_0_0t" or p["ref"] == "oldbook_3_1r" or p["style"] == "oldbook_5" for p in pool)
    got = select_pairs(pool, images, cfg)
    assert got == select_pairs(list(reversed(pool)), images, cfg)
    assert collections.Counter(p["source"] for p in got) == {s: 6 for s in cfg.sources}
    assert len({p["style"] for p in got}) == 24
    for s in cfg.sources:
        mine = [p for p in got if p["source"] == s]
        assert sum(images[p["target"]]["woman"] and images[p["target"]]["close"] for p in mine) >= 3
    assert got != select_pairs(pool, images, dc.replace(cfg, seed=1))


@pytest.mark.skipif(not pl.Path(SelectConfig.manifest).exists(), reason="no local v5 dataset")
def test_selector_on_the_release_manifest() -> None:
    rows, images, info = load_selection(SelectConfig())
    assert info["pairs"] == 945 and info["eligible"] == 786
    assert collections.Counter(r["source"] for r in rows) == {"mj": 6, "wikiart": 6, "comix": 6, "oldbook": 6}
    assert len({r["style"] for r in rows}) == 24 and all(r["caption"] for r in rows)
    assert not {x for r in rows for x in (r["style"], r["ref"], r["target"])} & HANDPICKED_IDS
    assert rows == load_selection(SelectConfig())[0]


@pytest.mark.skipif(not pl.Path(SelectConfig.manifest).exists(), reason="no local v5 dataset")
def test_m1_pool_never_holds_a_private_source() -> None:
    rows, images, info = load_pool(SelectConfig(), CurateConfig())
    assert info["eligible"] == 786 and info["excluded_private"] == 138 and info["pool"] == len(rows) == 648
    assert {r["source"] for r in rows} == {"mj", "comix", "oldbook", "wikiart", "k1"}
    assert not {r[k] for r in rows for k in ("ref_repo", "target_repo")} & {"tensorkelechi/chameleon-private-eval"}
    assert not any(images[r[k]]["source"] == "moodboard" for r in rows for k in ("ref", "target"))
    assert len({r["pair_id"] for r in rows}) == len(rows)


CUR = CurateConfig()


def score(**kw: float | None) -> dict:
    """A coherent winner-like score, with overrides."""
    return dict(oneig=0.7, csd=0.7, dino=0.3, clip_t=0.25, siglip_t=0.15, face_margin=0.05, sharpness=1000.0) | kw


def test_winner_coherence_bounds() -> None:
    assert curate.incoherent(score(oneig=0.6, csd=0.6, siglip_t=0.08, dino=0.65), CUR) == []
    assert curate.incoherent(score(oneig=0.59, csd=0.6), CUR) == ["winner_style_low"]
    assert curate.incoherent(score(siglip_t=0.079), CUR) == ["winner_prompt_low"]
    assert curate.incoherent(score(dino=0.66), CUR) == ["winner_copies_ref"]
    assert curate.incoherent(score() | {"held_csd": 0.71}, CUR) == ["near_held_out"]


def test_keep_gate() -> None:
    w = score()
    same = score()
    assert curate.keep(w, same, CUR) == (False, ["no_clear_signal"])
    # a better-styled loser is never punished, whatever else says; exactly +0.02 is still allowed
    assert curate.keep(w, score(oneig=0.73, csd=0.73, dino=0.9, siglip_t=0.0), CUR) == (False, ["loser_style_better"])
    assert curate.keep(w, score(oneig=0.72, csd=0.72, dino=0.5), CUR)[0] is True
    assert curate.keep(w, score(oneig=0.62, csd=0.62), CUR) == (True, ["style"])  # gap 0.08 up to float noise
    assert curate.keep(w, score(oneig=0.63, csd=0.63), CUR)[0] is False
    assert curate.keep(w, score(face_margin=0.02), CUR) == (True, ["face"])
    assert curate.keep(w, score(face_margin=None), CUR)[0] is False
    assert curate.keep(score(face_margin=0.02), score(face_margin=-0.05), CUR)[0] is False  # winner face not stylized
    assert curate.keep(w, score(dino=0.38), CUR) == (True, ["leak"])
    # between -0.02 and the floor: loser slightly better in style blocks the side signals
    assert curate.keep(w, score(oneig=0.719, csd=0.719, dino=0.38), CUR)[0] is True
    assert curate.keep(w, score(oneig=0.73, csd=0.73, dino=0.38), CUR)[0] is False
    assert curate.keep(score(oneig=0.4, csd=0.4), score(oneig=0.2, csd=0.2), CUR) == (False, ["winner_style_low"])


def test_collapse_signals_and_laplacian() -> None:
    rng = np.random.default_rng(0)
    noisy = Image.fromarray((rng.random((600, 400)) * 255).astype(np.uint8))
    blurry = noisy.resize((20, 30)).resize((400, 600))
    flat = Image.new("RGB", (400, 600), (128, 128, 128))
    assert curate.sharpness(flat) == 0 and curate.sharpness(blurry) < 0.35 * curate.sharpness(noisy)
    w = score(sharpness=curate.sharpness(noisy))
    assert curate.collapse(w, w, CUR) == []
    assert curate.collapse(w, w | {"sharpness": curate.sharpness(blurry)}, CUR) == ["blur"]
    assert curate.collapse(w, w | {"siglip_t": 0.11}, CUR) == ["siglip_drop"]
    assert curate.collapse(w, w | {"clip_t": 0.20}, CUR) == ["clip_drop"]
    assert curate.collapse(w, w | {"siglip_t": 0.12, "clip_t": 0.21}, CUR) == []
    assert curate.keep(w, w | {"clip_t": 0.19}, CUR) == (True, ["collapse"])


def fake_row(i: int, source: str, unit: str, woman: bool = False) -> dict:
    return dict(pair_id=f"p{i}", style=unit, source=source, target=f"t{i}", woman=woman, close=woman)


def test_candidate_order_face_slice_and_jobs() -> None:
    cfg = dc.replace(CUR, max_pairs=5, face_slice=2)
    rows = [fake_row(0, "k1", "a"), fake_row(1, "oldbook", "b"), fake_row(2, "mj", "c"), fake_row(3, "mj", "c"),
            fake_row(4, "comix", "d"), fake_row(5, "mj", "e"), fake_row(6, "wikiart", "f", woman=True)]
    winners = {r["pair_id"]: score(face_margin=None) for r in rows}
    winners["p3"] = score(oneig=0.9, csd=0.9, face_margin=0.04)
    winners["p5"] = score(oneig=0.5, csd=0.5)  # incoherent
    winners["p6"] = score(face_margin=0.026)  # woman close-up: the lower floor applies
    cands = curate.candidates(rows, winners, cfg)
    # tier 0 first (the second pair of unit c after every unit gave one), then tier 1; the cap drops k1
    assert [r["pair_id"] for r in cands] == ["p3", "p4", "p2", "p1", "p6"]
    face = curate.face_slice(cands, winners, cfg)
    assert face == ["p3", "p6"]
    assert not curate.is_portrait(fake_row(9, "mj", "z"), score(face_margin=0.026), cfg)
    jobs = curate.jobs(cands, face, 0.25)
    assert [j["pair_id"] for j in jobs] == ["p3", "p3__fc", "p4", "p2", "p1", "p6", "p6__fc"]
    fc = jobs[1]
    assert fc["loser_kind"] == "face_contrast" and fc["lora_scale"] == 0.25 and fc["winner_id"] == "p3"
    assert len({j["loser_path"] for j in jobs}) == len(jobs)


def test_probe_scale_choice() -> None:
    w = score(face_margin=0.06)

    def probes(zero: dict) -> list[dict]:
        return [dict(scale=0.0, winner=w, loser=score(face_margin=-0.03) | zero),
                dict(scale=0.25, winner=w, loser=score(face_margin=-0.01))]

    assert curate.pick_scale(probes({}), (0.0, 0.25), CUR) == 0.0
    for bad in ({"face_margin": None}, {"face_margin": 0.05}, {"siglip_t": 0.02}, {"dino": 0.9}):
        assert curate.pick_scale(probes(bad), (0.0, 0.25), CUR) == 0.25


def rows_for_trainer() -> list[dict]:
    return [dict(pair_id="a", keep=True, loser_kind="v5"), dict(pair_id="a__fc", keep=True, loser_kind="face_contrast"),
            dict(pair_id="b", keep=False, loser_kind="v5")]


def test_trainer_loads_only_curated_rows(tmp_path: pl.Path) -> None:
    def write(name: str, rows: list[dict]) -> None:
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))

    write("m1_curated.jsonl", rows_for_trainer()[:2])
    write("m1_all_scored.jsonl", rows_for_trainer())
    write("pilot_pairs.jsonl", [dict(pair_id="a")])
    assert [r["pair_id"] for r in dpo.load_rows(tmp_path)] == ["a", "a__fc"]
    assert dpo.loser_kinds(dpo.load_rows(tmp_path)) == {"face_contrast": 1, "v5": 1}
    for name in ("m1_all_scored.jsonl", "pilot_pairs.jsonl"):
        with pytest.raises(ValueError, match="not curated"):
            dpo.load_rows(tmp_path, name)
    assert len(dpo.load_rows(tmp_path, "m1_all_scored.jsonl", allow_unfiltered=True)) == 3
    write("m1_curated.jsonl", [])
    with pytest.raises(ValueError, match="no pairs"):
        dpo.load_rows(tmp_path)


def test_render_size() -> None:
    for train in ((768, 768), (320, 480), (672, 896), (1088, 544)):
        w, h = bp.render_size(train, 768)
        assert w % 32 == 0 and h % 32 == 0 and abs(w * h / 768**2 - 1) < 0.05
        assert abs((w / h) / (train[0] / train[1]) - 1) < 0.06


def test_curated_outputs_and_recurate(tmp_path: pl.Path) -> None:
    (tmp_path / "images").mkdir()
    Image.new("RGB", (64, 96), (200, 10, 10)).save(tmp_path / "images/a.png")
    base = dict(source="mj", style="u", caption="a fox", render_size=[640, 928], ref_path="images/a.png",
                winner_path="images/a.png", loser_path="images/a.png", loser_kind="v5")
    winner = score(face_margin=None)
    scored = bp.curate_rows([base | dict(pair_id="a", winner_id="a", winner=winner, loser=score(oneig=0.4, csd=0.4)),
                             base | dict(pair_id="b", winner_id="b", winner=winner, loser=winner)], CUR)
    assert [r["keep"] for r in scored] == [True, False]
    pool = [base | dict(pair_id=i, rejects=[]) for i in ("a", "b")]
    info = dict(eligible_by_source={"mj": 2}, excluded_private=0)
    funnel = report.funnel(info, pool, pool, [], scored)
    assert funnel["kept"] == {"mj": 1} and funnel["totals"] == dict(candidates=2, rendered=2, kept=1)
    summary = bp.write_outputs(scored, dict(funnel=funnel, checks={}, timing={}), tmp_path)
    assert summary["kept"]["oneig"] == dict(winner=0.7, loser=0.4, delta=0.3, n=1)
    assert summary["kept"]["face_margin"]["n"] == 0
    assert (tmp_path / "m1_kept_grid.jpg").exists() and (tmp_path / "m1_rejected_grid.jpg").exists()
    assert [r["pair_id"] for r in dpo.load_rows(tmp_path)] == ["a"]
    (tmp_path / "m1_winners_scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool))
    (tmp_path / "m1_candidates.json").write_text(json.dumps(dict(candidates=["a", "b"], face_slice=[])))
    (tmp_path / "config.json").write_text(json.dumps(dict(selection=info)))
    assert bp.recurate(CUR, tmp_path)["funnel"] == funnel


def test_stratify_takes_every_group_and_its_extremes() -> None:
    rows = [dict(pair_id=f"{g}{i}", g=g) for g, n in (("a", 20), ("b", 2), ("c", 9)) for i in range(n)]
    got = report.stratify(rows, lambda r: r["g"], 12)
    ids = {r["pair_id"] for r in got}
    assert len(got) == len(ids) == 12 and {r["g"] for r in got} == {"a", "b", "c"}
    assert {"a0", "b0", "b1", "c0"} <= ids


class FakeJudges:
    """Style embeddings are the image's mean colour, so a picture in the reference colour scores 1; dino never copies."""

    def embed(self, name: str, ims: list, bs: int = 8) -> torch.Tensor:
        if name.startswith("dino"):
            return torch.eye(len(ims))
        x = torch.tensor([np.asarray(im.convert("RGB"), dtype=np.float32).mean((0, 1)).tolist() for im in ims])
        return torch.nn.functional.normalize(x + 1e-3, dim=-1)

    def text(self, prompts: list) -> torch.Tensor:
        return torch.nn.functional.normalize(torch.ones(len(prompts), 3), dim=-1)


class FakeSigLip:
    """A caption matches the images whose blue channel carries the same pair number."""

    def __init__(self, *a: object) -> None:
        pass

    def prompt_score(self, im: Image.Image, caption: str) -> float:
        blue = float(np.asarray(im)[..., 2].mean())
        return 0.15 if blue > 60 or round(blue / 20) == int(caption.split()[-1]) else 0.0

    def face_stylization_margin(self, im: Image.Image) -> float:
        return 0.05 if np.asarray(im)[..., 0].mean() > 100 else -0.04


def test_build_runs_end_to_end_with_fake_models(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The three stages wired together; only the networks are fake."""
    import concurrent.futures as cf

    import chameleon.v5.judges

    files, images, rows = {}, {}, []
    for i, source in enumerate(("mj", "comix", "k1")):
        for k in (f"r{i}", f"t{i}"):
            files[k] = str(tmp_path / f"{k}.png")
            Image.new("RGB", (216, 328), (200, 20, 20 * i)).save(files[k])
            images[k] = dict(width=216, height=328, part="b")
        rows.append(dict(pair_id=f"r{i}__t{i}", style=f"u{i}", source=source, family=source, ref=f"r{i}", target=f"t{i}",
                         caption=f"fox {i}", woman=i == 0, close=i == 0, figure=True))
    dit = tiny_dit(torch.bfloat16)
    model.attach(dit, NAMES, 32, 32, 0)
    fake = bp.infer.Models(type("C", (), dict(dit=dit))(), None, None)
    lora = tmp_path / "v5.safetensors"
    lora.write_bytes(b"x")
    done: cf.Future = cf.Future()
    done.set_result(str(lora))
    seen = []

    def render(m: object, prompt: str, ims: list, seed: int, size: tuple, steps: int) -> Image.Image:
        scale = next(x for x in dit.modules() if isinstance(x, model.LoraLinear)).scale
        seen.append(scale)
        return Image.new("RGB", size, (20, 200, 90) if scale == 1.0 else (20, 150, 90))

    monkeypatch.setattr(chameleon.v5.judges, "Judges", FakeJudges)
    monkeypatch.setattr(bp, "SigLip", FakeSigLip)
    monkeypatch.setattr(bp, "Faces", lambda: lambda im: [(0, 0, 8, 8)])
    monkeypatch.setattr(bp, "pin_base", lambda cfg: None)
    monkeypatch.setattr(bp.benchmark, "locked_cases", lambda: [])
    monkeypatch.setattr(bp.benchmark, "held_refs", lambda: dict(h=Image.new("RGB", (8, 8), (0, 0, 255))))
    monkeypatch.setattr(bp, "load_pool", lambda *a: (rows, images, dict(eligible_by_source=dict(mj=1, comix=1, k1=1),
                                                                        excluded_private=0)))
    monkeypatch.setattr(bp, "versions", dict)
    monkeypatch.setattr(bp, "prefetch_base", lambda cfg: done)
    monkeypatch.setattr(bp, "fetch", lambda rows: files)
    monkeypatch.setattr(bp.infer, "load", lambda path: fake)
    monkeypatch.setattr(bp.infer, "sample", render)
    monkeypatch.setattr(bp.qm, "snapshot", lambda *a: pl.Path(bp.BuildConfig.base_rev))
    monkeypatch.setattr(bp.qm, "DEV", "cpu")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    out = tmp_path / "out"
    summary = bp.build(SelectConfig(), bp.BuildConfig(), CUR, out, False)
    assert summary["funnel"]["totals"] == dict(candidates=3, rendered=6, kept=6)
    assert summary["funnel"]["kept_face_contrast"] == dict(comix=1, k1=1, mj=1)
    assert set(seen) == {0.0, 0.25, 1.0} and summary["timing"]["face_scale"] == 0.0
    assert all(m.scale == 1.0 for m in dit.modules() if isinstance(m, model.LoraLinear))
    assert len(dpo.load_rows(out)) == 6 and (out / "m1_kept_grid.jpg").exists()
    assert bp.recurate(CUR, out)["funnel"] == summary["funnel"]
