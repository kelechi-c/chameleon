"""cpu checks of taste-dpo with the tiny fake dit: batched forward parity, subject balance, loss signs and gradients,
caption hygiene and the published manifest."""
from __future__ import annotations

import collections
import dataclasses as dc
import pathlib as pl
import random
import re
import sys

import pytest
import torch
from PIL import Image
from torch import Tensor

ROOT = pl.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests")]

from v5_fakes import tiny_dit  # noqa: E402

from chameleon.qport import model as qm  # noqa: E402
from chameleon.qport.dit import layout  # noqa: E402
from chameleon.v5 import model  # noqa: E402
from experiments.flowdpo.dpo_train import Losses, flow_dpo_loss, set_delta  # noqa: E402
from experiments.tastedpo import caption, eval_taste  # noqa: E402
from experiments.tastedpo import train_taste_dpo as taste  # noqa: E402
from experiments.tastedpo import train_taste_sft as sft  # noqa: E402
from experiments.tastedpo.common import MANIFEST, OUT, balanced_weights, bucket, load_manifest, pull  # noqa: E402
from experiments.tastedpo.config import (DPO_ADAPTER, HF_REPO, SFT_ADAPTER, EvalConfig,  # noqa: E402
                                          TasteDpoConfig, TasteSftConfig)
from experiments.tastedpo.forward import context, pad_states, t2i_velocity  # noqa: E402

SHAPE = (4, 6)
CFG = TasteDpoConfig(grad_checkpoint=False)
COUNTS = dict(portraits=57, figures=72, landscapes=58, architecture=44, animals=46, still=54, graphic=72)


def trained_dit() -> tuple:
    """Tiny dit with a rank-16 delta whose B is non-zero."""
    dit = tiny_dit()
    mods = model.attach(dit, model.lora_names(32), 16, 16, 3)
    gen = torch.Generator().manual_seed(4)
    for m in mods.values():
        m.B.data = torch.randn(m.B.shape, generator=gen) * 0.01
    return dit, mods


def pairs(lengths: list[int]) -> list[taste.Pair]:
    torch.manual_seed(1)
    return [taste.Pair(f"p{i}", "g", torch.randn(1, n, 32), torch.randn(24, 64), torch.randn(24, 64), SHAPE)
            for i, n in enumerate(lengths)]


def single(dit, x: Tensor, states: Tensor, sigma: Tensor) -> Tensor:
    rope, keys = context([states.shape[1]], states.shape[1], SHAPE, dit.cfg, "cpu")
    return t2i_velocity(dit, x, states, rope, keys, sigma)


@torch.no_grad()
def test_forward_matches_the_ported_prefill() -> None:
    dit, _ = trained_dit()
    x, states, sigma = torch.randn(1, 24, 64), torch.randn(1, 7, 32), torch.tensor([0.7])
    lay = layout(torch.zeros(7, dtype=torch.bool), [SHAPE], dit.cfg)
    assert torch.allclose(single(dit, x, states, sigma), dit.prefill(x, states, sigma, lay)[0], atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_padded_batch_matches_single_forwards() -> None:
    dit, _ = trained_dit()
    states = [torch.randn(1, n, 32) for n in (5, 11, 8)]
    x, sigma = torch.randn(3, 24, 64), torch.tensor([0.9, 0.5, 0.2])
    text, lengths = pad_states(states)
    rope, keys = context(lengths, 11, SHAPE, dit.cfg, "cpu")
    got = t2i_velocity(dit, x, text, rope, keys, sigma)
    for i, s in enumerate(states):
        assert (got[i] - single(dit, x[i:i + 1], s, sigma[i:i + 1])[0]).abs().max() < 1e-5


@pytest.mark.parametrize("lengths", [[7, 7], [5, 11]])
def test_batched_winner_loser_forward_equals_separate_forwards(lengths: list[int]) -> None:
    dit, mods = trained_dit()
    items = pairs(lengths)
    noise, t = torch.randn(2, 24, 64), torch.tensor([0.8, 0.3])
    got = taste.dpo_forward(t2i_velocity, dit, mods, items, noise, t, CFG)
    with torch.no_grad():
        for scale, w, l in ((0.0, got.ref_w, got.ref_l), (1.0, got.pol_w, got.pol_l)):
            set_delta(mods, scale)
            for j, it in enumerate(items):
                for x0, value in ((it.winner, w[j]), (it.loser, l[j])):
                    xt = torch.lerp(x0[None], noise[j:j + 1], float(t[j]))
                    v = single(dit, xt, it.states, model.level(t[j:j + 1]))
                    assert abs(float((v - (noise[j] - x0)).pow(2).mean()) - float(value)) < 1e-5
    assert (got.pol_w - got.ref_w).abs().max() > 1e-6  # the delta really was on


@pytest.mark.parametrize("checkpointed", [False, True])
def test_zero_delta_agrees_and_gradients_reach_every_adapter(checkpointed: bool) -> None:
    dit = tiny_dit()
    mods = model.attach(dit, model.lora_names(32), 16, 16, 3)
    cfg = dc.replace(CFG, grad_checkpoint=checkpointed)
    losses = taste.dpo_forward(t2i_velocity, dit, mods, pairs([5, 9]), torch.randn(2, 24, 64),
                               torch.tensor([0.8, 0.3]), cfg)
    loss, delta = flow_dpo_loss(losses, cfg.beta, cfg.sft_weight)
    assert delta.abs().max() < 1e-5 and loss.dtype == torch.float32
    loss.sum().backward()  # reference losses come from inference mode
    assert all(float(m.B.grad.norm()) > 0 for m in mods.values())


def test_flow_dpo_loss_sign_gradient_and_sft_anchor() -> None:
    one = torch.tensor([1.0])
    pol_w, pol_l = torch.tensor([1.0], requires_grad=True), torch.tensor([1.0], requires_grad=True)
    loss, delta = flow_dpo_loss(Losses(pol_w, pol_l, one, one), CFG.beta, CFG.sft_weight)
    loss.sum().backward()
    assert float(delta.detach()) == 0.0
    assert pol_w.grad > 0 and pol_l.grad < 0  # descent: fit the winner better, the loser worse
    assert torch.allclose(pol_w.grad + pol_l.grad, torch.tensor([CFG.sft_weight]), atol=1e-4)  # only the anchor is left over
    better = flow_dpo_loss(Losses(one - 0.01, one + 0.01, one, one), CFG.beta, CFG.sft_weight)[0]
    worse = flow_dpo_loss(Losses(one + 0.01, one - 0.01, one, one), CFG.beta, CFG.sft_weight)[0]
    assert better < loss < worse


@pytest.mark.parametrize("micro_bs", [2, 4])
def test_schedule_balances_the_seven_groups(micro_bs: int) -> None:
    groups = [g for g, n in COUNTS.items() for _ in range(n)]
    rng = random.Random(0)
    shapes = [rng.choice([(48, 48), (56, 42), (42, 56), (64, 36)]) for _ in groups]
    plan = taste.schedule(shapes, [rng.randint(20, 80) for _ in groups], groups, CFG, micro_bs)
    assert len(plan) == CFG.steps and all(sum(map(len, step)) == CFG.eff_batch for step in plan)
    for step in plan:
        assert all(len(mb) <= micro_bs and len({shapes[i] for i in mb}) == 1 for mb in step)
    seen = collections.Counter(groups[i] for step in plan for mb in step for i in mb)
    share = CFG.steps * CFG.eff_batch / len(COUNTS)
    assert set(seen) == set(COUNTS) and all(abs(n - share) <= 2 for n in seen.values())


def test_a_resume_with_another_micro_batch_keeps_the_draws_per_step() -> None:
    groups = [g for g, n in COUNTS.items() for _ in range(n)]
    shapes, lengths = [(48, 48)] * len(groups), list(range(len(groups)))
    a, b = (taste.schedule(shapes, lengths, groups, CFG, bs) for bs in (2, 4))
    assert [sorted(i for mb in s for i in mb) for s in a] == [sorted(i for mb in s for i in mb) for s in b]


def test_balanced_weights_and_buckets() -> None:
    groups = ["a"] * 6 + ["b"] * 2
    w = balanced_weights(groups)
    assert sum(w[:6]) == pytest.approx(sum(w[6:])) and sum(w) == pytest.approx(len(groups))
    for size in ((1024, 1024), (1904, 2544), (2688, 1792), (816, 1968), (2944, 1232)):
        bw, bh = bucket(*size)
        assert bw % 32 == 0 and bh % 32 == 0 and 0.9 < bw * bh / 768**2 < 1.1
        assert abs(bw / bh / (size[0] / size[1]) - 1) < 0.2


def test_neutral_caption_hygiene() -> None:
    dirty = "A stunning red fox, softly lit, in a dreamy cinematic painting."
    assert {"stunning", "red", "softly", "dreamy", "cinematic", "painting"} <= set(caption.hits(dirty))
    assert not caption.hits(caption.scrub(dirty))
    assert not caption.hits("close-up of a fox sitting in snow, its head turned left")
    assert all(not caption.hits(p) for _, p in eval_taste.PROMPTS) and len(eval_taste.PROMPTS) == 16
    for word in ("style", "colors", "mood", "lighting", "quality", "camera distance"):
        assert word in caption.INSTRUCTION


def test_manifest_integrity() -> None:
    if not (OUT / MANIFEST).exists():
        pull(HF_REPO, [MANIFEST], OUT)  # public, no token needed
    rows = load_manifest(OUT)
    assert len(rows) == 403
    assert len({r["sha256"] for r in rows}) == len({r["id"] for r in rows}) == 403
    assert all(re.fullmatch(rf"winners/{r['id']}\.(png|jpg|jpeg)", r["hf_path"]) for r in rows)
    assert [r["id"] for r in rows] == [f"taste_{n:04d}" for n in range(1, 404)]
    assert all(min(r["width"], r["height"]) >= 768 for r in rows)
    total = collections.defaultdict(float)
    for r in rows:
        total[r["subject_group"]] += r["sampling_weight"]
    assert len(total) == 7 and all(v == pytest.approx(403 / 7, rel=1e-3) for v in total.values())


def winners(lengths: list[int]) -> list[sft.Winner]:
    torch.manual_seed(1)
    return [sft.Winner(f"w{i}", "g", torch.randn(1, n, 32), torch.randn(24, 64), SHAPE) for i, n in enumerate(lengths)]


@pytest.mark.parametrize("checkpointed", [False, True])
def test_sft_loss_is_the_flow_matching_mse_and_reaches_every_adapter(checkpointed: bool) -> None:
    dit, mods = trained_dit()
    items = winners([5, 11])
    noise, t = torch.randn(2, 24, 64), torch.tensor([0.8, 0.3])
    loss = sft.sft_loss(t2i_velocity, dit, items, noise, t, checkpointed)
    with torch.no_grad():
        for j, it in enumerate(items):
            v = single(dit, torch.lerp(it.latent[None], noise[j:j + 1], float(t[j])), it.states, model.level(t[j:j + 1]))
            assert abs(float((v - (noise[j] - it.latent)).pow(2).mean()) - float(loss[j])) < 1e-5
    loss.sum().backward()
    assert loss.dtype == torch.float32 and all(float(m.B.grad.norm()) > 0 for m in mods.values())


def test_checkpoint_schedules_and_the_two_runs_stay_apart() -> None:
    dpo, plain = TasteDpoConfig(), TasteSftConfig()
    assert dpo.steps == 150 and dpo.save_steps == (25, 50, 75, 100, 150)
    assert plain.steps == 400 and plain.save_steps == (100, 200, 300, 400)
    assert dpo.push_folder == "runs/dpo" and plain.push_folder == "runs/sft" and DPO_ADAPTER != SFT_ADAPTER
    assert (plain.lr, plain.lr_final, plain.rank, plain.alpha, plain.eff_batch, plain.logit_mean) == (
        1e-4, 1e-5, 16, 16, 8, 0.15)
    assert EvalConfig().dpo_steps == dpo.save_steps and EvalConfig().sft_steps == plain.save_steps
    assert not any(s.startswith("taste_dpo") for s in taste.pushed_files(SFT_ADAPTER))


@pytest.mark.parametrize("cfg,adapter", [(TasteDpoConfig(), DPO_ADAPTER), (TasteSftConfig(), SFT_ADAPTER)])
def test_the_real_schedule_exports_and_pushes_every_save_step(cfg, adapter: str, tmp_path: pl.Path,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """the whole step count with a trivial loss in place of the dit."""
    monkeypatch.setattr(qm, "DEV", "cpu")
    pushed: list[tuple[str, str, bool]] = []
    monkeypatch.setattr(taste, "push", lambda repo, folder, patterns, message, path_in_repo="", required=False:
                        pushed.append((message, path_in_repo, required)))
    mods = model.attach(tiny_dit(), model.lora_names(32), 16, 16, 3)

    def micro(items: list, gen: torch.Generator) -> tuple[Tensor, dict[str, Tensor]]:
        return sum(m.B.sum() for m in mods.values()) * torch.ones(len(items)), {}

    taste.fit_lora(micro, winners([5] * 8), mods, cfg, tmp_path, "repo", 4, adapter)
    stem = adapter.removesuffix(".safetensors")
    got = sorted(int(p.stem.rsplit("step", 1)[1]) for p in tmp_path.glob(f"{stem}_step*.safetensors"))
    assert got == list(cfg.save_steps) and (tmp_path / adapter).exists()
    assert pushed == [(f"{cfg.push_folder} step {s}", cfg.push_folder, s == cfg.steps) for s in cfg.save_steps]


@pytest.mark.parametrize("module,cfg", [(taste, TasteDpoConfig()), (sft, TasteSftConfig())])
def test_a_finished_run_reads_its_own_state_and_loads_no_model(module, cfg, tmp_path: pl.Path,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def hub(repo: str, patterns: list[str], dest: pl.Path) -> pl.Path:
        asked.extend(patterns)
        (dest / cfg.push_folder / "ckpt").mkdir(parents=True)
        torch.save(dict(step=cfg.steps), dest / cfg.push_folder / taste.STATE)
        return dest

    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("loaded a model")

    monkeypatch.setattr(taste, "pull", hub)
    monkeypatch.setattr(module, "push", lambda *a, **k: None)
    monkeypatch.setattr(qm, "load_encoder", never)
    module.run(cfg, tmp_path / "data", tmp_path / "out", "repo")
    assert asked == [f"{cfg.push_folder}/ckpt/state.pt"]


@torch.no_grad()
def test_merge_matches_the_applied_delta_and_restores_bit_for_bit() -> None:
    dit, mods = trained_dit()
    x, states, sigma = torch.randn(1, 24, 64), torch.randn(1, 7, 32), torch.tensor([0.7])
    set_delta(mods, 0.6)
    applied = single(dit, x, states, sigma)
    before = {n: m.base.weight.clone() for n, m in mods.items()}
    plain = eval_taste.merge(mods, 0.6)
    model.detach(dit, mods)
    assert torch.allclose(single(dit, x, states, sigma), applied, atol=1e-5)
    eval_taste.restore(mods, plain)
    assert all(torch.equal(m.base.weight, before[n]) for n, m in mods.items())


def test_style_eval_covers_the_updated_handpicked_set() -> None:
    cfg = EvalConfig()
    assert len(cfg.styles) == 13 and "h05" not in cfg.styles and cfg.old_styles == ("h05",)
    keys = [*cfg.styles, "h05_old"]
    assert set(keys) == set(eval_taste.STYLE_PROMPTS)
    jobs = eval_taste.style_jobs(cfg, {s: Image.new("RGB", (8, 8)) for s in keys})
    assert len(jobs) == len({j[0] for j in jobs}) == 14 * 2 + 4 and {j[3] for j in jobs} == {1234}
    assert [j[0] for j in jobs if j[0].startswith("h05")] == ["h05_old_a", "h05_old_b", "h05_old_f"]
