"""cpu checks of the factorized cfg sampler, apg, the taper, unmerged adapter stacking, and the whole eval job with fake
weights, judges and hub."""
from __future__ import annotations

import dataclasses as dc
import json
import pathlib as pl
import sys

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

ROOT = pl.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests")]

from v5_fakes import CFG, FakeJudges, patch_qm, slots, tiny_dit  # noqa: E402

from chameleon.qport import model as qm  # noqa: E402
from chameleon.v5 import benchmark, infer, model  # noqa: E402
from chameleon.v5.common import TRIGGER  # noqa: E402
from experiments.flowdpo import siglip  # noqa: E402
from experiments.tastedpo.config import EvalConfig  # noqa: E402
from experiments.tastedpo.probe_taste import attach_stack, retention, stacked  # noqa: E402
from experiments.v6_pdr import eval_cfg_taste as e  # noqa: E402


def adapter(rank: int, seed: int, std: float = 0.02, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    mods = model.attach(tiny_dit(), model.lora_names(32), rank, rank, seed)
    gen = torch.Generator().manual_seed(seed)
    for m in mods.values():
        m.B.data = torch.randn(m.B.shape, generator=gen) * std
    return model.lora_state(mods, dtype)


def fixed_encode(enc: object, proc: object, prompt: str, images: list) -> tuple[torch.Tensor, torch.Tensor]:
    n = sum(im.width * im.height for im in images) // 1024
    mask = slots(n)
    gen = torch.Generator().manual_seed(sum(prompt.encode()) + n)
    return torch.randn(1, len(mask), 32, generator=gen).bfloat16(), mask


def fixed_latents(core: object, images: list) -> torch.Tensor:
    gen = torch.Generator().manual_seed(5)
    return torch.randn(len(images), images[0].width * images[0].height // 256, 64, generator=gen).bfloat16()


def fake_models(monkeypatch: pytest.MonkeyPatch, latents: list[torch.Tensor]) -> infer.Models:
    patch_qm(monkeypatch)
    monkeypatch.setattr(qm, "encode", fixed_encode)
    monkeypatch.setattr(qm, "to_latents", fixed_latents)
    monkeypatch.setattr(qm, "noise", lambda shape, seed: torch.randn(
        1, shape[0] * shape[1], 64, generator=torch.Generator().manual_seed(seed)).bfloat16())
    image = qm.to_image
    monkeypatch.setattr(qm, "to_image", lambda core, lat, shape: latents.append(lat.float()) or image(core, lat, shape))
    return infer.Models(qm.Core(tiny_dit(torch.bfloat16), None, torch.zeros(1), torch.ones(1)), None, None)


def test_apg_splits_the_delta_in_fp32() -> None:
    gen = torch.Generator().manual_seed(0)
    delta, on = (torch.randn(2, 256, 64, generator=gen).bfloat16() for _ in range(2))
    par, orth = e.split(delta, on)
    assert par.dtype == orth.dtype == torch.float32
    torch.testing.assert_close(par + orth, delta.float())
    for i in range(2):  # per sample
        p, o, t = par[i].flatten(), orth[i].flatten(), on[i].float().flatten()
        assert abs(float(o @ t / (o.norm() * t.norm()))) < 1e-5
        assert abs(float(p @ t / (p.norm() * t.norm()))) == pytest.approx(1.0, abs=1e-5)
    torch.testing.assert_close(e.apg(delta, on, eta=1.0), delta.float())
    torch.testing.assert_close(e.apg(delta, on, eta=0.0), orth)
    torch.testing.assert_close(e.apg(delta, on, eta=0.5), 0.5 * par + orth)
    clipped = e.apg(delta, on, eta=1.0, r_clip=2.5)
    torch.testing.assert_close(clipped.norm(dim=(1, 2)), torch.full((2,), 2.5))
    torch.testing.assert_close(e.apg(delta, on, eta=1.0, r_clip=1e9), delta.float())  # under the cap: unchanged


def test_style_weights_taper_over_the_last_steps() -> None:
    assert e.style_weights(20, e.FLAT) == [2.0] * 20
    w = e.style_weights(20, e.TAPER)
    assert w[:14] == [2.2] * 14 and w[-1] == 1.0 and len(w) == 20
    gaps = [a - b for a, b in zip(w[13:], w[14:])]
    assert all(g == pytest.approx(0.2) for g in gaps)  # linear, from 2.2 to 1.0 in six steps


def test_combine_with_unit_weights_is_the_full_branch() -> None:
    gen = torch.Generator().manual_seed(1)
    u, t, f = (torch.randn(1, 64, 64, generator=gen).bfloat16() for _ in range(3))
    unit = e.Guide(w_text=1.0, w_style=1.0, eta=1.0)
    assert torch.equal(e.combine(u, t, f, 1.0, unit).bfloat16(), f)
    got = e.combine(u, t, f, 3.0, e.Guide(w_text=2.0, eta=1.0))
    torch.testing.assert_close(got, u.float() + 2 * (t.float() - u.float()) + 3 * (f.float() - t.float()))


@pytest.mark.parametrize("project_on", ["full", "text"])
def test_sampler_matches_upstream_with_unit_weights(monkeypatch: pytest.MonkeyPatch, project_on: str) -> None:
    """w_text = w_style = eta = 1 is one cfg-1 render of the full branch: the loop equals `qm.edit_mix`."""
    lats: list[torch.Tensor] = []
    m = fake_models(monkeypatch, lats)
    mods = attach_stack(m.core.dit, stacked([(adapter(4, 1), 1.0)]))
    ref = Image.new("RGB", (64, 64), (10, 20, 30))
    infer.sample(m, TRIGGER + "a fox", [ref], 7, (96, 64), 4)
    stats: list = []
    unit = e.Guide(w_text=1.0, w_style=1.0, eta=1.0, project_on=project_on)
    e.sample_cfg(m, "a fox", ref, 7, (96, 64), 4, unit, stats)
    torch.testing.assert_close(lats[1], lats[0], atol=2e-2, rtol=2e-2)
    assert len(stats) == 4 and all(0 <= share <= 1 for _, share in stats)
    e.sample_cfg(m, "a fox", ref, 7, (96, 64), 4, e.FLAT)
    assert (lats[2] - lats[0]).norm() > 3 * (lats[1] - lats[0]).norm()  # guidance moves it past the parity gap
    model.detach(m.core.dit, mods)


def test_branches_follow_v5_training_conventions(monkeypatch: pytest.MonkeyPatch) -> None:
    m = fake_models(monkeypatch, [])
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(qm, "encode", lambda enc, proc, prompt, ims: calls.append((prompt, len(ims)))
                        or fixed_encode(enc, proc, prompt, ims))
    e.sample_cfg(m, "a fox", Image.new("RGB", (64, 64)), 7, (64, 64), 2, e.TAPER)
    assert calls == [(TRIGGER + "a fox", 1), ("a fox", 0), ("", 0)]


def test_unmerged_stack_keeps_a_small_delta_that_a_bf16_merge_drops() -> None:
    """the taste delta is held as fp32 factors and applied beside the weight, so it survives; added into bf16 weights it
    would be mostly rounded away."""
    style, taste = adapter(4, 1, dtype=torch.bfloat16), adapter(2, 2, std=2e-5)
    dit = tiny_dit(torch.bfloat16)
    for p in dit.parameters():
        p.data = torch.randn(p.shape, generator=torch.Generator().manual_seed(p.numel())).bfloat16()
    name = "transformer_blocks.3.attn.to_k"
    assert retention(dit, taste, 1.0)["norm_ratio"] < 0.9
    mods = attach_stack(dit, stacked([({k: v.float() for k, v in style.items()}, 1.0), (taste, 1.0)]))
    lin = mods[name]
    assert lin.A.dtype == lin.B.dtype == torch.float32 and lin.A.shape[0] == 6 and lin.scale == 1.0
    want = sum(s[f"transformer.{name}.lora_B.weight"].float() @ s[f"transformer.{name}.lora_A.weight"].float()
               for s in (style, taste))
    torch.testing.assert_close(lin.B @ lin.A, want, rtol=1e-4, atol=1e-7)
    model.detach(dit, mods)
    only = attach_stack(dit, stacked([(taste, 1.0)]))[name]
    only.base.weight.data.zero_()  # the delta path alone
    x = torch.randn(8, CFG.width, generator=torch.Generator().manual_seed(3)).bfloat16()
    exact = x.float() @ (taste[f"transformer.{name}.lora_B.weight"] @ taste[f"transformer.{name}.lora_A.weight"]).T
    assert float((only(x).float() - exact).norm() / exact.norm()) < 0.02


class FakeSigLip:
    def __init__(self, repo: str = "", dev: str = "cpu") -> None:
        pass

    def prompt_score(self, im: Image.Image, text: str) -> float:
        return 0.2


def test_whole_job_runs_and_resumes(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = fake_models(monkeypatch, [])
    paths = {}
    for key, rank, seed in (("v5", 4, 1), ("m2", 6, 2), ("taste", 2, 3)):
        paths[key] = tmp_path / f"{key}.safetensors"
        save_file(adapter(rank, seed), str(paths[key]))
    cases = [benchmark.Case(f"s{i}", i, f"caption {i}", "r", f"{i}.png") for i in range(2)]
    monkeypatch.setattr(benchmark, "locked_cases", lambda: cases)
    monkeypatch.setattr(benchmark, "locked_refs", lambda cs: {x.style: Image.new("RGB", (80, 60)) for x in cs})
    monkeypatch.setattr(e, "h03_ref", lambda data, ecfg: Image.new("RGB", (64, 64), (200, 10, 10)))
    monkeypatch.setattr(e, "adapters", lambda data, ecfg: paths)
    monkeypatch.setattr(e, "pin", lambda *a: None)
    monkeypatch.setattr(e, "check_base", lambda *a: None)
    monkeypatch.setattr(model, "load_models", lambda: (m.core, None, None))
    monkeypatch.setattr("chameleon.v5.judges.Judges", FakeJudges)
    monkeypatch.setattr(siglip, "SigLip", FakeSigLip)
    ecfg = dc.replace(EvalConfig(), res=64, ref_px=64, steps=3)
    out = e.run(tmp_path, publish=False, ecfg=ecfg)
    folder = tmp_path / e.DIR
    assert list(out["arms"]) == [a.name for a in e.ARMS] and len(out["arms"]) == 8
    for name, arm in out["arms"].items():
        assert set(e.METRICS) <= set(arm["means"]) and arm["means"]["n"] == 2
        assert ("delta_rms" in arm["records"][0]) == ("fcfg" in name)
    assert (folder / e.SHEET).exists() and (folder / "private" / e.H03_SHEET).exists()
    public = json.dumps(json.loads((folder / "summary.json").read_text()))
    assert "h03" not in public  # the private rows stay out of what is published
    assert not isinstance(m.core.dit.transformer_blocks[0].attn.to_q, model.LoraLinear)  # every stack detached
    monkeypatch.setattr(e, "render", lambda *a: (_ for _ in ()).throw(AssertionError("rendered a stored arm")))
    assert e.run(tmp_path, publish=False, ecfg=ecfg)["arms"].keys() == out["arms"].keys()
