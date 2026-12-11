"""cpu checks of the two-branch cfg sampler and the whole cfg2 eval (render, hpsv3 list, report) with fake weights,
judges and hub.

    PYTHONPATH=src:.:tests pytest experiments/v6_multi/tests/test_cfg2.py
"""
from __future__ import annotations

import json
import pathlib as pl
import sys

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

ROOT = pl.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests"), str(ROOT / "experiments/v6_pdr/tests")]

from test_cfg_apg import adapter, fake_models, fixed_encode  # noqa: E402
from v5_fakes import FakeJudges  # noqa: E402

from chameleon.qport import model as qm  # noqa: E402
from chameleon.v5 import benchmark, infer, model  # noqa: E402
from chameleon.v5.common import TRIGGER  # noqa: E402
from experiments.v6_multi import eval_cfg2 as e  # noqa: E402
from experiments.v6_pdr import eval_cfg_taste as eg  # noqa: E402


def test_arms_are_the_six_asked_for() -> None:
    assert [a for a, _, _ in e.ARMS] == ["v5_s800_cfg1", "v5_s800_cfg2", "m2_s100_cfg1", "m2_s100_cfg2",
                                        "v6_multi_s800_cfg1", "v6_multi_s800_cfg2"]


def test_sampler_is_upstream_at_one_and_the_verified_cfg_at_two(monkeypatch: pytest.MonkeyPatch) -> None:
    """w = 1 is one render of the full branch. w = 2 equals the 3-branch sampler with unit-style weights 2 and eta 1,
    where the text branch cancels: u + 2 (t - u) + 2 (f - t) = u + 2 (f - u)."""
    lats: list[torch.Tensor] = []
    m = fake_models(monkeypatch, lats)
    model.attach(m.core.dit, model.lora_names(32), 4, 4, 1)
    ref = Image.new("RGB", (64, 64), (10, 20, 30))
    infer.sample(m, TRIGGER + "a fox", [ref], 7, (96, 64), 4)
    e.sample_cfg2(m, "a fox", ref, 7, (96, 64), 4, 1.0)
    torch.testing.assert_close(lats[1], lats[0], atol=2e-2, rtol=2e-2)
    e.sample_cfg2(m, "a fox", ref, 7, (96, 64), 4, 2.0)
    eg.sample_cfg(m, "a fox", ref, 7, (96, 64), 4, eg.Guide(w_text=2.0, w_style=2.0, eta=1.0))
    torch.testing.assert_close(lats[2], lats[3], atol=2e-2, rtol=2e-2)
    assert (lats[2] - lats[0]).norm() > 3 * (lats[1] - lats[0]).norm()


def test_cfg2_branches_are_full_and_empty_uncond(monkeypatch: pytest.MonkeyPatch) -> None:
    m = fake_models(monkeypatch, [])
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(qm, "encode", lambda enc, proc, prompt, ims: calls.append((prompt, len(ims)))
                        or fixed_encode(enc, proc, prompt, ims))
    e.sample_cfg2(m, "a fox", Image.new("RGB", (64, 64)), 7, (64, 64), 2, 2.0)
    assert calls == [(TRIGGER + "a fox", 1), ("", 0)]


def test_paired_differences() -> None:
    def rows(offset: float) -> dict:
        return dict(records=[{k: float(i) + offset for k in e.KEYS} for i in range(3)])

    out = e.paired({a: rows(0.5 * (w - 1)) for a, _, w in e.ARMS})
    assert out["m2_s100"]["oneig"] == dict(delta=0.5, se=0.0, higher=3, n=3)


def test_whole_job_runs_reports_and_resumes(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = fake_models(monkeypatch, [])
    paths = {}
    for name, rank, seed in zip(e.ADAPTERS, (4, 6, 4), (1, 2, 3)):
        paths[name] = tmp_path / f"{name}.safetensors"
        save_file(adapter(rank, seed), str(paths[name]))
    cases = [benchmark.Case(f"s{i}", i, f"caption {i}", "r", f"{i}.png") for i in range(2)]
    monkeypatch.setattr(benchmark, "locked_cases", lambda: cases)
    monkeypatch.setattr(benchmark, "locked_refs", lambda cs: {x.style: Image.new("RGB", (80, 60)) for x in cs})
    monkeypatch.setattr(eg, "h03_ref", lambda data, ecfg: Image.new("RGB", (64, 64), (200, 10, 10)))
    monkeypatch.setattr(e.ev, "adapter", lambda arm, data: paths[arm])
    monkeypatch.setattr(e.taste_common, "pin", lambda *a: None)
    monkeypatch.setattr(e.taste_common, "check_base", lambda *a: None)
    monkeypatch.setattr(model, "load_models", lambda: (m.core, None, None))
    monkeypatch.setattr("chameleon.v5.judges.Judges", FakeJudges)
    charts: list[pl.Path] = []
    try:
        import matplotlib  # noqa: F401
    except ModuleNotFoundError:
        monkeypatch.setattr(e, "chart", lambda arms, peak, note, dest: charts.append(dest))
    cfg = infer.Settings(steps=3, res=64, ref_px=64)
    e.render(tmp_path, publish=False, cfg=cfg)
    out = tmp_path / e.DIR
    jobs = json.loads((out / e.hpsv3_score.JOBS).read_text())
    assert len(jobs) == 6 * 4 and len({j["id"] for j in jobs}) == len(jobs)
    assert all(j["image"].startswith("private/") == j["id"].startswith("h03/") for j in jobs)
    e.write_json(out / e.hpsv3_score.SCORES, {j["id"]: dict(mu=1.0, sigma=0.1) for j in jobs})
    summary = e.report(tmp_path, publish=False)
    assert list(summary["arms"]) == [a for a, _, _ in e.ARMS]
    for arm in summary["arms"].values():
        assert arm["means"]["n"] == 2 and arm["means"]["hpsv3"] == 1.0 and arm["means"]["latency_s"] is not None
    assert (out / e.SHEET).exists() and (out / "private" / e.H03_SHEET).exists()
    assert (out / "private" / e.H03_SUMMARY).exists()
    assert "h03" not in (out / e.SUMMARY).read_text()  # nothing private in the published summary
    assert not isinstance(m.core.dit.transformer_blocks[0].attn.to_q, model.LoraLinear)
    calls: list[int] = []
    monkeypatch.setattr(e, "sample", lambda m, caption, ref, seed, scale, cfg: calls.append(scale)
                        or Image.new("RGB", (64, 64)))
    before = (out / "latency.json").read_text()
    e.render(tmp_path, publish=False, cfg=cfg)
    assert calls == [1, 2]  # a resume renders only the two warm-up images
    assert (out / "latency.json").read_text() == before
