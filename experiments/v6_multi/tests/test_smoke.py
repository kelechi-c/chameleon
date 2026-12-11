"""cpu smoke of the two gpu entry points on a tiny fake dit: the patched upstream trainer (with a resume), then eval
render -> hpsv3 job list -> report. no weights, no network.

    PYTHONPATH=src:.:tests pytest experiments/v6_multi/tests/test_smoke.py
"""
from __future__ import annotations

import json
import pathlib as pl

import pytest
import torch
from PIL import Image

from test_v6_multi import FakeHPS, multi_slots, staged
from v5_fakes import CFG, FakeJudges, patch_qm, tiny_dit

from chameleon.qport import model as qm
from chameleon.v5 import benchmark, infer, judges, model, train
from experiments.v6_multi import config as c
from experiments.v6_multi import dataset as ds
from experiments.v6_multi import eval_v6_multi as ev
from experiments.v6_multi import hpsv3_score as hps
from experiments.v6_multi import train_v6_multi as tv


def encode(enc, proc, prompt, refs):
    slots = multi_slots([(im.height // 16, im.width // 16) for im in refs])
    return torch.randn(1, len(slots), CFG.context_dim), slots


class FakeApi:
    def __init__(self) -> None:
        self.uploads: list[str] = []

    def __getattr__(self, name):
        return lambda **kw: self.uploads.append(name)

    def list_repo_files(self, repo):
        return []


def fake_dataset(root: pl.Path) -> None:
    """A v5-shaped folder: one three-image unit and one two-image unit."""
    root.mkdir()
    images, pairs, caps = [], [], {}
    for unit, ids in dict(u=("a", "b", "c"), v=("d", "e")).items():
        for i in ids:
            Image.new("RGB", (64, 64), (200, ord(i), 90)).save(root / f"{i}.png")
            images.append(dict(id=i, style=unit, source="wikiart", part="b", width=64, height=64, repo=None,
                               file=f"{i}.png"))
            caps[i] = f"a fox {i}"
        pairs += [dict(style=unit, ref=x, target=y, source="wikiart") for x in ids for y in ids if x != y]
    (root / "manifest.json").write_text(json.dumps(dict(images=images, pairs=pairs)))
    (root / "captions.json").write_text(json.dumps(caps))


def test_trainer_runs_resumes_and_restores_upstream(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_qm(monkeypatch)
    monkeypatch.setattr(c, "REF_PX", 128)
    monkeypatch.setattr(qm, "encode", encode)
    monkeypatch.setattr(qm, "to_latents",
                        lambda core, ims: torch.randn(len(ims), ims[0].width * ims[0].height // 256, 64))
    fake_data = tmp_path / "data"
    fake_dataset(fake_data)
    root = staged(tmp_path)
    (root / ds.CAPTIONS).write_text(json.dumps({r["id"]: dict(caption="a tree") for r in ds.load_extra(root)}))

    def fake_release(pairs, images, ims, sha, cfg, out):
        (out / "gates.json").write_text(json.dumps(dict(thresholds=dict(
            coherence_human=0.45, coherence_generated=0.4, dino_pair_max=0.6))))
        return pairs

    api = FakeApi()
    monkeypatch.setattr(tv, "release_pairs", fake_release)
    monkeypatch.setattr(judges, "Judges", FakeJudges)
    monkeypatch.setattr(tv, "api", lambda: api)
    monkeypatch.setattr(tv, "pull", lambda repo, out: None)
    monkeypatch.setattr(tv, "pin", lambda base, rev: None)
    monkeypatch.setattr(tv, "check_base", lambda dit, base, rev: None)
    monkeypatch.setattr(tv, "LOAD", lambda: (qm.Core(tiny_dit(), None, torch.zeros(1), torch.ones(1)), None, None))
    monkeypatch.setattr(model, "slot_ids", lambda proc: (0, 0))
    before = (train.micro_batch, train.schedule, train.load_dataset, train.gates_stage, model.load_models)

    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(json.dumps(dict(save_every=1, warmup=1)))
    out = tmp_path / "run"
    for steps in (1, 2):
        tv.run(out, root, ["--data", str(fake_data), "--config", str(cfg_file), "--steps", str(steps)])

    assert before == (train.micro_batch, train.schedule, train.load_dataset, train.gates_stage, model.load_models)
    assert (out / "ckpt" / "lora_step_0002.safetensors").exists() and (out / "partners.json").exists()
    split = json.loads((out / "ksplit.json").read_text())
    assert split["samples"] == 16 and set(split["by_source"]) <= {"wikiart", "n640"}
    assert "upload_folder" in api.uploads
    saved = json.loads((out / "config.json").read_text())
    assert saved["composition"]["by_source"] == dict(n640=20, wikiart=8)


def test_eval_render_score_report(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    from experiments.tastedpo import common
    from experiments.tastedpo.config import EvalConfig

    patch_qm(monkeypatch)
    out = tmp_path / c.EVAL_DIR
    cases = [benchmark.Case(f"s{i}", i, "a fox", "rev", f"f{i}") for i in range(2)]

    def styles(folder):
        (folder / "refs").mkdir(parents=True, exist_ok=True)
        refs = {k.style: [Image.new("RGB", (640, 640), (40 * n, 90, 90)) for n in range(3)] for k in cases}
        for s, ims in refs.items():
            for n, im in enumerate(ims):
                im.save(folder / "refs" / f"{s}_{n}.png")
        return cases, refs

    def tastes(folder):
        (folder / "taste").mkdir(exist_ok=True)
        Image.new("RGB", (32, 32)).save(folder / "taste" / "x.png")
        return [dict(id=f"taste/{col}/p", image="taste/x.png", prompt="p") for col in ("base", "dpo_v2_s50")]

    (out / "h03_ref" / EvalConfig().refs_dir).mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(out / "h03_ref" / EvalConfig().refs_dir / "h03.png")
    seen: list[list[tuple[int, int]]] = []

    def sample(m, prompt, images, seed, size, steps):
        seen.append([im.size for im in images])
        return Image.new("RGB", (64, 64), (seed % 255, len(images) * 60, 10))

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: None)
    monkeypatch.setattr(ev, "style_images", styles)
    monkeypatch.setattr(ev, "taste_jobs", tastes)
    monkeypatch.setattr(ev, "adapter", lambda arm, data: pl.Path(f"{arm}.safetensors"))
    monkeypatch.setattr(ev, "private_push", lambda *a, **k: None)
    monkeypatch.setattr(common, "pin", lambda base, rev: None)
    monkeypatch.setattr(common, "check_base", lambda dit, base, rev: None)
    monkeypatch.setattr(model, "load_models",
                        lambda: (qm.Core(tiny_dit(), None, torch.zeros(1), torch.ones(1)), None, None))
    monkeypatch.setattr(model, "load_adapter", lambda dit, path: {})
    monkeypatch.setattr(model, "detach", lambda dit, mods: None)
    monkeypatch.setattr(infer, "sample", sample)
    monkeypatch.setattr(judges, "Judges", FakeJudges)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "cpu")

    ev.render(tmp_path)
    assert len(seen) == 4 * 3 * 2 + 2 * 2  # arms x k x cases, and the h03 pairs
    assert seen[0] == [(512, 512)] and seen[2] == [(352, 352)] * 2 and seen[4] == [(288, 288)] * 3
    ev.render(tmp_path)
    assert len(seen) == 28  # a rerun renders nothing

    jobs = hps.load_jobs(out / hps.JOBS)
    assert len(jobs) == 24 + 4 + 2
    scores = hps.score(FakeHPS(), jobs, out)
    hps.write(out / hps.SCORES, scores)
    summary = ev.report(tmp_path, publish=False)
    assert summary["single"]["v6_multi_s800"]["n"] == 2 and summary["single"]["m2_s100"]["hpsv3"] == 5.0
    assert set(summary["multi"]["v5_s800"]) == {"1", "2", "3"}
    assert all((out / f).exists() for f in ev.PUBLIC_FILES) and (out / "h03_sheet.jpg").exists()
    assert "h03" not in (out / "summary.json").read_text()
