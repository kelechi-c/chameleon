"""cpu checks of v5 training: forward parity, buckets, timesteps, gates, schedule, and a full dry run of the job with a
tiny dit and fake encoder / judges / references."""
import collections
import dataclasses as dc
import json
import pathlib as pl
import random
import types

import pytest
import torch
from PIL import Image
from torch import nn
from v5_fakes import CFG, FakeJudges, patch_qm, slots, tiny_dit

from chameleon.qport import model as qm
from chameleon.qport.dit import layout
from chameleon.v5 import benchmark, model, train


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("with_ref", [False, True])
def test_training_forward_equals_prefill(checkpointed: bool, with_ref: bool) -> None:
    dit = tiny_dit()
    mods = model.attach(dit, model.lora_names(32), 4, 4, 0)
    for m in mods.values():
        nn.init.normal_(m.B, std=0.02)
    mask = slots(4 if with_ref else 0)
    lay = layout(mask, ([(4, 4)] if with_ref else []) + [(4, 6)], CFG)
    torch.manual_seed(1)
    lat = torch.randn(2, (16 if with_ref else 0) + 24, 64)
    text = torch.randn(2, len(mask), 32)
    sigma = torch.tensor([0.3, 0.8])
    grads, outs = [], []
    for fn in (lambda: dit.prefill(lat, text, sigma, lay)[0], lambda: train.velocity(dit, lat, text, sigma, lay, checkpointed)):
        for m in mods.values():
            m.A.grad = m.B.grad = None
        v = fn()
        v.pow(2).mean().backward()
        outs.append(v.detach())
        grads.append({k: (m.A.grad.clone(), m.B.grad.clone()) for k, m in mods.items()})
    torch.testing.assert_close(outs[0], outs[1])
    for k in mods:
        torch.testing.assert_close(grads[0][k][0], grads[1][k][0])
        torch.testing.assert_close(grads[0][k][1], grads[1][k][1])
    assert float(grads[1]["txt_in.in_layer"][1].norm()) > 0


def img(part: str, source: str, w: int, h: int) -> dict:
    return dict(part=part, source=source, width=w, height=h)


def test_target_size() -> None:
    tiers = (768, 640, 512)
    assert train.target_size(img("a", "mj", 216, 328), tiers) == (320, 480)
    assert train.target_size(img("a", "moodboard", 341, 512), tiers) == (352, 512)
    assert train.target_size(img("b", "moodboard", 640, 960), tiers) == (640, 960)
    assert train.target_size(img("b", "k1", 768, 768), tiers) == (768, 768)
    assert train.target_size(img("b", "comix", 569, 531), tiers) == (512, 512)
    rng = random.Random(0)
    for _ in range(500):
        w, h = rng.randint(512, 2400), rng.randint(512, 2400)
        bw, bh = train.target_size(img("b", "wikiart", w, h), tiers)
        assert bw <= w and bh <= h and bw % 32 == 0 and bh % 32 == 0 and bw * bh <= 1.06 * 768**2


def test_timesteps_and_lr() -> None:
    cfg = train.Config()
    t = train.draw_t(200_000, (48, 48), torch.Generator().manual_seed(0), cfg)
    assert abs(model.shift_mu(2304) - 0.603) < 1e-3
    assert abs(float(t.median()) - 0.680) < 0.005
    assert train.lr_at(40, cfg) == cfg.lr and abs(train.lr_at(800, cfg) - cfg.lr_final) < 1e-12


def test_config_overrides(tmp_path: pl.Path) -> None:
    (tmp_path / "c.json").write_text(json.dumps(dict(rank=16, tiers=[640, 512], source_weight=[["mj", 3]])))
    cfg = train.load_config(tmp_path / "c.json", steps=5, micro_bs=None)
    assert (cfg.rank, cfg.tiers, cfg.source_weight, cfg.steps, cfg.micro_bs) == (16, (640, 512), (("mj", 3),), 5, 1)
    assert train.load_config() == train.Config()
    with pytest.raises(TypeError):
        train.load_config(None, nope=1)


def test_augment_ref() -> None:
    im = Image.new("RGB", (341, 512), "white")
    im.paste("black", (0, 0, 120, 512))
    for i in range(50):
        assert train.augment_ref(im, random.Random(i), 512, (0.85, 1.0)).size == (512, 512)


def synthetic(n_units: int = 100, per_unit: int = 4) -> tuple[list[dict], dict[str, dict]]:
    pairs, images = [], {}
    for u in range(n_units):
        source = ("wikiart", "comix", "k1", "mj", "moodboard")[u % 5]
        ids = [f"{u}_{k}" for k in range(per_unit)]
        for i in ids:
            images[i] = dict(id=i, source=source, part="a" if source in ("mj", "moodboard") else "b",
                             width=216 if source == "mj" else 768, height=328 if source == "mj" else 768,
                             figure=i.endswith(("_0", "_1", "_2")))
        pairs += [dict(style=f"u{u}", ref=a, target=b, source=source) for a in ids for b in ids if a != b]
    return pairs, images


def test_moodboard_cap_and_coherence_floor() -> None:
    pairs, images = synthetic()
    capped = train.cap_moodboards(pairs, images, 8, 2, 1)
    for u in {p["style"] for p in capped if p["source"] == "moodboard"}:
        mine = [p for p in capped if p["style"] == u]
        assert len(mine) == 8 and max(collections.Counter(p["target"] for p in mine).values()) <= 2
        assert sum(images[p["ref"]]["figure"] and images[p["target"]]["figure"] for p in mine) >= 6
    assert len([p for p in capped if p["source"] != "moodboard"]) == len([p for p in pairs if p["source"] != "moodboard"])

    sims = [0.42 if p["source"] in train.HUMAN else 0.5 for p in pairs]
    cfg = dc.replace(train.Config(), pairs_floor=100)
    kept, human, gen = train.coherence_select(pairs, sims, images, cfg)
    assert (human, gen) == (0.45, 0.40) and not any(p["source"] in train.HUMAN for p in kept)
    kept, human, gen = train.coherence_select(pairs, sims, images, dc.replace(cfg, pairs_floor=len(kept) + 1))
    assert human == 0.42 and gen == 0.40 and any(p["source"] == "wikiart" for p in kept)
    kept, human, gen = train.coherence_select(pairs, [0.1] * len(pairs), images, cfg)
    assert len(kept) >= 100 and human < 0.1 + 1e-9


def test_gate_report_and_collapse() -> None:
    pairs, images = synthetic(20)
    ids = list(images)
    unit = nn.functional.normalize(torch.randn(len(ids), 64, generator=torch.Generator().manual_seed(0)), dim=-1)
    same = nn.functional.normalize(torch.ones(len(ids), 64) + 0.05 * unit, dim=-1)
    held = torch.zeros(len(ids), 2)
    held[[n for n, i in enumerate(ids) if i.startswith("0_")], 1] = 0.9
    cfg = dc.replace(train.Config(), pairs_floor=10)
    kept, rep = train.gate_report(pairs, images, same, held, ["h01", "h02"], unit, cfg)
    assert rep["dropped_units"] == {"u0": (0.9, "h02")} and not any(p["style"] == "u0" for p in kept)
    for s, r in rep["by_source"].items():
        assert r["pairs_in"] == sum(r[k] for k in ("held_out", "near_duplicate", "incoherent", "moodboard_cap", "kept")), s
    assert rep["pairs_kept"] == len(kept) == sum(r["kept"] for r in rep["by_source"].values())
    report = dict(by_source=dict(comix=dict(kept=3, pairs_in=110), k1=dict(kept=300, pairs_in=334)))
    assert train.collapsed(report, train.Config()) == {"comix": "3/110"}


def test_schedule() -> None:
    pairs, images = synthetic(40)
    sizes = [train.target_size(images[p["target"]], (768,)) for p in pairs]
    lengths = [len(p["target"]) for p in pairs]
    cfg = dc.replace(train.Config(), steps=400, micro_bs=2)
    plan = train.schedule(pairs, sizes, lengths, cfg)
    assert len(plan) == 400
    flat = [s for step in plan for mb in step for s in mb]
    for step in plan:
        n = sum(len(mb) for mb in step)
        assert n == 8 and [s.slot for mb in step for s in mb] == list(range(n))
        for mb in step:
            assert 1 <= len(mb) <= 2 and len({(s.mode != train.NOREF, sizes[s.pair]) for s in mb}) == 1
    modes = collections.Counter(s.mode for s in flat)
    assert abs(modes[train.NOREF] / len(flat) - 0.15) < 0.01 and abs(modes[train.EMPTY] / len(flat) - 0.10) < 0.01
    per = collections.Counter(pairs[s.pair]["source"] for s in flat)
    assert abs(per["mj"] / per["comix"] - 0.5) < 0.1
    assert plan == train.schedule(pairs, sizes, lengths, cfg)


def test_job_dry_run(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """gates -> train -> checkpoints -> resume, local only."""
    from huggingface_hub.errors import RepositoryNotFoundError

    patch_qm(monkeypatch)
    monkeypatch.setattr(train, "SMALL", {"mj": (64, 96), "moodboard": (64, 96)})
    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: pytest.fail("a default run must not push"))
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: pytest.fail("a default run must not pull"))

    def hub(repo, name, **kw):
        raise RepositoryNotFoundError.__new__(RepositoryNotFoundError)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", hub)  # one image lives in a repo this account cannot read
    monkeypatch.setattr(benchmark, "held_refs", lambda: {"h01": Image.new("RGB", (64, 64), "red")})
    monkeypatch.setattr("chameleon.v5.judges.Judges", FakeJudges)
    dit = tiny_dit(torch.bfloat16)
    core = types.SimpleNamespace(dit=dit)
    monkeypatch.setattr(model, "load_models", lambda: (core, None, None))
    monkeypatch.setattr(model, "slot_ids", lambda proc: (2, 9))

    def encode_batch(enc, proc, prompts, ims, ids):
        s = slots((ims[0].width // 16) ** 2 // 4 if ims else 0)
        return torch.randn(len(prompts), len(s), 32, dtype=torch.bfloat16), s

    monkeypatch.setattr(model, "encode_batch", encode_batch)

    pairs, images = synthetic(10, 3)
    data = tmp_path / "data"
    (data / "images").mkdir(parents=True)
    for i, v in images.items():
        w, h = (216, 328) if v["source"] == "mj" else (128, 128)
        v |= dict(width=w, height=h, repo=None, rev=None, file=f"images/{i}.png")
        Image.new("RGB", (w, h), "blue").save(data / v["file"])
    images["4_0"] |= dict(repo="someone/private", file="x.png")
    (data / "manifest.json").write_text(json.dumps(dict(pairs=pairs, images=list(images.values()))))
    (data / "captions.json").write_text(json.dumps({i: dict(caption=f"an owl {i}") for i in images}))
    small = dict(steps=8, warmup=2, save_every=2, keep_steps=[4, 8], ref_px=64, tiers=[64], pairs_floor=5,
                 csd_held_max=1.1, dino_pair_max=1.1, coherence_human=0.0, coherence_generated=0.0, rank=4, alpha=4)
    (tmp_path / "cfg.json").write_text(json.dumps(small))
    out = tmp_path / "out"
    argv = ["--out", str(out), "--data", str(data), "--config", str(tmp_path / "cfg.json")]

    train.run(train.parse_args([*argv, "--gates-only"]))
    gates = json.loads((out / "gates.json").read_text())
    assert not (out / "config.json").exists() and not any("4_0" in p for p in gates["kept"])
    train.run(train.parse_args(argv))
    config = json.loads((out / "config.json").read_text())
    assert config["cfg"]["rank"] == 4 and len(config["targets"]) == 226
    for name in ("qwen_image21_style_lora_v5_step4.safetensors", "qwen_image21_style_lora_v5_step8.safetensors",
                 "ckpt/lora_step_0006.safetensors", "ckpt/state.pt", "train_history.json"):
        assert (out / name).exists(), name
    assert torch.load(out / "ckpt/state.pt", weights_only=True)["step"] == 8

    # a relaunch of a finished run trains nothing; a longer one resumes from step 8
    monkeypatch.setattr("chameleon.v5.judges.Judges", lambda *a: pytest.fail("gates scored again"))
    monkeypatch.setattr(model, "load_models", lambda: (types.SimpleNamespace(dit=tiny_dit(torch.bfloat16)), None, None))
    seen: list[int] = []
    real = train.micro_batch
    monkeypatch.setattr(train, "preflight", lambda *a: None)
    monkeypatch.setattr(train, "micro_batch", lambda *a: seen.append(a[5]) or real(*a))
    train.run(train.parse_args(argv))
    assert seen == []
    train.run(train.parse_args([*argv, "--steps", "10"]))
    assert min(seen) == 9 and max(seen) == 10
    assert qm.DEV == "cpu"


def test_push_is_opt_in(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple] = []

    class Api:
        def create_repo(self, repo, **kw):
            calls.append((repo, kw["private"]))

        def upload_folder(self, **kw):
            calls.append((kw["repo_id"], tuple(kw["allow_patterns"])))
            raise OSError("down")

    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    assert train.parse_args(["--out", "x"]).push_repo is None
    train.push(None, tmp_path, "m")
    assert calls == []
    train.push("me/private-run", tmp_path, "m")
    assert calls[0] == ("me/private-run", True)
    with pytest.raises(OSError):
        train.push("me/private-run", tmp_path, "m", strict=True)
