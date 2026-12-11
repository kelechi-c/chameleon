"""cpu checks of position-decoupled reference keys on the tiny fake dit, and the whole v6 job with fake weights, judges
and hub: release pairs -> train with pdr -> publish -> eval (single, compose) -> taste-dpo v2 eval."""
from __future__ import annotations

import dataclasses as dc
import hashlib
import json
import pathlib as pl
import sys
import types

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from torch import nn

ROOT = pl.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests")]

from v5_fakes import CFG, FakeJudges, patch_qm, slots, tiny_dit  # noqa: E402

from chameleon.qport import dit as qdit  # noqa: E402
from chameleon.qport import model as qm  # noqa: E402
from chameleon.v5 import benchmark, infer, model, train  # noqa: E402
from experiments.flowdpo import siglip  # noqa: E402
from experiments.tastedpo import dpo_v2, eval_taste  # noqa: E402
from experiments.tastedpo import train_taste_dpo as taste  # noqa: E402
from experiments.tastedpo.config import DPO_ADAPTER, DPO_FOLDER, EvalConfig  # noqa: E402
from experiments.v6_pdr import config as c  # noqa: E402
from experiments.v6_pdr import eval_v6, train_v6  # noqa: E402
from experiments.v6_pdr.pdr import decouple, pdr, pdr_layout  # noqa: E402

REF, TGT = (4, 6), (6, 4)  # non-square, so rows and columns cannot be confused
N_REF, N_TGT = 24, 24
F = CFG.rope_axes[0] // 2  # complex columns of the frame axis


def lora_dit(dtype: torch.dtype = torch.float32, seed: int = 3) -> tuple:
    dit = tiny_dit(dtype)
    mods = model.attach(dit, model.lora_names(32), 4, 4, seed)
    gen = torch.Generator().manual_seed(seed)
    for m in mods.values():
        m.B.data = torch.randn(m.B.shape, generator=gen) * 0.02
    return dit, mods


def test_rope_of_reference_and_target_tokens() -> None:
    mask = slots(N_REF // 4)
    plain = qdit.layout(mask, [REF, TGT], CFG)
    lay = pdr_layout(mask, [REF, TGT], CFG)
    ref, tgt = lay.ref_idx, torch.arange(lay.prefix, lay.prefix + N_TGT)
    assert len(ref) == N_REF and torch.equal(lay.image, plain.image) and lay.segments == plain.segments
    # (1) target tokens keep a full, distinct 2d rope
    torch.testing.assert_close(lay.rope[tgt], plain.rope[tgt])
    assert len(torch.unique(torch.view_as_real(lay.rope[tgt][:, F:]).flatten(1), dim=0)) == N_TGT
    # (2) every reference token sits at (y, x) = (0, 0) and keeps its frame, which is not the target's
    assert torch.equal(lay.rope[ref][:, F:], torch.ones_like(lay.rope[ref][:, F:]))
    assert len(torch.unique(torch.view_as_real(plain.rope[ref][:, F:]).flatten(1), dim=0)) == N_REF  # upstream: distinct
    torch.testing.assert_close(lay.rope[ref][:, :F], plain.rope[ref][:, :F])
    assert torch.allclose(lay.rope[ref][:, :F], lay.rope[ref][:1, :F])
    assert not torch.allclose(lay.rope[ref][0, :F], lay.rope[tgt][0, :F])
    # text positions are untouched, and so is everything without a reference
    text = torch.ones(lay.image.numel(), dtype=torch.bool)
    text[ref] = text[tgt] = False
    torch.testing.assert_close(lay.rope[text], plain.rope[text])
    t2i = slots(0)
    torch.testing.assert_close(pdr_layout(t2i, [TGT], CFG).rope, qdit.layout(t2i, [TGT], CFG).rope)
    assert torch.equal(decouple(plain, CFG).rope, lay.rope) and not torch.equal(plain.rope, lay.rope)  # a copy


@pytest.mark.parametrize("use_pdr", [True, False])
def test_reference_order_is_invisible_only_with_pdr(use_pdr: bool) -> None:
    """(3) permuting the reference latent tokens (text states fixed) leaves the target velocity unchanged: no token can
    be addressed by its place. the plain layout is the control."""
    dit, _ = lora_dit()
    with torch.no_grad():  # sharp attention: the tiny fake's small qk weights would hide positions behind uniform scores
        for block in dit.transformer_blocks:
            block.attn.norm_q.weight.fill_(2.0)
            block.attn.norm_k.weight.fill_(2.0)
    mask = slots(N_REF // 4)
    lay = (pdr_layout if use_pdr else qdit.layout)(mask, [REF, TGT], CFG)
    torch.manual_seed(1)
    text, ref, tgt = torch.randn(1, len(mask), 32), torch.randn(1, N_REF, 64), torch.randn(1, N_TGT, 64)
    perm = torch.randperm(N_REF)
    sigma = torch.tensor([0.7])

    def both_steps(r: torch.Tensor) -> list[torch.Tensor]:
        with torch.no_grad():
            v, cache = dit.prefill(torch.cat([r, tgt], 1), text, sigma, lay)
            return [v, dit.decode(tgt, torch.tensor([0.3]), lay, cache, 1)]

    a, b = both_steps(ref), both_steps(ref[:, perm])
    for x, y in zip(a, b, strict=True):
        gap = float((x - y).abs().max() / x.abs().max())
        print(f"pdr {use_pdr}: relative gap after permuting the reference {gap:.2e}")
        assert gap < 1e-4 if use_pdr else gap > 1e-2


def test_hook_reaches_training_and_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_qm(monkeypatch)
    ropes: list[torch.Tensor] = []
    qkv = qdit.Attention.qkv
    monkeypatch.setattr(qdit.Attention, "qkv", lambda self, n, rope: ropes.append(rope) or qkv(self, n, rope))
    dit, _ = lora_dit(torch.bfloat16)
    mask = slots(N_REF // 4)
    states = torch.randn(1, len(mask), 32, dtype=torch.bfloat16)

    def zeroed(shapes: list) -> bool:
        lay = qdit.layout(mask, shapes, CFG)
        return bool(torch.all(ropes[0][lay.ref_idx][:, F:] == 1))

    def forward() -> None:
        ropes.clear()
        ref, x0 = torch.randn(1, N_REF, 64, dtype=torch.bfloat16), torch.randn(1, N_TGT, 64, dtype=torch.bfloat16)
        train.micro_loss(dit, (states, mask), ref, x0, torch.full((1, 1, 1), 0.5), torch.randn(1, N_TGT, 64), REF, TGT,
                         train.Config())

    def sample() -> None:
        ropes.clear()
        core = qm.Core(dit, None, torch.zeros(1), torch.ones(1))
        qm.edit_mix(core, [(states, mask)], [1.0], torch.randn(1, N_REF, 64, dtype=torch.bfloat16), [REF], 1,
                    out_shape=TGT, sigmas=[1.0, 0.5])

    monkeypatch.setattr(qm, "noise", lambda shape, seed: torch.randn(1, N_TGT, 64, dtype=torch.bfloat16))
    plain = train.layout, qm.layout
    for run in (forward, sample):
        run()
        assert not zeroed([REF, TGT])
        with pdr() as seen:
            run()
        assert zeroed([REF, TGT]) and seen["with_ref"] >= 1
    assert (train.layout, qm.layout) == plain


def test_compose_file_adds_the_two_deltas(tmp_path: pl.Path) -> None:
    files = []
    for rank, seed in ((32, 1), (8, 2)):
        dit = tiny_dit()
        mods = model.attach(dit, model.lora_names(32), rank, rank, seed)
        for m in mods.values():
            m.B.data = torch.randn(m.B.shape, generator=torch.Generator().manual_seed(seed)) * 0.02
        files.append(tmp_path / f"{rank}.safetensors")
        save_file(model.lora_state(mods), str(files[-1]))
    out = eval_v6.compose_file(*files, 0.5, tmp_path / "both.safetensors")
    mods = model.load_adapter(tiny_dit(), out)
    name, x = "transformer_blocks.3.attn.to_k", torch.randn(2, 64)
    a, b = (load_file(str(f)) for f in files)
    want = sum(s * x @ st[f"transformer.{name}.lora_A.weight"].T @ st[f"transformer.{name}.lora_B.weight"].T
               for st, s in ((a, 1.0), (b, 0.5)))
    torch.testing.assert_close(mods[name](x) - mods[name].base(x), want)
    assert len(mods) == 226 and mods[name].A.shape[0] == 40 and mods[name].scale == 1.0


class FakeSigLip:
    def __init__(self, repo: str = "", dev: str = "cpu") -> None:
        pass

    def prompt_score(self, im: Image.Image, text: str) -> float:
        return 0.2

    def image(self, im: Image.Image) -> torch.Tensor:
        return torch.ones(4) / 2


class FakeHub:
    """Records uploads; every repo starts empty."""

    calls: list[tuple[str, str, tuple]] = []
    files: dict[str, set[str]] = {}

    def create_repo(self, repo: str, **kw) -> None:
        self.calls.append((repo, "create", (kw.get("private"),)))

    def list_repo_files(self, repo: str, **kw) -> list[str]:
        return sorted(self.files.get(repo, set()))

    def upload_file(self, *, path_in_repo: str, repo_id: str, **kw) -> None:
        self.files.setdefault(repo_id, set()).add(path_in_repo)
        self.calls.append((repo_id, "file", (path_in_repo,)))

    def upload_folder(self, *, repo_id: str, folder_path: str, allow_patterns=None, ignore_patterns=None,
                      path_in_repo: str = "", **kw) -> None:
        self.calls.append((repo_id, path_in_repo, tuple(allow_patterns or ("*",))))


def test_whole_job_runs(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_v5_train import synthetic

    patch_qm(monkeypatch)
    monkeypatch.setattr(qm, "encode", lambda enc, proc, prompt, ims: (
        torch.randn(1, 4 + sum(i.width * i.height for i in ims) // 1024, 32, dtype=torch.bfloat16),
        torch.cat([torch.zeros(2, dtype=torch.bool),
                   torch.ones(sum(i.width * i.height for i in ims) // 1024, dtype=torch.bool),
                   torch.zeros(2, dtype=torch.bool)])))
    monkeypatch.setattr(qm, "to_latents", lambda core, ims: torch.randn(
        len(ims), ims[0].width * ims[0].height // 256, 64, dtype=torch.bfloat16))
    monkeypatch.setattr(train, "SMALL", {"mj": (64, 96), "moodboard": (64, 96)})
    monkeypatch.setattr("chameleon.v5.judges.Judges", FakeJudges)
    monkeypatch.setattr("chameleon.v5.faces.Faces", lambda *a: (lambda im: [(8, 8, 40, 40)]))
    monkeypatch.setattr(siglip, "SigLip", FakeSigLip)
    monkeypatch.setattr(model, "slot_ids", lambda proc: (2, 9))

    def encode_batch(enc, proc, prompts, ims, ids):
        s = slots((ims[0].width // 16) ** 2 // 4 if ims else 0)
        return torch.randn(len(prompts), len(s), 32, dtype=torch.bfloat16), s

    monkeypatch.setattr(model, "encode_batch", encode_batch)
    core = lambda: qm.Core(tiny_dit(torch.bfloat16), None, torch.zeros(1), torch.ones(1))  # noqa: E731
    monkeypatch.setattr(model, "load_models", lambda: (core(), None, None))
    monkeypatch.setattr(train_v6, "LOAD", lambda: (core(), None, None))
    for mod in (train_v6, eval_v6, dpo_v2):
        monkeypatch.setattr(mod, "pin", lambda base, rev: None)
        monkeypatch.setattr(mod, "check_base", lambda dit, base, rev: None)

    # data: a synthetic release (manifest + the stored kept list)
    pairs, images = synthetic(10, 3)
    data = tmp_path / "data"
    (data / "images").mkdir(parents=True)
    for i, v in images.items():
        w, h = (216, 328) if v["source"] == "mj" else (128, 128)
        v |= dict(width=w, height=h, repo=None, rev=None, file=f"images/{i}.png")
        Image.new("RGB", (w, h), "blue").save(data / v["file"])
    (data / "manifest.json").write_text(json.dumps(dict(pairs=pairs, images=list(images.values()))))
    (data / "captions.json").write_text(json.dumps({i: dict(caption=f"an owl {i}") for i in images}))
    kept = [[p["ref"], p["target"]] for p in pairs[:-2]]
    gates = tmp_path / "release_gates.json"
    gates.write_text(json.dumps(dict(kept=kept)))
    monkeypatch.setattr(train, "RELEASE_SHA", hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest())
    monkeypatch.setattr(c, "PAIRS_FETCHED", len(pairs))
    monkeypatch.setattr(c, "PAIRS_KEPT", len(kept))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo, name, **kw: str(gates))
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: None)
    hub = FakeHub()
    FakeHub.calls, FakeHub.files = [], {}
    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: hub)
    small = dict(steps=4, warmup=1, save_every=2, keep_steps=[2, 4], ref_px=64, tiers=[64], rank=4, alpha=4)
    (tmp_path / "cfg.json").write_text(json.dumps(small))
    monkeypatch.setattr(c, "STEPS", (2, 4))

    run = tmp_path / "out" / c.TRAIN_DIR
    assert not train_v6.published()
    train_v6.run(run, ["--data", str(data), "--config", str(tmp_path / "cfg.json")])
    assert train_v6.published() and train.layout is qdit.layout
    assert json.loads((run / "pdr.json").read_text())["layouts"]["with_ref"] > 0
    public = [(kind, what) for repo, kind, what in FakeHub.calls if repo == c.PUBLIC_REPO]
    assert FakeHub.files[c.PUBLIC_REPO] == {"v6_pdr_r32_step2.safetensors", "v6_pdr_r32_step4.safetensors",
                                            "config.json", "train_history.json"}
    assert all(kind in ("create", "file") for kind, _ in public)  # no folder upload: no gates, no state
    assert (c.PUBLIC_REPO, "create", (False,)) in FakeHub.calls

    # eval, single then compose
    cases = [benchmark.Case(f"s{i}", i, f"a woman {i}", "r", "f") for i in range(12)]
    held = {s: Image.new("RGB", (224, 341), "red") for s in ("h01", "h03")}
    monkeypatch.setattr(benchmark, "locked_cases", lambda: cases)
    monkeypatch.setattr(benchmark, "locked_refs", lambda x: {k.style: Image.new("RGB", (64, 64), "red") for k in x})
    monkeypatch.setattr(benchmark, "handpicked_refs", lambda: held)
    v5 = tmp_path / "v5.safetensors"
    save_file(model.lora_state(model.attach(tiny_dit(), model.lora_names(32), 32, 32, 5)), str(v5))
    monkeypatch.setattr(infer, "adapter_path", lambda lora=None: v5)
    monkeypatch.setattr(qm, "noise", lambda shape, seed: torch.randn(1, shape[0] * shape[1], 64, dtype=torch.bfloat16))
    out = tmp_path / "out"
    (out / "adapters").mkdir(parents=True)
    for step in (2, 4):  # as published
        (out / "adapters" / f"v6_pdr_r32_step{step}.safetensors").write_bytes(
            (run / c.UPSTREAM_ADAPTER.format(step=step)).read_bytes())
    monkeypatch.setattr(eval_taste, "pull", lambda repo, patterns, dest: dest)
    monkeypatch.setattr(dpo_v2, "pull", lambda repo, patterns, dest: dest)
    ecfg = EvalConfig()
    (out / ecfg.refs_dir).mkdir(parents=True)
    (out / ecfg.old_dir).mkdir(parents=True)
    for s in ecfg.styles:
        Image.new("RGB", (64, 64), (10, 80, 120)).save(out / ecfg.refs_dir / f"{s}.png")
    Image.new("RGB", (64, 64), (200, 80, 20)).save(out / ecfg.old_dir / "h05.png")
    for folder, adapter, steps, rank in ((dpo_v2.V2.push_folder, dpo_v2.ADAPTER, (50, 75, 100), 8),
                                         (DPO_FOLDER, DPO_ADAPTER, (100,), 16)):
        for step in steps:
            path = out / folder / adapter.replace(".safetensors", f"_step{step}.safetensors")
            path.parent.mkdir(parents=True, exist_ok=True)
            mods = model.attach(tiny_dit(), model.lora_names(32), rank, rank, step)
            for m in mods.values():
                m.B.data = torch.randn(m.B.shape) * 0.01
            save_file(model.lora_state(mods), str(path))
    settings = infer.Settings(steps=2, res=64, ref_px=64)
    FakeHub.calls = []
    single = eval_v6.run("single", out, 0, 100, True, settings, ecfg)
    assert list(single["arms"]) == ["v5_s800", "v6_s2", "v6_s4"] and single["picked_v6"] in ("v6_s2", "v6_s4")
    assert (out / c.EVAL_DIR / "locked12_v6_compare.jpg").exists()
    arm = json.loads((out / c.EVAL_DIR / "v6_s4" / "arm.json").read_text())
    assert arm["pdr"] and arm["layouts"]["with_ref"] > 0
    assert not json.loads((out / c.EVAL_DIR / "v5_s800" / "arm.json").read_text())["pdr"]
    monkeypatch.setattr(eval_v6, "run_arm", _count(eval_v6.run_arm, calls := []))
    both = eval_v6.run("compose", out, 4, 100, True, settings, ecfg)
    assert list(both["arms"])[3:] == ["v6_s4+taste0.5", "v6_s4+taste1.0"] and len(calls) == 5
    assert (out / c.EVAL_DIR / "handpicked_v6_compose.jpg").exists()
    styled = json.loads((out / c.EVAL_DIR / "handpicked_v2_summary.json").read_text())
    assert list(styled) == ["v5_s800", "v6_s4", "v6_s4+taste0.5", "v6_s4+taste1.0"]
    assert len(styled["v5_s800"]["records"]) == len(c.COMPOSE_ROWS)
    public = {p for repo, kind, patterns in FakeHub.calls if repo == c.PUBLIC_REPO for p in patterns}
    assert public == set(eval_v6.PUBLIC_PATTERNS) and not any("handpicked" in p for p in public)

    # taste v2 sheet
    monkeypatch.setattr(dpo_v2, "push", lambda *a, **k: None)
    cfg = EvalConfig(steps=2, res=64)
    summary = dpo_v2.evaluate(cfg, dpo_v2.V2, out, None)
    assert list(summary["benchmark"]) == ["base", "dpo v2 50", "dpo v2 75", "dpo v2 100"]
    assert summary["benchmark"]["dpo v2 100"]["weight_norm"] > 0 and summary["v1_dpo100_weight_norm"] > 0
    assert (out / "eval/dpo_v2/dpo_v2_grid.jpg").exists()


def _count(fn, calls: list):
    def wrapped(m, judges, faces, arm, out, cfg):
        calls.append(arm.name)
        return fn(m, judges, faces, arm, out, cfg)

    return wrapped
