"""cpu checks of the strength probe: the unmerged stack is additive, and the whole run on a tiny fake dit."""
from __future__ import annotations

import json
import pathlib as pl

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn

from test_tastedpo import eval_taste  # noqa: I001 - sets the paths
from test_pipeline import FakeSigLip
from v5_fakes import FakeJudges, image_slots, patch_qm, tiny_dit

from chameleon.qport import model as qm
from chameleon.v5 import infer, model
from experiments.flowdpo import siglip
from experiments.tastedpo import probe_taste
from experiments.tastedpo.config import DPO_ADAPTER, DPO_FOLDER, SFT_ADAPTER, SFT_FOLDER, EvalConfig
from experiments.tastedpo.probe_taste import attach_stack, stacked


def test_stack_is_additive() -> None:
    dit = nn.Module()
    dit.a, dit.b = nn.Linear(6, 5), nn.Linear(6, 5)
    x = torch.randn(3, 6)

    def adapter(name: str, rank: int) -> dict[str, torch.Tensor]:
        return {f"transformer.{name}.lora_A.weight": torch.randn(rank, 6),
                f"transformer.{name}.lora_B.weight": torch.randn(5, rank)}

    style, taste = adapter("a", 4), adapter("a", 2) | adapter("b", 2)
    delta = {n: sum(k * (s[f"transformer.{n}.lora_B.weight"] @ s[f"transformer.{n}.lora_A.weight"])
                    for s, k in ((style, 1.0), (taste, 0.4)) if f"transformer.{n}.lora_A.weight" in s)
             for n in ("a", "b")}
    want = {n: getattr(dit, n)(x) + x @ delta[n].T for n in delta}
    mods = attach_stack(dit, stacked([(style, 1.0), (taste, 0.4)]))
    for n in delta:
        torch.testing.assert_close(getattr(dit, n)(x), want[n])
    model.detach(dit, mods)
    assert type(dit.a) is nn.Linear and type(dit.b) is nn.Linear


def fake_encode_fp32(enc: object, proc: object, prompt: str, ims: list) -> tuple[torch.Tensor, torch.Tensor]:
    slots = torch.zeros(4 + image_slots(ims), dtype=torch.bool)
    slots[2:-2] = True
    return torch.randn(1, len(slots), 32), slots


def test_probe_runs_and_reuses_renders(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_qm(monkeypatch)
    monkeypatch.setattr(qm, "encode", fake_encode_fp32)  # the tiny dit is fp32
    monkeypatch.setattr(qm, "to_latents",
                        lambda core, ims: torch.randn(len(ims), ims[0].width * ims[0].height // 256, 64))
    monkeypatch.setattr(qm, "noise", lambda shape, seed: torch.randn(1, shape[0] * shape[1], 64))
    core = qm.Core(tiny_dit(), None, torch.zeros(1), torch.ones(1))
    monkeypatch.setattr(model, "load_models", lambda: (core, object(), object()))
    monkeypatch.setattr(siglip, "SigLip", FakeSigLip)
    monkeypatch.setattr(probe_taste, "Judges", FakeJudges)
    monkeypatch.setattr(probe_taste, "pin", lambda base, rev: None)
    monkeypatch.setattr(probe_taste, "check_base", lambda dit, base, rev: None)
    pulls: list[str] = []
    pushes: list[tuple[str | None, str, str]] = []
    monkeypatch.setattr(eval_taste, "pull", lambda repo, patterns, dest: dest)
    monkeypatch.setattr(probe_taste, "pull", lambda repo, patterns, dest: pulls.extend(patterns))
    for mod in (eval_taste, probe_taste):
        monkeypatch.setattr(mod, "push", lambda repo, folder, patterns, message, path_in_repo="", required=False:
                            pushes.extend((repo, path_in_repo, p) for p in patterns))
    cfg = EvalConfig(steps=2, res=128, ref_px=64)
    probe = probe_taste.ProbeConfig()

    v5 = tmp_path / "v5.safetensors"
    save_file(model.lora_state(model.attach(tiny_dit(), model.lora_names(32), 32, 32, 5)), str(v5))
    monkeypatch.setattr(infer, "adapter_path", lambda lora=None: v5)
    files = {}
    for kind, folder, adapter, step in (("sft", SFT_FOLDER, SFT_ADAPTER, 100), ("dpo", DPO_FOLDER, DPO_ADAPTER, 50),
                                        ("dpo", DPO_FOLDER, DPO_ADAPTER, 100)):
        path = tmp_path / folder / adapter.replace(".safetensors", f"_step{step}.safetensors")
        path.parent.mkdir(parents=True, exist_ok=True)
        state = model.lora_state(model.attach(tiny_dit(), model.lora_names(32), 16, 16, step))
        # nonzero, like a trained adapter
        save_file({k: torch.randn_like(v) * 0.01 if "lora_B" in k else v for k, v in state.items()}, str(path))
        files[kind, step] = path
    (tmp_path / cfg.refs_dir).mkdir(parents=True)
    (tmp_path / cfg.old_dir).mkdir(parents=True)
    for s in cfg.styles:
        Image.new("RGB", (64, 64), (10, 80, 120)).save(tmp_path / cfg.refs_dir / f"{s}.png")
    Image.new("RGB", (64, 64), (200, 80, 20)).save(tmp_path / cfg.old_dir / "h05.png")

    dpo = eval_taste.digest(files["dpo", 100])
    cached = [tmp_path / "eval/bench" / rel / f"{name}.png" for rel in ("base", f"dpo100-{dpo}-a1.0")
              for name, _ in eval_taste.PROMPTS]
    cached += [tmp_path / "taste_eval/style" / f"v5-{eval_taste.digest(v5)}" / f"{key}.png" for key in probe.rows]
    for path in cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (128, 128), (1, 2, 3)).save(path)
    calls: list[str] = []
    sample = infer.sample
    monkeypatch.setattr(infer, "sample", lambda *a: calls.append(a[1]) or sample(*a))

    before = {k: v.clone() for k, v in core.dit.state_dict().items()}
    probe_taste.run(cfg, probe, tmp_path, cfg.repo)
    assert len(calls) == 3 * 16 + 4 * 8  # dpo at 3, 5, 7 and the four compose columns; nothing cached is rendered
    after = core.dit.state_dict()
    assert after.keys() == before.keys() and all(torch.equal(after[k], v) for k, v in before.items())
    summary = json.loads((tmp_path / "eval/probe/probe_summary.json").read_text())
    assert list(summary["benchmark"]) == ["base", *(f"dpo100 @ {a}" for a in (1.0, 3.0, 5.0, 7.0))]
    assert len(summary["style"]) == 5 and all({"oneig", "csd", "siglip_ref"} <= set(r) for r in summary["style"].values())
    assert (tmp_path / "eval/probe/dpo_strength_probe.jpg").exists()
    assert (tmp_path / "taste_eval/probe/v5_light_compose_probe.jpg").exists()
    assert f"eval/bench/dpo100-{dpo}-a1.0/*" in pulls
    assert not any("style" in p or "compose" in p for repo, _, p in pushes if repo == cfg.repo)
    assert any("compose" not in p and "style" in p for repo, _, p in pushes if repo == cfg.refs_repo)
