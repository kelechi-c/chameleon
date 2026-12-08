"""cpu checks of the v5 inference and eval entry points: cli, published adapter layout, render plumbing."""
import json
import pathlib as pl
import types

import pytest
import safetensors.torch as st
import torch
from PIL import Image
from v5_fakes import FakeJudges, patch_qm, tiny_dit

from chameleon.v5 import benchmark, evaluate, infer, model
from chameleon.v5.common import LORA_FILE, LORA_REPO, TRIGGER

SMALL = infer.Settings(steps=2, res=64, ref_px=64, long_side=96)


def test_args() -> None:
    a = infer.parse_args(["--ref", "r.png", "--prompt", "a fox"])
    assert (a.prompt, a.source, a.seed, a.out, a.lora) == ("a fox", None, 1234, "out.png", None)
    assert infer.parse_args(["--ref", "r.png", "--source", "p.png"]).source == "p.png"
    for bad in ([], ["--ref", "r.png"], ["--ref", "r.png", "--prompt", "x", "--source", "p.png"]):
        with pytest.raises(SystemExit):
            infer.parse_args(bad)


def test_release_settings() -> None:
    cfg = infer.Settings()
    assert (cfg.steps, cfg.res, cfg.ref_px) == (20, 768, 512)
    assert TRIGGER == "qwen_styleref_transfer, Use image 1 as the exact style reference. "
    assert infer.photo_size(1000, 1500) == (544, 832)
    grid = model.base_sigmas(20, 48 * 48)
    assert len(grid) == 20 and grid[0] == 1.0 and abs(grid[-1] - 0.02) < 1e-6 and grid == sorted(grid, reverse=True)


def test_default_adapter_is_the_published_file(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo, name: seen.append((repo, name)) or "/x")
    assert infer.adapter_path() == pl.Path("/x") and seen == [(LORA_REPO, LORA_FILE)]
    assert infer.adapter_path("a.safetensors") == pl.Path("a.safetensors") and len(seen) == 1


def test_adapter_layout_and_round_trip(tmp_path: pl.Path) -> None:
    names = model.lora_names(32)
    assert len(names) == 226  # the published file holds 452 tensors
    dit = tiny_dit()
    mods = model.attach(dit, names, 4, 4, 0)
    for m in mods.values():
        torch.nn.init.normal_(m.B, std=0.02)
    state = model.lora_state(mods, torch.bfloat16)
    assert len(state) == 452 and "transformer.txt_in.in_layer.lora_A.weight" in state
    st.save_file(state, str(tmp_path / "a.safetensors"))
    model.detach(dit, mods)
    assert dit.state_dict().keys() == tiny_dit().state_dict().keys()
    back = model.load_adapter(dit, tmp_path / "a.safetensors")
    assert sorted(back) == sorted(names)
    torch.testing.assert_close(back[names[3]].B.float(), mods[names[3]].B.float(), atol=1e-3, rtol=1e-2)
    with pytest.raises(ValueError):
        model.load_lora(back, dict(list(state.items())[:-2]))


def test_generate_and_restyle(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_qm(monkeypatch)
    seen = []
    from chameleon.qport import model as qm

    fake = qm.encode
    monkeypatch.setattr(qm, "encode", lambda e, p, prompt, ims: seen.append((prompt, [i.size for i in ims])) or fake(e, p, prompt, ims))
    m = infer.Models(types.SimpleNamespace(dit=tiny_dit(torch.bfloat16)), None, None)
    ref = Image.new("RGB", (100, 60), "red")
    assert infer.generate(m, ref, "a fox", 1, SMALL).size == (64, 64)
    assert seen[-1] == (TRIGGER + "a fox", [(64, 64)])
    out = infer.restyle(m, Image.new("RGB", (100, 150), "blue"), ref, 1, "the pose", SMALL)
    assert out.size == (64, 96)
    prompt, sizes = seen[-1]  # source first, style reference second
    assert sizes == [(64, 96), (64, 64)] and prompt.startswith("qwen_styleref_transfer, Use image 2 as")
    assert prompt.endswith("while preserving the pose.")
    assert infer.sample(m, "a fox", [], 1, (64, 64), 2).size == (64, 64)


def test_eval_dry_run(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_qm(monkeypatch)
    cases = [benchmark.Case(f"s{i}", i, f"a woman {i}", "r", "f") for i in range(12)]
    held = {f"h{n:02d}": Image.new("RGB", (224, 341), "red") for n in range(1, 15)}
    monkeypatch.setattr(benchmark, "locked_cases", lambda: cases)
    monkeypatch.setattr(benchmark, "locked_refs", lambda c: {x.style: Image.new("RGB", (64, 64), "red") for x in c})
    monkeypatch.setattr(benchmark, "handpicked_refs", lambda: held)
    dit = tiny_dit(torch.bfloat16)
    mods = model.attach(dit, model.lora_names(32), 4, 4, 0)
    st.save_file(model.lora_state(mods), str(tmp_path / "a.safetensors"))
    model.detach(dit, mods)
    m = infer.Models(types.SimpleNamespace(dit=dit), None, None)
    evaluate.evaluate(m, FakeJudges(), lambda im: [(8, 8, 40, 40)], tmp_path / "a.safetensors", TRIGGER, tmp_path, SMALL)
    s = json.loads((tmp_path / "eval_summary.json").read_text())
    assert {g: v["n"] for g, v in s["means"].items()} == dict(locked12=12, handpicked=56, h03=2)
    assert s["face"]["n"] == 12 + 14 + 2 and (tmp_path / "sheet.jpg").exists()
    assert dit.state_dict().keys() == tiny_dit().state_dict().keys()
