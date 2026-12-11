"""cpu tests of v6-multi: sampler, token budget, multi-reference rope, extra_640n, the training step on a tiny fake dit,
eval bookkeeping and the hpsv3 batching (mocked).

    PYTHONPATH=src:.:tests pytest experiments/v6_multi/tests
"""
from __future__ import annotations

import collections
import json
import pathlib as pl
import random

import pytest
import torch
from PIL import Image

from v5_fakes import CFG, patch_qm, tiny_dit

from chameleon.qport import model as qm
from chameleon.qport.dit import SLOT, layout, rope_positions
from chameleon.v5 import model, train
from experiments.v6_multi import config as c
from experiments.v6_multi import dataset as ds
from experiments.v6_multi import eval_v6_multi as ev
from experiments.v6_multi import hpsv3_score as hps
from experiments.v6_multi import train_v6_multi as tv


# ---- sampler ---------------------------------------------------------------------------------------------------------


def draws(n_partners: int, n: int = 20000) -> tuple[collections.Counter, list[list[str]]]:
    partners = [f"r{i}" for i in range(n_partners)]
    got = [ds.pick_refs("r0", partners, ds.k_rng(1, step, 0)) for step in range(n)]
    return collections.Counter(len(g) for g in got), got


def test_two_image_units_give_one_reference() -> None:
    counts, got = draws(1, 200)
    assert counts == {1: 200} and all(g == ["r0"] for g in got)
    assert draws(0, 50)[1][0] == ["r0"]  # the pair's own reference even if the gates left no partner


@pytest.mark.parametrize("n_partners,ks", [(2, (2,)), (3, (2, 3)), (7, (2, 3, 4))])
def test_k_ratios(n_partners: int, ks: tuple[int, ...]) -> None:
    counts, got = draws(n_partners)
    assert set(counts) == {1, *ks}
    assert counts[1] / 20000 == pytest.approx(0.40, abs=0.015)
    for k in ks:
        assert counts[k] / 20000 == pytest.approx(0.60 / len(ks), abs=0.015)
    assert all(len(set(g)) == len(g) and "r0" in g for g in got)  # distinct, the pair's reference among them


def partner_fixture() -> tuple[list[dict], list[dict], dict[str, list[str]]]:
    release = [dict(style="u", ref="a", target="b", source="wikiart"), dict(style="u", ref="c", target="d", source="wikiart"),
               dict(style="v", ref="e", target="f", source="k1")]
    extra = ds.extra_pairs([dict(id=f"x{i}", group="G1") for i in range(3)])
    e = torch.eye(8)
    mix = lambda i, j, w: torch.nn.functional.normalize(w * e[i] + (1 - w) * e[j], dim=0)  # noqa: E731
    csd = {"a": e[0], "b": e[0], "c": e[0], "d": e[1], "e": e[2], "f": e[2]}  # d is another style
    dino = {"a": e[0], "b": e[1], "c": mix(0, 5, 0.9), "d": e[3], "e": e[4], "f": e[5]}  # c is a near copy of a
    floors = dict(wikiart=0.45, k1=0.40)
    return release, extra, ds.partner_map(release, extra, dino, csd, floors, 0.60)


def test_partners_follow_the_release_gates_and_exclude_the_target() -> None:
    _, _, partners = partner_fixture()
    assert all(t not in refs for t, refs in partners.items())
    assert partners["b"] == ["a", "c"]  # d fails the csd floor
    assert partners["a"] == ["b"]  # c is a near duplicate of a
    assert partners["d"] == ["c"]  # a release pair stays eligible whatever its scores
    assert partners["f"] == ["e"]
    assert partners["x0"] == ["x1", "x2"]  # curated groups: every other image


def test_target_never_among_refs_over_a_schedule() -> None:
    release, extra, partners = partner_fixture()
    pairs = release + extra
    cfg = train.Config(steps=60)
    plan = train.schedule(pairs, [(64, 64)] * len(pairs), [10] * len(pairs), cfg)
    for step, micro in enumerate(plan, 1):
        for s in (x for sub in micro for x in sub):
            pair = pairs[s.pair]
            refs = ds.pick_refs(pair["ref"], partners[pair["target"]], ds.k_rng(cfg.seed, step, s.slot))
            assert pair["target"] not in refs
    split = tv.k_split(plan, pairs, partners, cfg.seed)
    assert split["samples"] == 60 * 8 and split["k"]["0"] == pytest.approx(0.15 * 480, abs=12)
    assert split["k"]["2"] > 0 and split == tv.k_split(plan, pairs, partners, cfg.seed)  # deterministic


# ---- size ------------------------------------------------------------------------------------------------------------


def test_constant_token_budget() -> None:
    sides = {k: ds.ref_side(k) for k in range(1, 5)}
    assert sides == {1: 512, 2: 352, 3: 288, 4: 256}
    for k, side in sides.items():
        assert side % 32 == 0 and side * side >= 65536  # a vl slot, and above the processor's min_pixels
        assert 0.9 <= k * (side // 16) ** 2 / (512 // 16) ** 2 <= 1.0  # never more reference tokens than v5


def test_first_reference_augments_as_v5(monkeypatch: pytest.MonkeyPatch) -> None:
    im = Image.effect_noise((600, 400), 60).convert("RGB")
    data = train.Data([dict(ref="a", target="t", source="mj")], {}, {"a": im}, {}, {}, [])
    cfg = train.Config()
    names, refs = tv.sample_refs(data, train.Sample(0, train.FULL, 3), 7, cfg, {"t": ["a"]})
    plain = train.augment_ref(im, random.Random(f"{cfg.seed}:7:3"), cfg.ref_px, cfg.ref_scale)
    assert names == ["a"] and refs[0].tobytes() == plain.tobytes()
    assert tv.sample_refs(data, train.Sample(0, train.NOREF, 3), 7, cfg, {"t": ["a"]}) == ([], [])


# ---- rope ------------------------------------------------------------------------------------------------------------


def multi_slots(shapes: list[tuple[int, int]]) -> torch.Tensor:
    """text, then every reference's image slots with text between, as the chat template lays them out."""
    parts = [torch.zeros(3, dtype=torch.bool)]
    for h, w in shapes:
        parts += [torch.ones(h * w // SLOT, dtype=torch.bool), torch.zeros(4, dtype=torch.bool)]
    return torch.cat(parts)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_every_reference_has_its_own_frame_and_a_full_2d_grid(k: int) -> None:
    side = ds.ref_side(k) // 16
    shapes = [(side, side)] * k + [(8, 6)]
    slots = multi_slots(shapes[:-1])
    lay = layout(slots, shapes, CFG)
    frame, height, width = rope_positions(lay.image.tolist(), shapes)
    blocks = [(a, b) for a, b, is_text in lay.segments if not is_text] + [(lay.prefix, lay.image.numel())]
    assert [b - a for a, b in blocks] == [h * w for h, w in shapes]
    frames = []
    for (a, b), (h, w) in zip(blocks, shapes, strict=True):
        assert len(set(frame[a:b])) == 1  # one frame per image
        frames.append(frame[a])
        grid = set(zip(height[a:b], width[a:b], strict=True))
        assert grid == {(y, x) for y in range(-(h - h // 2), h // 2) for x in range(-(w - w // 2), w // 2)}
        assert len(grid) == h * w and any(height[a:b]) and any(width[a:b])  # every token has its own (y, x)
        rope = lay.rope[a:b, CFG.rope_axes[0] // 2:]
        assert not torch.allclose(rope, torch.ones_like(rope))  # unlike v6-pdr
    assert frames == sorted(frames) and len(set(frames)) == k + 1  # references in order, then the target


# ---- extra_640n ------------------------------------------------------------------------------------------------------


def staged(tmp_path: pl.Path, sizes: tuple[int, ...] = (4, 2, 3)) -> pl.Path:
    groups = []
    for g, n in enumerate(sizes):
        files = []
        for i in range(n):
            path = tmp_path / f"thing{i}_640_N ({g}).webp"
            Image.new("RGB", (640, 960), (g * 60, i * 50, 90)).save(path, lossless=True, xmp=b"<x>secret</x>")
            files.append(str(path))
        groups.append(dict(group_id=f"G{g}", style_summary="s", files=files))
    (tmp_path / "groups.json").write_text(json.dumps(dict(groups=groups)))
    ds.stage_extra(tmp_path / "groups.json", tmp_path / "extra")
    return tmp_path / "extra"


def test_extra_640n_loads_cleanly(tmp_path: pl.Path) -> None:
    root = staged(tmp_path)
    text = (root / "manifest.json").read_text()
    assert str(tmp_path) not in text  # relative paths only
    rows = ds.load_extra(root)
    assert len(rows) == 9 and len({r["id"] for r in rows}) == 9
    with Image.open(root / rows[0]["file"]) as im:
        assert im.size == (640, 960) and not {"xmp", "exif"} & set(im.info) and im.getpixel((0, 0)) == (0, 0, 90)
    images, pairs = ds.extra_images(rows), ds.extra_pairs(rows)
    assert len(pairs) == 4 * 3 + 2 + 3 * 2
    assert all(p["ref"] != p["target"] and images[p["ref"]]["style"] == images[p["target"]]["style"] == p["style"]
               for p in pairs)
    assert train.target_size(images[rows[0]["id"]], train.Config().tiers) == (640, 960)  # trained at native size
    (root / rows[0]["file"]).unlink()
    with pytest.raises(FileNotFoundError):
        ds.load_extra(root)


def test_gates_hook_grows_upstreams_dicts(tmp_path: pl.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = staged(tmp_path)
    release = [dict(style="u", ref="a", target="b", source="mj")]

    def fake_release(pairs, images, ims, sha, cfg, out):
        (out / "gates.json").write_text(json.dumps(dict(thresholds=dict(
            coherence_human=0.45, coherence_generated=0.4, dino_pair_max=0.6))))
        return pairs

    monkeypatch.setattr(tv, "release_pairs", fake_release)
    images, ims = {}, {i: Image.new("RGB", (64, 64)) for i in "ab"}
    partners: dict = {}
    got = tv.gates(release, images, ims, "sha", train.Config(), tmp_path, root=root, partners=partners,
                   embed=lambda ids, pics: ({i: torch.ones(2) / 2**0.5 for i in ids},) * 2)
    assert len(got) == 1 + 20 and len(images) == 9 and len(ims) == 11
    assert partners["b"] == ["a"] and partners["a"] == [] and len(partners["n640_g0_0"]) == 3  # a near copy: one way only
    assert json.loads((tmp_path / "partners.json").read_text()) == partners


# ---- training step ----------------------------------------------------------------------------------------------------


def test_micro_batch_with_three_references(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_qm(monkeypatch)
    monkeypatch.setattr(c, "REF_PX", 128)  # keep the tiny forward tiny
    seen: dict = {}

    def encode(enc, proc, prompt, refs):
        shapes = [(im.height // 16, im.width // 16) for im in refs]
        seen.update(prompt=prompt, sides=[im.size for im in refs])
        slots = multi_slots(shapes)
        return torch.randn(1, len(slots), CFG.context_dim), slots

    monkeypatch.setattr(qm, "encode", encode)
    monkeypatch.setattr(qm, "to_latents",
                        lambda core, ims: torch.randn(len(ims), ims[0].width * ims[0].height // 256, 64))
    names = ["a", "b", "c"]
    data = train.Data([dict(ref="a", target="t", source="mj")], {"t": "a fox"},
                      {n: Image.new("RGB", (200, 160), (200, 40, 40)) for n in names},
                      {"t": torch.randn(16, 64)}, {"t": (4, 4)}, [(64, 64)])
    dit = tiny_dit()
    mods = model.attach(dit, model.lora_names(len(dit.transformer_blocks)), 2, 2, 0)
    core = qm.Core(dit, None, torch.zeros(1), torch.ones(1))
    monkeypatch.setattr(ds, "draw_k", lambda n, rng: 3)
    loss = tv.micro_batch(core, None, None, data, [train.Sample(0, train.FULL, 0)], 1, torch.Generator().manual_seed(0),
                          (0, 0), train.Config(), partners={"t": names})
    loss.backward()
    side = ds.ref_side(3)
    assert seen["sides"] == [(side, side)] * 3 and seen["prompt"].startswith(train.TRIGGER)
    assert torch.isfinite(loss) and mods["transformer_blocks.0.attn.to_q"].B.grad.norm() > 0


def test_micro_loss_rejects_slot_mismatch() -> None:
    slots = multi_slots([(4, 4)])
    with pytest.raises(ValueError):
        tv.micro_loss(None, (torch.zeros(1, len(slots), 4), slots), torch.zeros(1, 32, 64), torch.zeros(1, 4, 64),
                      torch.zeros(1, 1, 1), torch.zeros(1, 4, 64), [(4, 4), (4, 4)], (2, 2), train.Config())


# ---- eval bookkeeping ------------------------------------------------------------------------------------------------


def test_multi_ref_ids_exclude_the_caption_target() -> None:
    meta = [dict(style_id="s", image_id=f"s__{i}") for i in "abcd"]
    pairs = [dict(eval_group="v1_locked_12", style_id="s", ref_image_id="s__c", target_image_id="s__a"),
             dict(eval_group="other", style_id="s", ref_image_id="s__a", target_image_id="s__b")]
    assert ev.multi_ref_ids(meta, pairs) == {"s": ["s__c", "s__b", "s__d"]}


def test_combine_and_summarise() -> None:
    per_ref = [dict(oneig=a, csd=a, dino_gram=a, dino_leakage=leak, clip_t=0.2)
               for a, leak in ((0.9, 0.1), (0.5, 0.3), (0.4, 0.8))]
    got = ev.combine(per_ref, 2)
    assert got["oneig"] == 0.9 and got["set_oneig"] == pytest.approx(0.6) and got["leak_used"] == 0.3
    records = [dict(id=f"locked/v5_s800/k{k}/s", arm="v5_s800", k=k, name="s", latency_s=2.0) | ev.combine(per_ref, k)
               for k in (1, 2)]
    summary = ev.summarise(records, {"locked/v5_s800/k1/s": dict(mu=7.0, sigma=1.0)})
    assert summary["single"]["v5_s800"]["hpsv3"] == 7.0 and summary["single"]["v5_s800"]["n"] == 1
    assert summary["multi"]["v5_s800"]["2"]["hpsv3"] is None and summary["multi"]["v5_s800"]["2"]["leak_used"] == 0.3


def test_rescore_pairs_by_prompt() -> None:
    jobs = [dict(id=f"taste/{col}/{n}", image="x", prompt="p") for col in ("base", "dpo_v2_s50") for n in "ab"]
    got = ev.rescore(jobs, {j["id"]: dict(mu=mu) for j, mu in zip(jobs, (1.0, 3.0, 2.0, 2.5), strict=True)})
    assert got["dpo_v2_s50"]["delta_vs_base"] == 0.25 and got["dpo_v2_s50"]["wins_vs_base"] == 1
    assert got["base"]["hpsv3"] == 2.0


# ---- hpsv3 (mocked) -------------------------------------------------------------------------------------------------


class FakeHPS:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], list[str]]] = []

    def reward(self, paths: list[str], prompts: list[str]) -> torch.Tensor:
        self.calls.append((paths, prompts))
        return torch.tensor([[float(len(p)), 1.0] for p in prompts], dtype=torch.bfloat16)


def test_hpsv3_batches_resumes_and_keeps_order(tmp_path: pl.Path) -> None:
    jobs = [hps.Job(f"j{i}", f"{i}.png", "x" * (i + 1)) for i in range(7)]
    assert [len(b) for b in hps.batched(jobs, 3)] == [3, 3, 1]
    fake, saved = FakeHPS(), []
    got = hps.score(fake, jobs, tmp_path, {"j2": dict(mu=-1.0, sigma=0.0)}, batch=4, save=lambda s: saved.append(len(s)))
    assert [len(p) for p, _ in fake.calls] == [4, 2] and saved == [5, 7]
    assert fake.calls[0][0][0] == str(tmp_path / "0.png") and "2.png" not in " ".join(fake.calls[0][0])
    assert got["j6"] == dict(mu=7.0, sigma=1.0) and got["j2"]["mu"] == -1.0


def test_hpsv3_rejects_a_wrong_shape_and_duplicate_ids(tmp_path: pl.Path) -> None:
    class Bad:
        def reward(self, paths, prompts):
            return torch.zeros(len(paths))

    with pytest.raises(ValueError):
        hps.score(Bad(), [hps.Job("a", "a.png", "p")], tmp_path)
    (tmp_path / "jobs.json").write_text(json.dumps([dict(id="a", image="a", prompt="p")] * 2))
    with pytest.raises(ValueError):
        hps.load_jobs(tmp_path / "jobs.json")
