"""cpu dry run of the v5 dataset build: stub embedders, synthetic candidates, the real filters and selection."""
from __future__ import annotations

import dataclasses as dc
import hashlib
import json
import pathlib as pl

import numpy as np
from PIL import Image
from v5_fakes import FakeJudges  # noqa: F401 - puts src on the path

from chameleon.v5 import captions, dataset, sources


def unit_vec(seed: str, d: int = 16) -> np.ndarray:
    v = np.random.default_rng(int(hashlib.sha1(seed.encode()).hexdigest()[:8], 16)).standard_normal(d)
    return (v / np.linalg.norm(v)).astype(np.float32)


class Stub:
    """random embeddings keyed by pixels; every fourth picture has a face."""

    def embed(self, name: str, ims: list[Image.Image]) -> np.ndarray:
        return np.stack([unit_vec(name + hashlib.sha1(im.tobytes()).hexdigest()) for im in ims])

    def text(self, prompts: list[str]) -> np.ndarray:
        return np.stack([unit_vec(p) for p in prompts])

    def faces(self, im: Image.Image) -> list[tuple[int, int, int, int]]:
        return [(100, 100, 400, 400)] if im.getpixel((0, 0))[0] % 4 == 0 else []

    def held(self) -> dict[str, Image.Image]:
        return {f"h{i}": Image.new("RGB", (64, 64), (i * 9, 3, 7)) for i in range(5)}


def make(tmp: pl.Path) -> list[sources.Cand]:
    rng = np.random.default_rng(0)
    out = []
    for source, units, per in (("mj", 3, 8), ("k1", 60, 4), ("wikiart", 20, 8), ("comix", 30, 6), ("oldbook", 8, 5)):
        for u in range(units):
            for k in range(per):
                cid = f"{source}_{u}_{k}"
                path = tmp / "pool" / source / f"{cid}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)).resize((800, 800)).save(path)
                remote = source in ("mj", "k1")
                out.append(sources.Cand(cid, source, f"{source}_u{u}", "k1:animation_comics" if source == "k1" else source,
                                        800, 800, str(path), "some/repo" if remote else None, None,
                                        f"images/{source}/{cid}.jpg"))
    return out


CFG = dc.replace(sources.Config(), pairs_min=60, pairs_max=420, weird_floor=-1.0)


def test_build(tmp_path: pl.Path) -> None:
    manifest = dataset.build(Stub(), make(tmp_path), tmp_path / "out", CFG)
    images = {i["id"]: i for i in manifest["images"]}
    assert manifest["pairs"] and len(manifest["pairs"]) <= CFG.pairs_max
    for p in manifest["pairs"]:
        assert p["ref"] != p["target"]
        assert images[p["ref"]]["style"] == images[p["target"]]["style"] == p["style"]
    assert np.unique([p["style"] for p in manifest["pairs"]], return_counts=True)[1].max() <= CFG.unit_cap_hard
    assert len({p["target"] for p in manifest["pairs"]}) == len(manifest["pairs"])
    for i in images.values():  # images without a hub copy are written into the folder, the others are not
        assert (tmp_path / "out" / i["file"]).exists() == (i["repo"] is None)
    assert json.loads((tmp_path / "out/manifest.json").read_text()) == json.loads(json.dumps(manifest))


def test_moodboards_and_filters(tmp_path: pl.Path) -> None:
    rows = []
    for board, photo in (("mb01_a", False), ("mb02_b", False), ("mb03_c", True)):
        (tmp_path / board).mkdir()
        Image.new("RGB", (341, 512)).save(tmp_path / board / f"{board}_1.png")
        rows.append(dict(moodboard=board, file=f"{board}_1.png", has_figure=True, photographic=photo))
    (tmp_path / "meta.jsonl").write_text("\n".join(map(json.dumps, rows)))
    got = sources.moodboards(tmp_path, drop=("mb02",), cartoon=("mb01",))
    assert [(c.unit, c.family, c.repo) for c in got] == [("mbd_mb01_a", "moodboard:cartoon", None)]
    k1 = dict(style_id="k1_0501_x", category="animation_comics", style_prompt="bold cel shaded cartoon")
    assert sources.k1_ok(k1)
    for bad in (dict(style_prompt="photoreal film still"), dict(category="photography_editorial_lighting"),
                dict(style_id="k1_0109_venetian")):
        assert not sources.k1_ok(k1 | bad)
    page = dict(page_class="story", detections=dict(fasterrcnn=dict(
        panels=[dict(bbox=[0, 0, 600, 700]), dict(bbox=[0, 0, 300, 300])], text=[], characters=[])))
    assert [b for b, _ in sources.page_panels(page, CFG)] == [(0, 0, 600, 700)]


def test_captions_resume(tmp_path: pl.Path, monkeypatch) -> None:
    (tmp_path / "images").mkdir()
    images = [dict(id=i, repo=None, rev=None, file=f"images/{i}.png") for i in ("a", "b")]
    for i in images:
        Image.new("RGB", (600, 600)).save(tmp_path / i["file"])
    manifest = dict(images=images, pairs=[dict(target="a"), dict(target="b")])
    (tmp_path / "captions.json").write_text(json.dumps(dict(a=dict(caption="an owl", scrubbed=False))))
    asked: list[str] = []

    def generate(enc, proc, ims, instructions, sample):
        asked.extend(instructions)
        return ["a wide view of a house on a hill"] * len(ims)

    monkeypatch.setattr(captions, "generate", generate)
    dataset.write_captions(manifest, tmp_path, None, None)
    got = json.loads((tmp_path / "captions.json").read_text())
    assert len(asked) == 1 and got["a"]["caption"] == "an owl" and got["b"]["caption"].startswith("a wide view")
    assert captions.style_hits("a red watercolour owl") == ["red", "watercolour"]
