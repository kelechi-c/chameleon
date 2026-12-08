"""Build the v5 style-pair set: candidates -> clip / csd / dino / face scores -> filters (size, weirdness per family, face
realism, held-out phash and csd) -> pair selection under composition quotas -> content-only captions of the targets.

    python -m chameleon.v5.dataset --out data/v5 [--moodboards DIR]

writes manifest.json, captions.json, gates.json, config.json and images/ into --out. needs one gpu; a relaunch reuses a
written manifest and continues the captions. the set the release trained on is published separately (see the readme):
a fresh build follows the same rules but is not identical to it.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses as dc
import json
import pathlib as pl
import random
import shutil
import sys
import typing as tp
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from chameleon.v5 import benchmark, captions, sources
from chameleon.v5.common import say, write_json
from chameleon.v5.faces import FACE_DRAWN, FACE_PHOTO, Faces, face_crop
from chameleon.v5.sources import Cand, Config, shrink

GENERATED: tuple[str, ...] = ("mj", "k1", "moodboard")
HUMAN: tuple[str, ...] = ("wikiart", "comix", "oldbook")
CARTOON_FAMILIES: tuple[str, ...] = ("comix", "oldbook", "k1:animation_comics", "k1:illustration_editorial",
                                     "moodboard:cartoon")


STYLIZED: tuple[str, ...] = (
    "a cartoon", "a flat vector illustration", "a woodcut print", "a linocut print", "a cubist painting",
    "an expressionist painting", "a hand-made zine page", "a collage artwork", "a japanese ukiyo-e print",
    "a rubber hose animation drawing", "a comic book panel", "a naive painting")
REALISTIC: tuple[str, ...] = ("a photograph", "a realistic oil painting", "a 3d render")
TAG_PROMPTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "figure": (("a picture of a person", "a drawing of a person", "a cartoon character", "a portrait of a woman",
                "a group of people"),
               ("a landscape with no people", "a still life of objects", "a picture of an animal",
                "a building or street with no people", "an abstract pattern", "a page of text")),
    "woman": (("a picture of a woman", "a picture of a girl", "a female character"),
              ("a picture of a man", "a male character", "a landscape with no people", "a picture of an object",
               "a picture of an animal")),
    "close": (("a close-up portrait of a face", "a head and shoulders portrait"),
              ("a full body figure", "a wide scene with small figures", "a landscape with no people",
               "a picture of an object")),
}


@dc.dataclass(frozen=True)
class Scored:
    """A candidate with its filter measurements."""

    cand: Cand
    weird: float
    face_margin: float | None
    figure: bool
    woman: bool
    close: bool
    held_phash: int


@dc.dataclass(frozen=True)
class Pair:
    """Directed (reference, target) pair of one style unit."""

    style: str
    ref: str
    target: str
    source: str
    family: str


def phash(im: Image.Image) -> np.ndarray:
    """64-bit dct perceptual hash plus a 64-bit gradient hash."""
    a = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    n = np.arange(32)
    basis = np.cos(np.pi * (2 * n[None] + 1) * n[:, None] / 64)
    d = (basis @ a @ basis.T)[:8, :8].flatten()
    g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    return np.concatenate([d > np.median(d[1:]), (g[:, 1:] > g[:, :-1]).flatten()])


class Backend(tp.Protocol):
    """The model calls of the build (stubbed in the cpu tests)."""

    def embed(self, name: str, ims: list[Image.Image]) -> np.ndarray: ...

    def text(self, prompts: list[str]) -> np.ndarray: ...

    def faces(self, im: Image.Image) -> list[tuple[int, int, int, int]]: ...

    def held(self) -> dict[str, Image.Image]: ...


class Real:
    """Judges (clip / csd / dino, fp32 outputs), the yunet face detector and the held-out references."""

    def __init__(self, cfg: Config) -> None:
        from chameleon.v5.judges import Judges

        self.judges = Judges()
        self.faces = Faces(cfg.face_score_min)

    def embed(self, name: str, ims: list[Image.Image]) -> np.ndarray:
        return self.judges.embed(name, ims, bs=64).float().numpy()

    def text(self, prompts: list[str]) -> np.ndarray:
        return self.judges.text(prompts).float().numpy()

    def held(self) -> dict[str, Image.Image]:
        return benchmark.held_refs()


def margin(image: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Best positive minus best negative cosine, per image row."""
    return (image @ pos.T).max(1) - (image @ neg.T).max(1)


def prob(image: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Clip zero-shot probability mass of the positive prompts (logit scale 100)."""
    logits = 100.0 * (image @ np.concatenate([pos, neg]).T)
    p = np.exp(logits - logits.max(1, keepdims=True))
    return p[:, :len(pos)].sum(1) / p.sum(1)


@dc.dataclass(frozen=True)
class Scores:
    """Per-candidate measurements plus the embeddings the gates need."""

    items: list[Scored]
    csd: np.ndarray  # (n, d)
    dino: np.ndarray  # (n, d)
    held_csd: np.ndarray  # (n, n_held)
    held_names: list[str]


def score(backend: Backend, cands: list[Cand], cfg: Config, chunk: int = 512) -> Scores:
    """Clip weirdness / tags / face realism, csd and dino embeddings, held-out distances."""
    held = backend.held()
    held_names = list(held)
    held_csd_emb = backend.embed("csd", [held[n] for n in held_names])
    held_hash = np.stack([phash(held[n]) for n in held_names])
    text = {k: backend.text(list(v)) for k, v in
            dict(sty=STYLIZED, real=REALISTIC, photo=FACE_PHOTO, drawn=FACE_DRAWN).items()}
    tag_text = {k: (backend.text(list(p)), backend.text(list(n))) for k, (p, n) in TAG_PROMPTS.items()}

    def thumb(c: Cand) -> tuple[Image.Image, np.ndarray]:
        with Image.open(c.path) as im:
            small = shrink(im, cfg.thumb_short)
        return small, phash(small)

    items: list[Scored] = []
    csds: list[np.ndarray] = []
    dinos: list[np.ndarray] = []
    for a in range(0, len(cands), chunk):
        part = cands[a:a + chunk]
        with ThreadPoolExecutor(16) as pool:
            loaded = list(pool.map(thumb, part))
        ims = [im for im, _ in loaded]
        clip = backend.embed("clip", ims)
        csds.append(backend.embed("csd", ims))
        dinos.append(backend.embed("dino", ims))
        weird = margin(clip, text["sty"], text["real"])
        tags = {k: prob(clip, *v) for k, v in tag_text.items()}
        crops: list[Image.Image] = []
        owner: list[int] = []
        area = np.zeros(len(part))
        for i, c in enumerate(part):
            with Image.open(c.path) as im:
                full = im.convert("RGB")
            for box in backend.faces(full):
                crop = face_crop(full, box)
                if min(crop.size) >= 24:
                    crops.append(crop)
                    owner.append(i)
                    area[i] = max(area[i], (box[2] - box[0]) * (box[3] - box[1]) / (full.width * full.height))
        worst: dict[int, float] = {}
        if crops:
            m = margin(backend.embed("clip", crops), text["photo"], text["drawn"])
            for i, v in zip(owner, m, strict=True):
                worst[i] = max(worst.get(i, -1.0), float(v))
        for i, c in enumerate(part):
            known = dict(c.meta)
            figure = known.get("figure", bool(tags["figure"][i] > 0.5 or area[i] >= cfg.face_close_area))
            woman = known.get("woman", bool(figure and tags["woman"][i] > 0.5))
            close = bool(figure and (area[i] >= cfg.face_close_area or known.get("close", tags["close"][i] > 0.5)))
            items.append(Scored(c, float(weird[i]), worst.get(i), figure, woman, close,
                                int((held_hash != loaded[i][1]).sum(1).min())))
        say(f"scored {a + len(part)}/{len(cands)}")
    csd = np.concatenate(csds).astype(np.float32)
    return Scores(items, csd, np.concatenate(dinos).astype(np.float32),
                  csd @ held_csd_emb.astype(np.float32).T, held_names)


def quantiles(values: tp.Sequence[float]) -> list[float]:
    """0 / 10 / 25 / 50 / 75 / 90 / 100 % points."""
    return [round(float(q), 4) for q in np.quantile(values, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])] if len(values) else []


def size_ok(c: Cand, cfg: Config) -> bool:
    """Minimum native short side to be used at all; midjourney tiles and moodboards (small-bucket targets) are exempt.
    k1 is 512 or 768 px: a 512 px image can still serve as a reference (references run at 512 px)."""
    if c.source in ("mj", "moodboard"):
        return True
    return min(c.width, c.height) >= (cfg.min_short_relaxed if c.source in ("wikiart", "comix", "k1") else cfg.min_short)


def target_ok(c: Cand, cfg: Config) -> bool:
    """Whether the image is large enough to be a target (k1 targets need the full 768 px)."""
    return c.source != "k1" or min(c.width, c.height) >= cfg.min_short


def filter_images(s: Scores, cfg: Config) -> tuple[list[int], dict]:
    """Apply size, per-family weirdness, face realism, held-out phash and held-out csd; returns kept rows + report."""
    drops: dict[str, list[int]] = {k: [] for k in ("size", "face", "weird", "held_phash", "held_unit")}
    sized = [i for i, x in enumerate(s.items) if size_ok(x.cand, cfg)]
    drops["size"] = sorted(set(range(len(s.items))) - set(sized))
    families: dict[str, list[int]] = {}
    for i in sized:
        families.setdefault(s.items[i].cand.family, []).append(i)
    thresholds = {}
    for fam, rows in sorted(families.items()):
        values = [s.items[i].weird for i in rows]
        # moodboards are hand-picked: the photo-beats-art floor applies, the keep-the-top-part cut does not
        cut = cfg.weird_floor if fam.startswith("moodboard") else max(
            cfg.weird_floor, float(np.quantile(values, cfg.weird_quantile)))
        thresholds[fam] = dict(n=len(rows), threshold=round(cut, 4), below_floor=sum(v < cfg.weird_floor for v in values),
                               quantiles=quantiles(values))
    kept = []
    for i in sized:
        x = s.items[i]
        if x.face_margin is not None and x.face_margin > cfg.face_margin_max:
            drops["face"].append(i)
        elif x.weird < thresholds[x.cand.family]["threshold"]:
            drops["weird"].append(i)
        elif x.held_phash <= cfg.phash_held_max:
            drops["held_phash"].append(i)
        else:
            kept.append(i)
    units: dict[str, list[int]] = {}
    for i in kept:
        units.setdefault(s.items[i].cand.unit, []).append(i)
    near = {}
    for unit, rows in units.items():
        mean = s.held_csd[rows].mean(0)
        k = int(mean.argmax())
        near[unit] = (float(mean[k]), s.held_names[k])
    gone = {u for u, (v, _) in near.items() if v >= cfg.csd_held_max}
    drops["held_unit"] = [i for i in kept if s.items[i].cand.unit in gone]
    kept = [i for i in kept if s.items[i].cand.unit not in gone]
    faces = [x.face_margin for x in s.items if x.face_margin is not None]
    top = sorted(near.items(), key=lambda kv: -kv[1][0])[:20]
    report = dict(
        candidates=len(s.items), kept=len(kept),
        dropped={k: len(v) for k, v in drops.items()},
        dropped_by_source={k: dict(collections.Counter(s.items[i].cand.source for i in v)) for k, v in drops.items()},
        weirdness=thresholds,
        face=dict(threshold=cfg.face_margin_max, images_with_face=len(faces), quantiles=quantiles(faces),
                  rejected_by_source=dict(collections.Counter(s.items[i].cand.source for i in drops["face"]))),
        held=dict(csd_max=cfg.csd_held_max, refs=len(s.held_names),
                  dropped_units={u: near[u] for u in sorted(gone)},
                  closest_units=[dict(unit=u, csd=round(v, 4), held=h) for u, (v, h) in top],
                  min_phash=min((x.held_phash for x in s.items), default=None)),
        rows=dict(face=drops["face"], weird=drops["weird"]))
    return kept, report


def unit_pairs(rows: list[int], s: Scores, cap: int, cfg: Config, rng: random.Random) -> tuple[list[tuple[int, int]], int]:
    """Up to `cap` (ref, target) pairs of one unit, each image target at most once; also the near-duplicate count."""
    every = [(a, b) for a in rows for b in rows if a != b and target_ok(s.items[b].cand, cfg)]
    ok = [(a, b) for a, b in every if float(s.dino[a] @ s.dino[b]) <= cfg.dino_pair_max]
    jitter = {p: rng.random() for p in ok}
    used_ref: collections.Counter[int] = collections.Counter()
    used_tgt: set[int] = set()
    out: list[tuple[int, int]] = []

    def key(p: tuple[int, int]) -> tuple:
        ref, tgt = s.items[p[0]], s.items[p[1]]
        return (not (ref.figure and tgt.figure), not (tgt.woman or tgt.close), used_ref[p[0]], jitter[p])

    while len(out) < min(cap, cfg.unit_cap_hard):
        free = [p for p in ok if p[1] not in used_tgt]
        if not free:
            break
        best = min(free, key=key)
        out.append(best)
        used_tgt.add(best[1])
        used_ref[best[0]] += 1
    return out, len(every) - len(ok)


def image_record(x: Scored) -> dict:
    """Manifest entry of one image."""
    c = x.cand
    return dict(id=c.id, style=c.unit, source=c.source, family=c.family,
                part="a" if min(c.width, c.height) < 512 else "b",  # "a" = 320x480 bucket when it is a target
                width=c.width, height=c.height, repo=c.repo, rev=c.rev, file=c.file,
                figure=x.figure, woman=x.woman, close=x.close, weird=round(x.weird, 4),
                face_margin=None if x.face_margin is None else round(x.face_margin, 4))


def flags(p: Pair, images: dict[str, dict]) -> dict[str, bool]:
    """Composition flags of one pair."""
    ref, tgt = images[p.ref], images[p.target]
    return dict(figure=ref["figure"] and tgt["figure"], women_close=tgt["woman"] or tgt["close"],
                cartoon=tgt["family"] in CARTOON_FAMILIES, generated=p.source in GENERATED)


def shares(pairs: list[Pair], images: dict[str, dict]) -> dict[str, float]:
    """Share of pairs carrying each composition flag."""
    n = max(1, len(pairs))
    got = [flags(p, images) for p in pairs]
    return {k: round(sum(f[k] for f in got) / n, 4) for k in ("figure", "women_close", "cartoon", "generated")}


def drop_one(pairs: list[Pair], among: list[int]) -> None:
    """Pop one of the `among` positions, from the unit with the most pairs so units survive."""
    count = collections.Counter(p.style for p in pairs)
    pairs.pop(max(among, key=lambda i: (count[pairs[i].style], i)))


def rebalance(pairs: list[Pair], images: dict[str, dict], cfg: Config) -> list[Pair]:
    """Trim human pairs that do not help a failing quota, never below pairs_min (generated pairs all stay)."""
    pairs = list(pairs)
    floors = dict(figure=cfg.figure_min, women_close=cfg.women_close_min, cartoon=cfg.cartoon_min)
    while len(pairs) > cfg.pairs_min:
        have = shares(pairs, images)
        failing = [k for k, v in floors.items() if have[k] < v]
        bad = [i for i, p in enumerate(pairs)
               if p.source in HUMAN and not any(flags(p, images)[k] for k in failing)]
        if not failing or not bad:
            break
        drop_one(pairs, bad)
    return pairs


def compose(generated: list[Pair], human: dict[str, list[Pair]], images: dict[str, dict],
            cfg: Config) -> tuple[list[Pair], dict]:
    """Every generated pair, then human pairs up to pairs_max in the budget proportions, then the quotas."""
    weights = {s: w for s, w, _ in cfg.human_budget}
    room = max(0, cfg.pairs_max - len(generated))
    quota = {s: min(len(human.get(s, [])), int(room * w / sum(weights.values()))) for s, w in weights.items()}
    while sum(quota.values()) < room:  # hand a short source's share to the others
        spare = [s for s in quota if quota[s] < len(human.get(s, []))]
        if not spare:
            break
        quota[max(spare, key=lambda s: len(human[s]) - quota[s])] += 1
    chosen = list(generated)
    for source, n in quota.items():
        part = list(human.get(source, []))
        while len(part) > n:
            drop_one(part, list(range(len(part))))
        chosen += part
    pairs = rebalance(chosen, images, cfg)
    have = shares(pairs, images)
    units = len({p.style for p in pairs})
    return pairs, dict(
        composition=have | dict(pairs=len(pairs), units=units),
        targets_met=dict(pairs=cfg.pairs_min <= len(pairs) <= cfg.pairs_max, units=units >= 150,
                         figure=have["figure"] >= cfg.figure_min, women_close=have["women_close"] >= cfg.women_close_min,
                         cartoon=have["cartoon"] >= cfg.cartoon_min),
        human_quota=quota)


def pairs_by_source(s: Scores, kept: list[int], cfg: Config) -> tuple[dict[str, list[Pair]], dict]:
    """All candidate pairs per source, units ordered with figure-rich ones favoured. moodboards pair every ordered
    in-group pair (curated, weighted up); other units give each image as target at most once, at most 8 pairs."""
    caps = {src: cap for src, _, cap in cfg.human_budget}
    images = {x.cand.id: image_record(x) for x in s.items}
    units: dict[str, dict[str, list[int]]] = {}
    for i in kept:
        units.setdefault(s.items[i].cand.source, {}).setdefault(s.items[i].cand.unit, []).append(i)
    out: dict[str, list[Pair]] = {}
    report: dict[str, tp.Any] = dict(per_source={}, dino_dropped_directed_pairs=0)
    for source, by_unit in units.items():
        built: dict[str, list[Pair]] = {}
        for unit, rows in sorted(by_unit.items()):
            if source == "moodboard":
                every = [(a, b) for a in rows for b in rows if a != b]
                got = [p for p in every if float(s.dino[p[0]] @ s.dino[p[1]]) <= cfg.dino_pair_max]
                dup = len(every) - len(got)
            else:
                got, dup = unit_pairs(rows, s, caps.get(source, cfg.unit_cap_hard), cfg,
                                      random.Random(f"{cfg.seed}:{unit}"))
            report["dino_dropped_directed_pairs"] += dup
            if got:
                built[unit] = [Pair(unit, s.items[a].cand.id, s.items[b].cand.id, source, s.items[b].cand.family)
                               for a, b in got]
        order = sorted(built, key=lambda u: -(random.Random(f"{cfg.seed}:order:{u}").random()
                                              + 0.7 * shares(built[u], images)["figure"]))
        out[source] = [p for u in order for p in built[u]]
        report["per_source"][source] = dict(available_pairs=len(out[source]), available_units=len(built))
    return out, report


def select(s: Scores, kept: list[int], cfg: Config) -> tuple[list[Pair], dict]:
    """Pair every kept unit and compose the set."""
    built, report = pairs_by_source(s, kept, cfg)
    images = {x.cand.id: image_record(x) for x in s.items}
    generated = [p for src in GENERATED for p in built.get(src, [])]
    pairs, composed = compose(generated, {src: built.get(src, []) for src in HUMAN}, images, cfg)
    return pairs, report | composed


def counts(pairs: list[Pair], images: dict[str, dict]) -> dict:
    """Pairs / units / images per source and per style family, and the generated split."""
    def table(key: str) -> dict:
        got: dict[str, list[Pair]] = {}
        for p in pairs:
            got.setdefault(getattr(p, key), []).append(p)
        return {k: dict(pairs=len(v), units=len({p.style for p in v}),
                        images=len({i for p in v for i in (p.ref, p.target)})) for k, v in sorted(got.items())}

    gen = sum(p.source in GENERATED for p in pairs)
    relaxed = sum(i["source"] in ("wikiart", "comix") and min(i["width"], i["height"]) < 768 for i in images.values())
    k1_small = sum(i["source"] == "k1" and min(i["width"], i["height"]) < 768 for i in images.values())
    return dict(per_source=table("source"), per_family=table("family"), generated_pairs=gen, human_pairs=len(pairs) - gen,
                images=len(images), images_below_768_relaxed=relaxed, k1_512px_reference_only_images=k1_small,
                images_below_768_relaxed_share=round(relaxed / max(1, len(images)), 4),
                small_bucket_320x480_target_pairs=dict(collections.Counter(
                    p.source for p in pairs if images[p.target]["part"] == "a")))


def build(backend: Backend, cands: list[Cand], out: pl.Path, cfg: Config) -> dict:
    """Score, filter, select and write the dataset folder; returns the manifest."""
    scores = score(backend, cands, cfg)
    kept, gates = filter_images(scores, cfg)
    say(f"filters: {gates['candidates']} -> {gates['kept']} images, dropped {gates['dropped']}")
    pairs, selection = select(scores, kept, cfg)
    say(f"selection: {selection['composition']} targets {selection['targets_met']}")
    by = {x.cand.id: x for x in scores.items}
    images = {}
    for i in sorted({i for p in pairs for i in (p.ref, p.target)}):
        c = by[i].cand
        images[i] = image_record(by[i])
        if c.repo is None:  # no hub copy: training reads it from this folder
            (out / c.file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(c.path, out / c.file)
    gates.pop("rows")
    gates["selection"] = selection
    gates["counts"] = counts(pairs, images)
    manifest = dict(summary=selection["composition"] | dict(images=len(images)), config=dc.asdict(cfg),
                    pairs=[dc.asdict(p) for p in pairs], images=list(images.values()))
    write_json(out / "config.json", dict(cfg=dc.asdict(cfg), argv=sys.argv, sources=dict(
        wikiart=dict(repo=sources.WIKIART, shards=sources.WIKIART_SHARDS, styles=sources.WIKIART_STYLES),
        oldbook=sources.OLDBOOK, comix=sources.COMIX, mj=sources.MJ_DIR,
        k1=dict(repo=sources.K1, rev=sources.K1_REV, drop_categories=sources.K1_DROP_CATEGORIES,
                drop_prompt=sources.K1_DROP_PROMPT)),
        prompts=dict(stylized=STYLIZED, realistic=REALISTIC, face_photo=FACE_PHOTO, face_drawn=FACE_DRAWN,
                     tags=TAG_PROMPTS)))
    write_json(out / "gates.json", gates)
    write_json(out / "manifest.json", manifest)  # last: its presence means the folder is complete
    return manifest


def image_path(img: dict, root: pl.Path) -> pl.Path:
    """Local path of a manifest image: a hub file, or a file of the dataset folder."""
    if img["repo"] is None:
        return root / img["file"]
    from huggingface_hub import hf_hub_download

    return pl.Path(hf_hub_download(img["repo"], img["file"], revision=img["rev"], repo_type="dataset"))


def write_captions(manifest: dict, out: pl.Path, enc: tp.Any, proc: tp.Any, chunk: int = 192) -> None:
    """Content-only captions of every target, saved every `chunk` images so a relaunch continues."""
    path = out / "captions.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    images = {i["id"]: i for i in manifest["images"]}
    todo = [i for i in sorted({p["target"] for p in manifest["pairs"]}) if i not in done]
    say(f"captions: {len(done)} cached, {len(todo)} to do")

    def one(i: str) -> Image.Image:
        with Image.open(image_path(images[i], out)) as im:
            return shrink(im, 512)

    for a in range(0, len(todo), chunk):
        ids = todo[a:a + chunk]
        with ThreadPoolExecutor(16) as pool:
            ims = dict(zip(ids, pool.map(one, ids), strict=True))
        done |= captions.caption(enc, proc, ims, ids)
        write_json(path, done)
        say(f"captions: {len(done)} saved")
    say(f"captions: {len(done)} total, {sum(v['scrubbed'] for v in done.values())} scrubbed")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=pl.Path, required=True, help="dataset folder to write")
    ap.add_argument("--moodboards", type=pl.Path, help="optional local board folder (meta.jsonl + <board>/<file>)")
    ap.add_argument("--drop-boards", nargs="*", default=[], help="board prefixes to leave out")
    ap.add_argument("--cartoon-boards", nargs="*", default=[], help="board prefixes counted as cartoon")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Build (or reuse) the manifest, then caption."""
    args = parse_args(argv)
    cfg = Config()
    out: pl.Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        manifest = json.loads((out / "manifest.json").read_text())
        say(f"reusing the manifest in {out}: {manifest['summary']}")
    else:
        cands = sources.gather(out, cfg, args.moodboards, tuple(args.drop_boards), tuple(args.cartoon_boards))
        manifest = build(Real(cfg), cands, out, cfg)
    write_captions(manifest, out, *captions.load_captioner())
    say("done")


if __name__ == "__main__":
    main()
