"""Candidate images of the v5 pair set: wikiart, oldbook illustrations, comic panels, krea-2 k1, midjourney tiles and an
optional local moodboard folder. the by-eye drop lists of the release build live here.
"""
from __future__ import annotations

import dataclasses as dc
import hashlib
import io
import json
import pathlib as pl
import random
import re
import tarfile
import typing as tp
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from chameleon.v5.common import CACHE_REPO, say

Image.MAX_IMAGE_PIXELS = 200_000_000
K1, K1_REV = "tensorkelechi/krea2-style-refs-k1", "87c0ccf1948bc604f535f78b9d18320c8a22b654"
WIKIART, OLDBOOK = "huggan/wikiart", "gigant/oldbookillustrations"
COMIX = "emanuelevivoli/comix-v0_1-pages-tiny"
MJ_DIR = "qwen_v4_curated/dataset"  # published midjourney grid tiles
WIKIART_SHARDS: tuple[int, ...] = (*range(12), 13, 14, 16, 54, 55, 56, 57)
WIKIART_STYLES: tuple[str, ...] = (
    "Art_Nouveau", "Analytical_Cubism", "Synthetic_Cubism", "Cubism", "Expressionism", "Fauvism",
    "Naive_Art_Primitivism", "Pointillism", "Pop_Art", "Ukiyo_e")
K1_DROP_CATEGORIES: tuple[str, ...] = ("photography_editorial_lighting", "alt_process_nature_photo", "cinematic_genre_film",
                                       "tactile_3d_craft")  # the last one reads as photographs of objects
# by eye on the first build: classical realism / romanticism / soft impressionism, then photographed objects
K1_DROP_STYLES: frozenset[str] = frozenset((
    "0105", "0109", "0110", "0111", "0115", "0117", "0120", "0136", "0137", "0144", "0150", "0154", "0156", "0160",
    "0164", "0170", "0189", "0220", "0443", "0445", "0737"))
K1_DROP_IMAGES: frozenset[str] = frozenset(("k1_0112_abstract_expressionist_gesture__p01_grinning_woman",))  # near-photographic face under paint strokes
WIKIART_DROP_ARTISTS: tuple[str, ...] = ("zinaida-serebriakova", "jacek-malczewski", "lucian-freud")  # realist units
# by eye: child nudity or explicit content (first 15), then one japanese print filed under roerich
WIKIART_DROP_UNSAFE: frozenset[str] = frozenset((
    "wa_00_00229", "wa_02_00923", "wa_04_01066", "wa_05_00104", "wa_09_00139", "wa_11_00866", "wa_12_00822",
    "wa_13_01101", "wa_14_00462", "wa_14_00878", "wa_14_00907", "wa_16_00064", "wa_16_00546", "wa_16_00552",
    "wa_17_00660"))
WIKIART_DROP_IMAGES: frozenset[str] = WIKIART_DROP_UNSAFE | {"wa_07_00536"}
K1_DROP_PROMPT = (r"photograph|photo\b|photo-|photoreal|hyper-?real|film still|cinemat|\blens\b|bokeh|depth of field|"
                  r"octane|unreal engine|\brender|\b3d\b|macro shot|studio light|tilt-shift|dslr|35mm|kodak|film grain")


@dc.dataclass(frozen=True)
class Config:
    """Every threshold and budget of the build, written next to the outputs."""

    seed: int = 12081208
    min_short: int = 768
    min_short_relaxed: int = 512  # wikiart and comic panels (pages are only ~1000-1200 px wide)
    save_short: int = 1024
    thumb_short: int = 448
    weird_quantile: float = 0.30  # drop the bottom share of every family
    weird_floor: float = 0.0  # and anything a photo / realistic / 3d prompt matches better than every stylized one
    face_margin_max: float = 0.02
    face_score_min: float = 0.7
    face_close_area: float = 0.06
    csd_held_max: float = 0.70
    dino_pair_max: float = 0.60
    phash_held_max: int = 10  # drop an image this close (hamming of 128 bits) to a held-out reference
    pairs_min: int = 800
    pairs_max: int = 1200
    figure_min: float = 0.40
    women_close_min: float = 0.25
    cartoon_min: float = 0.30
    unit_cap_hard: int = 8
    human_budget: tuple[tuple[str, int, int], ...] = (  # (source, relative pairs, pairs per unit)
        ("wikiart", 260, 6), ("comix", 160, 5), ("oldbook", 70, 4))
    wikiart_per_unit: int = 24
    oldbook_per_unit: int = 6
    comix_per_book: int = 14
    comix_text_max: float = 0.20


@dc.dataclass(frozen=True)
class Cand:
    """One candidate image: its style unit, family, native size and where training reads it (a hub file when `repo` is
    set, otherwise `file` relative to the dataset folder)."""

    id: str
    source: str
    unit: str
    family: str
    width: int
    height: int
    path: str  # local copy for scoring
    repo: str | None
    rev: str | None
    file: str
    meta: tuple[tuple[str, bool], ...] = ()  # tags known from the source (moodboard meta.jsonl)


def slug(text: str) -> str:
    """Short filesystem-safe name with a hash suffix."""
    keep = "".join(c if c.isalnum() else "_" for c in text.lower())[:40].strip("_")
    return f"{keep}_{hashlib.sha1(text.encode()).hexdigest()[:6]}"


def shrink(im: Image.Image, short: int) -> Image.Image:
    """Rgb copy with the short side at most `short` (never upscales)."""
    rgb = im.convert("RGB")
    s = short / min(rgb.size)
    return rgb if s >= 1 else rgb.resize((round(rgb.width * s), round(rgb.height * s)), Image.Resampling.LANCZOS)


def save_jpg(im: Image.Image, path: pl.Path, short: int) -> None:
    """Write the training copy of an image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    shrink(im, short).save(path, quality=95)


def hub_files(repo: str, patterns: list[str], rev: str | None = None) -> pl.Path:
    """Snapshot of the matching files of a dataset repo."""
    from huggingface_hub import snapshot_download

    return pl.Path(snapshot_download(repo, repo_type="dataset", revision=rev, allow_patterns=patterns, max_workers=8))


def wikiart(shards: list[pl.Path], styles: list[str], artists: list[str], out: pl.Path, cfg: Config) -> list[Cand]:
    """Stylized (artist, style) units; unknown artists dropped."""
    import pyarrow.parquet as pq

    keys: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for n, f in enumerate(shards):
        t = pq.read_table(f, columns=["artist", "style"])
        for row, (a, s) in enumerate(zip(t["artist"].to_pylist(), t["style"].to_pylist(), strict=True)):
            if (a is not None and artists[a] not in ("Unknown Artist", *WIKIART_DROP_ARTISTS) and styles[s] in WIKIART_STYLES
                    and f"wa_{n:02d}_{row:05d}" not in WIKIART_DROP_IMAGES):
                keys.setdefault((a, s), []).append((n, row))
    picked: dict[int, list[tuple[int, tuple[int, int]]]] = {}
    for key, rows in sorted(keys.items()):
        if len(rows) < 4:
            continue
        for n, row in random.Random(f"{cfg.seed}:{key}").sample(rows, min(len(rows), cfg.wikiart_per_unit)):
            picked.setdefault(n, []).append((row, key))
    result: list[Cand] = []
    for n, rows in sorted(picked.items()):
        col = pq.read_table(shards[n], columns=["image"])["image"]

        def one(item: tuple[int, tuple[int, int]]) -> Cand:
            row, (a, s) = item
            im = Image.open(io.BytesIO(col[row].as_py()["bytes"]))
            cid = f"wa_{n:02d}_{row:05d}"
            path = out / "wikiart" / f"{cid}.jpg"
            w, h = im.size
            save_jpg(im, path, cfg.save_short)
            return Cand(cid, "wikiart", f"wa_{slug(artists[a])}_{styles[s].lower()}", f"wikiart:{styles[s]}", w, h,
                        str(path), None, None, f"images/wikiart/{cid}.jpg")

        with ThreadPoolExecutor(16) as pool:
            result += list(pool.map(one, rows))
    return result


def oldbook(shards: list[pl.Path], out: pl.Path, cfg: Config) -> list[Cand]:
    """Public-domain book illustrations, one unit per (artist, book)."""
    import pyarrow.parquet as pq

    keys: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for n, f in enumerate(shards):
        t = pq.read_table(f, columns=["artist_name", "book_title"])
        for row, (a, b) in enumerate(zip(t["artist_name"].to_pylist(), t["book_title"].to_pylist(), strict=True)):
            if a and b and a.strip().lower() not in ("unknown", "anonymous", "unidentified"):
                keys.setdefault((a, b), []).append((n, row))
    picked: dict[int, list[tuple[int, tuple[str, str]]]] = {}
    for key, rows in sorted(keys.items()):
        if len(rows) < 4:
            continue
        for n, row in random.Random(f"{cfg.seed}:{key}").sample(rows, min(len(rows), cfg.oldbook_per_unit)):
            picked.setdefault(n, []).append((row, key))
    result: list[Cand] = []
    for n, rows in sorted(picked.items()):
        col = pq.read_table(shards[n], columns=["1600px"])["1600px"]

        def one(item: tuple[int, tuple[str, str]]) -> Cand | None:
            row, (a, b) = item
            cell = col[row].as_py()
            if not cell or not cell["bytes"]:
                return None
            im = Image.open(io.BytesIO(cell["bytes"]))
            cid = f"ob_{n:02d}_{row:04d}"
            path = out / "oldbook" / f"{cid}.jpg"
            w, h = im.size
            save_jpg(im, path, cfg.save_short)
            return Cand(cid, "oldbook", f"ob_{slug(a + ' ' + b)}", "oldbook", w, h, str(path), None, None,
                        f"images/oldbook/{cid}.jpg")

        with ThreadPoolExecutor(16) as pool:
            result += [c for c in pool.map(one, rows) if c is not None]
    return result


@dc.dataclass(frozen=True)
class Panel:
    """A clean comic panel box inside one page of a tar shard."""

    tar: pl.Path
    member: str
    book: str
    page: str
    box: tuple[int, int, int, int]
    characters: bool


def overlap(a: tp.Sequence[float], b: tp.Sequence[float]) -> float:
    """Intersection area of two corner boxes."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def page_panels(meta: dict, cfg: Config) -> list[tuple[tuple[int, int, int, int], bool]]:
    """Large, low-text panels of a story page, with whether a character was detected inside."""
    if str(meta.get("page_class", "")).lower() not in ("story", "first-page"):
        return []
    det = meta.get("detections", {}).get("fasterrcnn", {})
    texts = [t["bbox"] for t in det.get("text", det.get("textboxes", []))]
    chars = [c["bbox"] for c in det.get("characters", [])]
    out = []
    for p in det.get("panels", []):
        x0, y0, x1, y1 = p["bbox"]
        w, h = x1 - x0, y1 - y0
        if min(w, h) < cfg.min_short_relaxed or not 0.6 <= w / h <= 1.7:
            continue
        if sum(overlap(p["bbox"], t) for t in texts) / (w * h) > cfg.comix_text_max:
            continue
        has = any(overlap(p["bbox"], c) > 0.5 * (c[2] - c[0]) * (c[3] - c[1]) for c in chars)
        out.append(((round(x0), round(y0), round(x1), round(y1)), has))
    return out


def comix(tars: list[pl.Path], out: pl.Path, cfg: Config) -> list[Cand]:
    """One panel per page, one unit per book."""
    books: dict[str, list[Panel]] = {}
    for f in tars:
        with tarfile.open(f) as t:
            for m in t:
                if not m.name.endswith(".json"):
                    continue
                meta = json.loads(t.extractfile(m).read())
                found = page_panels(meta, cfg)
                if not found:
                    continue
                box, has = max(found, key=lambda x: (x[1], (x[0][2] - x[0][0]) * (x[0][3] - x[0][1])))
                books.setdefault(meta["book_id"], []).append(
                    Panel(f, m.name.removesuffix(".json") + ".jpg", meta["book_id"], meta["page_id"], box, has))
    wanted: dict[pl.Path, dict[str, Panel]] = {}
    for book, panels in sorted(books.items()):
        rng = random.Random(f"{cfg.seed}:{book}")
        panels = sorted(panels, key=lambda p: (not p.characters, rng.random()))[:cfg.comix_per_book]
        if len(panels) >= 2:
            for p in panels:
                wanted.setdefault(p.tar, {})[p.member] = p
    result: list[Cand] = []
    for f, members in sorted(wanted.items()):
        with tarfile.open(f) as t:
            for m in t:
                p = members.get(m.name)
                if p is None:
                    continue
                try:
                    im = Image.open(io.BytesIO(t.extractfile(m).read())).convert("RGB").crop(p.box)
                except OSError as e:
                    say(f"comix: unreadable page {m.name}: {e}")
                    continue
                cid = f"cx_{p.page}"
                path = out / "comix" / f"{cid}.jpg"
                w, h = im.size
                save_jpg(im, path, cfg.save_short)
                result.append(Cand(cid, "comix", f"cx_{p.book}", "comix", w, h, str(path), None, None,
                                   f"images/comix/{cid}.jpg"))
    return result


def k1_ok(row: dict) -> bool:
    """Drop photographic / photoreal categories and style prompts."""
    return (row.get("image_id") not in K1_DROP_IMAGES and row["category"] not in K1_DROP_CATEGORIES and row["style_id"].split("_")[1] not in K1_DROP_STYLES
            and not re.search(K1_DROP_PROMPT, row["style_prompt"], re.I))


def k1(shards: list[pl.Path], out: pl.Path, cfg: Config) -> list[Cand]:
    """Krea-2 style refs, non-photographic styles only; the manifest points at the source dataset."""
    import pyarrow.parquet as pq

    result: list[Cand] = []
    cols = ["image", "image_id", "style_id", "category", "style_prompt", "file_name"]
    for f in shards:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=64, columns=cols):

            def one(r: dict) -> Cand:
                path = out / "k1" / f"{r['image_id']}.jpg"
                im = Image.open(io.BytesIO(r["image"]["bytes"]))
                w, h = im.size
                save_jpg(im, path, cfg.save_short)
                return Cand(r["image_id"], "k1", r["style_id"], f"k1:{r['category']}", w, h, str(path), K1, K1_REV,
                            r["file_name"])

            with ThreadPoolExecutor(16) as pool:
                result += list(pool.map(one, [r for r in batch.to_pylist() if k1_ok(r)]))
    return result


def mj(root: pl.Path, manifest: dict, out: pl.Path) -> list[Cand]:
    """The midjourney grid tiles of v4 (216 x 328, exempt from the size rule)."""
    result = []
    for img in manifest["images"]:
        if img["part"] != "a":
            continue
        path = out / "mj" / f"{img['id']}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(root / img["file"]) as im:
            rgb = im.convert("RGB")
        rgb.save(path)
        result.append(Cand(img["id"], "mj", img["style"], "mj", rgb.width, rgb.height, str(path), CACHE_REPO, None,
                           img["file"]))
    return result


def moodboards(root: pl.Path, drop: tuple[str, ...] = (), cartoon: tuple[str, ...] = ()) -> list[Cand]:
    """A local folder of hand-picked boards: `meta.jsonl` rows (moodboard, file, has_figure, photographic) next to
    `<board>/<file>`. `drop` and `cartoon` name boards by their prefix before the first underscore."""
    result = []
    for line in (root / "meta.jsonl").read_text().splitlines():
        r = json.loads(line)
        board, file = r["moodboard"], pl.Path(r["file"]).name
        if board.split("_")[0] in drop or r.get("photographic"):
            continue
        with Image.open(root / board / file) as im:
            w, h = im.size
        kind = "cartoon" if board.split("_")[0] in cartoon else "art"
        result.append(Cand(f"mbd_{pl.Path(file).stem}", "moodboard", f"mbd_{board}", f"moodboard:{kind}", w, h,
                           str(root / board / file), None, None, f"images/moodboard/{board}/{file}",
                           meta=(("figure", bool(r["has_figure"])),)))
    return result


def gather(work: pl.Path, cfg: Config, boards: pl.Path | None = None, drop: tuple[str, ...] = (),
           cartoon: tuple[str, ...] = ()) -> list[Cand]:
    """Download every source and cut the candidate images."""
    from huggingface_hub import hf_hub_download

    out = work / "pool"

    def run_wikiart() -> list[Cand]:
        root = hub_files(WIKIART, [f"data/train-{i:05d}-of-00072.parquet" for i in WIKIART_SHARDS] + ["dataset_infos.json"])
        feats = list(json.loads((root / "dataset_infos.json").read_text()).values())[0]["features"]
        return wikiart([root / f"data/train-{i:05d}-of-00072.parquet" for i in WIKIART_SHARDS], feats["style"]["names"],
                       feats["artist"]["names"], out, cfg)

    def run_oldbook() -> list[Cand]:
        return oldbook(sorted(hub_files(OLDBOOK, ["data/*.parquet"]).glob("data/*.parquet")), out, cfg)

    def run_comix() -> list[Cand]:
        return comix(sorted(hub_files(COMIX, ["*.tar"]).glob("*.tar")), out, cfg)

    def run_k1() -> list[Cand]:
        return k1(sorted(hub_files(K1, ["data/*.parquet"], K1_REV).glob("data/*.parquet")), out, cfg)

    def run_mj() -> list[Cand]:
        manifest = hf_hub_download(CACHE_REPO, f"{MJ_DIR}/manifest.json", repo_type="dataset")
        return mj(hub_files(CACHE_REPO, [f"{MJ_DIR}/tiles/*"]), json.loads(pl.Path(manifest).read_text()), out)

    runs: dict[str, tp.Callable[[], list[Cand]]] = dict(mj=run_mj, k1=run_k1, wikiart=run_wikiart, comix=run_comix,
                                                        oldbook=run_oldbook)
    if boards is not None:
        runs["moodboard"] = lambda: moodboards(boards, drop, cartoon)

    def timed(name: str) -> list[Cand]:
        got = runs[name]()
        say(f"source {name}: {len(got)} candidates, {len({c.unit for c in got})} units")
        return got

    # sources run side by side: the slow part of each is network
    with ThreadPoolExecutor(len(runs)) as pool:
        return [c for got in pool.map(timed, runs) for c in got]
