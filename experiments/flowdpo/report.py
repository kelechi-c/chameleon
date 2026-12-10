"""Summary tables and visual contact sheets of the m1 pairs (no torch)."""
from __future__ import annotations

import collections
import itertools
import pathlib as pl
import textwrap
import typing as tp
from statistics import mean

from PIL import Image, ImageDraw, ImageFont, ImageOps

from experiments.flowdpo.curate import style

METRICS: tuple[str, ...] = ("siglip_t", "oneig", "csd", "dino", "clip_t", "face_margin", "sharpness")


def means(rows: list[dict]) -> dict:
    """Winner and loser mean of every metric (face_margin over the pairs with a face on both sides)."""
    table = {}
    for k in METRICS:
        both = [r for r in rows if r["winner"][k] is not None and r["loser"][k] is not None]
        w = round(mean(r["winner"][k] for r in both), 4) if both else None
        v = round(mean(r["loser"][k] for r in both), 4) if both else None
        table[k] = dict(winner=w, loser=v, delta=round(w - v, 4) if both else None, n=len(both))
    return table


def by(rows: list[dict], key: str) -> dict[str, int]:
    """Row counts per value of `key`."""
    return dict(sorted(collections.Counter(r[key] for r in rows).items()))


def funnel(info: dict, winners: list[dict], cands: list[dict], face_ids: list[str], scored: list[dict]) -> dict:
    """Counts of every stage by source. winners = every pool row with its stage 1 reject reasons."""
    kept = [r for r in scored if r["keep"]]
    kind = lambda rows, k: by([r for r in rows if r["loser_kind"] == k], "source")  # noqa: E731
    return dict(
        eligible=info["eligible_by_source"], excluded_private=info["excluded_private"], pool=by(winners, "source"),
        stage1_clean=by([r for r in winners if not r["rejects"]], "source"),
        stage1_reject_reasons=dict(collections.Counter(x for r in winners for x in r["rejects"])),
        candidates=by(cands, "source"), face_slice=by([r for r in cands if r["pair_id"] in face_ids], "source"),
        rendered_v5=kind(scored, "v5"), rendered_face_contrast=kind(scored, "face_contrast"),
        kept=by(kept, "source"), kept_v5=kind(kept, "v5"), kept_face_contrast=kind(kept, "face_contrast"),
        keep_reasons=dict(collections.Counter(x for r in kept for x in r["reasons"])),
        reject_reasons=dict(collections.Counter(x for r in scored if not r["keep"] for x in r["reasons"])),
        totals=dict(candidates=len(cands), rendered=len(scored), kept=len(kept)))


def summarize(rows: list[dict]) -> dict:
    """Winner / loser means of the kept pairs, overall and by source and loser kind, plus all rendered pairs."""
    kept = [r for r in rows if r["keep"]]

    def split(key: str) -> dict:
        return {v: means([r for r in kept if r[key] == v]) for v in by(kept, key)}

    return dict(kept=means(kept), kept_by_source=split("source"), kept_by_loser_kind=split("loser_kind"),
                all_rendered=means(rows))


def stratify(rows: list[dict], key: tp.Callable[[dict], tp.Hashable], n: int) -> list[dict]:
    """Up to `n` rows, one group at a time, evenly spaced inside each group so best and worst both show."""
    groups: dict[tp.Hashable, list[dict]] = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    spread = []
    for _, g in sorted(groups.items(), key=lambda kv: str(kv[0])):
        take = min(len(g), n)
        spread.append([g[round(i * (len(g) - 1) / max(take - 1, 1))] for i in range(take)])
    flat = [r for tup in itertools.zip_longest(*spread) for r in tup if r is not None]
    return sorted(flat[:n], key=lambda r: (str(key(r)), r["pair_id"]))


def stamp(s: dict) -> tuple[str, str]:
    """Two compact metric lines of one image."""
    face = "-" if s["face_margin"] is None else f"{s['face_margin']:+.3f}"
    return (f"sig {s['siglip_t']:.3f} clip {s['clip_t']:.3f} face {face} sharp {s['sharpness']:.0f}",
            f"style {style(s):.3f} (oneig {s['oneig']:.2f} csd {s['csd']:.2f}) dino {s['dino']:.3f}")


def contact_sheet(rows: list[dict], out: pl.Path, tile: int = 384) -> Image.Image:
    """`ref | real target (w) | loser` with ids, verdict, gaps and metric stamps on every row."""
    big, small = ImageFont.load_default(size=17), ImageFont.load_default(size=15)
    ink, soft, bad = (50, 42, 38), (110, 100, 92), (176, 72, 40)
    label_w, head, foot, gap = 260, 44, 48, 12
    sheet = Image.new("RGB", (label_w + 3 * (tile + gap), head + len(rows) * (tile + foot)), (247, 245, 240))
    draw = ImageDraw.Draw(sheet)
    for x, title in enumerate(("ref", "real target (W)", "loser (L)")):
        draw.text((label_w + x * (tile + gap) + 4, 12), title, fill=ink, font=big)
    for y, r in enumerate(rows):
        top = head + y * (tile + foot)
        draw.line((8, top - 4, sheet.width - 8, top - 4), fill=(212, 205, 195))
        draw.text((10, top + 6), f"{y + 1:02d}  {r['source']}  {r['loser_kind']}", fill=ink, font=big)
        lines = [*textwrap.wrap(r["pair_id"].replace("__", " > "), 30)[:4], ""]
        lines += textwrap.wrap(r["caption"], 32)[:9]
        for i, line in enumerate(lines):
            draw.text((10, top + 34 + i * 18), line, fill=soft, font=small)
        g = r["gaps"]
        face = "-" if g["face_gap"] is None else f"{g['face_gap']:+.3f}"
        for i, line in enumerate((f"style W-L {g['style_gap']:+.3f}  leak {g['leak_gap']:+.3f}",
                                  f"face {face}  sig {g['siglip_t_gap']:+.3f}",
                                  ("keep: " if r["keep"] else "reject: ") + " ".join(r["reasons"]))):
            draw.text((10, top + tile - 58 + i * 18), line, fill=ink if r["keep"] else bad, font=small)
        for x, path in enumerate((r["ref_path"], r["winner_path"], r["loser_path"])):
            with Image.open(out / path) as im:
                pic = im.convert("RGB")
            if x == 1:
                pic = ImageOps.fit(pic, tuple(r["render_size"]), Image.Resampling.LANCZOS)
            left = label_w + x * (tile + gap)
            sheet.paste(ImageOps.pad(pic, (tile, tile), Image.Resampling.LANCZOS, color=(236, 232, 224)), (left, top))
            if x:
                for i, line in enumerate(stamp(r["winner" if x == 1 else "loser"])):
                    draw.text((left + 2, top + tile + 4 + i * 18), line, fill=ink, font=small)
    return sheet
