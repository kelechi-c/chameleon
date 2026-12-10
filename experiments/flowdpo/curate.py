"""Pure m1 gates and ordering (no torch). scores are the per-image dicts: oneig, csd, dino, clip_t, siglip_t,
face_margin (None = no face, positive = stylized), sharpness."""
from __future__ import annotations

import collections

import numpy as np
from PIL import Image

from experiments.flowdpo.config import CurateConfig


def style(s: dict) -> float:
    """Closeness to the reference style: mean of oneig and csd."""
    return (s["oneig"] + s["csd"]) / 2


def sharpness(im: Image.Image, px: int = 512) -> float:
    """Variance of the 4-neighbour laplacian of the grey image resized to a long side of `px`."""
    s = px / max(im.size)
    size = (max(3, round(im.width * s)), max(3, round(im.height * s)))
    g = np.asarray(im.convert("L").resize(size, Image.Resampling.LANCZOS), dtype=np.float64)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


def gaps(w: dict, v: dict) -> dict[str, float | None]:
    """Signed gaps, positive = the winner is better (face: more stylized; leak: the loser copies more)."""
    face = None if w["face_margin"] is None or v["face_margin"] is None else w["face_margin"] - v["face_margin"]
    raw = dict(style_gap=style(w) - style(v), face_gap=face, leak_gap=v["dino"] - w["dino"],
               siglip_t_gap=w["siglip_t"] - v["siglip_t"], clip_t_gap=w["clip_t"] - v["clip_t"])
    return {k: None if x is None else round(x, 6) for k, x in raw.items()}


def incoherent(w: dict, cfg: CurateConfig) -> list[str]:
    """Why a winner is not good enough to be a positive ([] = it is)."""
    bad = {"winner_style_low": round(style(w), 6) < cfg.min_style,
           "winner_prompt_low": w["siglip_t"] < cfg.min_siglip_t,
           "winner_copies_ref": w["dino"] > cfg.max_dino,
           "near_held_out": w.get("held_csd", 0.0) >= cfg.held_csd_max}
    return [k for k, on in bad.items() if on]


def collapse(w: dict, v: dict, cfg: CurateConfig) -> list[str]:
    """Signs that the loser lost the prompt or the picture ([] = none)."""
    g = gaps(w, v)
    signs = {"siglip_drop": g["siglip_t_gap"] >= cfg.siglip_gap, "clip_drop": g["clip_t_gap"] >= cfg.clip_gap,
             "blur": v["sharpness"] < cfg.blur_ratio * w["sharpness"]}
    return [k for k, on in signs.items() if on]


def keep(w: dict, v: dict, cfg: CurateConfig) -> tuple[bool, list[str]]:
    """(keep, reasons): the signals that keep a pair, or why it is rejected."""
    g = gaps(w, v)
    if -g["style_gap"] > cfg.loser_style_slack:
        return False, ["loser_style_better"]
    if bad := incoherent(w, cfg):
        return False, bad
    floor = g["style_gap"] >= cfg.style_floor
    signals = {
        "style": g["style_gap"] >= cfg.style_gap,
        "face": (floor and g["face_gap"] is not None and g["face_gap"] >= cfg.face_gap
                 and w["face_margin"] >= cfg.winner_face_min),
        "leak": floor and g["leak_gap"] >= cfg.leak_gap,
        "collapse": floor and bool(collapse(w, v, cfg)),
    }
    why = [k for k, on in signals.items() if on]
    return (True, why) if why else (False, ["no_clear_signal"])


def tier_of(source: str, cfg: CurateConfig) -> int:
    """Render priority of a source (0 first)."""
    return next(i for i, t in enumerate(cfg.tiers) if source in t)


def candidates(rows: list[dict], winners: dict[str, dict], cfg: CurateConfig) -> list[dict]:
    """The coherent winners in render order, capped. inside a tier every style unit gives its best pair before any
    unit gives a second one."""
    clean = [r for r in rows if not incoherent(winners[r["pair_id"]], cfg)]
    best = sorted(clean, key=lambda r: (-style(winners[r["pair_id"]]), r["pair_id"]))
    seen: collections.Counter[str] = collections.Counter()
    rank = {}
    for r in best:
        rank[r["pair_id"]] = seen[r["style"]]
        seen[r["style"]] += 1
    return sorted(best, key=lambda r: (tier_of(r["source"], cfg), rank[r["pair_id"]]))[:cfg.max_pairs]


def is_portrait(row: dict, w: dict, cfg: CurateConfig) -> bool:
    """A stylized portrait: a detected drawn face that is strongly stylized, or a woman close-up with one."""
    m = w["face_margin"]
    if m is None or m < cfg.winner_face_min:
        return False
    return m >= cfg.portrait_margin or bool(row["woman"] and row["close"])


def face_slice(cands: list[dict], winners: dict[str, dict], cfg: CurateConfig) -> list[str]:
    """Pair ids that also get a face-contrast loser: the most stylized portraits, higher tiers first, one per target."""
    portraits = sorted((r for r in cands if is_portrait(r, winners[r["pair_id"]], cfg)),
                       key=lambda r: (tier_of(r["source"], cfg), -winners[r["pair_id"]]["face_margin"], r["pair_id"]))
    seen: set[str] = set()
    out = []
    for r in portraits:
        if r["target"] not in seen:
            seen.add(r["target"])
            out.append(r["pair_id"])
    return out[:cfg.face_slice]


def jobs(cands: list[dict], face_ids: list[str], face_scale: float) -> list[dict]:
    """One row per loser to render, a portrait's face-contrast loser right after its v5 loser."""
    out = []
    for r in cands:
        base = r | dict(winner_id=r["pair_id"], loser_path=f"images/loser_{r['pair_id']}.png", loser_kind="v5",
                        lora_scale=1.0)
        out.append(base)
        if r["pair_id"] in face_ids:
            out.append(base | dict(pair_id=f"{r['pair_id']}__fc", loser_kind="face_contrast", lora_scale=face_scale,
                                   loser_path=f"images/loser_{r['pair_id']}__fc.png"))
    return out


def pick_scale(probes: list[dict], scales: tuple[float, ...], cfg: CurateConfig) -> float:
    """The first scale whose probe losers all show a clearly less stylized face, follow the prompt and are not a copy of
    the reference; else the last scale. probe = dict(scale, winner, loser)."""
    def ok(p: dict) -> bool:
        w, v = p["winner"], p["loser"]
        return (v["face_margin"] is not None and w["face_margin"] - v["face_margin"] >= cfg.face_gap
                and v["siglip_t"] >= cfg.min_siglip_t and v["dino"] <= cfg.max_dino)

    for s in scales:
        mine = [p for p in probes if p["scale"] == s]
        if mine and all(ok(p) for p in mine):
            return s
    return scales[-1]
