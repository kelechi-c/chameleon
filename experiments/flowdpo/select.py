"""Deterministic stratified selection of the pilot pairs.

    PYTHONPATH=src python -m experiments.flowdpo.select
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib as pl
import typing as tp

from experiments.flowdpo.config import CurateConfig, SelectConfig

HANDPICKED_IDS: frozenset[str] = frozenset(f"h{n:02d}" for n in range(1, 15))


def stable_int(key: str) -> int:
    """A process-independent 32-bit integer of a string."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def caption_of(captions: dict[str, tp.Any], image_id: str) -> str:
    """The caption text of an image ("" when missing)."""
    v = captions.get(image_id, "")
    return (v["caption"] if isinstance(v, dict) else v).strip()


def eligible(pairs: list[dict], captions: dict[str, tp.Any], kept: set[tuple[str, str]] | None,
             dropped_units: set[str], held_ids: set[str]) -> list[dict]:
    """Pairs with a captioned target that passed the train gates and share no id with a held-out set."""
    return [p for p in pairs
            if caption_of(captions, p["target"])
            and (kept is None or (p["ref"], p["target"]) in kept)
            and p["style"] not in dropped_units
            and not {p["style"], p["ref"], p["target"]} & held_ids]


def _take(pool: list[dict], want: tp.Callable[[dict], bool], n: int, units: set[str]) -> list[dict]:
    """The first `n` pool pairs that pass `want`, one per style unit; `units` is updated."""
    out: list[dict] = []
    for p in pool:
        if len(out) == n:
            break
        if p["style"] not in units and want(p):
            out.append(p)
            units.add(p["style"])
    return out


def select_pairs(pairs: list[dict], images: dict[str, dict], cfg: SelectConfig) -> list[dict]:
    """Per source: woman+close targets, then figure targets, then the rest, in a seeded order, one pair per unit."""
    out: list[dict] = []
    for source in cfg.sources:
        pool = sorted((p for p in pairs if p["source"] == source),
                      key=lambda p: stable_int(f"{cfg.seed}:{p['ref']}:{p['target']}"))
        units: set[str] = set()
        picked = _take(pool, lambda p: images[p["target"]]["woman"] and images[p["target"]]["close"],
                       min(cfg.women_close, cfg.per_source), units)
        picked += _take(pool, lambda p: images[p["target"]]["figure"],
                        min(cfg.figures, cfg.per_source - len(picked)), units)
        picked += _take(pool, lambda p: True, cfg.per_source - len(picked), units)
        if len(picked) != cfg.per_source:
            raise ValueError(f"{source}: only {len(picked)} of {cfg.per_source} pairs available")
        out += picked
    return out


def pair_row(p: dict, images: dict[str, dict], captions: dict[str, tp.Any]) -> dict:
    """One pair with its caption and where its two pictures live."""
    ref, t = images[p["ref"]], images[p["target"]]
    return dict(pair_id=f"{p['ref']}__{p['target']}", style=p["style"], source=p["source"], family=p["family"],
                ref=p["ref"], target=p["target"], ref_file=ref["file"], ref_repo=ref.get("repo"), ref_rev=ref.get("rev"),
                target_file=t["file"], target_repo=t.get("repo"), target_rev=t.get("rev"),
                caption=caption_of(captions, p["target"]), figure=t["figure"], woman=t["woman"], close=t["close"])


def load_eligible(cfg: SelectConfig, held_ids: set[str] = frozenset()) -> tuple[list[dict], dict[str, dict], dict, dict]:
    """(eligible pairs, images by id, captions, provenance) from the local dataset files."""
    raw = pl.Path(cfg.manifest).read_bytes()
    manifest = json.loads(raw)
    images = {i["id"]: i for i in manifest["images"]}
    captions = json.loads(pl.Path(cfg.captions).read_text())
    gates = json.loads(pl.Path(cfg.gates).read_text())
    sha = hashlib.sha256(raw).hexdigest()
    if gates["key"]["manifest"] != sha:
        raise ValueError("gates.json was computed for another manifest")
    pool = eligible(manifest["pairs"], captions, {(a, b) for a, b in gates["kept"]}, set(gates["dropped_units"]),
                    set(held_ids) | HANDPICKED_IDS)
    info = dict(manifest_sha256=sha, pairs=len(manifest["pairs"]), eligible=len(pool))
    return pool, images, captions, info


def load_selection(cfg: SelectConfig, held_ids: set[str] = frozenset()) -> tuple[list[dict], dict[str, dict], dict]:
    """(selected pilot rows, images by id, provenance)."""
    pool, images, captions, info = load_eligible(cfg, held_ids)
    return [pair_row(p, images, captions) for p in select_pairs(pool, images, cfg)], images, info


def load_pool(cfg: SelectConfig, cur: CurateConfig,
              held_ids: set[str] = frozenset()) -> tuple[list[dict], dict[str, dict], dict]:
    """(every eligible m1 row, images by id, provenance): all pairs of the tiered sources, none from a private one."""
    pool, images, captions, info = load_eligible(cfg, held_ids)
    sources = {s for tier in cur.tiers for s in tier} - set(cur.private_sources)
    rows = [pair_row(p, images, captions) for p in pool if p["source"] in sources]
    info["eligible_by_source"] = dict(collections.Counter(p["source"] for p in pool))
    info["excluded_private"] = sum(p["source"] in cur.private_sources for p in pool)
    info["pool"] = len(rows)
    return rows, images, info


def main() -> None:
    """Print the pilot selection."""
    rows, _, info = load_selection(SelectConfig())
    print(info)
    for r in rows:
        print(r["source"], r["family"], r["pair_id"], "woman+close" if r["woman"] and r["close"] else "",
              "figure" if r["figure"] else "", "|", r["caption"][:80])
    print(collections.Counter(r["source"] for r in rows))


if __name__ == "__main__":
    main()
