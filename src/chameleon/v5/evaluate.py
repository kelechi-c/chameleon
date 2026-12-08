"""The core v5 eval: locked12 (12 cases) and handpicked (14 held-out refs x 4 prompts) renders on the base at the release
settings, five judges, and a face-restyle metric against plain-base renders.

    python -m chameleon.v5.evaluate --out runs/v5_eval [--lora runs/v5/qwen_image21_style_lora_v5_step800.safetensors]

writes config.json, eval_summary.json, renders and sheet.jpg.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import pathlib as pl
import sys
import time
import typing as tp
from statistics import mean

import torch
from PIL import Image
from torch import Tensor

from chameleon.qport import model as qm
from chameleon.v5 import benchmark, infer, model
from chameleon.v5.common import BASE, TRIGGER, fit, say, sheet, write_json
from chameleon.v5.faces import FACE_DRAWN, FACE_PHOTO, Faces, face_crop

KEYS: tuple[str, ...] = ("csd", "oneig", "dino_gram", "dino_leakage", "clip_t", "latency_s")


@dc.dataclass(frozen=True)
class FaceRef:
    """The plain-base renders, their face boxes (None = no face) and the clip prompt embeddings."""

    ims: dict[tuple[str, int], Image.Image]
    boxes: dict[tuple[str, int], tuple[int, int, int, int] | None]
    photo: Tensor
    drawn: Tensor


def eval_rows(cases: list[benchmark.Case], held: list[str]) -> list[dict]:
    """Every render: locked12, handpicked, and the two extra h03 woman prompts."""
    locked = [dict(name=c.style, group="locked12", style=c.style, caption=c.caption, seed=c.seed) for c in cases]
    hand = [dict(name=f"{s}_{k}", group="handpicked", style=s, caption=p, seed=benchmark.HP_SEED, key=k)
            for s in held for k, p in benchmark.HP_PROMPTS]
    h03 = [dict(name=f"h03close_{k}", group="h03", style="h03", caption=p, seed=benchmark.HP_SEED, key=k)
           for k, p in benchmark.H03_PROMPTS]
    return locked + hand + h03


def person_rows(rows: list[dict]) -> list[dict]:
    """Rows whose prompt may hold a human face."""
    return [r for r in rows if r["group"] != "handpicked" or r["key"] == "woman"]


def face_key(row: dict) -> tuple[str, int]:
    """The plain-base render a row's face is compared with."""
    return row["caption"], row["seed"]


def score(judges: tp.Any, rows: list[dict], refs: dict[str, Image.Image], ims: list[Image.Image]) -> list[dict]:
    """Csd, oneig, dino-gram, dino leakage and clip-t of every render, in fp32."""
    sources = [refs[r["style"]] for r in rows]
    captions = judges.text([r["caption"] for r in rows])
    csd_s, csd_i = judges.embed("csd", sources, bs=8), judges.embed("csd", ims, bs=8)
    one_s, one_i = judges.embed("oneig", sources, bs=8), judges.embed("oneig", ims, bs=8)
    dg_s, dg_i = judges.embed("dino_gram", sources, bs=8), judges.embed("dino_gram", ims, bs=8)
    dino = judges.embed("dino", sources + ims, bs=8)
    clip = judges.embed("clip", ims, bs=8)
    n = len(rows)
    return [r | dict(csd=float(csd_s[i] @ csd_i[i]), oneig=float(one_s[i] @ one_i[i]), dino_gram=float(dg_s[i] @ dg_i[i]),
                     dino_leakage=float(dino[i] @ dino[i + n]), clip_t=float(clip[i] @ captions[i]))
            for i, r in enumerate(rows)]


def summaries(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Per-group means of the judges and latency."""
    out = {}
    for g in dict.fromkeys(r["group"] for r in rows):
        mine = [r for r in rows if r["group"] == g]
        out[g] = {k: round(mean(r[k] for r in mine), 4) for k in KEYS if k in mine[0]} | dict(n=len(mine))
    return out


def iou(a: tp.Sequence[float], b: tp.Sequence[float]) -> float:
    """Intersection over union of two (x0, y0, x1, y1) boxes."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def face_metric(judges: tp.Any, faces: tp.Callable, ref: FaceRef, rows: list[dict],
                ims: dict[str, Image.Image]) -> list[dict]:
    """Per row with a base face: dino similarity of the same crop (lower = more restyled), the clip photo-vs-drawn margin
    of the styled and base crops, and whether a face is still detected at that place."""
    use = [r for r in rows if r["name"] in ims and ref.boxes.get(face_key(r)) is not None]
    if not use:
        return []
    boxes = [ref.boxes[face_key(r)] for r in use]
    base = [face_crop(ref.ims[face_key(r)], b) for r, b in zip(use, boxes, strict=True)]
    styled = [face_crop(ims[r["name"]], b) for r, b in zip(use, boxes, strict=True)]
    dino = (judges.embed("dino", base, bs=16) * judges.embed("dino", styled, bs=16)).sum(1)

    def margin(crops: list[Image.Image]) -> Tensor:
        e = judges.embed("clip", crops, bs=16)
        return (e @ ref.photo.T).max(1).values - (e @ ref.drawn.T).max(1).values

    styled_m, base_m = margin(styled), margin(base)
    return [dict(name=r["name"], group=r["group"], face_dino=float(dino[i]), face_margin=float(styled_m[i]),
                 base_margin=float(base_m[i]), face_kept=any(iou(b, boxes[i]) > 0.3 for b in faces(ims[r["name"]])))
            for i, r in enumerate(use)]


def face_summary(records: list[dict]) -> dict[str, float | None]:
    """Means over the face rows."""
    def avg(k: str) -> float | None:
        return round(mean(float(r[k]) for r in records), 4) if records else None

    return {k: avg(k) for k in ("face_dino", "face_margin", "base_margin", "face_kept")} | dict(n=len(records))


def timed(make: tp.Callable[[], Image.Image]) -> tuple[Image.Image, float]:
    """A render and its seconds, with the gpu synced around the clock."""
    if qm.DEV == "cuda":
        torch.cuda.synchronize()
    a = time.perf_counter()
    im = make()
    if qm.DEV == "cuda":
        torch.cuda.synchronize()
    return im, time.perf_counter() - a


def evaluate(m: infer.Models, judges: tp.Any, faces: tp.Callable, lora: pl.Path, trigger: str, out: pl.Path,
             cfg: infer.Settings = infer.Settings()) -> dict:
    """Plain-base face renders, then the adapter arm, scores, face metric and the sheet."""
    cases = benchmark.locked_cases()
    held = benchmark.handpicked_refs()
    refs = benchmark.locked_refs(cases) | held
    rows = eval_rows(cases, list(held))
    renders_dir = out / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    base: dict[tuple[str, int], Image.Image] = {}
    boxes: dict[tuple[str, int], tuple[int, int, int, int] | None] = {}
    for key in dict.fromkeys(face_key(r) for r in person_rows(rows)):
        base[key] = infer.sample(m, key[0], [], key[1], (cfg.res,) * 2, cfg.steps)
        found = faces(base[key])
        boxes[key] = found[0] if found else None
    say(f"base renders: {len(base)}, with a face {sum(b is not None for b in boxes.values())}")

    mods = model.load_adapter(m.core.dit, lora)
    ims: dict[str, Image.Image] = {}
    made: list[dict] = []
    for r in rows:
        ref = fit(refs[r["style"]], (cfg.ref_px,) * 2)
        ims[r["name"]], lat = timed(
            lambda: infer.sample(m, trigger + r["caption"], [ref], r["seed"], (cfg.res,) * 2, cfg.steps))
        ims[r["name"]].save(renders_dir / f"{r['name']}.png")
        made.append(r | dict(latency_s=lat))
    model.detach(m.core.dit, mods)

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    records = score(judges, made, refs, [ims[r["name"]] for r in made])
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    face_ref = FaceRef(base, boxes, judges.text(list(FACE_PHOTO)), judges.text(list(FACE_DRAWN)))
    face_records = face_metric(judges, faces, face_ref, person_rows(rows), ims)
    summary = dict(means=summaries(records), face=face_summary(face_records), records=records, face_records=face_records)
    write_json(out / "eval_summary.json", summary)
    sheet([(s, [held[s], *[ims[f"{s}_{k}"] for k, _ in benchmark.HP_PROMPTS]]) for s in held]
          + [(c.style, [refs[c.style], ims[c.style]]) for c in cases],
          ["reference", *[k for k, _ in benchmark.HP_PROMPTS]]).save(out / "sheet.jpg", quality=90)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=pl.Path, required=True)
    ap.add_argument("--lora", help="adapter file (default: the published v5 adapter)")
    ap.add_argument("--trigger", default=TRIGGER, help="prompt prefix of the adapter")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load base and judges, evaluate one adapter."""
    from chameleon.v5.judges import Judges

    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    lora = infer.adapter_path(args.lora)
    write_json(args.out / "config.json", dict(base=BASE, lora=str(lora), trigger=args.trigger,
                                              settings=dc.asdict(infer.Settings()), argv=sys.argv))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    core, enc, proc = model.load_models()
    core.dit.eval()
    summary = evaluate(infer.Models(core, enc, proc), Judges(), Faces(), lora, args.trigger, args.out)
    say(f"means {summary['means']}")
    say(f"face {summary['face']}")


if __name__ == "__main__":
    main()
