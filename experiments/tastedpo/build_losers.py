"""Losers: the plain base (no lora, no reference, 20 euler steps, cfg 1) renders each winner's neutral caption at the
winner's bucket. a siglip-2 gate re-renders (and finally drops) losers that did not follow the caption.

    PYTHONPATH=src:. python -m experiments.tastedpo.build_losers [--compile]

resumes from taste_pairs.jsonl and losers/ on disk or on the hub, pushed every `push_every` renders.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses as dc
import pathlib as pl
import random
import typing as tp
from statistics import mean

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from chameleon.qport import model as qm
from chameleon.v5 import model
from chameleon.v5.common import fit, say, sheet, write_json
from experiments.tastedpo.caption import FILE as CAPTIONS
from experiments.tastedpo.common import (MANIFEST, OUT, bucket, check_base, load_manifest, pin, pull, push, read_jsonl,
                                         stable_seed, write_jsonl)
from experiments.tastedpo.config import LoserConfig
from experiments.tastedpo.forward import context, pad_states, t2i_velocity

PAIRS: str = "taste_pairs.jsonl"
GRID: str = "taste_pairs_grid.jpg"
PUSHED: list[str] = [PAIRS, GRID, "losers/*.png", "loser_config.json", "loser_summary.json"]


def image_stats(im: Image.Image, px: int) -> dict[str, float]:
    """Colorfulness (hasler-susstrunk), rms luma contrast and laplacian variance in fp32, at most `px` on a side."""
    small = im.convert("RGB")
    small.thumbnail((px, px), Image.Resampling.LANCZOS)
    a = np.asarray(small, dtype=np.float32)
    rg, yb = a[..., 0] - a[..., 1], 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    luma = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    lap = (luma[:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, :-2] + luma[1:-1, 2:] - 4 * luma[1:-1, 1:-1])
    color = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
    return dict(color=round(float(color), 3), contrast=round(float(luma.std()), 3), sharpness=round(float(lap.var()), 3))


@torch.inference_mode()
def render(core: tp.Any, velocity: tp.Callable, states: list[Tensor], seeds: list[int], size: tuple[int, int],
           steps: int) -> list[Image.Image]:
    """Cfg-1 euler renders of one bucket as one batch, with the release sigma grid and per-item noise."""
    shape = (size[1] // 16, size[0] // 16)
    text, lengths = pad_states(states)
    rope, keys = context(lengths, text.shape[1], shape, core.dit.cfg, text.device)
    sig = torch.tensor([*model.base_sigmas(steps, shape[0] * shape[1]), 0.0], device=text.device)
    levels = (sig * 1000).to(torch.bfloat16) / 1000
    lat = torch.cat([qm.noise(shape, s) for s in seeds])
    for i in range(steps):
        v = velocity(core.dit, lat, text, rope, keys, levels[i].expand(len(seeds)))
        lat = qm.euler(lat, v, sig[i], sig[i + 1])
    return [qm.to_image(core, lat[j:j + 1], shape) for j in range(len(seeds))]


def follows(loser: float, winner: float, gap: float) -> bool:
    """Did the loser draw what the caption says, judged against the winner's own similarity."""
    return loser >= winner - gap


def pair_grid(rows: list[dict], root: pl.Path, n: int) -> Image.Image:
    """`n` winner | loser pairs, three per row, spread over the subject groups."""
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for r in random.Random(0).sample(rows, len(rows)):
        groups[r["subject_group"]].append(r)
    picked: list[dict] = []
    while len(picked) < min(n, len(rows)):
        picked += [g.pop() for g in groups.values() if g]
    picked = sorted(picked[:n], key=lambda r: r["subject_group"])
    lines = []
    for a in range(0, len(picked), 3):
        chunk = picked[a:a + 3]
        ims = [Image.open(root / r[k]).convert("RGB") for r in chunk for k in ("winner_path", "loser_path")]
        ims += [Image.new("RGB", (8, 8), (236, 232, 224))] * (6 - len(ims))
        lines.append((chunk[0]["subject_group"].split(" /")[0], ims))
    return sheet(lines, ["winner", "loser"] * 3)


def summarize(rows: list[dict]) -> dict:
    """Kept counts per group and the mean winner / loser scores of the kept pairs."""
    kept = [r for r in rows if r["keep"]]
    means = {f"{side}_{k}": round(mean(r[side][k] for r in kept), 4) for side in ("winner", "loser")
             for k in kept[0][side]} if kept else {}
    return dict(pairs=len(rows), kept=len(kept), kept_by_group=dict(collections.Counter(r["subject_group"]
                                                                                       for r in kept)), means=means)


def run(cfg: LoserConfig, out: pl.Path, push_repo: str | None, compile_dit: bool) -> list[dict]:
    """Encode, render, gate and publish the pairs."""
    from experiments.flowdpo.siglip import SigLip

    pull(cfg.repo, [MANIFEST, "winners/*", CAPTIONS, PAIRS, "losers/*"], out)
    caps = {r["id"]: r["caption"] for r in read_jsonl(out / CAPTIONS)}
    images = load_manifest(out)
    missing = [r["id"] for r in images if r["id"] not in caps]
    if missing:
        raise RuntimeError(f"{len(missing)} winners without a caption: run experiments.tastedpo.caption")
    rows = [r for r in read_jsonl(out / PAIRS) if (out / r["loser_path"]).exists() and r["caption"] == caps[r["id"]]]
    done = {r["id"] for r in rows}
    todo = [r for r in images if r["id"] not in done]
    (out / "losers").mkdir(parents=True, exist_ok=True)
    write_json(out / "loser_config.json", dc.asdict(cfg) | dict(compile=compile_dit, torch=torch.__version__))
    say(f"losers: {len(done)} done, {len(todo)} to go")
    if todo:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        pin(cfg.base, cfg.base_rev)
        enc, proc = qm.load_encoder(cfg.base)
        model.fast_patch_embed(enc)
        ids = model.slot_ids(proc)
        with torch.no_grad():
            states = {r["id"]: model.encode_batch(enc, proc, [caps[r["id"]]], None, ids)[0] for r in todo}
        del enc, proc
        torch.cuda.empty_cache()
        core = qm.load_core(cfg.base)
        check_base(core.dit, cfg.base, cfg.base_rev)
        judge = SigLip(cfg.siglip)
        velocity: tp.Callable = torch.compile(t2i_velocity, dynamic=True) if compile_dit else t2i_velocity
        buckets: dict[tuple[int, int], list[dict]] = collections.defaultdict(list)
        for r in todo:
            buckets[bucket(r["width"], r["height"])].append(r)
        made = pushed = 0
        for size, group in sorted(buckets.items()):
            group.sort(key=lambda r: states[r["id"]].shape[1])
            for a in range(0, len(group), cfg.bs):
                chunk = group[a:a + cfg.bs]
                wins = {r["id"]: fit(Image.open(out / r["hf_path"]), size) for r in chunk}
                win_s = {i: judge.prompt_score(im, caps[i]) for i, im in wins.items()}
                best: dict[str, tuple[float, int, int, Image.Image]] = {}
                retry = list(chunk)
                for attempt in range(cfg.retries + 1):
                    seeds = [stable_seed(f"{cfg.seed}:{r['id']}:{attempt}") for r in retry]
                    args = ([states[r["id"]] for r in retry], seeds, size, cfg.steps)
                    try:
                        ims = render(core, velocity, *args)
                    except Exception as error:  # noqa: BLE001 - compile is optional
                        if velocity is t2i_velocity:
                            raise
                        say(f"warning: compile failed ({type(error).__name__}), rendering without it")
                        velocity = t2i_velocity
                        ims = render(core, velocity, *args)
                    for r, seed, im in zip(retry, seeds, ims, strict=True):
                        score = judge.prompt_score(im, caps[r["id"]])
                        if r["id"] not in best or score > best[r["id"]][0]:
                            best[r["id"]] = score, seed, attempt + 1, im
                    retry = [r for r in retry if not follows(best[r["id"]][0], win_s[r["id"]], cfg.siglip_gap)]
                    if not retry:
                        break
                for r in chunk:
                    score, seed, attempts, im = best[r["id"]]
                    path = f"losers/{r['id']}.png"
                    im.save(out / path)
                    rows.append(dict(id=r["id"], caption=caps[r["id"]], subject_group=r["subject_group"],
                                     sampling_weight=r["sampling_weight"], winner_path=r["hf_path"], loser_path=path,
                                     width=size[0], height=size[1], seed=seed, attempts=attempts,
                                     keep=follows(score, win_s[r["id"]], cfg.siglip_gap),
                                     winner=dict(siglip=round(win_s[r["id"]], 4), **image_stats(wins[r["id"]], cfg.stat_px)),
                                     loser=dict(siglip=round(score, 4), **image_stats(im, cfg.stat_px))))
                write_jsonl(out / PAIRS, rows)
                made += len(chunk)
                say(f"losers {len(rows)}/{len(images)} bucket {size}")
                if made - pushed >= cfg.push_every:
                    push(push_repo, out, PUSHED, f"{len(rows)} losers")
                    pushed = made
        n = min(64, len(rows))
        say("siglip matched {:.4f} shuffled {:.4f}".format(
            mean(r["loser"]["siglip"] for r in rows[:n]),
            mean(judge.prompt_score(Image.open(out / rows[i]["loser_path"]), rows[(i + 7) % len(rows)]["caption"])
                 for i in range(n))))
    rows.sort(key=lambda r: r["id"])
    write_jsonl(out / PAIRS, rows)
    pair_grid(rows, out, cfg.grid_n).save(out / GRID, quality=86)
    summary = summarize(rows)
    write_json(out / "loser_summary.json", summary)
    say(f"pairs {summary}")
    push(push_repo, out, PUSHED, f"{summary['kept']} kept pairs", required=True)
    return rows


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=pl.Path, default=OUT)
    ap.add_argument("--bs", type=int, default=LoserConfig.bs)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = LoserConfig(bs=args.bs)
    run(cfg, args.out, None if args.no_push else cfg.repo, args.compile)


if __name__ == "__main__":
    main()
