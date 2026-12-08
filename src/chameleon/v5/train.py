"""Train the v5 style-reference lora: startup gates (held-out csd, near-duplicate dino, ref-target csd coherence,
moodboard cap) -> flow matching on the target velocity, with only a rank-32 lora on the dit trained. one 80 gb gpu.

    python -m chameleon.v5.train --out runs/v5

`--data` takes a dataset folder (chameleon.v5.dataset) or `<hf dataset repo>:<subfolder>`; the default is the published
pair set the release trained on. images this account cannot read are dropped with a log line. everything is written to
--out, and a relaunch with the same command resumes from its last checkpoint. `--push-repo` mirrors checkpoints to a
private hf dataset repo and resumes from it on a fresh machine.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses as dc
import hashlib
import json
import math
import pathlib as pl
import random
import sys
import time
import typing as tp
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image, ImageStat
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from chameleon.qport import model as qm
from chameleon.qport.dit import SLOT, layout
from chameleon.v5 import benchmark, model
from chameleon.v5.common import BASE, CACHE_REPO, TRIGGER, fit, say, write_json
from chameleon.v5.dataset import HUMAN, image_path

DATA: str = f"{CACHE_REPO}:qwen_v5/dataset"
RELEASE_SHA: str = "36a7f2fec282c52b6cdefa74cb62ce5b19194759a433062dedc154ec28dcedc5"  # manifest the release trained on
FULL, EMPTY, NOREF = 0, 1, 2  # sample modes
ASPECTS: tuple[float, ...] = (0.42, 0.5, 0.5625, 2 / 3, 0.75, 0.846, 1.0, 1.182, 4 / 3, 1.5, 16 / 9, 2.0, 2.4)
SMALL: dict[str, tuple[int, int]] = {"mj": (320, 480), "moodboard": (352, 512)}  # (width, height) of part-a targets
PUSHED: tuple[str, ...] = ("ckpt/*", "*.safetensors", "config.json", "gates.json", "train_history.json")


@dc.dataclass(frozen=True)
class Config:
    """Every gate and training setting; the defaults are the release run. written to config.json before training."""

    seed: int = 12081209
    steps: int = 800
    eff_batch: int = 8
    micro_bs: int = 1
    grad_checkpoint: bool = False  # the release run peaked at 54 gib without it
    lr: float = 1e-4
    lr_final: float = 1e-5
    warmup: int = 40
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    rank: int = 32
    alpha: int = 32
    ref_px: int = 512
    ref_scale: tuple[float, float] = (0.85, 1.0)  # square center-fit (as at eval), shrunk and padded, then maybe mirrored
    tiers: tuple[int, ...] = (768, 640, 512)  # target area side; the largest that needs no upscaling
    empty_caption: float = 0.10
    no_ref: float = 0.15
    logit_mean: float = 0.15
    logit_std: float = 1.0
    source_weight: tuple[tuple[str, int], ...] = (("mj", 1),)  # copies per double epoch; every other source gets 2
    save_every: int = 200
    keep_steps: tuple[int, ...] = (400, 600, 800)  # also exported as bf16 adapter files
    csd_held_max: float = 0.70
    dino_pair_max: float = 0.60
    coherence_human: float = 0.45
    coherence_generated: float = 0.40
    coherence_step: float = 0.005  # relaxation step when the floor is not met: human first, then generated
    pairs_floor: int = 600
    source_min_keep: float = 0.10  # stop before the model loads if a source keeps less than this share of its pairs
    moodboard_cap: int = 8
    moodboard_target_cap: int = 2


@dc.dataclass(frozen=True)
class Sample:
    """One training sample: pair index, dropout mode, position inside its step."""

    pair: int
    mode: int
    slot: int = 0


@dc.dataclass(frozen=True)
class Data:
    """What training reads: the gated pairs, captions, reference pictures, target latents and their latent shapes."""

    pairs: list[dict]
    captions: dict[str, str]
    ims: dict[str, Image.Image]
    latents: dict[str, Tensor]
    shapes: dict[str, tuple[int, int]]
    sizes: list[tuple[int, int]]  # per pair, (width, height)


def load_config(path: pl.Path | None = None, **overrides: tp.Any) -> Config:
    """Defaults, then the json file's fields, then explicit overrides (None = not given)."""
    def freeze(v: tp.Any) -> tp.Any:
        return tuple(freeze(x) for x in v) if isinstance(v, list) else v

    given = {} if path is None else json.loads(path.read_text())
    given |= {k: v for k, v in overrides.items() if v is not None}
    return Config(**{k: freeze(v) for k, v in given.items()})


# ---- data --------------------------------------------------------------------------------------------------------


def load_dataset(data: str) -> tuple[list[dict], dict[str, dict], dict[str, str], str, pl.Path]:
    """(pairs, images by id, captions by id, manifest sha256, folder holding the local image files)."""
    if pl.Path(data).is_dir():
        root = pl.Path(data)
    else:
        from huggingface_hub import hf_hub_download

        repo, _, sub = data.partition(":")
        prefix = f"{sub}/" if sub else ""
        root = pl.Path(hf_hub_download(repo, f"{prefix}manifest.json", repo_type="dataset")).parent
        hf_hub_download(repo, f"{prefix}captions.json", repo_type="dataset")
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    images = {i["id"]: i for i in manifest["images"]}
    caps = json.loads((root / "captions.json").read_text())
    caps = {k: v["caption"] if isinstance(v, dict) else v for k, v in caps.items()}
    missing = sorted({p["target"] for p in manifest["pairs"]} - set(caps))
    if missing:
        raise SystemExit(f"{len(missing)} targets without a caption, e.g. {missing[:3]}")
    sha = hashlib.sha256(raw).hexdigest()
    say(f"manifest {len(manifest['pairs'])} pairs, {len(images)} images, sha256 {sha[:12]}"
        + (" (the release set)" if sha == RELEASE_SHA else ""))
    return manifest["pairs"], images, caps, sha, root


def fetch(images: dict[str, dict], root: pl.Path) -> dict[str, Image.Image]:
    """Open every training image; those in a repo this account cannot read are left out."""
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    def one(img: dict) -> Image.Image | None:
        try:
            path = image_path(img, root)
        except (RepositoryNotFoundError, EntryNotFoundError):
            return None
        with Image.open(path) as im:
            return im.convert("RGB")

    with ThreadPoolExecutor(16) as pool:
        got = dict(zip(images, pool.map(one, images.values()), strict=True))
    lost = collections.Counter(images[i]["source"] for i, im in got.items() if im is None)
    if lost:
        say(f"warning: {sum(lost.values())} images are not readable and their pairs are dropped: {dict(lost)}")
    return {i: im for i, im in got.items() if im is not None}


def target_size(img: dict, tiers: tuple[int, ...]) -> tuple[int, int]:
    """(width, height) a target is trained at. small images keep a fixed bucket (midjourney tiles are upscaled ~1.5x
    into 320x480, 341x512 moodboards ~3% into 352x512); everything else is never upscaled."""
    if img["part"] == "a":
        return SMALL[img["source"]]
    w, h = img["width"], img["height"]
    if w % 32 == 0 and h % 32 == 0 and w * h <= 1.05 * tiers[0] ** 2 and min(w, h) >= 512:
        return w, h  # k1 768x768 and 640x960 stay at their native pixels
    ar = min(ASPECTS, key=lambda a: abs(math.log(a * h / w)))
    for tier in tiers:
        bw, bh = (round(tier * ar**0.5 / 32) * 32, round(tier / ar**0.5 / 32) * 32)
        if bw <= w and bh <= h:
            return bw, bh
    s = min(1.0, w / bw, h / bh)
    return max(32, int(bw * s // 32) * 32), max(32, int(bh * s // 32) * 32)


def augment_ref(im: Image.Image, rng: random.Random, px: int, scale: tuple[float, float]) -> Image.Image:
    """The eval's square center-fit, shrunk to `scale` of the canvas, padded with the border colour at a random offset,
    and mirrored half the time. proportions are never changed."""
    base = fit(im, (px, px))
    side = round(px * rng.uniform(*scale))
    x, y = rng.randint(0, px - side), rng.randint(0, px - side)
    out = base
    if side < px:
        edges = (base.crop((0, 0, px, 1)), base.crop((0, px - 1, px, px)), base.crop((0, 0, 1, px)),
                 base.crop((px - 1, 0, px, px)))
        fill = tuple(round(sum(ImageStat.Stat(e).mean[c] for e in edges) / 4) for c in range(3))
        out = Image.new("RGB", (px, px), fill)
        out.paste(base.resize((side, side), Image.Resampling.LANCZOS), (x, y))
    return out.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else out


# ---- gates -------------------------------------------------------------------------------------------------------


def quantiles(xs: list[float], qs: tp.Sequence[float] = (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)) -> list[float]:
    """Plain quantiles of a list."""
    s = sorted(xs)
    return [round(s[int(q * (len(s) - 1))], 4) for q in qs] if s else []


def cap_moodboards(pairs: list[dict], images: dict[str, dict], cap: int, per_target: int, seed: int) -> list[dict]:
    """At most `cap` pairs per moodboard unit, each image a target at most `per_target` times; pairs with figures first,
    then the least used target and reference."""
    units: dict[str, list[dict]] = {}
    for p in pairs:
        if p["source"] == "moodboard":
            units.setdefault(p["style"], []).append(p)
    keep: set[tuple[str, str]] = set()
    for unit, rows in sorted(units.items()):
        rng = random.Random(f"{seed}:{unit}")
        pool = [(rng.random(), p) for p in sorted(rows, key=lambda p: (p["ref"], p["target"]))]
        tgt: collections.Counter = collections.Counter()
        ref: collections.Counter = collections.Counter()
        for _ in range(cap):
            free = [x for x in pool if tgt[x[1]["target"]] < per_target]
            if not free:
                break
            best = min(free, key=lambda x: (-sum(bool(images[x[1][k]].get("figure")) for k in ("ref", "target")),
                                            tgt[x[1]["target"]], ref[x[1]["ref"]], x[0]))
            pool.remove(best)
            tgt[best[1]["target"]] += 1
            ref[best[1]["ref"]] += 1
            keep.add((best[1]["ref"], best[1]["target"]))
    return [p for p in pairs if p["source"] != "moodboard" or (p["ref"], p["target"]) in keep]


def coherence_select(pairs: list[dict], sims: list[float], images: dict[str, dict],
                     cfg: Config) -> tuple[list[dict], float, float]:
    """Drop incoherent pairs, then cap moodboards. if fewer than `pairs_floor` remain, lower the human threshold step by
    step, and only then the generated one. returns (kept, human threshold, generated threshold)."""
    human, gen = cfg.coherence_human, cfg.coherence_generated
    while True:
        passed = [p for p, s in zip(pairs, sims, strict=True) if s >= (human if p["source"] in HUMAN else gen)]
        kept = cap_moodboards(passed, images, cfg.moodboard_cap, cfg.moodboard_target_cap, cfg.seed)
        if len(kept) >= cfg.pairs_floor or (human <= -1 and gen <= -1):
            return kept, human, gen
        if human > -1:
            human = round(human - cfg.coherence_step, 4) if human > 0 else -1.0
        else:
            gen = round(gen - cfg.coherence_step, 4) if gen > 0 else -1.0


def composition(pairs: list[dict], images: dict[str, dict], cfg: Config) -> dict[str, tp.Any]:
    """Counts of a pair list: per source and per target bucket."""
    sizes = [target_size(images[p["target"]], cfg.tiers) for p in pairs]
    return dict(pairs=len(pairs), units=len({p["style"] for p in pairs}),
                by_source=dict(sorted(collections.Counter(p["source"] for p in pairs).items())),
                buckets={f"{a}x{b}": n for (a, b), n in collections.Counter(sizes).most_common()})


def gate_report(pairs: list[dict], images: dict[str, dict], csd: Tensor, held_csd: Tensor, held_names: list[str],
                dino: Tensor, cfg: Config) -> tuple[list[dict], dict]:
    """Apply the gates to precomputed embeddings (rows follow list(images)). order: held-out units, near duplicates,
    coherence, moodboard cap."""
    row = {i: n for n, i in enumerate(images)}
    units: dict[str, set[int]] = {}
    for p in pairs:
        units.setdefault(p["style"], set()).update((row[p["ref"]], row[p["target"]]))
    near = {}
    for unit, rows in units.items():
        mean = held_csd[sorted(rows)].mean(0)
        k = int(mean.argmax())
        near[unit] = (round(float(mean[k]), 4), held_names[k])
    drop_units = {u for u, (v, _) in near.items() if v > cfg.csd_held_max}
    reason: dict[int, str] = {}
    for n, p in enumerate(pairs):
        if p["style"] in drop_units:
            reason[n] = "held_out"
        elif float(dino[row[p["ref"]]] @ dino[row[p["target"]]]) > cfg.dino_pair_max:
            reason[n] = "near_duplicate"
    alive = [p for n, p in enumerate(pairs) if n not in reason]
    sims = [float(csd[row[p["ref"]]] @ csd[row[p["target"]]]) for p in alive]
    kept, human, gen = coherence_select(alive, sims, images, cfg)
    keys = {(p["ref"], p["target"]) for p in kept}
    per: dict[str, dict] = {}
    for s in sorted({p["source"] for p in pairs}):
        mine = [(p, v) for p, v in zip(alive, sims, strict=True) if p["source"] == s]
        th = human if s in HUMAN else gen
        incoherent = sum(v < th for _, v in mine)
        left = sum((p["ref"], p["target"]) in keys for p, _ in mine)
        why = collections.Counter(reason[n] for n, p in enumerate(pairs) if n in reason and p["source"] == s)
        per[s] = dict(pairs_in=sum(p["source"] == s for p in pairs), held_out=why["held_out"],
                      near_duplicate=why["near_duplicate"], incoherent=incoherent,
                      moodboard_cap=len(mine) - incoherent - left, kept=left, threshold=th,
                      csd_quantiles=quantiles([v for _, v in mine]))
    relaxed = human != cfg.coherence_human or gen != cfg.coherence_generated
    report = dict(pairs_in=len(pairs), pairs_kept=len(kept), thresholds=dict(
        csd_held_max=cfg.csd_held_max, dino_pair_max=cfg.dino_pair_max, coherence_human=human,
        coherence_generated=gen, relaxed=relaxed, floor=cfg.pairs_floor), by_source=per,
        dropped_units={u: near[u] for u in sorted(drop_units)}, composition=composition(kept, images, cfg))
    return kept, report


def collapsed(report: dict, cfg: Config) -> dict[str, str]:
    """Sources that kept almost none of their pairs."""
    return {s: f"{r['kept']}/{r['pairs_in']}" for s, r in report["by_source"].items()
            if r["kept"] < cfg.source_min_keep * r["pairs_in"]}


def gates_stage(pairs: list[dict], images: dict[str, dict], ims: dict[str, Image.Image], sha: str, cfg: Config,
                out: pl.Path, allow_collapse: bool = False) -> list[dict]:
    """Reuse the gate result in `out` for these pairs and thresholds, otherwise score and write it."""
    key = dict(manifest=sha, pairs=len(pairs), config=[
        cfg.seed, cfg.csd_held_max, cfg.dino_pair_max, cfg.coherence_human, cfg.coherence_generated, cfg.pairs_floor,
        cfg.moodboard_cap])
    path = out / "gates.json"
    done = json.loads(path.read_text()) if path.exists() else None
    if done is not None and done.get("key") == key:
        say(f"gates: reusing {path} ({done['pairs_kept']} pairs)")
        keep = {(a, b) for a, b in done["kept"]}
        return [p for p in pairs if (p["ref"], p["target"]) in keep]
    from chameleon.v5.judges import Judges

    judges = Judges(qm.DEV)
    ids = list(images)
    held = benchmark.held_refs()
    csd = judges.embed("csd", [ims[i] for i in ids], bs=32)
    held_csd = csd @ judges.embed("csd", list(held.values()), bs=16).T
    dino = judges.embed("dino", [ims[i] for i in ids], bs=32)
    kept, report = gate_report(pairs, images, csd, held_csd, list(held), dino, cfg)
    report = dict(key=key, **report, kept=[[p["ref"], p["target"]] for p in kept])
    say(f"gates: {report['pairs_in']} -> {report['pairs_kept']} pairs, thresholds {report['thresholds']}")
    for s, r in report["by_source"].items():
        say(f"gates {s}: {r}")
    say(f"gates: dropped units {report['dropped_units']}")
    if len(kept) < cfg.pairs_floor:
        raise RuntimeError(f"only {len(kept)} pairs even with the coherence gate off")
    write_json(path, report)
    gone = collapsed(report, cfg)
    if gone and not allow_collapse:
        raise RuntimeError(f"gates: sources collapsed {gone}; check gates.json (--allow-collapse to train anyway)")
    return kept


# ---- training ----------------------------------------------------------------------------------------------------


def prompt_for(mode: int, caption: str) -> str:
    """Text of a training sample: trigger + caption; empty-caption keeps the trigger; no-ref drops it."""
    return {FULL: TRIGGER + caption, EMPTY: TRIGGER.strip(), NOREF: caption}[mode]


def lr_at(step: int, cfg: Config) -> float:
    """Linear warmup, then cosine from lr to lr_final at the last step."""
    if step <= cfg.warmup:
        return cfg.lr * step / cfg.warmup
    prog = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr_final + (cfg.lr - cfg.lr_final) * (1 + math.cos(math.pi * min(1.0, prog))) / 2


def draw_t(n: int, shape: tuple[int, int], gen: torch.Generator, cfg: Config) -> Tensor:
    """Logit-normal times (mean shifted up) after the base resolution shift of this latent shape."""
    u = torch.randn(n, device=gen.device, generator=gen) * cfg.logit_std + cfg.logit_mean
    return model.shift_time(u.sigmoid(), model.shift_mu(shape[0] * shape[1]))


def schedule(pairs: list[dict], sizes: list[tuple[int, int]], lengths: list[int], cfg: Config,
             window: int = 64) -> list[list[list[Sample]]]:
    """steps -> microbatches -> samples. weighted shuffled double epochs with exact empty-caption / no-reference shares;
    inside each window of draws, microbatches pair samples of one (reference?, target size) with similar captions."""
    rng = random.Random(cfg.seed)
    weight = dict(cfg.source_weight)
    total = cfg.steps * cfg.eff_batch + 2 * window
    order: list[int] = []
    while len(order) < total:
        epoch = [i for i, p in enumerate(pairs) for _ in range(weight.get(p["source"], 2))]
        rng.shuffle(epoch)
        order += epoch
    empty, noref = round(total * cfg.empty_caption), round(total * cfg.no_ref)
    modes = [EMPTY] * empty + [NOREF] * noref + [FULL] * (total - empty - noref)
    rng.shuffle(modes)
    micro: list[list[Sample]] = []
    for a in range(0, total, window):
        keyed: dict[tuple[bool, tuple[int, int]], list[Sample]] = {}
        for i, m in zip(order[a:a + window], modes[a:a + window]):
            keyed.setdefault((m != NOREF, sizes[i]), []).append(Sample(i, m))
        chunk = []
        for group in keyed.values():
            group.sort(key=lambda s: 0 if s.mode == EMPTY else lengths[s.pair])
            chunk += [group[k:k + cfg.micro_bs] for k in range(0, len(group), cfg.micro_bs)]
        rng.shuffle(chunk)
        micro += chunk
    steps: list[list[list[Sample]]] = []
    current: list[list[Sample]] = []
    n = 0
    for mb in micro:
        while mb:  # every step holds exactly eff_batch samples; a microbatch that overflows is split
            head, mb = mb[:cfg.eff_batch - n], mb[cfg.eff_batch - n:]
            current.append([dc.replace(s, slot=n + k) for k, s in enumerate(head)])
            n += len(head)
            if n == cfg.eff_batch:
                steps.append(current)
                current, n = [], 0
                if len(steps) == cfg.steps:
                    return steps
    raise RuntimeError("schedule ran out of draws")


def velocity(dit: tp.Any, latents: Tensor, text: Tensor, sigma: Tensor, lay: tp.Any, checkpointed: bool) -> Tensor:
    """`Dit.prefill` for training: the same arithmetic, but no block's keys and values are kept, and each block can be
    gradient-checkpointed."""
    batch, target = latents.shape[0], lay.image.numel() - lay.prefix
    t = dit.text_embed(text)
    x = torch.cat([t, t.new_zeros(batch, target // SLOT, t.shape[-1])], dim=1).repeat_interleave(lay.repeats, dim=1)
    x[:, lay.image] = dit.img_in(latents)
    temb = dit.time_embed(torch.cat([sigma, sigma.new_zeros(1)]))
    mod, final = dit.modulate(temb, torch.arange(lay.image.numel(), device=x.device) >= lay.prefix)
    for block in dit.transformer_blocks:
        def run(h: Tensor, b: tp.Any = block) -> Tensor:
            return b.prefill(h, mod, lay)[0]

        x = checkpoint(run, x, use_reentrant=False) if checkpointed else run(x)
    return dit.head(x[:, lay.prefix:], final[:, lay.prefix:])


def micro_loss(dit: tp.Any, text: tuple[Tensor, Tensor], ref: Tensor | None, tgt: Tensor, t: Tensor, noise: Tensor,
               ref_shape: tuple[int, int], tgt_shape: tuple[int, int], cfg: Config) -> Tensor:
    """Summed (over the microbatch) fp32 flow-matching mse on the target velocity."""
    states, slots = text
    if ref is not None and int(slots.sum()) * 4 != ref.shape[1]:
        raise ValueError(f"reference slots {int(slots.sum())} x 4 != reference tokens {ref.shape[1]}")
    lay = layout(slots, ([ref_shape] if ref is not None else []) + [tgt_shape], dit.cfg)
    x0 = tgt.float()
    xt = torch.lerp(x0, noise, t)
    inp = xt.to(states.dtype) if ref is None else torch.cat([ref.to(states.dtype), xt.to(states.dtype)], dim=1)
    v = velocity(dit, inp, states, model.level(t.view(-1)), lay, cfg.grad_checkpoint)
    return (v.float() - (noise - x0)).pow(2).mean((1, 2)).sum()


def build_data(core: tp.Any, pairs: list[dict], images: dict[str, dict], captions: dict[str, str],
               ims: dict[str, Image.Image], cfg: Config) -> Data:
    """Encode every target once, at its bucket's size."""
    sizes = {p["target"]: target_size(images[p["target"]], cfg.tiers) for p in pairs}
    latents: dict[str, Tensor] = {}
    for size in sorted(set(sizes.values())):
        ids = sorted(i for i in sizes if sizes[i] == size)
        for a in range(0, len(ids), 16):
            chunk = ids[a:a + 16]
            for i, z in zip(chunk, qm.to_latents(core, [fit(ims[i], size) for i in chunk]), strict=True):
                latents[i] = z.clone()
    say(f"data: {len(pairs)} pairs, {len(latents)} target latents in {len(set(sizes.values()))} buckets")
    return Data(pairs, captions, ims, latents, {i: (h // 16, w // 16) for i, (w, h) in sizes.items()},
                [sizes[p["target"]] for p in pairs])


def micro_batch(core: tp.Any, enc: tp.Any, proc: tp.Any, data: Data, sub: list[Sample], step: int, gen: torch.Generator,
                ids: tuple[int, int], cfg: Config) -> Tensor:
    """Augment the references, encode them (qwen3-vl and vae see the same pixels) and run one loss."""
    pairs = [data.pairs[s.pair] for s in sub]
    refs = None
    if sub[0].mode != NOREF:
        refs = [augment_ref(data.ims[p["ref"]], random.Random(f"{cfg.seed}:{step}:{s.slot}"), cfg.ref_px, cfg.ref_scale)
                for s, p in zip(sub, pairs, strict=True)]
    prompts = [prompt_for(s.mode, data.captions[p["target"]]) for s, p in zip(sub, pairs, strict=True)]
    with torch.no_grad():
        text = model.encode_batch(enc, proc, prompts, refs, ids)
        z_ref = None if refs is None else qm.to_latents(core, refs)
    tgt = torch.stack([data.latents[p["target"]] for p in pairs])
    shape = data.shapes[pairs[0]["target"]]
    t = draw_t(len(sub), shape, gen, cfg).view(-1, 1, 1)
    noise = torch.randn(tgt.shape, device=qm.DEV, generator=gen)
    return micro_loss(core.dit, text, z_ref, tgt, t, noise, (cfg.ref_px // 16,) * 2, shape, cfg)


def peak_gib() -> float:
    """Peak allocated gib (0 on cpu)."""
    return torch.cuda.max_memory_allocated() / 2**30 if qm.DEV == "cuda" else 0.0


def preflight(core: tp.Any, enc: tp.Any, proc: tp.Any, mods: dict, data: Data, cfg: Config) -> None:
    """One microbatch at the largest bucket with the longest caption: finite loss, grads reach block and text loras."""
    area = [a * b for a, b in data.sizes]
    long = max((i for i in range(len(data.pairs)) if area[i] == max(area)),
               key=lambda i: len(data.captions[data.pairs[i]["target"]]))
    gen = torch.Generator(qm.DEV).manual_seed(cfg.seed)
    sub = [Sample(long, FULL, k) for k in range(cfg.micro_bs)]
    loss = micro_batch(core, enc, proc, data, sub, 0, gen, model.slot_ids(proc), cfg)
    loss.backward()
    last = len(core.dit.transformer_blocks) - 1
    grads = {k: float(mods[k].B.grad.norm()) for k in
             ("transformer_blocks.0.attn.to_q", f"transformer_blocks.{last}.img_mlp.out", *model.TEXT_TARGETS)}
    for m in mods.values():
        m.A.grad = m.B.grad = None
    say(f"preflight: bucket {data.sizes[long]} loss {float(loss.detach()) / cfg.micro_bs:.4f} peak {peak_gib():.1f}gib "
        f"grads {grads}")
    if not (torch.isfinite(loss) and all(g > 0 for g in grads.values())):
        raise RuntimeError("preflight: bad loss or a lora target without gradient")


# ---- checkpoints -------------------------------------------------------------------------------------------------


def pull(repo: str | None, out: pl.Path) -> None:
    """On a machine without a local checkpoint, fetch what an earlier attempt mirrored."""
    if repo is None or (out / "ckpt" / "state.pt").exists():
        return
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=list(PUSHED))
    except RepositoryNotFoundError:
        say(f"push repo {repo} does not exist yet")


def push(repo: str | None, out: pl.Path, message: str, strict: bool = False) -> None:
    """Mirror the run's files to a dataset repo (created private); a failed mid-run push only warns."""
    if repo is None:
        return
    from huggingface_hub import HfApi

    try:
        api = HfApi()
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(out), allow_patterns=list(PUSHED),
                          commit_message=message)
    except Exception as error:  # noqa: BLE001 - a network flake must not kill a run
        if strict:
            raise
        say(f"warning: push failed ({type(error).__name__}: {str(error)[:160]})")


def train(core: tp.Any, enc: tp.Any, proc: tp.Any, mods: dict, data: Data, cfg: Config, out: pl.Path,
          push_repo: str | None = None) -> list[dict]:
    """Accumulated adamw steps; resumes from `out`/ckpt, saves every `save_every` and exports the keep steps."""
    from safetensors.torch import load_file, save_file

    params = [p for m in mods.values() for p in (m.A, m.B)]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, fused=qm.DEV == "cuda")
    ckpt = out / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    start = 0
    if (ckpt / "state.pt").exists():
        state = torch.load(ckpt / "state.pt", map_location=qm.DEV, weights_only=True)
        start = int(state["step"])
        model.load_lora(mods, load_file(ckpt / f"lora_step_{start:04d}.safetensors"))
        opt.load_state_dict(state["opt"])
        if (out / "train_history.json").exists():
            history = [h for h in json.loads((out / "train_history.json").read_text()) if h["step"] <= start]
        say(f"resumed at step {start}")
    plan = schedule(data.pairs, data.sizes, [len(data.captions[p["target"]]) for p in data.pairs], cfg)
    ids = model.slot_ids(proc)
    t0, window = time.time(), []
    for step in range(start + 1, cfg.steps + 1):
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        gen = torch.Generator(qm.DEV).manual_seed(cfg.seed + step)
        n = sum(len(mb) for mb in plan[step - 1])
        total = 0.0
        for sub in plan[step - 1]:
            loss = micro_batch(core, enc, proc, data, sub, step, gen, ids, cfg)
            (loss / n).backward()
            total += float(loss.detach()) / n
        if not math.isfinite(total):
            raise RuntimeError(f"non-finite loss at step {step}")
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip))
        opt.step()
        opt.zero_grad(set_to_none=True)
        window.append(total)
        if step % 20 == 0 or step in (start + 1, cfg.steps):
            row = dict(step=step, loss=round(sum(window) / len(window), 5), lr=lr, grad_norm=round(gnorm, 4),
                       s_per_step=round((time.time() - t0) / (step - start), 3), peak_gib=round(peak_gib(), 1))
            history.append(row)
            window = []
            say(f"step {step}/{cfg.steps} loss {row['loss']:.4f} lr {lr:.2e} gnorm {row['grad_norm']} "
                f"{row['s_per_step']}s/step peak {row['peak_gib']}gib")
        if step % cfg.save_every == 0 or step in cfg.keep_steps or step == cfg.steps:
            save_file(model.lora_state(mods), str(ckpt / f"lora_step_{step:04d}.safetensors"))
            if step in cfg.keep_steps or step == cfg.steps:
                save_file(model.lora_state(mods, torch.bfloat16),
                          str(out / f"qwen_image21_style_lora_v5_step{step}.safetensors"))
            write_json(out / "train_history.json", history)
            torch.save(dict(step=step, opt=opt.state_dict()), ckpt / "state.tmp")
            (ckpt / "state.tmp").replace(ckpt / "state.pt")  # last: its step names a complete checkpoint
            push(push_repo, out, f"step {step}", strict=step == cfg.steps)
    return history


# ---- run ---------------------------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=pl.Path, required=True, help="run folder: config, gates, checkpoints, adapters")
    ap.add_argument("--data", default=DATA, help="dataset folder or <hf dataset repo>:<subfolder>")
    ap.add_argument("--config", type=pl.Path, help="json file overriding Config fields")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--micro-bs", type=int)
    ap.add_argument("--grad-checkpoint", action="store_true", default=None, help="less memory, slower")
    ap.add_argument("--push-repo", help="private hf dataset repo to mirror checkpoints to (default: local only)")
    ap.add_argument("--gates-only", action="store_true", help="score and write the gates, then exit")
    ap.add_argument("--allow-collapse", action="store_true", help="train even if a source keeps almost no pairs")
    return ap.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    """Data -> gates -> latents -> preflight -> train."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    cfg = load_config(args.config, steps=args.steps, micro_bs=args.micro_bs, grad_checkpoint=args.grad_checkpoint)
    out: pl.Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    pull(args.push_repo, out)
    pairs, images, captions, sha, root = load_dataset(args.data)
    ims = fetch(images, root)
    images = {i: v for i, v in images.items() if i in ims}
    pairs = [p for p in pairs if p["ref"] in ims and p["target"] in ims]
    pairs = gates_stage(pairs, images, ims, sha, cfg, out, args.allow_collapse)
    if args.gates_only:
        say("gates only: done")
        return
    torch.cuda.empty_cache()
    core, enc, proc = model.load_models()
    names = model.lora_names(len(core.dit.transformer_blocks))
    mods = model.attach(core.dit, names, cfg.rank, cfg.alpha, cfg.seed)
    n_params = sum(p.numel() for m in mods.values() for p in (m.A, m.B))
    say(f"lora: {len(mods)} modules, {n_params / 1e6:.2f}m params")
    data = build_data(core, pairs, images, captions, ims, cfg)
    write_json(out / "config.json", dict(
        cfg=dc.asdict(cfg), base=BASE, trigger=TRIGGER, targets=names, lora_params=n_params, data=args.data,
        manifest_sha256=sha, composition=composition(data.pairs, images, cfg), torch=torch.__version__, argv=sys.argv))
    preflight(core, enc, proc, mods, data, cfg)
    train(core, enc, proc, mods, data, cfg, out, args.push_repo)
    say("done")


if __name__ == "__main__":
    run(parse_args())
