"""Build the m1 flow-dpo pairs: winner = a curated v5 target, loser = a render of the same (ref, caption) by v5 step 800,
and for stylized portraits also by the base with the adapter turned down (face contrast).

    PYTHONPATH=src python -m experiments.flowdpo.build_pairs --out experiments/flowdpo/out/m1 --push

stage 1 judges every winner and drops the incoherent ones before anything is rendered, stage 2 renders the losers,
stage 3 judges them and curates. needs one 48 gb gpu. renders are saved as they are made and reused on a relaunch.
the unix time in RENDER_DEADLINE_FILE stops stage 2 early; what was rendered by then is still scored and curated.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import dataclasses as dc
import gc
import hashlib
import json
import math
import os
import pathlib as pl
import sys
import time
import typing as tp
from statistics import mean

import torch
from PIL import Image

from chameleon.qport import model as qm
from chameleon.v5 import benchmark, evaluate, infer, model
from chameleon.v5.common import TRIGGER, fit, say, write_json
from chameleon.v5.faces import Faces, face_crop
from chameleon.v5.train import target_size
from experiments.flowdpo import curate, report
from experiments.flowdpo.config import BuildConfig, CurateConfig, DpoTrainConfig, SelectConfig
from experiments.flowdpo.select import load_pool, stable_int
from experiments.flowdpo.siglip import SigLip

ALL_FILE: str = "m1_all_scored.jsonl"
CURATED_FILE: str = "m1_curated.jsonl"


def pin_base(cfg: BuildConfig) -> None:
    """The shared loader downloads the base at `main`; pin it to the revision v5 was trained on."""
    plain = qm.snapshot

    def pinned(parts: tuple[str, ...], repo: str = qm.MODEL) -> pl.Path:
        if repo != cfg.base:
            return plain(parts, repo)
        from huggingface_hub import snapshot_download

        pats = ["model_index.json"] + [f"{p}/*" for p in parts]
        return pl.Path(snapshot_download(repo, revision=cfg.base_rev, allow_patterns=pats))

    qm.snapshot = pinned


def render_size(train: tuple[int, int], area: int) -> tuple[int, int]:
    """(width, height) with about area**2 pixels at the aspect of the training bucket, in multiples of 32."""
    ar = train[0] / train[1]
    return round(area * math.sqrt(ar) / 32) * 32, round(area / math.sqrt(ar) / 32) * 32


def prepare(rows: list[dict], images: dict[str, dict], cfg: BuildConfig, tiers: tuple[int, ...]) -> list[dict]:
    """Add each pair's seed, training bucket, render size and relative image paths."""
    out = []
    for r in rows:
        train = target_size(images[r["target"]], tiers)
        out.append(r | dict(seed=stable_int(f"{cfg.seed}:{r['pair_id']}") % 2**31, train_size=list(train),
                            render_size=list(render_size(train, cfg.area)),
                            ref_path=f"images/{r['ref']}.png", winner_path=f"images/{r['target']}.png"))
    return out


def load_image(path: pl.Path | str) -> Image.Image:
    """An rgb image from disk."""
    with Image.open(path) as im:
        return im.convert("RGB")


def save_png(im: Image.Image, path: pl.Path) -> None:
    """Atomic png write, so an upload or relaunch never sees half a file."""
    tmp = path.with_suffix(".tmp")
    im.save(tmp, "PNG")
    tmp.replace(path)


def public_only(repos: set[str]) -> None:
    """Refuse to copy pixels of a private repo into the public output repo."""
    from huggingface_hub import HfApi

    api = HfApi()
    for repo in sorted(repos):
        if api.repo_info(repo, repo_type="dataset").private:
            raise RuntimeError(f"{repo} is private; its pictures must not go to the public output repo")


def fetch(rows: list[dict]) -> dict[str, str]:
    """Download every reference and target in parallel; image id -> local file."""
    from huggingface_hub import hf_hub_download

    want = {r[k]: (r[f"{k}_repo"], r[f"{k}_file"], r[f"{k}_rev"]) for r in rows for k in ("ref", "target")}
    public_only({w[0] for w in want.values()})

    def one(item: tuple[str, tuple[str, str, str | None]]) -> tuple[str, str]:
        key, (repo, name, rev) = item
        return key, hf_hub_download(repo, name, revision=rev, repo_type="dataset")

    with cf.ThreadPoolExecutor(16) as pool:
        return dict(pool.map(one, want.items()))


def prefetch_base(cfg: BuildConfig) -> cf.Future:
    """Download the base weights and the adapter in the background while stage 1 uses the gpu."""
    from huggingface_hub import hf_hub_download, snapshot_download

    def get() -> str:
        parts = ("transformer", "vae", "text_encoder", "processor", "tokenizer")
        snapshot_download(cfg.base, revision=cfg.base_rev,
                          allow_patterns=["model_index.json", *(f"{p}/*" for p in parts)])
        return hf_hub_download(cfg.lora_repo, cfg.lora_file)

    return cf.ThreadPoolExecutor(1).submit(get)


def render_deadline() -> float:
    """Unix seconds after which no render starts. read before every render, so a running job can be given more time."""
    path = os.environ.get("RENDER_DEADLINE_FILE")
    if path and pl.Path(path).exists():
        return float(pl.Path(path).read_text())
    return float("inf")


def free() -> None:
    """Give cached gpu memory back."""
    gc.collect()
    torch.cuda.empty_cache()


def face_margin(im: Image.Image, faces: Faces, siglip: SigLip) -> float | None:
    """Stylized-vs-photo margin of the largest face (None = no face)."""
    found = faces(im)
    return siglip.face_stylization_margin(face_crop(im, found[0])) if found else None


def judge(rows: list[dict], refs: list[Image.Image], ims: list[Image.Image], judges: tp.Any, siglip: SigLip,
          faces: Faces, px: int) -> list[dict]:
    """Every judge on one image per row (fp32)."""
    keyed = [dict(style=str(i), caption=r["caption"]) for i, r in enumerate(rows)]
    base = evaluate.score(judges, keyed, {str(i): im for i, im in enumerate(refs)}, ims)
    out = []
    for n, (r, b, im) in enumerate(zip(rows, base, ims, strict=True)):
        out.append(dict(siglip_t=siglip.prompt_score(im, r["caption"]), oneig=b["oneig"], csd=b["csd"],
                        dino=b["dino_leakage"], clip_t=b["clip_t"], face_margin=face_margin(im, faces, siglip),
                        sharpness=curate.sharpness(im, px)))
        if (n + 1) % 100 == 0:
            say(f"scored {n + 1}/{len(rows)}")
    return out


def stage1(rows: list[dict], files: dict[str, str], cfg: BuildConfig,
           cur: CurateConfig) -> tuple[dict[str, dict], dict]:
    """Judge every winner, including its closeness to the held-out references and a shuffled-caption sanity check."""
    from chameleon.v5.judges import Judges

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    judges, siglip, faces = Judges(), SigLip(cfg.siglip), Faces()
    refs = [load_image(files[r["ref"]]) for r in rows]
    wins = [fit(load_image(files[r["target"]]), tuple(r["render_size"])) for r in rows]
    scores = judge(rows, refs, wins, judges, siglip, faces, cur.sharp_px)
    held = judges.embed("csd", list(benchmark.held_refs().values()), bs=16)
    near = torch.maximum((judges.embed("csd", refs, bs=16) @ held.T).max(1).values,
                         (judges.embed("csd", wins, bs=16) @ held.T).max(1).values)
    n = min(64, len(rows))
    shuffled = [siglip.prompt_score(wins[i], rows[(i + 7) % len(rows)]["caption"]) for i in range(n)]
    checks = dict(siglip_matched=round(mean(s["siglip_t"] for s in scores[:n]), 4),
                  siglip_shuffled=round(mean(shuffled), 4))
    say(f"checks {checks}")
    if not checks["siglip_matched"] > checks["siglip_shuffled"] + 0.05:
        raise RuntimeError("siglip does not tell a true caption from a shuffled one")
    del judges, siglip, faces
    free()
    return {r["pair_id"]: s | dict(held_csd=round(float(v), 4)) for r, s, v in zip(rows, scores, near, strict=True)}, checks


def adapter_modules(m: infer.Models) -> list[model.LoraLinear]:
    """The v5 lora modules of a loaded model."""
    mods = [x for x in m.core.dit.modules() if isinstance(x, model.LoraLinear)]
    if not mods:
        raise RuntimeError("no lora modules on the loaded dit")
    return mods


def sample(m: infer.Models, mods: list, row: dict, files: dict[str, str], cfg: BuildConfig,
           scale: float) -> Image.Image:
    """One loser render with the adapter at `scale` (1 = v5, 0 = plain base), same prompt, reference and seed."""
    for x in mods:
        x.scale = scale
    try:
        ref = fit(load_image(files[row["ref"]]), (cfg.ref_px,) * 2)
        return infer.sample(m, TRIGGER + row["caption"], [ref], row["seed"], tuple(row["render_size"]), cfg.steps)
    finally:
        for x in mods:
            x.scale = 1.0


def probe(m: infer.Models, mods: list, rows: list[dict], files: dict[str, str], winners: dict[str, dict],
          cfg: BuildConfig, cur: CurateConfig, out: pl.Path) -> float:
    """Render a few portraits at every probe scale and pick the one that gives a clean face contrast."""
    path = out / "probe.json"
    if path.exists():
        return float(json.loads(path.read_text())["scale"])
    from chameleon.v5.judges import Judges

    judges, siglip, faces = Judges(), SigLip(cfg.siglip), Faces()
    records = []
    for r in rows[:cfg.probe_n]:
        ref = load_image(files[r["ref"]])
        for scale in cfg.probe_scales:
            im = sample(m, mods, r, files, cfg, scale)
            name = f"images/probe_{r['pair_id']}_{int(scale * 100):03d}.png"
            save_png(im, out / name)
            e = judges.embed("dino", [ref, im])
            loser = dict(siglip_t=siglip.prompt_score(im, r["caption"]), face_margin=face_margin(im, faces, siglip),
                         dino=float(e[0] @ e[1]), sharpness=curate.sharpness(im, cur.sharp_px))
            records.append(dict(pair_id=r["pair_id"], scale=scale, path=name, winner=winners[r["pair_id"]], loser=loser))
            say(f"probe {r['pair_id']} scale {scale} loser {loser} winner face {winners[r['pair_id']]['face_margin']}")
    scale = curate.pick_scale(records, cfg.probe_scales, cur) if records else cfg.probe_scales[0]
    write_json(path, dict(scale=scale, records=records))
    del judges, siglip, faces
    free()
    return scale


def uploader(out: pl.Path, cfg: BuildConfig, on: bool) -> tp.Callable[..., None]:
    """`push(message)` uploads the run folder in the background, `push(message, wait=True)` blocks until it is there."""
    if not on:
        return lambda message, wait=False: None
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(cfg.hf_repo, repo_type="dataset", private=False, exist_ok=True)
    if api.repo_info(cfg.hf_repo, repo_type="dataset").private:
        raise RuntimeError(f"{cfg.hf_repo} exists but is private; it must be public")
    last: list[cf.Future] = []

    def push(message: str, wait: bool = False) -> None:
        if last and not last[0].done() and not wait:
            return
        if last:
            try:
                last.pop().result()
            except Exception as e:  # a failed background upload is retried by the next one
                say(f"upload failed: {type(e).__name__}")
        kw = dict(repo_id=cfg.hf_repo, repo_type="dataset", folder_path=str(out), path_in_repo=cfg.hf_folder,
                  ignore_patterns=["*.tmp", ".cache/**"], commit_message=f"flow-dpo {cfg.hf_folder}: {message}")
        if wait:
            api.upload_folder(**kw)
        else:
            last.append(api.upload_folder(**kw, run_as_future=True))

    return push


def stage2(cands: list[dict], face_ids: list[str], files: dict[str, str], winners: dict[str, dict],
           lora: pl.Path, cfg: BuildConfig, cur: CurateConfig, out: pl.Path,
           push: tp.Callable) -> tuple[list[dict], dict]:
    """Render the missing losers in priority order; returns the rows that have one."""
    t = time.time()
    m = infer.load(str(lora))
    rev = qm.snapshot(("vae",), cfg.base).name
    mods = adapter_modules(m)
    dtype = mods[0].base.weight.dtype
    if rev != cfg.base_rev or dtype != torch.bfloat16:
        raise RuntimeError(f"wrong base: revision {rev}, dtype {dtype}")
    say(f"base {rev[:8]} {dtype}, {len(mods)} lora modules")
    stats: dict[str, tp.Any] = dict(load_s=round(time.time() - t, 1), base_rev=rev, dtype=str(dtype))
    scale = probe(m, mods, [r for r in cands if r["pair_id"] in face_ids], files, winners, cfg, cur, out)
    jobs = curate.jobs(cands, face_ids, scale)
    (out / "m1_jobs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in jobs))
    push("stage 1 and probe")
    latency: list[float] = []
    made = 0
    for n, r in enumerate(jobs):
        path = out / r["loser_path"]
        if path.exists():
            continue
        if time.time() + (mean(latency) if latency else 30.0) > render_deadline():
            say(f"render deadline: stopped at {n}/{len(jobs)}")
            break
        im, s = evaluate.timed(lambda: sample(m, mods, r, files, cfg, r["lora_scale"]))
        save_png(im, path)
        latency.append(s)
        made += 1
        say(f"render {n + 1}/{len(jobs)} {r['loser_kind']} {r['pair_id']} {r['render_size']} {s:.1f}s")
        if made == 10:
            say(f"projection: {len(jobs) - n - 1} left, about {(len(jobs) - n - 1) * mean(latency) / 60:.0f} min")
        if made % cfg.upload_every == 0:
            push(f"{n + 1} renders")
    done = [r for r in jobs if (out / r["loser_path"]).exists()]
    stats |= dict(face_scale=scale, jobs=len(jobs), losers=len(done), rendered_now=made,
                  render_s_mean=round(mean(latency), 2) if latency else None,
                  render_s_total=round(sum(latency), 1),
                  render_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1))
    del m, mods
    free()
    push(f"{len(done)} losers rendered")
    return done, stats


def stage3(done: list[dict], winners: dict[str, dict], cfg: BuildConfig, cur: CurateConfig,
           out: pl.Path) -> list[dict]:
    """Judge every loser; winner scores are those of stage 1."""
    from chameleon.v5.judges import Judges

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    judges, siglip, faces = Judges(), SigLip(cfg.siglip), Faces()
    refs = [load_image(out / r["ref_path"]) for r in done]
    losers = [load_image(out / r["loser_path"]) for r in done]
    scores = judge(done, refs, losers, judges, siglip, faces, cur.sharp_px)
    del judges, siglip, faces
    free()
    return [r | dict(winner=winners[r["winner_id"]], loser=v) for r, v in zip(done, scores, strict=True)]


def curate_rows(rows: list[dict], cur: CurateConfig) -> list[dict]:
    """Add the gaps and the keep verdict to scored rows."""
    out = []
    for r in rows:
        kept, why = curate.keep(r["winner"], r["loser"], cur)
        out.append(r | dict(gaps=curate.gaps(r["winner"], r["loser"]), keep=kept, reasons=why))
    return out


def write_outputs(scored: list[dict], extra: dict, out: pl.Path) -> dict:
    """All rows, the curated rows, the summary and the two contact sheets."""
    kept = [r for r in scored if r["keep"]]
    dropped = [r for r in scored if not r["keep"]]
    for name, rows in ((ALL_FILE, scored), (CURATED_FILE, kept)):
        (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    strata = lambda r: (r["loser_kind"], r["source"], r["reasons"][0])  # noqa: E731
    for name, rows in (("m1_kept_grid.jpg", report.stratify(kept, strata, 30)),
                       ("m1_rejected_grid.jpg", report.stratify(dropped, lambda r: (r["reasons"][0], r["source"]), 12))):
        if rows:
            report.contact_sheet(rows, out).save(out / name, quality=86)
    summary = extra | report.summarize(scored)
    write_json(out / "m1_summary.json", summary)
    return summary


def versions() -> dict[str, str]:
    """Library versions of this machine."""
    import diffusers
    import transformers

    return dict(torch=torch.__version__, transformers=transformers.__version__, diffusers=diffusers.__version__,
                gpu=torch.cuda.get_device_name(0))


def build(select: SelectConfig, cfg: BuildConfig, cur: CurateConfig, out: pl.Path, push_on: bool) -> dict:
    """Pool -> stage 1 -> renders -> scores -> curated set."""
    started = time.time()
    pin_base(cfg)
    held_ids = {c.style for c in benchmark.locked_cases()}
    rows, images, info = load_pool(select, cur, held_ids)
    rows = prepare(rows, images, cfg, DpoTrainConfig().tiers)
    (out / "images").mkdir(parents=True, exist_ok=True)
    config = dict(select=dc.asdict(select), build=dc.asdict(cfg), curate=dc.asdict(cur), selection=info,
                  versions=versions(), argv=sys.argv, git_sha=os.environ.get("GIT_SHA"),
                  face_margin_sign="siglip stylized - photo: positive = stylized (opposite of the v5 manifest face_margin)")
    write_json(out / "config.json", config)
    weights = prefetch_base(cfg)
    files = fetch(rows)
    say(f"fetched {len(files)} images for {len(rows)} pairs ({info})")
    push = uploader(out, cfg, push_on)

    t = time.time()
    winners, checks = stage1(rows, files, cfg, cur)
    pool_rows = [r | dict(winner=winners[r["pair_id"]], rejects=curate.incoherent(winners[r["pair_id"]], cur))
                 for r in rows]
    (out / "m1_winners_scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool_rows))
    cands = curate.candidates(rows, winners, cur)
    face_ids = curate.face_slice(cands, winners, cur)
    write_json(out / "m1_candidates.json", dict(candidates=[r["pair_id"] for r in cands], face_slice=face_ids))
    stage1_s = round(time.time() - t, 1)
    say(f"stage 1: {len(rows)} -> {sum(not r['rejects'] for r in pool_rows)} clean -> {len(cands)} candidates, "
        f"{len(face_ids)} portraits, {stage1_s}s")
    for r in cands:
        for key, path in (("ref", r["ref_path"]), ("target", r["winner_path"])):
            if not (out / path).exists():
                save_png(load_image(files[r[key]]), out / path)

    lora = pl.Path(weights.result())
    config["lora_sha256"] = hashlib.sha256(lora.read_bytes()).hexdigest()
    write_json(out / "config.json", config)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    done, timing = stage2(cands, face_ids, files, winners, lora, cfg, cur, out, push)
    t = time.time()
    scored = curate_rows(stage3(done, winners, cfg, cur, out), cur)
    timing |= dict(stage1_s=stage1_s, stage3_s=round(time.time() - t, 1), total_s=round(time.time() - started, 1))
    extra = dict(funnel=report.funnel(info, pool_rows, cands, face_ids, scored), checks=checks, timing=timing)
    summary = write_outputs(scored, extra, out)
    push("curated set", wait=True)
    return summary


def recurate(cur: CurateConfig, out: pl.Path) -> dict:
    """Re-apply the keep gate to a finished run from its stored raw scores (cpu only)."""
    scored = curate_rows([json.loads(x) for x in (out / ALL_FILE).read_text().splitlines()], cur)
    old = json.loads((out / "m1_summary.json").read_text())
    pool_rows = [json.loads(x) for x in (out / "m1_winners_scored.jsonl").read_text().splitlines()]
    config = json.loads((out / "config.json").read_text())
    write_json(out / "config.json", config | dict(curate=dc.asdict(cur)))
    chosen = json.loads((out / "m1_candidates.json").read_text())
    by_id = {r["pair_id"]: r for r in pool_rows}
    cands = [by_id[i] for i in chosen["candidates"]]
    funnel = report.funnel(config["selection"], pool_rows, cands, chosen["face_slice"], scored)
    return write_outputs(scored, dict(funnel=funnel, checks=old["checks"], timing=old["timing"]), out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=pl.Path, required=True, help="run folder")
    ap.add_argument("--manifest", default=SelectConfig.manifest, help="default: the local v5 dataset")
    ap.add_argument("--captions", default=SelectConfig.captions)
    ap.add_argument("--gates", default=SelectConfig.gates)
    ap.add_argument("--max-pairs", type=int, default=CurateConfig.max_pairs)
    ap.add_argument("--recurate", action="store_true", help="only re-apply the keep gate to --out (cpu)")
    ap.add_argument("--push", action="store_true", help="upload the run folder to the public dataset repo as it goes")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Build or re-curate one set of pairs."""
    args = parse_args(argv)
    cfg, cur = BuildConfig(), CurateConfig(max_pairs=args.max_pairs)
    select = SelectConfig(manifest=args.manifest, captions=args.captions, gates=args.gates)
    summary = recurate(cur, args.out) if args.recurate else build(select, cfg, cur, args.out, args.push)
    say(f"funnel {summary['funnel']}")
    say(f"kept {summary['kept']}")
    if args.recurate and args.push:
        uploader(args.out, cfg, True)("recurated", wait=True)


if __name__ == "__main__":
    main()
