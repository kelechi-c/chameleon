"""Rank 4 vs rank 8 taste-sft on the cached winners and captions, at half the lr of the rank-16 run.

    PYTHONPATH=src:. python -m experiments.tastedpo.rank_taste --stage train|eval|all

train: captions and latents encoded once, then one run per rank into runs/sft_r<rank> (runs/sft is only read).
eval: sft_r<rank>_grid (base | every checkpoint) and rank_compare_grid (base | r4 200 | r8 200 | r16 100 | r16 200)
on the 16 benchmark prompts (public, eval/rank48), v5_rank_compose_grid (private, taste_eval/rank48) with taste and v5
stacked unmerged, and rank48_summary.json with weight norms, scores and each render's nearest training image.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses as dc
import json
import math
import pathlib as pl
import sys
from statistics import mean

import torch
from PIL import Image
from torch import Tensor, nn

from chameleon.v5 import infer, model
from chameleon.v5.common import say, sheet, write_json
from chameleon.v5.judges import Judges
from experiments.flowdpo.dpo_train import gpu_gib, reset_memory
from experiments.tastedpo import eval_taste as ev
from experiments.tastedpo import train_taste_sft as sft
from experiments.tastedpo.caption import FILE as CAPTIONS
from experiments.tastedpo.common import (MANIFEST, OUT, check_base, load_manifest, pin, pull, push, read_jsonl,
                                         stable_seed)
from experiments.tastedpo.config import SFT_ADAPTER, SFT_FOLDER, SFT_SAVES, SIGLIP, EvalConfig, TasteSftConfig
from experiments.tastedpo.probe_taste import ProbeConfig, State, attach_stack, similarity, stacked
from experiments.tastedpo.train_taste_dpo import choose, fit_lora, pull_state

RESULTS: str = "rank48"  # sheets and numbers, under eval/ (public) and taste_eval/ (private)


@dc.dataclass(frozen=True)
class RankConfig:
    """The two new runs and what is compared. the seed, draws and noise are those of the rank-16 run."""

    ranks: tuple[int, ...] = (4, 8)
    steps: int = 400
    lr: float = 5e-5
    lr_final: float = 5e-6
    saves: tuple[int, ...] = SFT_SAVES
    compare: tuple[tuple[int, int], ...] = ((4, 200), (8, 200), (16, 100), (16, 200))  # (rank, step)
    compose: tuple[tuple[int, int, float], ...] = ((4, 200, 0.4), (4, 200, 0.6), (8, 200, 0.4), (8, 200, 0.6))
    rows: tuple[str, ...] = ProbeConfig.rows


def folder(rank: int) -> str:
    """Hub and disk folder of one rank; 16 is the finished run."""
    return SFT_FOLDER if rank == 16 else f"{SFT_FOLDER}_r{rank}"


def adapter(rank: int) -> str:
    """Adapter file name of one rank."""
    return SFT_ADAPTER.replace("r16", f"r{rank}")


def train_config(rank: int, cfg: RankConfig) -> TasteSftConfig:
    """The rank-16 recipe with this rank, a gentler cosine and its own folder."""
    return TasteSftConfig(rank=rank, alpha=rank, steps=cfg.steps, lr=cfg.lr, lr_final=cfg.lr_final,
                          save_steps=cfg.saves, push_folder=folder(rank))


def train(cfgs: list[TasteSftConfig], data: pl.Path, push_repo: str | None) -> None:
    """Encode the winners once, then fit every rank that is not finished. out dir = data / push_folder."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    todo = []
    for cfg in cfgs:
        if cfg.push_folder == SFT_FOLDER:
            raise ValueError(f"rank {cfg.rank} must not write into {SFT_FOLDER}")
        out = data / cfg.push_folder
        out.mkdir(parents=True, exist_ok=True)
        if pull_state(cfg, data, out, push_repo) < cfg.steps:
            todo.append((cfg, out))
        else:
            say(f"{cfg.push_folder} already at step {cfg.steps}")
    if not todo:
        return
    first = todo[0][0]
    pull(first.repo, [MANIFEST, "winners/*", CAPTIONS], data)
    caps = {r["id"]: r["caption"] for r in read_jsonl(data / CAPTIONS)}
    images = load_manifest(data)
    missing = [r["id"] for r in images if r["id"] not in caps]
    if missing:
        raise RuntimeError(f"{len(missing)} winners without a caption")
    rows = [r | dict(caption=caps[r["id"]]) for r in images]
    groups = dict(collections.Counter(r["subject_group"] for r in rows))
    say(f"winners: {len(rows)} {groups}")
    pin(first.base, first.base_rev)
    dit, items = sft.encode_winners(first, data, rows)
    dit.eval()
    micro_bs = first.micro_bs or (4 if gpu_gib() >= 100 else 2)
    for cfg, out in todo:
        say(f"training rank {cfg.rank} into {cfg.push_folder}")
        mods = model.attach(dit, model.lora_names(len(dit.transformer_blocks)), cfg.rank, cfg.alpha, cfg.seed)
        cfg, velocity = choose(dit, mods, items, cfg, micro_bs, sft.preflight)
        write_json(out / "config.json", dict(cfg=dc.asdict(cfg), micro_bs=micro_bs, images=len(items),
                                             by_group=groups, torch=torch.__version__, gpu_gib=round(gpu_gib(), 1),
                                             argv=sys.argv))
        fit_lora(sft.sft_step(velocity, dit, cfg), items, mods, cfg, out, push_repo, micro_bs, adapter(cfg.rank))
        model.detach(dit, mods)
        del mods
        reset_memory()
    say("training done")


def weight_norm(state: State) -> float:
    """||B A||_F over all modules: ||BA||^2 = sum((B'B) * (AA')), in fp64."""
    total = 0.0
    for name in sorted({k.rsplit(".lora_", 1)[0] for k in state}):
        a, b = state[f"{name}.lora_A.weight"].double(), state[f"{name}.lora_B.weight"].double()
        total += float(((b.T @ b) * (a @ a.T)).sum())
    return round(math.sqrt(total), 4)


def loss_means(path: pl.Path, width: int = 100) -> dict[str, float]:
    """Mean training loss of every `width` steps of a train_history.json."""
    rows = json.loads(path.read_text()) if path.exists() else []
    out: dict[str, list[float]] = collections.defaultdict(list)
    for r in rows:
        a = (r["step"] - 1) // width * width
        out[f"{a + 1}-{a + width}"].append(r["loss"])
    return {k: round(mean(v), 4) for k, v in out.items()}


def nearest(judge: object, cols: dict[str, list[Image.Image]], bank: Tensor, ids: list[str],
            names: list[str]) -> dict[str, dict]:
    """Per column and prompt the closest training image: a memorized render sits near one winner."""
    out = {}
    for head, ims in cols.items():
        sims = torch.stack([bank @ judge.image(im) for im in ims])
        best, at = sims.max(dim=1)
        out[head] = dict(mean=round(float(best.mean()), 4), max=round(float(best.max()), 4),
                         rows={n: [ids[int(i)], round(float(s), 4)] for n, s, i in zip(names, best, at, strict=True)})
    return out


def evaluate(cfg: EvalConfig, rank: RankConfig, data: pl.Path, push_repo: str | None) -> None:
    """Benchmark columns, the unmerged composition with v5, sheets and numbers."""
    from safetensors.torch import load_file

    out, styled_out = data / "eval", data / "taste_eval"
    (out / RESULTS).mkdir(parents=True, exist_ok=True)
    (styled_out / RESULTS).mkdir(parents=True, exist_ok=True)
    private = cfg.refs_repo if push_repo else None
    keys = [(r, s) for r in rank.ranks for s in rank.saves]
    keys += [k for k in rank.compare if k not in keys]
    paths = {(r, s): ev.checkpoint(cfg, data, folder(r), adapter(r), s) for r, s in keys}
    state = {k: load_file(str(p)) for k, p in paths.items()}
    norms = {f"r{r} {s}": weight_norm(state[r, s]) for r, s in keys}
    say(f"weight norms {norms}")
    refs = ev.load_refs(cfg, data)
    v5 = infer.adapter_path()
    tag = ev.digest(v5)
    if push_repo:  # base, rank-16 and v5-alone renders of earlier jobs, and anything of this one before a preemption
        pull(cfg.repo, ["eval/bench/base/*", "eval/bench/sft*/*"], data)
        pull(cfg.refs_repo, [f"taste_eval/style/v5-{tag}/*", f"taste_eval/style/v5-{tag}+r*-cat-*/*"], data)

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    pin(cfg.base, cfg.base_rev)
    core, enc, proc = model.load_models()
    check_base(core.dit, cfg.base, cfg.base_rev)
    m = infer.Models(core, enc, proc)
    dit: nn.Module = core.dit

    def render(job: ev.Job) -> Image.Image:
        return infer.sample(m, job[1], job[2], job[3], (cfg.res,) * 2, cfg.steps)

    bench = [(name, prompt, [], stable_seed(f"{cfg.seed}:{name}")) for name, prompt in ev.PROMPTS]
    cols = {"base": ev.column(render, bench, out, "bench/base", push_repo)}
    for r, s in keys:
        mods = model.load_adapter(dit, paths[r, s])  # unmerged, alpha = rank
        for x in mods.values():
            x.scale = cfg.alpha
        name = f"sft{s}" if r == 16 else f"sft_r{r}_{s}"  # the rank-16 folders are those of eval_taste
        cols[f"r{r} {s}"] = ev.column(render, bench, out, f"bench/{name}-{ev.digest(paths[r, s])}-a{cfg.alpha}",
                                      push_repo)
        model.detach(dit, mods)
    rows = [name for name, _ in ev.PROMPTS]
    sheets = {f"sft_r{r}_grid": ["base", *(f"r{r} {s}" for s in rank.saves)] for r in rank.ranks}
    sheets["rank_compare_grid"] = ["base", *(f"r{r} {s}" for r, s in rank.compare)]
    for file, heads in sheets.items():
        sheet([(name, [cols[h][i] for h in heads]) for i, name in enumerate(rows)], heads).save(
            out / RESULTS / f"{file}.jpg", quality=88)
    push(push_repo, out, [f"{RESULTS}/*.jpg"], "rank 4 vs 8 benchmark sheets", "eval", required=True)

    by_key = {j[0]: j for j in ev.style_jobs(cfg, refs)}
    jobs = [by_key[k] for k in rank.rows]
    style = load_file(str(v5))
    styled: dict[str, list[Image.Image]] = {}
    combos = [("v5 alone", None, f"style/v5-{tag}"), *(
        (f"v5 + r{r} {s} @ {a}", (state[r, s], a), f"style/v5-{tag}+r{r}s{s}-{ev.digest(paths[r, s])}-cat-a{a}")
        for r, s, a in rank.compose)]
    for label, part, rel in combos:
        mods = attach_stack(dit, stacked([(style, 1.0), *([part] if part else [])]))
        styled[label] = ev.column(render, jobs, styled_out, rel, private)
        model.detach(dit, mods)
    ref_ims = [j[2][0] for j in jobs]
    sheet([(j[0], [ref_ims[i], *(c[i] for c in styled.values())]) for i, j in enumerate(jobs)],
          ["style ref", *styled]).save(styled_out / RESULTS / "v5_rank_compose_grid.jpg", quality=88)
    push(private, styled_out, [f"{RESULTS}/*.jpg"], "v5 rank compose grid", "taste_eval", required=True)

    from experiments.flowdpo.siglip import SigLip

    siglip = SigLip(SIGLIP)
    pull(cfg.repo, [MANIFEST, "winners/*", *(f"{folder(r)}/train_history.json" for r in {r for r, _ in keys})], data)
    winners = load_manifest(data)
    bank = []
    for r in winners:
        with Image.open(data / r["hf_path"]) as im:
            bank.append(siglip.image(im.convert("RGB")))
    near = nearest(siglip, cols, torch.stack(bank), [r["id"] for r in winners], rows)
    bench_scores = ev.score(siglip, cols, [p for _, p in ev.PROMPTS])
    for head, row in bench_scores.items():
        row |= dict(nn_winner_mean=near[head]["mean"], nn_winner_max=near[head]["max"])
    style_scores = ev.score(siglip, styled, [j[1].removeprefix(ev.TRIGGER) for j in jobs], ref_ims)
    try:  # extra judges; their failure must not lose the other numbers
        sims = similarity(Judges(), styled, ref_ims)
    except Exception as error:  # noqa: BLE001
        say(f"warning: no oneig / csd scores ({type(error).__name__}: {error})")
        sims = {name: {} for name in styled}
    for name, row in style_scores.items():
        row |= {metric: round(mean(v), 4) for metric, v in sims[name].items()}
    write_json(out / RESULTS / "rank48_summary.json", dict(
        config=dc.asdict(rank), seed=cfg.seed, ref_seed=cfg.ref_seed, res=cfg.res, steps=cfg.steps,
        base_rev=cfg.base_rev, v5=v5.name, torch=torch.__version__,
        adapters={f"r{r} {s}": ev.digest(p) for (r, s), p in paths.items()}, weight_norm=norms,
        train_loss={f"r{r}": loss_means(data / folder(r) / "train_history.json") for r in sorted({r for r, _ in keys})},
        benchmark=bench_scores, nearest_winner={h: v["rows"] for h, v in near.items()}, style=style_scores,
        style_rows={name: {k: {x: round(sims[name][x][i], 4) for x in sims[name]} for i, k in enumerate(rank.rows)}
                    for name in styled}))
    push(push_repo, out, [f"{RESULTS}/*.json"], "rank48 summary", "eval", required=True)


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=pl.Path, default=OUT)
    ap.add_argument("--stage", choices=("train", "eval", "all"), default="all")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args(argv)
    rank, cfg = RankConfig(), EvalConfig()
    repo = None if args.no_push else cfg.repo
    if args.stage != "eval":
        train([train_config(r, rank) for r in rank.ranks], args.data, repo)
    if args.stage != "train":
        evaluate(cfg, rank, args.data, repo)


if __name__ == "__main__":
    main()
