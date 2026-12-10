"""Three sheets. benchmark (16 fixed prompts): sft_grid is base | every sft checkpoint, dpo_grid is base | every dpo
checkpoint. style_compose_grid: the updated handpicked_v2 refs (plus the old h05) under v5 alone, v5 + best sft and
v5 + best dpo. each comes with mean image statistics and siglip similarities. the benchmark goes to the public repo
(eval/); anything that shows a ref goes to the private one (taste_eval/).

    PYTHONPATH=src:. python -m experiments.tastedpo.eval_taste [--sft-best 300 --dpo-best 25]

renders already on disk or on the hub are kept (a column's folder carries its adapter hash), and each column is pushed
when it is done. taste and v5 cannot be stacked as modules, so the taste delta is merged into the weights, v5 is
attached on top, and the plain weights are put back afterwards.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import hashlib
import pathlib as pl
import typing as tp
from statistics import mean

import torch
from PIL import Image
from torch import Tensor, nn

from chameleon.qport import model as qm
from chameleon.v5 import benchmark, infer, model
from chameleon.v5.common import TRIGGER, fit, say, sheet, write_json
from experiments.tastedpo.build_losers import image_stats
from experiments.tastedpo.common import OUT, check_base, pin, pull, push, stable_seed
from experiments.tastedpo.config import DPO_ADAPTER, DPO_FOLDER, SFT_ADAPTER, SFT_FOLDER, SIGLIP, EvalConfig

PROMPTS: tuple[tuple[str, str], ...] = (
    ("portrait_1", "close-up of an old fisherman with a short beard, looking to the left, a harbor behind him"),
    ("portrait_2", "close-up of a young woman resting her chin on her hand by a window"),
    ("figure_1", "medium shot of a cyclist leaning over the handlebars on a wet city street"),
    ("figure_2", "wide view of two children flying a kite on a grassy hill"),
    ("landscape_1", "wide view of a river winding through a valley below mountains"),
    ("landscape_2", "wide view of waves hitting a rocky shore with a lighthouse on the cliff"),
    ("architecture_1", "wide view of a stone staircase inside a tall library"),
    ("architecture_2", "wide view of a narrow street between apartment buildings with laundry lines"),
    ("animal_1", "close-up of a fox sitting in snow, facing forward"),
    ("animal_2", "medium shot of a heron standing in shallow water among reeds"),
    ("still_life_1", "close-up of a bowl of pears and a knife on a wooden table"),
    ("still_life_2", "medium shot of a bicycle leaning against a wall next to potted plants"),
    ("graphic_1", "a large sun above three mountains and a lone sailboat, arranged flat on a vertical sheet"),
    ("graphic_2", "a hand holding a vinyl record, with large letters spelling NIGHT along the top"),
    ("scene_1", "medium shot of a cook tossing vegetables in a pan in a small kitchen"),
    ("scene_2", "wide view of a train crossing a bridge over a forest"),
)
STYLE_PROMPTS: dict[str, tuple[str, str]] = {  # the two subjects each ref had in the v5 showcase
    "h01": ("A herd of elephants walking across a savanna toward a watering hole, acacia trees on the horizon",
            "A steam train crossing a stone bridge over a canyon"),
    "h02": ("A small red seaplane floating beside a wooden pier on a calm bay",
            "A bowl of ramen with chopsticks, a glass of iced tea and a folded newspaper on a cafe table"),
    "h03": ("An astronaut floating beside a satellite above the Earth",
            "A cat sleeping on a stack of books next to a potted plant by a window"),
    "h09": ("A gothic cathedral facade with two towers and a round rose window",
            "A hummingbird hovering at a hibiscus flower"),
    "h11": ("A wolf howling on a snowy ridge under a full moon", "A ruined castle on a hill above a lake"),
    "h13": ("Kids jumping rope in a schoolyard, two holding the rope, one jumping, others waiting in line",
            "A red sports car parked in front of a gas station"),
    "k087": ("A heron standing in shallow water among reeds",
             "A mountain range with clouds drifting between the peaks"),
    "k207": ("A fox curled up asleep in tall grass", "Hot air balloons rising over a green valley"),
    "k354": ("A rocket launching from a launch pad with smoke billowing out",
             "Four friends taking a selfie together on a city rooftop"),
    "k37b": ("A galloping horse with its mane flying", "A dancer mid-leap with arms stretched out"),
    "k6f6": ("A city skyline at night with a crescent moon and a comet in the sky", "Children flying kites on a hill"),
    "k9f6": ("A rooster standing on a wooden fence in a farmyard",
             "A tugboat pushing a barge along a river past factory chimneys"),
    "kdba": ("A sailboat on the sea under a large sun",
             "A ringed planet with three moons over a rocky alien landscape"),
    "h05_old": (benchmark.HP_PROMPTS[0][1], benchmark.HP_PROMPTS[3][1]),  # woman and owl of the v5 benchmark
}
PORTRAIT: str = benchmark.H03_PROMPTS[1][1]  # close-up woman: where over-polished faces show
Job = tuple[str, str, list[Image.Image], int]  # key, full prompt, condition images, seed


@torch.no_grad()
def merge(mods: dict[str, model.LoraLinear], alpha: float) -> dict[str, Tensor]:
    """Add alpha * B A into the base weights (fp32 sum, stored in the weight dtype); returns the plain weights."""
    plain = {}
    for name, m in mods.items():
        w = m.base.weight
        plain[name] = w.detach().to("cpu", copy=True)
        w.copy_((w.float() + alpha * (m.B.float() @ m.A.float())).to(w.dtype))
    return plain


@torch.no_grad()
def restore(mods: dict[str, model.LoraLinear], plain: dict[str, Tensor]) -> None:
    """Put the weights `merge` returned back, bit for bit."""
    for name, m in mods.items():
        m.base.weight.copy_(plain[name])


def digest(path: pl.Path) -> str:
    """Short content hash of an adapter file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]


def checkpoint(cfg: EvalConfig, data: pl.Path, folder: str, adapter: str, step: int) -> pl.Path:
    """The adapter of one training step, from the disk or the hub."""
    name = f"{folder}/{adapter.replace('.safetensors', f'_step{step}.safetensors')}"
    pull(cfg.repo, [name], data)
    if not (data / name).exists():
        raise FileNotFoundError(f"no checkpoint {name} on disk or in {cfg.repo}: train it first")
    return data / name


def style_jobs(cfg: EvalConfig, refs: dict[str, Image.Image]) -> list[Job]:
    """Two subjects per ref, plus the face close-up on the portrait styles."""
    prompts = [(s, i, p) for s in refs for i, p in enumerate(STYLE_PROMPTS[s])]
    prompts += [(s, 2, PORTRAIT) for s in cfg.portraits if s in refs]
    return [(f"{s}_{'abf'[i]}", TRIGGER + p, [refs[s]], cfg.ref_seed) for s, i, p in sorted(prompts)]


def load_refs(cfg: EvalConfig, data: pl.Path) -> dict[str, Image.Image]:
    """The updated refs from the private repo and the extra old ones from the public cache, center-fit."""
    files = {s: (cfg.refs_repo, f"{cfg.refs_dir}/{s}.png") for s in cfg.styles}
    files |= {f"{s}_old": (cfg.old_repo, f"{cfg.old_dir}/{s}.png") for s in cfg.old_styles}
    out = {}
    for key, (repo, name) in files.items():
        pull(repo, [name], data)
        with Image.open(data / name) as im:
            out[key] = fit(im.convert("RGB"), (cfg.ref_px,) * 2)
    return out


def column(render: tp.Callable[[Job], Image.Image], jobs: list[Job], out: pl.Path, rel: str,
           push_repo: str | None) -> list[Image.Image]:
    """One column of a sheet: render what is not on disk yet, then push it."""
    folder = out / rel
    folder.mkdir(parents=True, exist_ok=True)
    ims = []
    for job in jobs:
        path = folder / f"{job[0]}.png"
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            render(job).save(tmp, format="PNG")
            tmp.replace(path)
        with Image.open(path) as im:
            ims.append(im.convert("RGB"))
    say(f"column {rel}")
    push(push_repo, out, [f"{rel}/*.png"], f"eval {rel}", out.name)
    return ims


def score(judge: tp.Any, cols: dict[str, list[Image.Image]], prompts: list[str],
          refs: list[Image.Image] | None = None) -> dict[str, dict[str, float]]:
    """Per column means: colorfulness, contrast, sharpness, siglip prompt score and, with refs, similarity to them."""
    ref_z = None if refs is None else [judge.image(r) for r in refs]
    out = {}
    for name, ims in cols.items():
        rows = [image_stats(im, 512) | dict(siglip_prompt=judge.prompt_score(im, p))
                for im, p in zip(ims, prompts, strict=True)]
        if ref_z is not None:
            for row, im, z in zip(rows, ims, ref_z, strict=True):
                row["siglip_ref"] = float(judge.image(im) @ z)
        out[name] = {k: round(mean(r[k] for r in rows), 4) for k in rows[0]}
    return out


def run(cfg: EvalConfig, data: pl.Path, push_repo: str | None) -> None:
    """Every column, then the sheets and their numbers."""
    from safetensors.torch import load_file

    out, styled_out = data / "eval", data / "taste_eval"  # same names as the folders on the hub
    out.mkdir(parents=True, exist_ok=True)
    styled_out.mkdir(parents=True, exist_ok=True)
    private = cfg.refs_repo if push_repo else None
    if push_repo:
        pull(cfg.repo, ["eval/bench/*"], data)
        pull(cfg.refs_repo, ["taste_eval/style/*"], data)
    runs = {"sft": (SFT_FOLDER, SFT_ADAPTER, cfg.sft_steps, cfg.sft_best),
            "dpo": (DPO_FOLDER, DPO_ADAPTER, cfg.dpo_steps, cfg.dpo_best)}
    paths = {(kind, step): checkpoint(cfg, data, folder, adapter, step)
             for kind, (folder, adapter, steps, best) in runs.items() for step in sorted({*steps, best})}
    refs = load_refs(cfg, data)

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    pin(cfg.base, cfg.base_rev)
    core, enc, proc = model.load_models()
    check_base(core.dit, cfg.base, cfg.base_rev)
    m = infer.Models(core, enc, proc)
    dit: nn.Module = core.dit
    names = model.lora_names(len(dit.transformer_blocks))

    def render(job: Job) -> Image.Image:
        return infer.sample(m, job[1], job[2], job[3], (cfg.res,) * 2, cfg.steps)

    bench = [(name, prompt, [], stable_seed(f"{cfg.seed}:{name}")) for name, prompt in PROMPTS]
    cols = {"base": column(render, bench, out, "bench/base", push_repo)}
    mods = model.attach(dit, names, 16, 16, 0)
    for kind, (_, _, steps, _) in runs.items():
        for step in steps:
            model.load_lora(mods, load_file(str(paths[kind, step])))
            for x in mods.values():
                x.scale = cfg.alpha
            rel = f"bench/{kind}{step}-{digest(paths[kind, step])}-a{cfg.alpha}"
            cols[f"{kind} {step}"] = column(render, bench, out, rel, push_repo)
    model.detach(dit, mods)

    jobs = style_jobs(cfg, refs)
    v5 = infer.adapter_path()
    tag = digest(v5)
    style = model.load_adapter(dit, v5)
    styled = {"v5 ref": column(render, jobs, styled_out, f"style/v5-{tag}", private)}
    model.detach(dit, style)
    for kind, (_, _, _, best) in runs.items():
        mods = model.attach(dit, names, 16, 16, 0)
        model.load_lora(mods, load_file(str(paths[kind, best])))
        plain = merge(mods, cfg.ref_alpha)
        model.detach(dit, mods)  # mods keep the base linears
        style = model.load_adapter(dit, v5)
        rel = f"style/v5-{tag}+{kind}{best}-{digest(paths[kind, best])}-a{cfg.ref_alpha}"
        styled[f"v5 + {kind} {best}"] = column(render, jobs, styled_out, rel, private)
        model.detach(dit, style)
        restore(mods, plain)

    for kind in runs:
        heads = ["base", *(h for h in cols if h.startswith(f"{kind} "))]
        sheet([(name, [cols[h][i] for h in heads]) for i, (name, _) in enumerate(PROMPTS)], heads).save(
            out / f"{kind}_grid.jpg", quality=88)
    sheet([(job[0], [job[2][0], *(styled[h][i] for h in styled)]) for i, job in enumerate(jobs)],
          ["style ref", *styled]).save(styled_out / "style_compose_grid.jpg", quality=88)

    from experiments.flowdpo.siglip import SigLip

    judge = SigLip(SIGLIP)
    write_json(out / "eval_summary.json", dict(benchmark=score(judge, cols, [p for _, p in PROMPTS])))
    write_json(styled_out / "style_summary.json", dict(style=score(
        judge, styled, [j[1].removeprefix(TRIGGER) for j in jobs], [j[2][0] for j in jobs])))
    write_json(out / "eval_config.json", dc.asdict(cfg) | dict(
        adapters={f"{k}{s}": digest(p) for (k, s), p in paths.items()}, v5=v5.name, prompts=dict(PROMPTS),
        style_prompts={j[0]: j[1] for j in jobs}, torch=torch.__version__, dev=qm.DEV))
    push(push_repo, out, ["*.jpg", "*.json", "bench/*.png"], "benchmark sheets", "eval", required=True)
    push(private, styled_out, ["*.jpg", "*.json", "style/*.png"], "style sheet", "taste_eval", required=True)


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=pl.Path, default=OUT)
    ap.add_argument("--sft-best", type=int, default=EvalConfig.sft_best)
    ap.add_argument("--dpo-best", type=int, default=EvalConfig.dpo_best)
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args(argv)
    cfg = EvalConfig(sft_best=args.sft_best, dpo_best=args.dpo_best)
    run(cfg, args.data, None if args.no_push else cfg.repo)


if __name__ == "__main__":
    main()
