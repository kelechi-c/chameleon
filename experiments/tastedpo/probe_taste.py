"""Eval-only strength probe. dpo_strength_probe: base | dpo 100 at alpha 1, 3, 5, 7 on the 16 benchmark prompts (public).
v5_light_compose_probe: ref | v5 | + sft 100 at 0.25, 0.4 | + dpo 100 at 3, 5 on eight style jobs (private).

    PYTHONPATH=src:. python -m experiments.tastedpo.probe_taste

taste and v5 are stacked unmerged (concatenated low-rank factors): a merge into bf16 weights rounds small deltas away.
how much of each delta a merge would keep is recorded next to the scores, to read the earlier alpha 0.6 sheet.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import pathlib as pl
from statistics import mean

import torch
from PIL import Image
from torch import Tensor, nn

from chameleon.v5 import infer, model
from chameleon.v5.common import say, sheet, write_json
from chameleon.v5.judges import Judges
from experiments.tastedpo import eval_taste as ev
from experiments.tastedpo.common import OUT, check_base, pin, pull, push, stable_seed
from experiments.tastedpo.config import DPO_ADAPTER, DPO_FOLDER, SFT_ADAPTER, SFT_FOLDER, SIGLIP, EvalConfig


@dc.dataclass(frozen=True)
class ProbeConfig:
    """Strengths and rows of the two probes; renders, seeds and prompts are those of EvalConfig."""

    sft_step: int = 100
    dpo_step: int = 100
    bench_alphas: tuple[float, ...] = (1.0, 3.0, 5.0, 7.0)
    compose: tuple[tuple[str, float], ...] = (("sft", 0.25), ("sft", 0.4), ("dpo", 3.0), ("dpo", 5.0))
    rows: tuple[str, ...] = ("h03_f", "h05_old_f", "h01_a", "h13_a", "k087_a", "k354_f", "k37b_a", "kdba_a")
    merged_checks: tuple[tuple[str, int, float], ...] = (("sft", 100, 0.6), ("dpo", 50, 0.6), ("dpo", 100, 1.0))


State = dict[str, Tensor]


def names_of(state: State) -> set[str]:
    """Module paths an adapter file targets."""
    return {k.removeprefix("transformer.").rsplit(".lora_", 1)[0] for k in state}


def stacked(parts: list[tuple[State, float]]) -> dict[str, tuple[Tensor, Tensor]]:
    """(A, B) per module whose product is the sum of strength * B A over the parts (each part has alpha = rank)."""
    out = {}
    for name in sorted(set().union(*(names_of(s) for s, _ in parts))):
        key = f"transformer.{name}.lora_"
        have = [(s, k) for s, k in parts if f"{key}A.weight" in s]
        out[name] = (torch.cat([s[f"{key}A.weight"] for s, _ in have]),
                     torch.cat([s[f"{key}B.weight"] * k for s, k in have], dim=1))
    return out


def attach_stack(dit: nn.Module, factors: dict[str, tuple[Tensor, Tensor]]) -> dict[str, model.LoraLinear]:
    """Wrap every module of `factors` at scale 1 with its factors."""
    mods = {}
    for rank in sorted({a.shape[0] for a, _ in factors.values()}):
        group = model.attach(dit, [n for n, (a, _) in factors.items() if a.shape[0] == rank], rank, rank, 0)
        with torch.no_grad():
            for name, m in group.items():
                m.A.copy_(factors[name][0])
                m.B.copy_(factors[name][1])
        mods |= group
    return mods


@torch.no_grad()
def retention(dit: nn.Module, state: State, alpha: float) -> dict[str, float]:
    """What merging alpha * B A into the stored weights would keep: ||effective|| / ||intended||, share of weights hit."""
    got = want = changed = total = 0.0
    for name in sorted(names_of(state)):
        w = dit.get_submodule(name).weight
        key = f"transformer.{name}.lora_"
        delta = alpha * (state[f"{key}B.weight"].to(w.device).float() @ state[f"{key}A.weight"].to(w.device).float())
        diff = (w.float() + delta).to(w.dtype).float() - w.float()
        got += float(diff.square().sum())
        want += float(delta.square().sum())
        changed += float((diff != 0).sum())
        total += diff.numel()
    return dict(norm_ratio=round((got / want) ** 0.5, 4), changed=round(changed / total, 4))


def similarity(judges: Judges, cols: dict[str, list[Image.Image]], refs: list[Image.Image]) -> dict[str, dict]:
    """Per column and per row oneig / csd cosine to the row's ref."""
    out: dict[str, dict] = {name: {} for name in cols}
    for metric in ("oneig", "csd"):
        z_ref = judges.embed(metric, refs)
        for name, ims in cols.items():
            out[name][metric] = (judges.embed(metric, ims) * z_ref).sum(-1).tolist()
    return out


def run(cfg: EvalConfig, probe: ProbeConfig, data: pl.Path, push_repo: str | None) -> None:
    """Both probes, then their numbers."""
    from safetensors.torch import load_file

    out, styled_out = data / "eval", data / "taste_eval"
    (out / "probe").mkdir(parents=True, exist_ok=True)
    (styled_out / "probe").mkdir(parents=True, exist_ok=True)
    private = cfg.refs_repo if push_repo else None
    v5 = infer.adapter_path()
    tag = ev.digest(v5)
    steps = {("sft", probe.sft_step), ("dpo", probe.dpo_step), *((k, s) for k, s, _ in probe.merged_checks)}
    files = {"sft": (SFT_FOLDER, SFT_ADAPTER), "dpo": (DPO_FOLDER, DPO_ADAPTER)}
    paths = {(k, s): ev.checkpoint(cfg, data, *files[k], s) for k, s in steps}
    taste = {k: load_file(str(p)) for k, p in paths.items()}
    best = {"sft": probe.sft_step, "dpo": probe.dpo_step}
    refs = ev.load_refs(cfg, data)
    if push_repo:  # earlier renders of the same prompts and seeds: base, dpo at 1.0 and v5 alone
        dpo_rel = f"bench/dpo{probe.dpo_step}-{ev.digest(paths['dpo', probe.dpo_step])}"
        pull(cfg.repo, ["eval/bench/base/*", *(f"eval/{dpo_rel}-a{a}/*" for a in probe.bench_alphas)], data)
        pull(cfg.refs_repo, [f"taste_eval/style/v5-{tag}/*", f"taste_eval/style/v5-{tag}+*-cat-*/*"], data)

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    pin(cfg.base, cfg.base_rev)
    core, enc, proc = model.load_models()
    check_base(core.dit, cfg.base, cfg.base_rev)
    m = infer.Models(core, enc, proc)
    dit: nn.Module = core.dit
    merged = {f"{k}{s} @ {a}": retention(dit, taste[k, s], a) for k, s, a in probe.merged_checks}
    say(f"merge retention {merged}")

    def render(job: ev.Job) -> Image.Image:
        return infer.sample(m, job[1], job[2], job[3], (cfg.res,) * 2, cfg.steps)

    bench = [(name, prompt, [], stable_seed(f"{cfg.seed}:{name}")) for name, prompt in ev.PROMPTS]
    cols = {"base": ev.column(render, bench, out, "bench/base", push_repo)}
    step = probe.dpo_step
    mods = model.attach(dit, model.lora_names(len(dit.transformer_blocks)), 16, 16, 0)
    model.load_lora(mods, taste["dpo", step])
    for alpha in probe.bench_alphas:
        for x in mods.values():
            x.scale = alpha  # alpha = rank in the file, so the strength is the scale
        rel = f"bench/dpo{step}-{ev.digest(paths['dpo', step])}-a{alpha}"
        cols[f"dpo{step} @ {alpha}"] = ev.column(render, bench, out, rel, push_repo)
    model.detach(dit, mods)
    sheet([(name, [c[i] for c in cols.values()]) for i, (name, _) in enumerate(ev.PROMPTS)], list(cols)).save(
        out / "probe" / "dpo_strength_probe.jpg", quality=88)
    push(push_repo, out, ["probe/*.jpg"], "dpo strength probe", "eval", required=True)

    by_key = {j[0]: j for j in ev.style_jobs(cfg, refs)}
    jobs = [by_key[k] for k in probe.rows]
    style = load_file(str(v5))
    styled: dict[str, list[Image.Image]] = {}
    for label, part, rel in [("v5 alone", None, f"style/v5-{tag}"), *(
            (f"v5 + {k}{best[k]} @ {a}", (taste[k, best[k]], a),
             f"style/v5-{tag}+{k}{best[k]}-{ev.digest(paths[k, best[k]])}-cat-a{a}") for k, a in probe.compose)]:
        mods = attach_stack(dit, stacked([(style, 1.0), *([part] if part else [])]))
        styled[label] = ev.column(render, jobs, styled_out, rel, private)
        model.detach(dit, mods)
    ref_ims = [j[2][0] for j in jobs]
    sheet([(j[0], [ref_ims[i], *(c[i] for c in styled.values())]) for i, j in enumerate(jobs)],
          ["style ref", *styled]).save(styled_out / "probe" / "v5_light_compose_probe.jpg", quality=88)
    push(private, styled_out, ["probe/*.jpg"], "v5 light compose probe", "taste_eval", required=True)

    from experiments.flowdpo.siglip import SigLip

    siglip = SigLip(SIGLIP)
    bench_scores = ev.score(siglip, cols, [p for _, p in ev.PROMPTS])
    prompts = [j[1].removeprefix(ev.TRIGGER) for j in jobs]
    style_scores = ev.score(siglip, styled, prompts, ref_ims)
    sims = similarity(Judges(), styled, ref_ims)
    for name, row in style_scores.items():
        row |= {metric: round(mean(v), 4) for metric, v in sims[name].items()}
    write_json(out / "probe" / "probe_summary.json", dict(
        config=dc.asdict(probe), seed=cfg.seed, ref_seed=cfg.ref_seed, res=cfg.res, steps=cfg.steps,
        base_rev=cfg.base_rev, v5=v5.name, torch=torch.__version__,
        adapters={f"{k}{s}": ev.digest(p) for (k, s), p in paths.items()}, merge_retention=merged,
        benchmark=bench_scores, style=style_scores,
        style_rows={name: dict(zip(probe.rows, [{x: round(sims[name][x][i], 4) for x in sims[name]}
                                                for i in range(len(jobs))])) for name in styled}))
    push(push_repo, out, ["probe/*.json"], "probe summary", "eval", required=True)


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=pl.Path, default=OUT)
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args(argv)
    cfg = EvalConfig()
    run(cfg, ProbeConfig(), args.data, None if args.no_push else cfg.repo)


if __name__ == "__main__":
    main()
