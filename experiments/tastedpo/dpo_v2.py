"""Taste-DPO v2: the cached winners, captions and base losers again, with a rank-8 delta at a higher lr.

    PYTHONPATH=src:. python -m experiments.tastedpo.dpo_v2 --stage train    # saves 50 / 75 / 100 to runs/dpo_v2
    PYTHONPATH=src:. python -m experiments.tastedpo.dpo_v2 --stage eval     # 16 prompts, unmerged, strength 1.0

the trainer is train_taste_dpo (loss, schedule, resume, preflight) under another config, hub folder and adapter name.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import json
import pathlib as pl

import torch
from PIL import Image
from torch import Tensor

from chameleon.v5 import infer, model
from chameleon.v5.common import say, sheet, write_json
from experiments.tastedpo import eval_taste as ev
from experiments.tastedpo import train_taste_dpo as taste
from experiments.tastedpo.common import OUT, check_base, pin, pull, push, stable_seed
from experiments.tastedpo.config import DPO_ADAPTER, DPO_FOLDER, SIGLIP, EvalConfig, TasteDpoConfig

V2 = TasteDpoConfig(push_folder="runs/dpo_v2", rank=8, alpha=8, lr=6e-5, lr_final=8e-6, warmup=15, steps=100,
                    save_steps=(50, 75, 100))
ADAPTER: str = "taste_dpo_v2_r8.safetensors"


def train(cfg: TasteDpoConfig, data: pl.Path, push_repo: str | None) -> None:
    """`train_taste_dpo.run` writing the v2 adapter name."""
    out = data / "dpo_v2"
    out.mkdir(parents=True, exist_ok=True)
    plain = taste.DPO_ADAPTER
    taste.DPO_ADAPTER = ADAPTER
    try:
        taste.run(cfg, data, out, push_repo)
    finally:
        taste.DPO_ADAPTER = plain


def weight_norm(state: dict[str, Tensor]) -> float:
    """||B A||_F over every module (alpha = rank): sqrt of the summed tr(B'B AA')."""
    total = 0.0
    for key, b in state.items():
        if key.endswith("lora_B.weight"):
            a = state[key.replace("lora_B", "lora_A")].double()
            total += float(((b.double().T @ b.double()) * (a @ a.T)).sum())
    return total**0.5


def evaluate(cfg: EvalConfig, train_cfg: TasteDpoConfig, data: pl.Path, push_repo: str | None) -> dict:
    """base | every v2 checkpoint on the benchmark prompts, with image statistics, siglip score and delta norm."""
    from safetensors.torch import load_file

    out = data / "eval"
    (out / "dpo_v2").mkdir(parents=True, exist_ok=True)
    if push_repo:
        pull(cfg.repo, ["eval/bench/base/*", "eval/dpo_v2/*"], data)
    paths = {s: ev.checkpoint(cfg, data, train_cfg.push_folder, ADAPTER, s) for s in train_cfg.save_steps}
    v1 = ev.checkpoint(cfg, data, DPO_FOLDER, DPO_ADAPTER, 100)

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    pin(cfg.base, cfg.base_rev)
    core, enc, proc = model.load_models()
    check_base(core.dit, cfg.base, cfg.base_rev)
    m = infer.Models(core, enc, proc)

    def render(job: ev.Job) -> Image.Image:
        return infer.sample(m, job[1], job[2], job[3], (cfg.res,) * 2, cfg.steps)

    bench = [(name, prompt, [], stable_seed(f"{cfg.seed}:{name}")) for name, prompt in ev.PROMPTS]
    cols = {"base": ev.column(render, bench, out, "bench/base", push_repo)}
    for step, path in paths.items():
        mods = model.load_adapter(core.dit, path)  # unmerged fp32 factors, strength alpha / rank = 1
        cols[f"dpo v2 {step}"] = ev.column(render, bench, out, f"dpo_v2/renders/step{step}-{ev.digest(path)}",
                                           push_repo)
        model.detach(core.dit, mods)
    sheet([(name, [c[i] for c in cols.values()]) for i, (name, _) in enumerate(ev.PROMPTS)], list(cols)).save(
        out / "dpo_v2" / "dpo_v2_grid.jpg", quality=88)

    from experiments.flowdpo.siglip import SigLip

    scores = ev.score(SigLip(SIGLIP), cols, [p for _, p in ev.PROMPTS])
    for step, path in paths.items():
        scores[f"dpo v2 {step}"]["weight_norm"] = round(weight_norm(load_file(str(path))), 4)
    history = data / train_cfg.push_folder / "train_history.json"
    if push_repo and not history.exists():
        pull(cfg.repo, [f"{train_cfg.push_folder}/train_history.json"], data)
    local = data / "dpo_v2" / "train_history.json"
    found = local if local.exists() else history
    summary = dict(benchmark=scores, v1_dpo100_weight_norm=round(weight_norm(load_file(str(v1))), 4),
                   config=dc.asdict(train_cfg), strength=1.0, seed=cfg.seed, res=cfg.res, steps=cfg.steps,
                   adapters={s: ev.digest(p) for s, p in paths.items()},
                   history=json.loads(found.read_text()) if found.exists() else [])
    write_json(out / "dpo_v2" / "dpo_v2_summary.json", summary)
    push(push_repo, out, ["dpo_v2/*.jpg", "dpo_v2/*.json"], "dpo v2 sheet and summary", "eval", required=True)
    say(f"dpo v2 {scores}")
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=("train", "eval"), required=True)
    ap.add_argument("--data", type=pl.Path, default=OUT)
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args(argv)
    cfg = EvalConfig()
    repo = None if args.no_push else cfg.repo
    if args.stage == "train":
        train(V2, args.data, repo)
    else:
        evaluate(cfg, V2, args.data, repo)


if __name__ == "__main__":
    main()
