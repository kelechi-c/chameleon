"""HPSv3 (MizzenAI/HPSv3, a qwen2-vl-7b reward head) over images already on disk. its own process and its own venv
(the `hpsv3` wheel pins transformers 4.45.2), so qwen-image is never on the gpu next to it.

    .venv-hps/bin/python -m experiments.v6_multi.hpsv3_score --root out/v6_multi/eval

reads <root>/hps_jobs.json (rows of id, image path relative to root, prompt), writes <root>/hpsv3.json (id -> mu,
sigma). rows already scored are kept.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import json
import pathlib as pl
import typing as tp

JOBS: str = "hps_jobs.json"
SCORES: str = "hpsv3.json"


@dc.dataclass(frozen=True)
class Job:
    """One image to score."""

    id: str
    image: str  # relative to the root
    prompt: str  # content prompt, without the lora trigger


def batched(jobs: tp.Sequence[Job], size: int) -> list[list[Job]]:
    """Jobs in order, in runs of at most `size`."""
    if size < 1:
        raise ValueError("batch size must be positive")
    return [list(jobs[a:a + size]) for a in range(0, len(jobs), size)]


def load_jobs(path: pl.Path) -> list[Job]:
    """The job list; ids must be unique."""
    jobs = [Job(**row) for row in json.loads(path.read_text())]
    if len({j.id for j in jobs}) != len(jobs):
        raise ValueError("duplicate job ids")
    return jobs


def score(inferencer: tp.Any, jobs: tp.Sequence[Job], root: pl.Path, done: dict[str, dict] | None = None,
          batch: int = 8, save: tp.Callable[[dict], None] = lambda scores: None) -> dict[str, dict]:
    """id -> {mu, sigma} of every job; `done` rows are not rendered again. the model returns (b, 2) = (mu, sigma)."""
    import torch

    scores = dict(done or {})
    for chunk in batched([j for j in jobs if j.id not in scores], batch):
        paths = [str(root / j.image) for j in chunk]
        with torch.inference_mode():
            out = inferencer.reward(paths, [j.prompt for j in chunk])
        out = out.float().cpu()
        if tuple(out.shape) != (len(chunk), 2):
            raise ValueError(f"expected rewards {(len(chunk), 2)}, got {tuple(out.shape)}")
        for job, (mu, sigma) in zip(chunk, out.tolist(), strict=True):
            scores[job.id] = dict(mu=round(mu, 4), sigma=round(sigma, 4))
        save(scores)
    return scores


def load_model() -> tp.Any:
    """The released HPSv3 7b in bf16 (rm head fp32) on the gpu."""
    from hpsv3 import HPSv3RewardInferencer

    return HPSv3RewardInferencer(device="cuda")


def write(path: pl.Path, value: tp.Any) -> None:
    """Atomic json write."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    tmp.replace(path)


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=pl.Path, required=True)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args(argv)
    jobs = load_jobs(args.root / JOBS)
    path = args.root / SCORES
    done = json.loads(path.read_text()) if path.exists() else {}
    todo = sum(j.id not in done for j in jobs)
    print(f"hpsv3: {len(jobs)} images, {todo} to score", flush=True)
    if todo:
        score(load_model(), jobs, args.root, done, args.batch, lambda s: write(path, s))
    print(f"hpsv3: wrote {path}", flush=True)


if __name__ == "__main__":
    main()
