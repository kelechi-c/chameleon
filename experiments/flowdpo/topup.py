"""M2 stage A: render and curate the clean winners the m1 cap cut, then write the pure-v5 training file.

    PYTHONPATH=src python -m experiments.flowdpo.topup --out <local m1 folder> --push

downloads the public m1/ folder into --out when it is not there. winners keep their stored m1 scores; only the new losers
are rendered and judged. m1's own files are left untouched.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses as dc
import hashlib
import json
import os
import pathlib as pl
import sys
import time
from statistics import mean

import torch

from chameleon.qport import model as qm
from chameleon.v5 import evaluate, infer
from chameleon.v5.common import say, write_json
from experiments.flowdpo import build_pairs as bp
from experiments.flowdpo import report
from experiments.flowdpo.config import BuildConfig, CurateConfig

N_TOPUP: int = 102  # clean winners beyond the m1 cap of 420, all k1
SIGLIP_SLACK: float = 0.04  # a loser this much better on its caption is dropped from training
CLIP_SLACK: float = 0.05
ALL_FILE: str = "m1_all_scored_v2.jsonl"
TRAIN_FILE: str = "m1_train_v5only.jsonl"
SUMMARY_FILE: str = "m1_summary_v2.json"
CONFIG_FILE: str = "config_topup.json"


def read_rows(path: pl.Path) -> list[dict]:
    """A jsonl file."""
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def write_rows(path: pl.Path, rows: list[dict]) -> None:
    """Rows as jsonl."""
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def topup_rows(pool: list[dict], chosen: list[str]) -> list[dict]:
    """Winners that passed stage 1 but were not rendered in m1."""
    done = set(chosen)
    return sorted((r for r in pool if not r["rejects"] and r["pair_id"] not in done), key=lambda r: r["pair_id"])


def render_jobs(rows: list[dict]) -> list[dict]:
    """One v5 loser per row, shaped like the m1 job rows."""
    return [{k: v for k, v in r.items() if k not in ("winner", "rejects")}
            | dict(winner_id=r["pair_id"], loser_path=f"images/loser_{r['pair_id']}.png", loser_kind="v5",
                   lora_scale=1.0) for r in rows]


def adherent(row: dict) -> bool:
    """The loser does not follow the caption clearly better than the winner."""
    w, v = row["winner"], row["loser"]
    return v["siglip_t"] <= w["siglip_t"] + SIGLIP_SLACK and v["clip_t"] <= w["clip_t"] + CLIP_SLACK


def train_rows(rows: list[dict]) -> list[dict]:
    """Kept v5 losers that pass the adherence filter."""
    return [r for r in rows if r["keep"] and r["loser_kind"] == "v5" and adherent(r)]


def by_source(rows: list[dict]) -> dict[str, int]:
    """Row counts per source."""
    return dict(sorted(collections.Counter(r["source"] for r in rows).items()))


def summarize(scored: list[dict], new_ids: set[str]) -> dict:
    """Counts at every filter and the score means of the training set."""
    v5 = [r for r in scored if r["loser_kind"] == "v5"]
    kept = [r for r in v5 if r["keep"]]
    train = train_rows(scored)
    return dict(topup=dict(rendered=len(new_ids), kept=sum(r["keep"] for r in scored if r["pair_id"] in new_ids),
                           train=sum(r["pair_id"] in new_ids for r in train)),
                rendered_v5=by_source(v5), kept_v5=by_source(kept),
                adherence_excluded=by_source([r for r in kept if not adherent(r)]), train=by_source(train),
                train_total=len(train), adherence=dict(siglip_slack=SIGLIP_SLACK, clip_slack=CLIP_SLACK),
                train_scores=report.summarize(train))


def same_gates(stored: dict, cfg: CurateConfig) -> bool:
    """The m1 run used today's keep gate (the render cap aside)."""
    now = json.loads(json.dumps(dc.asdict(cfg)))
    return {k: v for k, v in stored.items() if k != "max_pairs"} == {k: v for k, v in now.items() if k != "max_pairs"}


def pull_m1(out: pl.Path, cfg: BuildConfig) -> None:
    """Download the public m1 folder into `out` (named like the repo folder)."""
    if (out / "m1_winners_scored.jsonl").exists():
        return
    from huggingface_hub import snapshot_download

    if out.name != cfg.hf_folder:
        raise ValueError(f"--out must end in {cfg.hf_folder}")
    snapshot_download(cfg.hf_repo, repo_type="dataset", local_dir=out.parent, allow_patterns=[f"{cfg.hf_folder}/*"])


def push(out: pl.Path, names: list[str], cfg: BuildConfig, message: str) -> None:
    """Upload the named files of `out` to m1/."""
    from huggingface_hub import HfApi

    HfApi().upload_folder(repo_id=cfg.hf_repo, repo_type="dataset", folder_path=str(out), path_in_repo=cfg.hf_folder,
                          allow_patterns=names, commit_message=f"flow-dpo {cfg.hf_folder}: {message}")
    say(f"pushed {message} ({len(names)} files)")


def render(jobs: list[dict], files: dict[str, str], lora: pl.Path, cfg: BuildConfig, out: pl.Path,
           push_on: bool) -> dict:
    """The missing losers on the pinned base with v5."""
    m = infer.load(str(lora))
    mods = bp.adapter_modules(m)
    rev, dtype = qm.snapshot(("vae",), cfg.base).name, mods[0].base.weight.dtype
    if rev != cfg.base_rev or dtype != torch.bfloat16:
        raise RuntimeError(f"wrong base: revision {rev}, dtype {dtype}")
    say(f"base {rev[:8]} {dtype}, {len(mods)} lora modules")
    latency: list[float] = []
    made: list[str] = []
    for n, r in enumerate(jobs):
        path = out / r["loser_path"]
        if path.exists():
            continue
        im, s = evaluate.timed(lambda: bp.sample(m, mods, r, files, cfg, r["lora_scale"]))
        bp.save_png(im, path)
        latency.append(s)
        made.append(r["loser_path"])
        say(f"render {n + 1}/{len(jobs)} {r['pair_id']} {r['render_size']} {s:.1f}s")
        if push_on and len(made) % 50 == 0:
            push(out, made[-50:], cfg, f"top-up {n + 1} renders")
    del m, mods
    bp.free()
    return dict(rendered_now=len(made), render_s_mean=round(mean(latency), 2) if latency else None,
                base_rev=rev, dtype=str(dtype))


def run(out: pl.Path, push_on: bool, cfg: BuildConfig = BuildConfig(), cur: CurateConfig = CurateConfig()) -> dict:
    """Download m1 -> render the cut pairs -> judge -> curate -> pure-v5 training file."""
    started = time.time()
    bp.pin_base(cfg)
    pull_m1(out, cfg)
    stored = json.loads((out / "config.json").read_text())
    if not same_gates(stored["curate"], cur):
        raise ValueError("the curation gates differ from the ones m1 was built with")
    pool = read_rows(out / "m1_winners_scored.jsonl")
    rows = topup_rows(pool, json.loads((out / "m1_candidates.json").read_text())["candidates"])
    if len(rows) != N_TOPUP or {r["source"] for r in rows} != {"k1"}:
        raise ValueError(f"expected {N_TOPUP} k1 rows to top up, found {len(rows)} {by_source(rows)}")
    jobs = render_jobs(rows)
    weights = bp.prefetch_base(cfg)
    files = bp.fetch(jobs)
    new_files = []
    for r in jobs:
        for key, name in (("ref", r["ref_path"]), ("target", r["winner_path"])):
            if not (out / name).exists():
                bp.save_png(bp.load_image(files[r[key]]), out / name)
                new_files.append(name)
    lora = pl.Path(weights.result())
    sha = hashlib.sha256(lora.read_bytes()).hexdigest()
    if sha != stored["lora_sha256"]:
        raise RuntimeError("the v5 adapter is not the one m1 rendered with")
    config = dict(build=dc.asdict(cfg), curate=dc.asdict(cur), lora_sha256=sha, topup=len(rows),
                  versions=bp.versions(), git_sha=os.environ.get("GIT_SHA"), argv=sys.argv)
    write_json(out / CONFIG_FILE, config)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    timing = render(jobs, files, lora, cfg, out, push_on)
    t = time.time()
    winners = {r["pair_id"]: r["winner"] for r in rows}
    new = bp.curate_rows(bp.stage3(jobs, winners, cfg, cur, out), cur)
    timing |= dict(judge_s=round(time.time() - t, 1), total_s=round(time.time() - started, 1))
    scored = read_rows(out / "m1_all_scored.jsonl") + new
    if len({r["pair_id"] for r in scored}) != len(scored):
        raise ValueError("duplicate pair ids after the top-up")
    write_rows(out / ALL_FILE, scored)
    write_rows(out / TRAIN_FILE, train_rows(scored))
    summary = summarize(scored, {r["pair_id"] for r in new}) | dict(timing=timing)
    write_json(out / SUMMARY_FILE, summary)
    if push_on:
        images = new_files + [r["loser_path"] for r in jobs]
        push(out, images + [ALL_FILE, TRAIN_FILE, SUMMARY_FILE, CONFIG_FILE], cfg, "top-up and pure-v5 training file")
    say(f"topup {summary['topup']} train {summary['train_total']} {summary['train']} "
        f"adherence excluded {summary['adherence_excluded']}")
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=pl.Path, required=True, help="local m1 folder (downloaded when empty)")
    ap.add_argument("--push", action="store_true", help="upload the new files to the public dataset repo")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.out, args.push)


if __name__ == "__main__":
    main()
