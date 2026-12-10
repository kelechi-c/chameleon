"""M2 stage C: the m2 checkpoints against v5 step 800 with upstream chameleon.v5.evaluate, on one gpu.

    PYTHONPATH=src python -m experiments.flowdpo.m2_eval --run <train out> --out <dir> --base-renders <v5 eval/base>

every checkpoint renders locked12 and all prompts that hold a face (28 renders), the best one then the rest of
handpicked, and v5 last re-renders only locked12 as a same-gpu control: v5's full numbers are the published ones. the
plain-base face renders of the v5 release eval are reused so the face metric has the same anchor.
writes config.json, eval_summary.json, refs/ and renders/<arm>/.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import gc
import json
import os
import pathlib as pl
import re
import sys
import typing as tp

import torch
from PIL import Image

from chameleon.qport import model as qm
from chameleon.v5 import benchmark, evaluate, infer, model
from chameleon.v5.common import TRIGGER, fit, say, write_json
from chameleon.v5.faces import FACE_DRAWN, FACE_PHOTO, Faces
from experiments.flowdpo.build_pairs import pin_base
from experiments.flowdpo.config import BuildConfig

ANCHOR: str = "v5_s800"
LEAK_SLACK: float = 0.005  # a checkpoint may leak this much more than v5 and still be picked
CLIP_SLACK: float = 0.01
PUBLISHED_V5: dict = dict(  # v5 step 800 release eval (h100), same base renders, seeds and settings
    locked12=dict(oneig=0.5374, csd=0.5474, dino_leakage=0.0972, clip_t=0.2405, n=12),
    handpicked=dict(oneig=0.6601, csd=0.5829, dino_leakage=0.1426, clip_t=0.2144, n=56),
    h03=dict(oneig=0.3428, csd=0.6968, dino_leakage=0.4231, clip_t=0.2133, n=2),
    face=dict(face_dino=0.4154, face_margin=-0.0268, base_margin=0.0262, face_kept=0.8235, n=17))
MERGED: re.Pattern = re.compile(r"merged_r48_step(\d+)\.safetensors")


def checkpoints(run: pl.Path) -> dict[str, pl.Path]:
    """Arm name -> merged adapter, in step order."""
    found = sorted((int(m[1]), p) for p in run.iterdir() if (m := MERGED.fullmatch(p.name)))
    return {f"m2_s{step}": p for step, p in found}


def style_score(means: dict) -> float:
    """Mean of oneig and csd."""
    return (means["oneig"] + means["csd"]) / 2


def pick_best(locked: dict[str, dict], anchor: str = ANCHOR) -> str:
    """The best style on locked12 among checkpoints that neither copy more nor follow the prompt worse than v5; when
    none qualifies, the best style minus its excess leak."""
    base = locked[anchor]
    arms = [a for a in locked if a != anchor]
    ok = [a for a in arms if locked[a]["dino_leakage"] <= base["dino_leakage"] + LEAK_SLACK
          and locked[a]["clip_t"] >= base["clip_t"] - CLIP_SLACK]
    if ok:
        return max(ok, key=lambda a: style_score(locked[a]))
    return max(arms, key=lambda a: style_score(locked[a]) - max(0.0, locked[a]["dino_leakage"] - base["dino_leakage"]))


def stored_base(folder: pl.Path | None) -> tuple[dict, dict]:
    """The v5 eval's plain-base renders and face boxes by (caption, seed)."""
    ims, boxes = {}, {}
    if folder is not None:
        for e in json.loads((folder / "index.json").read_text()):
            key = (e["caption"], e["seed"])
            with Image.open(folder / e["file"]) as im:
                ims[key] = im.convert("RGB")
            boxes[key] = None if e["box"] is None else tuple(e["box"])
    return ims, boxes


def render(m: infer.Models, lora: pl.Path, rows: list[dict], refs: dict[str, Image.Image], out: pl.Path,
           cfg: infer.Settings) -> tuple[dict[str, Image.Image], list[dict]]:
    """The rows with one adapter attached, as upstream evaluate does it."""
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    mods = model.load_adapter(m.core.dit, lora)
    ims, made = {}, []
    for r in rows:
        ref = fit(refs[r["style"]], (cfg.ref_px,) * 2)
        ims[r["name"]], lat = evaluate.timed(
            lambda: infer.sample(m, TRIGGER + r["caption"], [ref], r["seed"], (cfg.res,) * 2, cfg.steps))
        ims[r["name"]].save(out / f"{r['name']}.png")
        made.append(r | dict(latency_s=lat))
    model.detach(m.core.dit, mods)
    return ims, made


def unload(judges: tp.Any) -> None:
    """Drop the judge weights so the next arm renders with the gpu to itself; they reload from the local cache."""
    getattr(judges, "_m", {}).clear()
    if qm.DEV == "cuda":
        gc.collect()
        torch.cuda.empty_cache()


def measure(judges: tp.Any, faces: tp.Callable, face_ref: evaluate.FaceRef, rows: list[dict],
            refs: dict[str, Image.Image], ims: dict[str, Image.Image]) -> dict:
    """Judge means per group and the face metric; a partial handpicked group is named for what it holds."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    records = evaluate.score(judges, rows, refs, [ims[r["name"]] for r in rows])
    face_records = evaluate.face_metric(judges, faces, face_ref, evaluate.person_rows(rows), ims)
    means = evaluate.summaries(records)
    unload(judges)
    if "handpicked" in means and means["handpicked"]["n"] < 56:
        means["handpicked_woman"] = means.pop("handpicked")
    return dict(means=means, face=evaluate.face_summary(face_records), records=records, face_records=face_records)


def push(repo: str | None, folder: str, out: pl.Path, message: str, wait: bool = False) -> None:
    """Mirror the eval folder; a failed mid-run push only warns."""
    if repo is None:
        return
    from huggingface_hub import HfApi

    try:
        HfApi().upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(out), path_in_repo=folder,
                              commit_message=f"flow-dpo {folder}: {message}")
        say(f"pushed {message}")
    except Exception as error:  # noqa: BLE001 - a network flake must not kill a run
        if wait:
            raise
        say(f"warning: push failed ({type(error).__name__})")


def run(m: infer.Models, judges: tp.Any, faces: tp.Callable, arms: dict[str, pl.Path], base_dir: pl.Path | None,
        out: pl.Path, repo: str | None = None, folder: str = "runs/m2/eval",
        cfg: infer.Settings = infer.Settings()) -> dict:
    """Face renders and locked12 of every checkpoint, the rest of handpicked for the best, then locked12 of v5."""
    cases = benchmark.locked_cases()
    held = benchmark.handpicked_refs()
    refs = benchmark.locked_refs(cases) | held
    (out / "refs").mkdir(parents=True, exist_ok=True)
    for style, im in refs.items():
        im.save(out / "refs" / f"{style}.png")
    rows = evaluate.eval_rows(cases, list(held))
    first = evaluate.person_rows(rows)
    first += [r for r in rows if r["group"] == "locked12" and r not in first]
    rest = [r for r in rows if r not in first]

    base, boxes = stored_base(base_dir)
    reused = 0
    for key in dict.fromkeys(evaluate.face_key(r) for r in evaluate.person_rows(rows)):
        if key in base:
            reused += 1
            continue
        base[key] = infer.sample(m, key[0], [], key[1], (cfg.res,) * 2, cfg.steps)
        found = faces(base[key])
        boxes[key] = found[0] if found else None
    say(f"base renders: {reused} reused, {len(base) - reused} rendered")
    face_ref = evaluate.FaceRef(base, boxes, judges.text(list(FACE_PHOTO)), judges.text(list(FACE_DRAWN)))
    unload(judges)

    summary: dict[str, tp.Any] = dict(arms={}, published_v5=PUBLISHED_V5)
    ims: dict[str, dict] = {}
    made: dict[str, list[dict]] = {}
    for arm, lora in arms.items():
        if arm == ANCHOR:
            continue
        ims[arm], made[arm] = render(m, lora, first, refs, out / "renders" / arm, cfg)
        summary["arms"][arm] = measure(judges, faces, face_ref, made[arm], refs, ims[arm])
        say(f"{arm} {summary['arms'][arm]['means']} face {summary['arms'][arm]['face']}")
        write_json(out / "eval_summary.json", summary)
        push(repo, folder, out, arm)
    best = pick_best({ANCHOR: PUBLISHED_V5["locked12"]} | {a: s["means"]["locked12"] for a, s in summary["arms"].items()})
    summary["best"] = best
    say(f"best checkpoint: {best}")
    more, more_rows = render(m, arms[best], rest, refs, out / "renders" / best, cfg)
    ims[best] |= more
    summary["arms"][best] = measure(judges, faces, face_ref, made[best] + more_rows, refs, ims[best])
    say(f"{best} full {summary['arms'][best]['means']}")
    write_json(out / "eval_summary.json", summary)
    push(repo, folder, out, f"{best} full")
    locked = [r for r in first if r["group"] == "locked12"]
    anchor_ims, anchor_rows = render(m, arms[ANCHOR], locked, refs, out / "renders" / ANCHOR, cfg)
    summary["arms"][ANCHOR] = measure(judges, faces, face_ref, anchor_rows, refs, anchor_ims)
    say(f"{ANCHOR} {summary['arms'][ANCHOR]['means']}")
    write_json(out / "eval_summary.json", summary)
    push(repo, folder, out, ANCHOR, wait=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    """Load base and judges once, evaluate v5 and every checkpoint of --run."""
    from chameleon.v5.judges import Judges

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=pl.Path, required=True, help="training out folder")
    ap.add_argument("--out", type=pl.Path, required=True)
    ap.add_argument("--base-renders", type=pl.Path, help="v5 eval/base folder with index.json")
    ap.add_argument("--push-repo")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    build = BuildConfig()
    pin_base(build)
    arms = {ANCHOR: infer.adapter_path()} | checkpoints(args.run)
    if len(arms) < 2:
        raise RuntimeError(f"no merged_r48_step*.safetensors in {args.run}")
    core, enc, proc = model.load_models()
    core.dit.eval()
    rev = qm.snapshot(("vae",), build.base).name
    if rev != build.base_rev:
        raise RuntimeError(f"wrong base revision {rev}")
    write_json(args.out / "config.json", dict(base=build.base, base_rev=rev, arms={a: p.name for a, p in arms.items()},
                                              settings=dc.asdict(infer.Settings()), leak_slack=LEAK_SLACK,
                                              clip_slack=CLIP_SLACK, gpu=torch.cuda.get_device_name(0),
                                              git_sha=os.environ.get("GIT_SHA"), argv=sys.argv))
    run(infer.Models(core, enc, proc), Judges(), Faces(), arms, args.base_renders, args.out, args.push_repo)


if __name__ == "__main__":
    main()
