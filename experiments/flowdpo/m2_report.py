"""Pull the finished m2 run from the public repo, build the v5-vs-m2 sheets and upload them. cpu, run locally.

    PYTHONPATH=src python -m experiments.flowdpo.m2_report --out experiments/flowdpo/out/m2 --push
"""
from __future__ import annotations

import argparse
import json
import pathlib as pl
import shutil

from PIL import Image

from chameleon.v5 import benchmark
from chameleon.v5.common import say, sheet
from experiments.flowdpo.config import DATA_REPO

RUN: str = "runs/m2"
ANCHOR: str = "v5_s800"
STORED_V5: pl.Path = pl.Path(__file__).resolve().parents[2] / "runs/qwen_v5/eval/v5_s800"
H03: tuple[tuple[str, str], ...] = (("close-up", "h03close_closeup"), ("medium shot", "h03close_medium"),
                                    ("woman prompt", "h03_woman"))


def load(path: pl.Path) -> Image.Image:
    """An rgb image from disk."""
    with Image.open(path) as im:
        return im.convert("RGB")


def pull(out: pl.Path, repo: str) -> pl.Path:
    """The run's records and eval files, then the picked checkpoint's two adapters."""
    from huggingface_hub import hf_hub_download, snapshot_download

    mirror = pl.Path(snapshot_download(repo, repo_type="dataset", local_dir=out / "repo",
                                       allow_patterns=[f"{RUN}/*.json", f"{RUN}/eval/*"])) / RUN
    for src, dst in (("train_history.json", "train_history.json"), ("config.json", "train_config.json"),
                     ("eval/eval_summary.json", "eval_summary.json")):
        shutil.copy(mirror / src, out / dst)
    step = json.loads((out / "eval_summary.json").read_text())["best"].split("_s")[1]
    for name in ("delta_r16", "merged_r48"):
        got = hf_hub_download(repo, f"{RUN}/{name}_step{step}.safetensors", repo_type="dataset", local_dir=out / "repo")
        shutil.copy(got, out / f"{name}.safetensors")
    return mirror / "eval"


def v5_render(ev: pl.Path, name: str) -> pl.Path:
    """The run's own v5 render, else the one stored by the v5 release eval."""
    here = ev / "renders" / ANCHOR / f"{name}.png"
    return here if here.exists() else STORED_V5 / f"{name}.png"


def sheets(ev: pl.Path, best: str, out: pl.Path) -> list[pl.Path]:
    """locked12 and handpicked (v5 s800 beside the picked checkpoint) and h03 across every checkpoint."""
    ref = lambda s: load(ev / "refs" / f"{s}.png")  # noqa: E731
    shot = lambda arm, name: load(v5_render(ev, name) if arm == ANCHOR else ev / "renders" / arm / f"{name}.png")  # noqa: E731
    tag = "m2 " + best.split("_s")[1]
    styles = [c.style for c in benchmark.locked_cases()]
    hand = [f"h{n:02d}" for n in range(1, 15)]
    keys = [k for k, _ in benchmark.HP_PROMPTS]
    arms = [ANCHOR, *sorted((p.name for p in (ev / "renders").iterdir() if p.name != ANCHOR),
                            key=lambda a: int(a.split("_s")[1]))]
    made = {
        "locked12_v5_vs_m2.jpg": sheet([(s, [ref(s), shot(ANCHOR, s), shot(best, s)]) for s in styles],
                                       ["reference", "v5 step 800", tag]),
        "handpicked_v5_vs_m2.jpg": sheet(
            [(s, [ref(s), *[shot(a, f"{s}_{k}") for k in keys for a in (ANCHOR, best)]]) for s in hand],
            ["reference", *[f"{k}: {a}" for k in keys for a in ("v5", tag)]]),
        "h03_v5_vs_m2.jpg": sheet([(label, [ref("h03"), *[shot(a, name) for a in arms]]) for label, name in H03],
                                  ["reference", *["v5 step 800" if a == ANCHOR else "m2 " + a.split("_s")[1]
                                                  for a in arms]], tile=480),
    }
    for name, im in made.items():
        im.save(out / name, quality=90)
    return [out / name for name in made]


def table(summary: dict) -> str:
    """Markdown rows of the locked12 benchmark."""
    head = "| arm | OneIG | CSD | DINO leak | CLIP-T | face dino | face margin |\n|---|---:|---:|---:|---:|---:|---:|"
    arms = [("v5_s800 (published)", summary["published_v5"]["locked12"], summary["published_v5"]["face"])]
    arms += [(a, s["means"]["locked12"], s["face"]) for a, s in summary["arms"].items()]
    rows = [f"| {a} | {m['oneig']:.3f} | {m['csd']:.3f} | {m['dino_leakage']:.3f} | {m['clip_t']:.3f} "
            f"| {f['face_dino']:.3f} (n={f['n']}) | {f['face_margin']:.4f} |" for a, m, f in arms]
    return "\n".join([head, *rows])


def main(argv: list[str] | None = None) -> None:
    """Pull, draw, upload, print the table."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=pl.Path, required=True)
    ap.add_argument("--repo", default=DATA_REPO)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    ev = pull(args.out, args.repo)
    summary = json.loads((args.out / "eval_summary.json").read_text())
    made = sheets(ev, summary["best"], args.out)
    if args.push:
        from huggingface_hub import HfApi

        for p in made:
            HfApi().upload_file(path_or_fileobj=str(p), path_in_repo=f"{RUN}/eval/{p.name}", repo_id=args.repo,
                                repo_type="dataset", commit_message=f"flow-dpo {RUN}/eval: {p.name}")
    say(f"best {summary['best']}\n{table(summary)}")


if __name__ == "__main__":
    main()
