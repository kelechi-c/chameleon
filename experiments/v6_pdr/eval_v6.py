"""v5-parity eval of v6-pdr with upstream `chameleon.v5.evaluate`, one folder per arm.

    PYTHONPATH=src:. python -m experiments.v6_pdr.eval_v6 --stage single            # v5 anchor, v6 steps 600 / 800
    PYTHONPATH=src:. python -m experiments.v6_pdr.eval_v6 --stage compose [--v6-step 800 --taste-step 100]

`single` renders v5 step 800 with pdr off and the v6 adapters with pdr on, on the same gpu. `compose` adds unmerged
v6 + taste-dpo v2 (concatenated fp32 factors) and the handpicked_v2 sheet. the sheet that shows private refs and every
render go to the private repo; the public one gets the benchmark summaries and the locked12 sheet. arms with a stored
summary are not rendered again.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses as dc
import json
import pathlib as pl
import typing as tp

import torch
from PIL import Image

from chameleon.v5 import benchmark, evaluate, infer, model
from chameleon.v5.common import BASE, BASE_REV, TRIGGER, say, sheet, write_json
from experiments.flowdpo.m2_eval import pick_best
from experiments.tastedpo import eval_taste
from experiments.tastedpo.common import check_base, pin
from experiments.tastedpo.config import EvalConfig
from experiments.tastedpo.dpo_v2 import ADAPTER as TASTE_ADAPTER
from experiments.tastedpo.dpo_v2 import V2
from experiments.tastedpo.probe_taste import stacked
from experiments.v6_pdr import config as c
from experiments.v6_pdr.pdr import pdr

PICK_RULE: str = ("best (oneig + csd) / 2 on locked12 among v6 steps with dino leak <= anchor + 0.005 and clip-t >= "
                  "anchor - 0.01; none: best style minus excess leak (experiments.flowdpo.m2_eval.pick_best)")
PUBLIC_PATTERNS: list[str] = ["summary.json", "*/eval_summary.json", "locked12_v6_compare.jpg"]


@dc.dataclass(frozen=True)
class Arm:
    """One column: an adapter file and whether pdr is on while it renders."""

    name: str
    lora: pl.Path
    pdr: bool


def hook(arm: Arm) -> tp.ContextManager:
    """The layout hook of an arm."""
    return pdr() if arm.pdr else contextlib.nullcontext()


def compose_file(v6: pl.Path, taste: pl.Path, alpha: float, out: pl.Path) -> pl.Path:
    """v6 + alpha * taste as one unmerged fp32 adapter (ranks add; the products stay separate low-rank terms)."""
    from safetensors.torch import load_file, save_file

    parts = [({k: v.float() for k, v in load_file(str(p)).items()}, s) for p, s in ((v6, 1.0), (taste, alpha))]
    factors = stacked(parts)
    ranks = {a.shape[0] for a, _ in factors.values()}
    if len(ranks) != 1:
        raise RuntimeError(f"the two adapters do not cover the same modules: ranks {ranks}")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file({f"transformer.{n}.lora_{k}.weight": v.contiguous() for n, pair in factors.items()
               for k, v in zip("AB", pair, strict=True)}, str(out))
    return out


def run_arm(m: infer.Models, judges: tp.Any, faces: tp.Callable, arm: Arm, out: pl.Path, cfg: infer.Settings) -> dict:
    """Upstream evaluate with this arm's adapter and layout hook (skipped if its summary is stored)."""
    folder = out / arm.name
    path = folder / "eval_summary.json"
    if path.exists():
        say(f"{arm.name}: stored")
        return json.loads(path.read_text())
    with hook(arm) as seen:
        evaluate.evaluate(m, judges, faces, arm.lora, TRIGGER, folder, cfg)
    if arm.pdr and not seen["with_ref"]:
        raise RuntimeError(f"{arm.name}: pdr never saw a reference layout")
    write_json(folder / "arm.json", dict(adapter=arm.lora.name, sha=eval_taste.digest(arm.lora), pdr=arm.pdr,
                                         layouts=None if seen is None else dict(seen), settings=dc.asdict(cfg),
                                         base_rev=BASE_REV, torch=torch.__version__,
                                         gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"))
    return json.loads(path.read_text())


def brief(summary: dict) -> dict:
    """Group means and the face means of one arm."""
    return dict(means=summary["means"], face=summary["face"])


def locked_sheet(arms: list[str], out: pl.Path) -> None:
    """Reference and every rendered arm on the 12 locked cases."""
    cases = benchmark.locked_cases()
    refs = benchmark.locked_refs(cases)
    rows = []
    for case in cases:
        ims = [refs[case.style]]
        for name in arms:
            with Image.open(out / name / "renders" / f"{case.style}.png") as im:
                ims.append(im.convert("RGB"))
        rows.append((case.style, ims))
    sheet(rows, ["reference", *arms]).save(out / "locked12_v6_compare.jpg", quality=90)


def handpicked(m: infer.Models, judges: tp.Any, arms: list[Arm], data: pl.Path, out: pl.Path, ecfg: EvalConfig,
               cfg: infer.Settings) -> dict:
    """The handpicked_v2 rows under every arm: private sheet and judge means."""
    refs = eval_taste.load_refs(ecfg, data)
    by_key = {j[0]: j for j in eval_taste.style_jobs(ecfg, refs)}
    jobs = [by_key[k] for k in c.COMPOSE_ROWS]
    cols: dict[str, list[Image.Image]] = {}
    for arm in arms:
        folder = out / arm.name / "handpicked_v2"
        folder.mkdir(parents=True, exist_ok=True)
        with hook(arm):
            mods = None
            ims = []
            for key, prompt, images, seed in jobs:
                path = folder / f"{key}.png"
                if not path.exists():
                    if mods is None:
                        mods = model.load_adapter(m.core.dit, arm.lora)
                    infer.sample(m, prompt, images, seed, (cfg.res,) * 2, cfg.steps).save(path)
                with Image.open(path) as im:
                    ims.append(im.convert("RGB"))
            if mods is not None:
                model.detach(m.core.dit, mods)
        cols[arm.name] = ims
        say(f"handpicked_v2 {arm.name}")
    sheet([(j[0], [j[2][0], *(col[i] for col in cols.values())]) for i, j in enumerate(jobs)],
          ["style ref", *cols]).save(out / "handpicked_v6_compose.jpg", quality=90)
    styles = [j[0].rsplit("_", 1)[0] for j in jobs]
    ref_by_style = {s: j[2][0] for s, j in zip(styles, jobs, strict=True)}
    rows = [dict(name=j[0], group="handpicked_v2", style=s, caption=j[1].removeprefix(TRIGGER))
            for s, j in zip(styles, jobs, strict=True)]
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    scored = {name: evaluate.score(judges, rows, ref_by_style, ims) for name, ims in cols.items()}
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    return {name: dict(means=evaluate.summaries(r)["handpicked_v2"], records=r) for name, r in scored.items()}


def push(out: pl.Path, message: str, public: bool, required: bool = False) -> None:
    """Mirror the eval folder: everything private, the benchmark summaries and locked12 sheet public."""
    from huggingface_hub import HfApi

    try:
        api = HfApi()
        api.upload_folder(repo_id=c.PRIVATE_REPO, repo_type="dataset", folder_path=str(out), path_in_repo=c.EVAL_DIR,
                          ignore_patterns=["adapters/*"], commit_message=f"[v6-pdr] eval {message}")
        if public:
            api.upload_folder(repo_id=c.PUBLIC_REPO, folder_path=str(out), path_in_repo="eval",
                              allow_patterns=PUBLIC_PATTERNS, commit_message=f"v6-pdr eval {message}")
        say(f"pushed {message}")
    except Exception as error:  # noqa: BLE001 - a network flake must not kill a run
        if required:
            raise
        say(f"warning: push failed ({type(error).__name__})")


def pull(repo: str, repo_type: str, patterns: list[str], dest: pl.Path) -> None:
    """Fetch matching files into `dest`."""
    from huggingface_hub import snapshot_download

    snapshot_download(repo, repo_type=repo_type, allow_patterns=patterns, local_dir=dest)


def v6_adapter(step: int, data: pl.Path) -> pl.Path:
    """A published v6 adapter."""
    name = c.ADAPTER.format(step=step)
    if not (data / "adapters" / name).exists():
        pull(c.PUBLIC_REPO, "model", [name], data / "adapters")
    return data / "adapters" / name


def run(stage: str, data: pl.Path, v6_step: int, taste_step: int, publish: bool = True,
        cfg: infer.Settings = infer.Settings(), ecfg: EvalConfig = EvalConfig()) -> dict:
    """The arms of one stage, then the sheets and the summary."""
    from chameleon.v5.faces import Faces
    from chameleon.v5.judges import Judges

    out = data / c.EVAL_DIR
    out.mkdir(parents=True, exist_ok=True)
    if publish:
        pull(c.PRIVATE_REPO, "dataset", [f"{c.EVAL_DIR}/*"], data)
    summary_path = out / "summary.json"
    summary: dict = json.loads(summary_path.read_text()) if summary_path.exists() else dict(arms={})

    v5 = Arm(c.ANCHOR, infer.adapter_path(), False)
    singles = [v5, *(Arm(f"v6_s{s}", v6_adapter(s, data), True) for s in c.STEPS)]

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    pin(BASE, BASE_REV)
    core, enc, proc = model.load_models()
    check_base(core.dit, BASE, BASE_REV)
    core.dit.eval()
    m = infer.Models(core, enc, proc)
    judges, faces = Judges(), Faces()

    for arm in singles:
        summary["arms"][arm.name] = brief(run_arm(m, judges, faces, arm, out, cfg))
        say(f"{arm.name} {summary['arms'][arm.name]['means']['locked12']} face {summary['arms'][arm.name]['face']}")
        write_json(summary_path, summary)
        if publish:
            push(out, arm.name, public=True)
    locked = {a.name: summary["arms"][a.name]["means"]["locked12"] for a in singles}
    best = f"v6_s{v6_step}" if v6_step else pick_best(locked, c.ANCHOR)
    summary |= dict(picked_v6=best, pick_rule=PICK_RULE if not v6_step else f"step {v6_step} chosen by the caller")
    say(f"best v6: {best}")
    shown = [a.name for a in singles]

    if stage == "compose":
        taste = eval_taste.checkpoint(ecfg, data, V2.push_folder, TASTE_ADAPTER, taste_step)
        step = int(best.removeprefix("v6_s"))
        composed = [Arm(f"{best}+taste{a}", compose_file(v6_adapter(step, data), taste, a,
                                                         data / "adapters" / f"{best}+taste{taste_step}-a{a}.safetensors"),
                        True) for a in c.TASTE_ALPHAS]
        for arm in composed:
            summary["arms"][arm.name] = brief(run_arm(m, judges, faces, arm, out, cfg))
            say(f"{arm.name} {summary['arms'][arm.name]['means']['locked12']} face {summary['arms'][arm.name]['face']}")
            write_json(summary_path, summary)
            if publish:
                push(out, arm.name, public=True)
        summary["taste_step"] = taste_step
        shown += [a.name for a in composed]
        by_name = {a.name: a for a in singles}
        styled = handpicked(m, judges, [v5, by_name[best], *composed], data, out, ecfg, cfg)
        write_json(out / "handpicked_v2_summary.json", styled)  # private: it names the private refs
    locked_sheet(shown, out)
    write_json(summary_path, summary)
    if publish:
        push(out, f"{stage} done", public=True, required=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=("single", "compose"), required=True)
    ap.add_argument("--data", type=pl.Path, default=c.OUT)
    ap.add_argument("--v6-step", type=int, default=0, help="v6 checkpoint to compose (0: by the pick rule)")
    ap.add_argument("--taste-step", type=int, default=c.TASTE_STEP)
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args(argv)
    run(args.stage, args.data, args.v6_step, args.taste_step, not args.no_push)


if __name__ == "__main__":
    main()
