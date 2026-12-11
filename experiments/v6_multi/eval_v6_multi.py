"""Eval of v6-multi: locked12 with one, two and three references for every arm, h03 face renders, the judges, and the
image list HPSv3 scores in its own process.

    PYTHONPATH=src:. python -m experiments.v6_multi.eval_v6_multi --stage render     # gpu: renders, judges, hps_jobs
    <hps venv> -m experiments.v6_multi.hpsv3_score --root experiments/v6_multi/out/v6_multi/eval
    PYTHONPATH=src:. python -m experiments.v6_multi.eval_v6_multi --stage report     # sheets, summary, upload

the multi-reference sets are held out: each locked12 style has four eval images; the references are the locked one
(k = 1, as upstream) plus one or two of the others, never the image whose caption is the prompt. style similarity of
every render is measured against all three, so k = 1, 2, 3 are comparable.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import json
import pathlib as pl
import typing as tp
from statistics import mean

from PIL import Image

from chameleon.v5.common import BASE, BASE_REV, TRIGGER, fit, say, sheet, write_json
from experiments.v6_multi import config as c
from experiments.v6_multi import dataset as ds
from experiments.v6_multi import hpsv3_score

STYLE_KEYS: tuple[str, ...] = ("oneig", "csd", "dino_gram", "dino_leakage")
SINGLE_KEYS: tuple[str, ...] = ("oneig", "csd", "dino_leakage", "clip_t", "hpsv3", "latency_s")
MULTI_KEYS: tuple[str, ...] = ("set_oneig", "set_csd", "oneig", "csd", "leak_used", "set_dino_leakage", "clip_t",
                               "hpsv3")
PUBLIC_FILES: list[str] = ["summary.json", "hpsv3_rescore.json", "locked12_sheet.jpg", "multiref_sheet.jpg"]


# ---- pure ------------------------------------------------------------------------------------------------------------


def multi_ref_ids(meta: list[dict], pairs: list[dict], group: str = "v1_locked_12") -> dict[str, list[str]]:
    """style -> three image ids: the locked reference first, then the other two that are not the caption's target."""
    out = {}
    for p in pairs:
        if p["eval_group"] != group:
            continue
        mine = sorted(r["image_id"] for r in meta if r["style_id"] == p["style_id"])
        others = [i for i in mine if i not in (p["ref_image_id"], p["target_image_id"])]
        if len(others) < 2:
            raise ValueError(f"{p['style_id']}: only {len(others)} spare references")
        out[p["style_id"]] = [p["ref_image_id"], *others[:2]]
    return out


def combine(per_ref: list[dict], k: int) -> dict:
    """One render scored against each of the three references (in order; the first k were given): the primary
    reference's scores (the published metrics), the means over all three, and the leak against the given ones."""
    first = per_ref[0]
    return ({key: first[key] for key in (*STYLE_KEYS, "clip_t")}
            | {f"set_{key}": mean(r[key] for r in per_ref) for key in STYLE_KEYS}
            | dict(leak_used=max(r["dino_leakage"] for r in per_ref[:k])))


def means(records: list[dict], keys: tp.Sequence[str]) -> dict:
    """Mean of each key over the records that have it (None if none do), and the count."""
    out = {}
    for key in keys:
        values = [r[key] for r in records if r.get(key) is not None]
        out[key] = round(mean(values), 4) if values else None
    return out | dict(n=len(records))


def summarise(records: list[dict], hps: dict[str, dict]) -> dict:
    """Single-reference and multi-reference means per arm."""
    rows = [r | dict(hpsv3=hps.get(r["id"], {}).get("mu")) for r in records]
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    single = {a: means([r for r in rows if r["arm"] == a and r["k"] == 1], SINGLE_KEYS) for a in arms}
    multi = {a: {str(k): means([r for r in rows if r["arm"] == a and r["k"] == k], MULTI_KEYS)
                 for k in sorted({r["k"] for r in rows if r["arm"] == a})} for a in arms}
    return dict(single=single, multi=multi, records=rows)


def rescore(jobs: list[dict], hps: dict[str, dict]) -> dict:
    """Base against every taste-dpo v2 step on the same prompts: mean mu, paired difference and wins."""
    cols: dict[str, dict[str, float]] = {}
    for j in jobs:
        group, col, name = j["id"].split("/", 2)
        if group == "taste" and j["id"] in hps:
            cols.setdefault(col, {})[name] = hps[j["id"]]["mu"]
    if "base" not in cols:
        return {}
    base = cols["base"]
    out = {}
    for col, vals in cols.items():
        shared = sorted(set(vals) & set(base))
        out[col] = dict(hpsv3=round(mean(vals[n] for n in shared), 4), n=len(shared),
                        delta_vs_base=round(mean(vals[n] - base[n] for n in shared), 4),
                        wins_vs_base=sum(vals[n] > base[n] for n in shared), per_prompt={n: vals[n] for n in shared})
    return out


# ---- render ----------------------------------------------------------------------------------------------------------


def adapter(arm: str, data: pl.Path) -> pl.Path:
    """The adapter file of an arm."""
    from huggingface_hub import hf_hub_download

    from chameleon.v5 import infer

    if arm == c.ANCHOR:
        return infer.adapter_path()
    if arm == "m2_s100":
        return pl.Path(hf_hub_download(c.M2_REPO, c.M2_FILE, repo_type="dataset"))
    step = int(arm.removeprefix("v6_multi_s"))
    return pl.Path(hf_hub_download(c.PUBLIC_REPO, c.ADAPTER.format(step=step), local_dir=data / "adapters"))


def style_images(out: pl.Path) -> tuple[list, dict[str, list[Image.Image]]]:
    """The locked cases and each style's three references (the first is the benchmark's own)."""
    from huggingface_hub import hf_hub_download

    from chameleon.v5 import benchmark

    cases = benchmark.locked_cases()
    meta = benchmark._rows("metadata_v3.jsonl")
    ids = multi_ref_ids(meta, benchmark._rows("pairs_eval_v3.jsonl"))
    files = {r["image_id"]: r["file_name"] for r in meta}
    refs: dict[str, list[Image.Image]] = {}
    (out / "refs").mkdir(parents=True, exist_ok=True)
    for case in cases:
        if files[ids[case.style][0]] != case.file:
            raise RuntimeError(f"{case.style}: the first reference is not the benchmark's")
        refs[case.style] = []
        for n, i in enumerate(ids[case.style]):
            rev = benchmark.DATA_REV if files[i].startswith("images_v3/") else benchmark.OLD_DATA_REV
            with Image.open(hf_hub_download(benchmark.DATA, files[i], revision=rev, repo_type="dataset")) as im:
                refs[case.style].append(im.convert("RGB"))
            refs[case.style][-1].save(out / "refs" / f"{case.style}_{n}.png")
    return cases, refs


def private_push(out: pl.Path, message: str, required: bool = False) -> None:
    """Mirror the eval folder to the private repo."""
    from huggingface_hub import HfApi

    try:
        HfApi().upload_folder(repo_id=c.PRIVATE_REPO, repo_type="dataset", folder_path=str(out),
                              path_in_repo=c.EVAL_DIR, ignore_patterns=["taste/*"],
                              commit_message=f"[v6-multi] eval {message}")
        say(f"pushed {message}")
    except Exception as error:  # noqa: BLE001 - a network flake must not kill a run
        if required:
            raise
        say(f"warning: push failed ({type(error).__name__})")


def taste_jobs(out: pl.Path) -> list[dict]:
    """HPSv3 jobs over the stored base and taste-dpo v2 benchmark renders (no re-render)."""
    from huggingface_hub import snapshot_download

    from experiments.tastedpo.eval_taste import PROMPTS

    root = out / "taste"
    snapshot_download(c.TASTE_REPO, repo_type="dataset", local_dir=root,
                      allow_patterns=["eval/bench/base/*", "eval/dpo_v2/renders/*"])
    folders = {"base": root / "eval/bench/base"}
    for step in c.TASTE_STEPS:
        found = sorted((root / "eval/dpo_v2/renders").glob(f"step{step}-*"))
        if len(found) != 1:
            raise RuntimeError(f"taste-dpo v2 step {step}: {len(found)} render folders")
        folders[f"dpo_v2_s{step}"] = found[0]
    return [dict(id=f"taste/{col}/{name}", image=str((folder / f"{name}.png").relative_to(out)), prompt=prompt)
            for col, folder in folders.items() for name, prompt in PROMPTS]


def render(data: pl.Path) -> None:
    """Every render, the judges' records, and the HPSv3 job list."""
    import torch
    from huggingface_hub import snapshot_download

    from chameleon.v5 import benchmark, evaluate, infer, model
    from chameleon.v5.judges import Judges
    from experiments.tastedpo.common import check_base, pin
    from experiments.tastedpo.config import EvalConfig

    out = data / c.EVAL_DIR
    out.mkdir(parents=True, exist_ok=True)
    snapshot_download(c.PRIVATE_REPO, repo_type="dataset", local_dir=data, allow_patterns=[f"{c.EVAL_DIR}/*"])
    cases, refs = style_images(out)
    loras = {arm: adapter(arm, data) for arm in c.ARMS}
    ecfg = EvalConfig()
    snapshot_download(ecfg.refs_repo, repo_type="dataset", local_dir=out / "h03_ref",
                      allow_patterns=[f"{ecfg.refs_dir}/h03.png"])
    h03_path = out / "h03_ref" / ecfg.refs_dir / "h03.png"
    h03 = None
    if h03_path.exists():
        with Image.open(h03_path) as im:
            h03 = im.convert("RGB")
    else:
        say("warning: h03 reference not available; skipping its renders")

    cfg = infer.Settings()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    pin(BASE, BASE_REV)
    core, enc, proc = model.load_models()
    check_base(core.dit, BASE, BASE_REV)
    core.dit.eval()
    m = infer.Models(core, enc, proc)
    latency_path = out / "latency.json"
    latency: dict[str, float] = json.loads(latency_path.read_text()) if latency_path.exists() else {}

    def one(rel: str, prompt: str, images: list[Image.Image], seed: int) -> None:
        path = out / rel
        if path.exists():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        im, latency[rel] = evaluate.timed(
            lambda: infer.sample(m, TRIGGER + prompt, images, seed, (cfg.res,) * 2, cfg.steps))
        tmp = path.with_suffix(".tmp")
        im.save(tmp, format="PNG")
        tmp.replace(path)

    for arm in c.ARMS:
        mods = model.load_adapter(core.dit, loras[arm])
        for k in c.EVAL_KS:
            for case in cases:
                px = ds.ref_side(k)
                one(f"renders/{arm}/k{k}/{case.style}.png", case.caption,
                    [fit(im, (px, px)) for im in refs[case.style][:k]], case.seed)
        if h03 is not None and arm in c.H03_ARMS:
            for key, prompt in benchmark.H03_PROMPTS:
                one(f"renders/{arm}/h03/{key}.png", prompt, [fit(h03, (cfg.ref_px,) * 2)], benchmark.HP_SEED)
        model.detach(core.dit, mods)
        write_json(latency_path, latency)
        say(f"rendered {arm}")
        private_push(out, arm)

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    judges = Judges()

    def load(rel: str) -> Image.Image:
        with Image.open(out / rel) as im:
            return im.convert("RGB")

    records, jobs = [], []
    for arm in c.ARMS:
        for k in c.EVAL_KS:
            rels = [f"renders/{arm}/k{k}/{case.style}.png" for case in cases]
            rows = [dict(name=case.style, style=case.style, caption=case.caption) for case in cases]
            ims = [load(rel) for rel in rels]
            scored = [evaluate.score(judges, rows, {s: r[n] for s, r in refs.items()}, ims) for n in range(3)]
            for i, (case, rel) in enumerate(zip(cases, rels, strict=True)):
                ident = f"locked/{arm}/k{k}/{case.style}"
                records.append(dict(id=ident, arm=arm, k=k, name=case.style, seed=case.seed,
                                    latency_s=latency.get(rel)) | combine([s[i] for s in scored], k))
                jobs.append(dict(id=ident, image=rel, prompt=case.caption))
        say(f"judged {arm}")
    write_json(out / "judges.json", records)

    if h03 is not None:
        rows = [dict(name=key, style="h03", caption=prompt) for key, prompt in benchmark.H03_PROMPTS]
        scored_h03 = {}
        for arm in c.H03_ARMS:
            rels = [f"renders/{arm}/h03/{key}.png" for key, _ in benchmark.H03_PROMPTS]
            scored_h03[arm] = evaluate.score(judges, rows, {"h03": fit(h03, (cfg.ref_px,) * 2)}, [load(r) for r in rels])
            jobs += [dict(id=f"h03/{arm}/{key}", image=rel, prompt=prompt)
                     for (key, prompt), rel in zip(benchmark.H03_PROMPTS, rels, strict=True)]
        write_json(out / "h03_judges.json", scored_h03)  # private

    jobs += taste_jobs(out)
    write_json(out / hpsv3_score.JOBS, jobs)
    write_json(out / "eval_config.json", dict(
        base=BASE, base_rev=BASE_REV, trigger=TRIGGER, settings=dc.asdict(cfg), arms={a: p.name for a, p in loras.items()},
        ks=c.EVAL_KS, ref_side={k: ds.ref_side(k) for k in c.EVAL_KS}, torch=torch.__version__,
        gpu=torch.cuda.get_device_name()))
    private_push(out, "renders and judges", required=True)


# ---- report ----------------------------------------------------------------------------------------------------------


def sheets(out: pl.Path, styles: list[str]) -> None:
    """locked12 (one reference, every arm), the multi-reference sheet and the private h03 sheet."""
    def load(rel: str) -> Image.Image:
        with Image.open(out / rel) as im:
            return im.convert("RGB")

    sheet([(s, [load(f"refs/{s}_0.png"), *(load(f"renders/{a}/k1/{s}.png") for a in c.ARMS)]) for s in styles],
          ["reference", *c.ARMS]).save(out / "locked12_sheet.jpg", quality=90)
    arms = (c.ANCHOR, "v6_multi_s800")
    short = {c.ANCHOR: "v5", "v6_multi_s800": "v6-multi"}
    sheet([(s, [*(load(f"refs/{s}_{n}.png") for n in range(3)),
                *(load(f"renders/{a}/k{k}/{s}.png") for a in arms for k in c.EVAL_KS)]) for s in styles],
          ["ref 1", "ref 2", "ref 3", *(f"{short[a]} k={k}" for a in arms for k in c.EVAL_KS)], tile=256).save(
        out / "multiref_sheet.jpg", quality=88)
    if (out / "renders" / c.ANCHOR / "h03").exists():
        from experiments.tastedpo.config import EvalConfig

        ref = load(f"h03_ref/{EvalConfig().refs_dir}/h03.png")
        sheet([(key, [ref, *(load(f"renders/{a}/h03/{key}.png") for a in c.H03_ARMS)])
               for key in ("medium", "closeup")], ["h03 ref", *c.H03_ARMS], tile=640).save(
            out / "h03_sheet.jpg", quality=92)


def report(data: pl.Path, publish: bool = True) -> dict:
    """Merge the judges with HPSv3, draw the sheets, upload."""
    out = data / c.EVAL_DIR
    records = json.loads((out / "judges.json").read_text())
    jobs = json.loads((out / hpsv3_score.JOBS).read_text())
    path = out / hpsv3_score.SCORES
    hps = json.loads(path.read_text()) if path.exists() else {}
    summary = summarise(records, hps)
    write_json(out / "summary.json", summary)
    write_json(out / "hpsv3_rescore.json", rescore(jobs, hps))
    h03 = {key: v for key, v in hps.items() if key.startswith("h03/")}
    write_json(out / "h03_hpsv3.json", h03)  # private
    sheets(out, list(dict.fromkeys(r["name"] for r in records)))
    for arm, row in summary["single"].items():
        say(f"single {arm}: {row}")
    for arm, ks in summary["multi"].items():
        for k, row in ks.items():
            say(f"multi {arm} k={k}: {row}")
    say(f"taste hpsv3: { {k: v['hpsv3'] for k, v in rescore(jobs, hps).items()} }")
    if publish:
        from huggingface_hub import HfApi

        private_push(out, "report", required=True)
        HfApi().upload_folder(repo_id=c.PUBLIC_REPO, folder_path=str(out), path_in_repo="eval",
                              allow_patterns=PUBLIC_FILES, commit_message="v6-multi eval")
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=("render", "report"), required=True)
    ap.add_argument("--data", type=pl.Path, default=c.OUT)
    ap.add_argument("--no-push", action="store_true", help="report only: keep everything local")
    args = ap.parse_args(argv)
    if args.stage == "render":
        render(args.data)
    else:
        report(args.data, not args.no_push)


if __name__ == "__main__":
    main()
