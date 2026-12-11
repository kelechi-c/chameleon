"""Eval only: cfg 1 against plain two-branch cfg 2 on v5 s800, m2 s100 and v6-multi s800, one reference.

    PYTHONPATH=src:. python -m experiments.v6_multi.eval_cfg2 --stage render     # gpu: renders, judges, hps_jobs
    <hps venv> -m experiments.v6_multi.hpsv3_score --root experiments/v6_multi/out/v6_multi/eval_cfg2
    PYTHONPATH=src:. python -m experiments.v6_multi.eval_cfg2 --stage push       # gpu: hpsv3 scores to the hub
    PYTHONPATH=src:. python -m experiments.v6_multi.eval_cfg2 --stage report     # anywhere: sheets, summary, chart

per step, in fp32: v = v_uncond + 2 (v_full - v_uncond). the two branches are `eval_cfg_taste.branches`' first and
last: full = trigger + caption with the ref (trained), uncond = the empty prompt without a ref. cfg 1 is the release
sampler, `infer.sample`. everything goes to the private repo; only the locked12 sheet, summary and chart are public.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import gc
import json
import pathlib as pl
from statistics import mean

import torch
from PIL import Image

from chameleon.qport import model as qm
from chameleon.v5 import benchmark, evaluate, infer, model
from chameleon.v5.common import BASE, BASE_REV, TRIGGER, fit, say, write_json
from experiments.tastedpo import common as taste_common
from experiments.tastedpo.config import EvalConfig
from experiments.v6_multi import config as c
from experiments.v6_multi import eval_v6_multi as ev
from experiments.v6_multi import hpsv3_score
from experiments.v6_pdr import eval_cfg_taste as eg

DIR: str = "v6_multi/eval_cfg2"  # under OUT and inside the private repo
PUBLIC_DIR: str = "eval_cfg2"  # inside the public repo
ADAPTERS: tuple[str, ...] = ("v5_s800", "m2_s100", "v6_multi_s800")
SCALES: tuple[int, ...] = (1, 2)
ARMS: tuple[tuple[str, str, int], ...] = tuple((f"{a}_cfg{w}", a, w) for a in ADAPTERS for w in SCALES)
KEYS: tuple[str, ...] = ("oneig", "csd", "dino_leakage", "clip_t", "hpsv3", "latency_s")
SHEET: str = "locked12_cfg2_sheet.jpg"
SUMMARY: str = "summary_cfg2.json"
CHART: str = "tradeoff_cfg2.png"
H03_SHEET: str = "h03_private_compare.jpg"
H03_SUMMARY: str = "h03_summary.json"
PUBLIC_FILES: list[str] = [SHEET, SUMMARY, CHART]


@torch.inference_mode()
def sample_cfg2(m: infer.Models, caption: str, ref: Image.Image, seed: int, size: tuple[int, int], steps: int,
                scale: float) -> Image.Image:
    """`infer.sample` with two kv-cached branches per step; noise, sigmas and euler are those of `qm.edit_mix`."""
    shape = (size[1] // 16, size[0] // 16)
    sig = torch.tensor([*model.base_sigmas(steps, shape[0] * shape[1]), 0.0], device=qm.DEV)
    levels = (sig * 1000).to(torch.bfloat16) / 1000
    lat = qm.noise(shape, seed)
    full, _, uncond = eg.branches(caption, ref)
    states, refs, lays = [], [], []
    for prompt, images in (full, uncond):
        text, slot_mask = qm.encode(m.enc, m.proc, prompt, images)
        states.append(text)
        refs.append(qm.to_latents(m.core, images) if images
                    else torch.zeros((1, 0, 64), device=qm.DEV, dtype=torch.bfloat16))
        shapes = [(im.height // 16, im.width // 16) for im in images]
        lays.append(qm.layout(slot_mask, [*shapes, shape], m.core.dit.cfg))
    caches: list = [None, None]
    for i in range(steps):
        vs = []
        for j, lay in enumerate(lays):
            if i == 0:
                v, caches[j] = m.core.dit.prefill(torch.cat([refs[j], lat], dim=1), states[j], levels[:1], lay)
            else:
                v = m.core.dit.decode(lat, levels[i:i + 1], lay, caches[j], i)
            vs.append(v)
        v_full, v_uncond = vs
        v = v_uncond.float() + scale * (v_full.float() - v_uncond.float())
        lat = qm.euler(lat, v.to(v_full.dtype), sig[i], sig[i + 1])
    del caches, vs
    return qm.to_image(m.core, lat, shape)


def sample(m: infer.Models, caption: str, ref: Image.Image, seed: int, scale: int, cfg: infer.Settings) -> Image.Image:
    """One render of an arm: cfg 1 is the release sampler."""
    size = (cfg.res,) * 2
    if scale == 1:
        return infer.sample(m, TRIGGER + caption, [ref], seed, size, cfg.steps)
    return sample_cfg2(m, caption, ref, seed, size, cfg.steps, scale)


def push(out: pl.Path, message: str, required: bool = False) -> None:
    """Mirror the folder to the private repo."""
    from huggingface_hub import HfApi

    try:
        HfApi().upload_folder(repo_id=c.PRIVATE_REPO, repo_type="dataset", folder_path=str(out), path_in_repo=DIR,
                              commit_message=f"[v6-multi] cfg2 {message}")
        say(f"pushed {message}")
    except Exception as error:  # noqa: BLE001 - a network flake must not kill a run
        if required:
            raise
        say(f"warning: push failed ({type(error).__name__})")


def pull(data: pl.Path) -> None:
    """The folder as stored in the private repo."""
    from huggingface_hub import snapshot_download

    snapshot_download(c.PRIVATE_REPO, repo_type="dataset", local_dir=data, allow_patterns=[f"{DIR}/*"])


def load(path: pl.Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def render_path(out: pl.Path, arm: str, row: dict) -> pl.Path:
    """h03 renders live under private/, so the public patterns can never match them."""
    root = out / "private" if row["group"] == "h03" else out
    return root / "renders" / arm / f"{row['name']}.png"


# ---- render ----------------------------------------------------------------------------------------------------------


def render(data: pl.Path, publish: bool = True, cfg: infer.Settings = infer.Settings()) -> None:
    """Every arm on locked12 and h03, then the judges and the HPSv3 job list."""
    out = data / DIR
    out.mkdir(parents=True, exist_ok=True)
    if publish:
        pull(data)

    cases = benchmark.locked_cases()
    refs = benchmark.locked_refs(cases)
    rows = eg.locked_rows(cases)
    private = eg.h03_ref(data, EvalConfig())
    if private is not None:
        refs["h03"] = private
        rows += eg.h03_rows()
        (out / "private").mkdir(exist_ok=True)
        private.save(out / "private" / "h03_ref.png")
    (out / "refs").mkdir(exist_ok=True)
    for case in cases:
        refs[case.style].save(out / "refs" / f"{case.style}.png")
    conditions = {r["style"]: fit(refs[r["style"]], (cfg.ref_px,) * 2) for r in rows}
    loras = {a: ev.adapter(a, data) for a in ADAPTERS}

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    taste_common.pin(BASE, BASE_REV)
    core, enc, proc = model.load_models()
    taste_common.check_base(core.dit, BASE, BASE_REV)
    core.dit.eval()
    m = infer.Models(core, enc, proc)
    cuda = qm.DEV == "cuda"

    stored = {k: json.loads(p.read_text()) if (p := out / f"{k}.json").exists() else {} for k in ("latency", "peak")}
    latency, peak = stored["latency"], stored["peak"]
    warm = False
    for adapter_name in ADAPTERS:
        mods = model.load_adapter(core.dit, loras[adapter_name])
        if not warm:  # one throwaway render per sampler, so the first timed arms are fair
            first = rows[0]
            for scale in SCALES:
                sample(m, first["caption"], conditions[first["style"]], first["seed"], scale, cfg)
            warm = True
        for arm, _, scale in (a for a in ARMS if a[1] == adapter_name):
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            made = 0
            for r in rows:
                path = render_path(out, arm, r)
                if path.exists():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                im, seconds = evaluate.timed(
                    lambda: sample(m, r["caption"], conditions[r["style"]], r["seed"], scale, cfg))
                tmp = path.with_suffix(".tmp")
                im.save(tmp, format="PNG")
                tmp.replace(path)
                latency[str(path.relative_to(out))] = round(seconds, 3)
                made += 1
            if made:
                peak[arm] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else 0.0
            write_json(out / "latency.json", latency)
            write_json(out / "peak.json", peak)
            say(f"rendered {arm} ({made} new), peak {peak.get(arm)} gib")
        model.detach(core.dit, mods)
        if publish:
            push(out, adapter_name)

    gpu = torch.cuda.get_device_name() if cuda else "cpu"
    write_json(out / "config.json", dict(
        base=BASE, base_rev=BASE_REV, dtype="bf16", res=cfg.res, ref_px=cfg.ref_px, steps=cfg.steps, references=1,
        seeds="locked case seeds, one per case", cfg="v_uncond + w (v_full - v_uncond), w in {1, 2}; w = 1 is one pass",
        branches=dict(full="trigger + caption, ref", uncond="empty prompt, no ref"),
        adapters={a: p.name for a, p in loras.items()}, torch=torch.__version__, gpu=gpu))

    del m, core, enc, proc, mods
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    from chameleon.v5.judges import Judges

    judges = Judges()
    records, mine, jobs = {}, {}, []
    for arm, _, _ in ARMS:
        for group, store in (("locked12", records), ("h03", mine)):
            picked = [r for r in rows if r["group"] == group]
            if not picked:
                continue
            paths = [render_path(out, arm, r) for r in picked]
            scored = evaluate.score(judges, picked, refs, [load(p) for p in paths])
            store[arm] = [s | dict(latency_s=latency.get(str(p.relative_to(out))))
                          for s, p in zip(scored, paths, strict=True)]
            prefix = "h03" if group == "h03" else "locked"
            jobs += [dict(id=f"{prefix}/{arm}/{r['name']}", image=str(p.relative_to(out)), prompt=r["caption"])
                     for r, p in zip(picked, paths, strict=True)]
        say(f"judged {arm}")
    write_json(out / "judges.json", records)
    if mine:
        write_json(out / "private" / "judges.json", mine)
    write_json(out / hpsv3_score.JOBS, jobs)
    if publish:
        push(out, "renders and judges", required=True)


# ---- report ----------------------------------------------------------------------------------------------------------


def summarise(records: dict[str, list[dict]], hps: dict[str, dict], prefix: str = "locked") -> dict:
    """Per arm: the rows with their HPSv3 score and the means (a missing score stays None)."""
    out = {}
    for arm, rows in records.items():
        rows = [r | dict(hpsv3=hps.get(f"{prefix}/{arm}/{r['name']}", {}).get("mu")) for r in rows]
        out[arm] = dict(means=ev.means(rows, KEYS), records=rows)
    return out


def paired(arms: dict[str, dict]) -> dict:
    """cfg 2 minus cfg 1 per adapter over the shared cases: mean, standard error and cases where cfg 2 is higher."""
    out = {}
    for adapter_name in ADAPTERS:
        low, high = (arms[f"{adapter_name}_cfg{w}"]["records"] for w in SCALES)
        stats = {}
        for key in KEYS:
            diffs = [b[key] - a[key] for a, b in zip(low, high, strict=True)
                     if a.get(key) is not None and b.get(key) is not None]
            if len(diffs) < 2:
                continue
            avg = mean(diffs)
            se = (sum((d - avg) ** 2 for d in diffs) / (len(diffs) - 1) / len(diffs)) ** 0.5
            stats[key] = dict(delta=round(avg, 4), se=round(se, 4), higher=sum(d > 0 for d in diffs), n=len(diffs))
        out[adapter_name] = stats
    return out


def chart(arms: dict[str, dict], peak: dict[str, float], note: str, dest: pl.Path) -> None:
    """Each judge against seconds per image, cfg 1 joined to cfg 2 per adapter, and peak memory per arm."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from experiments.v6_multi import chart as style

    series = (("v5_s800", "v5 800", style.BASELINE), ("m2_s100", "m2 100", style.PEER),
              ("v6_multi_s800", "v6-multi 800", style.HERO))
    panels = (("oneig", "OneIG style similarity (higher)"), ("csd", "CSD style similarity (higher)"),
              ("hpsv3", "HPSv3 preference (higher)"), ("clip_t", "CLIP-T prompt match (higher)"),
              ("dino_leakage", "DINO leak (lower copies less)"))
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=170)
    fig.patch.set_facecolor(style.PAPER)
    for ax, (key, title) in zip(axes.flat, panels):
        style.style(ax)
        points = []
        for adapter_name, label, color in series:
            rows = [arms[f"{adapter_name}_cfg{w}"]["means"] for w in SCALES]
            if any(r[key] is None or r["latency_s"] is None for r in rows):
                continue
            xs, ys = [r["latency_s"] for r in rows], [r[key] for r in rows]
            ax.plot(xs, ys, color=color, lw=2, label=label)
            ax.scatter(xs[0], ys[0], s=60, facecolor=style.PAPER, edgecolor=color, linewidth=1.8, zorder=3)
            ax.scatter(xs[1], ys[1], s=60, color=color, zorder=3)
            points += [(x, y, w) for x, y, w in zip(xs, ys, (0, 1), strict=True)]
        for w in (0, 1):  # labels beside each cluster, spread so close values stay readable
            group = sorted((y, x) for x, y, side in points if side == w)
            if not group:
                continue
            span = (max(p[1] for p in points) - min(p[1] for p in points)) or 0.05
            placed = float("-inf")
            for y, x in group:
                placed = max(y, placed + span * 0.075)
                text = f"{y:.2f}" if key == "hpsv3" else f"{y:.3f}"
                ax.annotate(text, (x, y), xytext=(x + (0.14 if w else -0.14), placed), va="center", fontsize=9,
                            ha="left" if w else "right", color=style.INK)
        ax.margins(x=0.28, y=0.16)
        ax.set_title(title, color=style.INK, fontsize=11.5, loc="left")
        ax.set_xlabel("seconds per image", color=style.MUTED, fontsize=10)
    ax = axes.flat[5]
    style.style(ax)
    names = [a for a, _, _ in ARMS if a in peak]
    colors = {adapter_name: color for adapter_name, _, color in series}
    ax.bar(range(len(names)), [peak[a] for a in names], color=[colors[a.rsplit("_", 1)[0]] for a in names], width=0.7)
    for i, a in enumerate(names):
        ax.annotate(f"{peak[a]:.1f}", (i, peak[a]), xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=9, color=style.INK)
    short = {a: f"{a.split('_s')[0].replace('v6_multi', 'v6m')}\ncfg {a[-1]}" for a in names}
    ax.set_xticks(range(len(names)), [short[a] for a in names], fontsize=8.5)
    ax.grid(False, axis="x")
    ax.set_title("peak GPU memory while rendering, GiB", color=style.INK, fontsize=11.5, loc="left")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False,
               labelcolor=style.INK, fontsize=10)
    fig.suptitle("cfg 2 against cfg 1: what the second pass buys", x=0.012, ha="left", color=style.INK, fontsize=15)
    fig.text(0.012, 0.012, note, color=style.MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(dest, facecolor=style.PAPER)
    plt.close(fig)


def report(data: pl.Path, publish: bool = True) -> dict:
    """Merge the judges with HPSv3, draw the sheets and the chart, upload the three public files."""
    out = data / DIR
    if publish:
        pull(data)
    hps_path = out / hpsv3_score.SCORES
    hps = json.loads(hps_path.read_text()) if hps_path.exists() else {}
    arms = summarise(json.loads((out / "judges.json").read_text()), hps)
    peak = json.loads((out / "peak.json").read_text())
    config = json.loads((out / "config.json").read_text())
    summary = dict(config=config, arms={a: r | dict(peak_gib=peak.get(a)) for a, r in arms.items()},
                   cfg2_minus_cfg1=paired(arms))
    write_json(out / SUMMARY, summary)

    first = arms[ARMS[0][0]]["records"]
    rows = [dict(name=r["name"], style=r["style"]) for r in first]
    refs = {r["style"]: load(out / "refs" / f"{r['style']}.png") for r in rows}
    names = [a for a, _, _ in ARMS]
    eg.columns(out, "renders", names, rows, refs, out / SHEET)
    chart(arms, peak, f"locked12 (12 cases, one seed), one reference, Qwen-Image 2.1 base bf16, {config['res']} px, "
          f"{config['steps']} Euler steps, {config['gpu']}. open dot = cfg 1, filled = cfg 2. n = 12: read small gaps "
          "as noise.", out / CHART)
    mine_path = out / "private" / "judges.json"
    if mine_path.exists():
        mine = summarise(json.loads(mine_path.read_text()), hps, "h03")
        write_json(out / "private" / H03_SUMMARY, mine)
        eg.columns(out, "private/renders", names, [dict(name=r["name"], style="h03") for r in mine[names[0]]["records"]],
                   dict(h03=load(out / "private" / "h03_ref.png")), out / "private" / H03_SHEET)
        for a in names:
            say(f"h03 {a}: {mine[a]['means']}")
    for a in names:
        say(f"{a}: {arms[a]['means']} peak {peak.get(a)}")
    if publish:
        from huggingface_hub import HfApi

        push(out, "report", required=True)
        HfApi().upload_folder(repo_id=c.PUBLIC_REPO, folder_path=str(out), path_in_repo=PUBLIC_DIR,
                              allow_patterns=PUBLIC_FILES, commit_message="v6-multi cfg2 eval")
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=("render", "push", "report"), required=True)
    ap.add_argument("--data", type=pl.Path, default=c.OUT)
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args(argv)
    if args.stage == "render":
        render(args.data, not args.no_push)
    elif args.stage == "push":
        push(args.data / DIR, "hpsv3", required=True)
    else:
        report(args.data, not args.no_push)


if __name__ == "__main__":
    main()
