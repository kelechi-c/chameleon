"""Eval-only: factorized 3-branch cfg with apg, and unmerged taste-dpo v2, on v5 step 800 and m2 step 100.

    PYTHONPATH=src:. python -m experiments.v6_pdr.eval_cfg_taste [--no-push]

per step, in fp32: v = v_uncond + w_text (v_text - v_uncond) + w_style(t) apg(v_full - v_text). the branches follow
`v5.train.prompt_for`: full = trigger + caption with the ref (trained), text = the bare caption without a ref (trained,
no_ref), uncond = the empty prompt without a ref. v5 never trained that last one: its empty_caption mode keeps the
trigger and the ref, so uncond is the base model's own unconditional with the adapter attached.

taste is stacked unmerged (concatenated low-rank factors held in fp32). m2 step 100 is `merged_r48_step100`, which is
the fp32 concatenation of the v5 factors and the dpo delta, not a merge into weights. locked12 goes to the public repo,
everything that shows the private h03 ref to the private one. an arm with a stored result is not rendered again.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import json
import pathlib as pl
import typing as tp
from statistics import mean

import torch
from PIL import Image
from torch import Tensor

from chameleon.qport import model as qm
from chameleon.v5 import benchmark, evaluate, infer, model
from chameleon.v5.common import BASE, BASE_REV, TRIGGER, fit, say, sheet, write_json
from experiments.flowdpo import siglip
from experiments.tastedpo import eval_taste
from experiments.tastedpo.build_losers import image_stats
from experiments.tastedpo.common import check_base, pin
from experiments.tastedpo.config import SIGLIP, EvalConfig
from experiments.tastedpo.dpo_v2 import ADAPTER as TASTE_ADAPTER
from experiments.tastedpo.dpo_v2 import V2
from experiments.tastedpo.probe_taste import attach_stack, retention, stacked
from experiments.v6_pdr import config as c

DIR: str = "eval_cfg_taste"  # under OUT and inside the public repo
PRIVATE_DIR: str = f"v6_pdr/{DIR}"  # inside the private repo
M2_REPO: str = "tensorkelechi/chameleon-flowdpo-data"
M2_FILE: str = "runs/m2/merged_r48_step100.safetensors"
TASTE_STEP: int = 100
SHEET: str = "locked12_cfg_taste_compare.jpg"
H03_SHEET: str = "h03_private_compare.jpg"
PUBLIC_PATTERNS: list[str] = ["summary.json", "config.json", SHEET]
METRICS: tuple[str, ...] = ("oneig", "csd", "dino_leakage", "dino_gram", "clip_t", "siglip_t", "color", "contrast",
                            "sharpness", "latency_s")


@dc.dataclass(frozen=True)
class Guide:
    """Factorized cfg: text and style weights, the apg parallel share and clip, and the late-step style taper."""

    w_text: float = 2.0
    w_style: float = 2.0
    eta: float = 0.0
    r_clip: float = 0.0  # cap on the l2 norm of the style delta; 0 = off
    project_on: str = "full"  # "full": the conditional prediction of the style step, as apg does; "text"
    taper_to: float | None = None  # style weight of the last step; None = flat
    taper_frac: float = 0.3  # share of the final steps over which w_style falls


FLAT: Guide = Guide()
TAPER: Guide = Guide(w_style=2.2, taper_to=1.0)


@dc.dataclass(frozen=True)
class Arm:
    """One column: the style adapter, the taste strength and the guidance (None = cfg 1)."""

    name: str
    style: str  # "v5" | "m2"
    taste: float = 0.0
    guide: Guide | None = None


ARMS: tuple[Arm, ...] = (  # grouped by adapter stack
    Arm("v5_s800", "v5"),
    Arm("v5_s800+fcfg_apg", "v5", guide=FLAT),
    Arm("v5_s800+fcfg_apg_taper", "v5", guide=TAPER),
    Arm("v5_s800+taste", "v5", 1.0),
    Arm("v5_s800+taste+fcfg_apg_taper", "v5", 1.0, TAPER),
    Arm("m2_s100", "m2"),
    Arm("m2_s100+taste", "m2", 1.0),
    Arm("m2_s100+taste+fcfg_apg_taper", "m2", 1.0, TAPER),
)


def style_weights(steps: int, g: Guide) -> list[float]:
    """w_style per step: flat, then linear down to `taper_to` over the last `taper_frac` of the steps."""
    tail = 0 if g.taper_to is None else round(steps * g.taper_frac)
    end = g.w_style if g.taper_to is None else g.taper_to
    return [g.w_style] * (steps - tail) + [g.w_style * (1 - a) + end * a for a in ((i + 1) / tail for i in range(tail))]


def split(delta: Tensor, on: Tensor) -> tuple[Tensor, Tensor]:
    """(parallel, orthogonal) parts of `delta` against `on`, per sample, in fp32."""
    d, o = delta.float(), on.float()
    dims = tuple(range(1, d.ndim))
    unit = o / o.norm(dim=dims, keepdim=True).clamp_min(1e-12)
    par = (d * unit).sum(dims, keepdim=True) * unit
    return par, d - par


def apg(delta: Tensor, on: Tensor, eta: float = 0.0, r_clip: float = 0.0) -> Tensor:
    """Adaptive projected guidance: cap the delta's norm, then keep `eta` of its part parallel to `on`."""
    d = delta.float()
    if r_clip > 0:
        norm = d.norm(dim=tuple(range(1, d.ndim)), keepdim=True)
        d = d * (r_clip / norm.clamp_min(1e-12)).clamp_max(1.0)
    par, orth = split(d, on)
    return eta * par + orth


def combine(v_uncond: Tensor, v_text: Tensor, v_full: Tensor, w_style: float, g: Guide) -> Tensor:
    """v_uncond + w_text (v_text - v_uncond) + w_style apg(v_full - v_text), in fp32."""
    u, t, f = v_uncond.float(), v_text.float(), v_full.float()
    return u + g.w_text * (t - u) + w_style * apg(f - t, f if g.project_on == "full" else t, g.eta, g.r_clip)


def delta_stats(v_text: Tensor, v_full: Tensor, g: Guide) -> tuple[float, float]:
    """(rms of the style delta over rms of v_full, share of the delta's energy parallel to the projection target)."""
    delta = v_full.float() - v_text.float()
    par, _ = split(delta, v_full if g.project_on == "full" else v_text)
    total = delta.square().sum().clamp_min(1e-24)
    return (float((total / v_full.float().square().sum().clamp_min(1e-24)).sqrt()),
            float(par.square().sum() / total))


def branches(caption: str, ref: Image.Image) -> tuple[tuple[str, list[Image.Image]], ...]:
    """(prompt, condition images) of the full, text-only and unconditional branches."""
    return (TRIGGER + caption, [ref]), (caption, []), ("", [])


@torch.inference_mode()
def sample_cfg(m: infer.Models, caption: str, ref: Image.Image, seed: int, size: tuple[int, int], steps: int,
               g: Guide, stats: list[tuple[float, float]] | None = None) -> Image.Image:
    """`infer.sample` with three kv-cached branches per step; noise, sigmas and euler are those of `qm.edit_mix`."""
    shape = (size[1] // 16, size[0] // 16)
    sig = torch.tensor([*model.base_sigmas(steps, shape[0] * shape[1]), 0.0], device=qm.DEV)
    levels = (sig * 1000).to(torch.bfloat16) / 1000
    lat = qm.noise(shape, seed)
    states, refs, lays = [], [], []
    for prompt, images in branches(caption, ref):
        text, slot_mask = qm.encode(m.enc, m.proc, prompt, images)
        states.append(text)
        refs.append(qm.to_latents(m.core, images) if images
                    else torch.zeros((1, 0, 64), device=qm.DEV, dtype=torch.bfloat16))
        shapes = [(im.height // 16, im.width // 16) for im in images]
        lays.append(qm.layout(slot_mask, [*shapes, shape], m.core.dit.cfg))
    caches: list = [None] * len(lays)
    for i, w_style in enumerate(style_weights(steps, g)):
        vs = []
        for j, lay in enumerate(lays):
            if i == 0:
                v, caches[j] = m.core.dit.prefill(torch.cat([refs[j], lat], dim=1), states[j], levels[:1], lay)
            else:
                v = m.core.dit.decode(lat, levels[i:i + 1], lay, caches[j], i)
            vs.append(v)
        full, text_only, uncond = vs
        if stats is not None:
            stats.append(delta_stats(text_only, full, g))
        lat = qm.euler(lat, combine(uncond, text_only, full, w_style, g).to(full.dtype), sig[i], sig[i + 1])
    del caches, vs, full, text_only, uncond
    return qm.to_image(m.core, lat, shape)


def locked_rows(cases: list[benchmark.Case]) -> list[dict]:
    """The 12 locked renders, as `evaluate.eval_rows` names them."""
    return [dict(name=x.style, group="locked12", style=x.style, caption=x.caption, seed=x.seed) for x in cases]


def h03_rows() -> list[dict]:
    """The two private h03 portraits: close-up, then medium."""
    prompts = dict(benchmark.H03_PROMPTS)
    return [dict(name=f"h03_{k}", group="h03", style="h03", caption=prompts[k], seed=benchmark.HP_SEED)
            for k in ("closeup", "medium")]


def render(m: infer.Models, arm: Arm, rows: list[dict], refs: dict[str, Image.Image], folder: pl.Path,
           cfg: EvalConfig) -> tuple[dict[str, Image.Image], list[dict]]:
    """The rows under one arm: images, and per row its latency and apg statistics."""
    folder.mkdir(parents=True, exist_ok=True)
    ims, made = {}, []
    for r in rows:
        ref = fit(refs[r["style"]], (cfg.ref_px,) * 2)
        stats: list[tuple[float, float]] = []
        im, seconds = evaluate.timed(
            lambda: infer.sample(m, TRIGGER + r["caption"], [ref], r["seed"], (cfg.res,) * 2, cfg.steps)
            if arm.guide is None
            else sample_cfg(m, r["caption"], ref, r["seed"], (cfg.res,) * 2, cfg.steps, arm.guide, stats))
        im.save(folder / f"{r['name']}.png")
        ims[r["name"]] = im
        extra = {} if not stats else dict(delta_rms=[round(a, 4) for a, _ in stats],
                                          parallel_share=[round(b, 4) for _, b in stats])
        made.append(r | dict(latency_s=seconds) | extra)
    return ims, made


def score(judges: tp.Any, clip: siglip.SigLip, rows: list[dict], refs: dict[str, Image.Image],
          ims: dict[str, Image.Image]) -> list[dict]:
    """Upstream judges (fp32, tf32 off), siglip prompt score and image statistics per row."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    records = evaluate.score(judges, rows, refs, [ims[r["name"]] for r in rows])
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    return [r | dict(siglip_t=clip.prompt_score(ims[r["name"]], r["caption"])) | image_stats(ims[r["name"]], 512)
            for r in records]


def means(records: list[dict]) -> dict[str, float]:
    """Means over rows."""
    return {k: round(mean(r[k] for r in records), 4) for k in METRICS} | dict(n=len(records))


def columns(out: pl.Path, folder: str, names: list[str], rows: list[dict],
            refs: dict[str, Image.Image], dest: pl.Path) -> None:
    """Reference and every arm, one line per row, from the stored renders."""
    lines = []
    for r in rows:
        ims = [refs[r["style"]]]
        for name in names:
            with Image.open(out / folder / name / f"{r['name']}.png") as im:
                ims.append(im.convert("RGB"))
        lines.append((r["name"], ims))
    heads = [n.replace("_s800", "").replace("_s100", "").replace("fcfg_apg", "fcfg") for n in names]
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet(lines, ["reference", *heads], tile=384).save(dest, quality=90)


def push(out: pl.Path, message: str, public: bool = False, required: bool = False) -> None:
    """Mirror the folder to the private repo; with `public`, the locked12 sheet, summary and config too."""
    from huggingface_hub import HfApi

    try:
        api = HfApi()
        api.upload_folder(repo_id=c.PRIVATE_REPO, repo_type="dataset", folder_path=str(out), path_in_repo=PRIVATE_DIR,
                          commit_message=f"[v6-pdr] cfg-taste {message}")
        if public:
            api.upload_folder(repo_id=c.PUBLIC_REPO, folder_path=str(out), path_in_repo=DIR,
                              allow_patterns=PUBLIC_PATTERNS, commit_message=f"v6-pdr cfg-taste {message}")
        say(f"pushed {message}")
    except Exception as error:  # noqa: BLE001 - a network flake must not kill a run
        if required:
            raise
        say(f"warning: push failed ({type(error).__name__})")


def adapters(data: pl.Path, ecfg: EvalConfig) -> dict[str, pl.Path]:
    """The v5 release, m2 step 100 and taste-dpo v2 step 100."""
    from huggingface_hub import hf_hub_download

    return dict(v5=infer.adapter_path(), m2=pl.Path(hf_hub_download(M2_REPO, M2_FILE, repo_type="dataset")),
                taste=eval_taste.checkpoint(ecfg, data, V2.push_folder, TASTE_ADAPTER, TASTE_STEP))


def h03_ref(data: pl.Path, ecfg: EvalConfig) -> Image.Image | None:
    """The private h03 ref, or None if this account cannot read it."""
    try:
        return eval_taste.load_refs(dc.replace(ecfg, styles=("h03",), old_styles=()), data)["h03"]
    except Exception as error:  # noqa: BLE001 - the private rows are optional
        say(f"no private h03 ref ({type(error).__name__}): locked12 only")
        return None


def run(data: pl.Path, publish: bool = True, ecfg: EvalConfig = EvalConfig()) -> dict:
    """Every arm on locked12 (and h03), then the sheets and the summary."""
    from safetensors.torch import load_file

    from chameleon.v5.judges import Judges

    out = data / DIR
    (out / "arms").mkdir(parents=True, exist_ok=True)
    if publish:
        from huggingface_hub import snapshot_download

        snapshot_download(c.PRIVATE_REPO, repo_type="dataset", allow_patterns=[f"{PRIVATE_DIR}/*"],
                          local_dir=data / "hub")
        for src in (data / "hub" / PRIVATE_DIR).rglob("*"):  # resume: stored arms and their renders
            dest = out / src.relative_to(data / "hub" / PRIVATE_DIR)
            if src.is_file() and not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(src.read_bytes())

    cases = benchmark.locked_cases()
    rows = locked_rows(cases)
    refs = benchmark.locked_refs(cases)
    private = h03_ref(data, ecfg)
    if private is not None:
        refs["h03"] = private
    paths = adapters(data, ecfg)
    states = {k: {n: t.float() for n, t in load_file(str(p)).items()} for k, p in paths.items()}

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    pin(BASE, BASE_REV)
    core, enc, proc = model.load_models()
    check_base(core.dit, BASE, BASE_REV)
    core.dit.eval()
    m = infer.Models(core, enc, proc)
    judges, clip = Judges(), siglip.SigLip(SIGLIP)
    cuda = torch.cuda.is_available() and qm.DEV == "cuda"
    kept = retention(core.dit, states["taste"], 1.0)
    say(f"a bf16 merge of taste would keep {kept}")
    write_json(out / "config.json", dict(
        base=BASE, base_rev=BASE_REV, res=ecfg.res, ref_px=ecfg.ref_px, steps=ecfg.steps,
        seeds="locked12 case seeds", arms=[dc.asdict(a) for a in ARMS],
        adapters={k: dict(file=p.name, sha=eval_taste.digest(p)) for k, p in paths.items()},
        taste_step=TASTE_STEP, taste_merge_retention_not_used=kept,
        branches=dict(full="trigger + caption, ref", text="caption, no ref (v5 no_ref mode)",
                      uncond="empty prompt, no ref (not a v5 training mode: its empty_caption keeps trigger and ref)"),
        style_weights={a.name: style_weights(ecfg.steps, a.guide) for a in ARMS if a.guide},
        torch=torch.__version__, gpu=torch.cuda.get_device_name() if cuda else "cpu"))
    infer.sample(m, TRIGGER + rows[0]["caption"], [fit(refs[rows[0]["style"]], (ecfg.ref_px,) * 2)],
                 rows[0]["seed"], (ecfg.res,) * 2, ecfg.steps)  # warm up, so the first arm's latency is fair

    results: dict[str, dict] = {}
    for style, taste in dict.fromkeys((a.style, a.taste) for a in ARMS):
        group = [a for a in ARMS if (a.style, a.taste) == (style, taste)]
        todo = [a for a in group if not (out / "arms" / f"{a.name}.json").exists()]
        mods = None
        if todo:
            parts = [(states[style], 1.0), *([(states["taste"], taste)] if taste else [])]
            mods = attach_stack(core.dit, stacked(parts))
            say(f"stack {style} taste {taste}: {len(mods)} modules, "
                f"rank {sorted({x.A.shape[0] for x in mods.values()})}, factors {next(iter(mods.values())).A.dtype}")
        for arm in todo:
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            ims, made = render(m, arm, rows, refs, out / "renders" / arm.name, ecfg)
            peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else 0.0
            records = score(judges, clip, made, refs, ims)
            if private is not None:
                ims, made = render(m, arm, h03_rows(), refs, out / "private" / "renders" / arm.name, ecfg)
                mine = score(judges, clip, made, refs, ims)
                write_json(out / "private" / "arms" / f"{arm.name}.json", dict(means=means(mine), records=mine))
            write_json(out / "arms" / f"{arm.name}.json",
                       dict(means=means(records), peak_gib=peak, arm=dc.asdict(arm), records=records))
            say(f"{arm.name} {means(records)} peak {peak} gib")
            if publish:
                push(out, arm.name)
        if mods is not None:
            model.detach(core.dit, mods)
        results |= {a.name: json.loads((out / "arms" / f"{a.name}.json").read_text()) for a in group}
        write_json(out / "summary.json", dict(arms=results))

    names = [a.name for a in ARMS]
    columns(out, "renders", names, rows, refs, out / SHEET)
    if private is not None:
        columns(out, "private/renders", names, h03_rows(), refs, out / "private" / H03_SHEET)
    if publish:
        push(out, "done", public=True, required=True)
    return json.loads((out / "summary.json").read_text())


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=pl.Path, default=c.OUT)
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args(argv)
    run(args.data, not args.no_push)


if __name__ == "__main__":
    main()
