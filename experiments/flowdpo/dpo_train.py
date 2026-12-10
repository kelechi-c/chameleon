"""Flow-DPO on top of v5 step 800: v5 is merged into the dit (that frozen model is the reference policy), a zero-init
rank-16 lora on the same linears is the policy delta, and both are run on the same noise and timestep.

    PYTHONPATH=src python -m experiments.flowdpo.dpo_train --data experiments/flowdpo/out/m1 --out runs/flowdpo_m2

reads only the curated pairs (m1_curated.jsonl, every row keep == true) unless --allow-unfiltered is given.

writes config.json, train_history.json and, every `save_every` steps, delta_r16_step{N}.safetensors and
merged_r48_step{N}.safetensors (v5 + delta in one adapter that chameleon.v5.model.load_adapter reads). needs one 48 gb gpu with checkpointing.
a relaunch resumes from --out/ckpt. the unix time in RENDER_DEADLINE_FILE saves the current step and stops early.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses as dc
import gc
import hashlib
import json
import math
import os
import pathlib as pl
import random
import sys
import time
import typing as tp

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn

from chameleon.qport import model as qm
from chameleon.qport.dit import layout
from chameleon.v5 import infer, model, train
from chameleon.v5.common import TRIGGER, fit, say, write_json
from experiments.flowdpo.build_pairs import pin_base, render_deadline
from experiments.flowdpo.config import BuildConfig, DpoTrainConfig

CURATED_FILE: str = "m1_curated.jsonl"
DELTA_FILE: str = "delta_r16.safetensors"
MERGED_FILE: str = "merged_r48.safetensors"
PUSH_PATTERNS: tuple[str, ...] = ("config.json", "train_history.json", "delta_r16_step*.safetensors",
                                  "merged_r48_step*.safetensors")  # never the optimizer state
PEAK_MAX_GIB: float = 75.0  # preflight fails above this
CKPT_OFF_GIB: float = 73.0  # checkpointing stays off only below this
SMALL_GPU_GIB: float = 70.0  # below this the no-checkpoint attempt is skipped


@dc.dataclass(frozen=True)
class Item:
    """One preference pair: caption, reference picture and both target latents (h*w, 64) of one bucket."""

    pair_id: str
    caption: str
    ref: Image.Image
    winner: Tensor
    loser: Tensor
    shape: tuple[int, int]  # latent (h, w)


@dc.dataclass(frozen=True)
class Losses:
    """Per-sample fp32 flow-matching losses of the policy and the reference policy."""

    pol_w: Tensor
    pol_l: Tensor
    ref_w: Tensor
    ref_l: Tensor


# ---- adapters ----------------------------------------------------------------------------------------------------


@torch.no_grad()
def merge_adapter(dit: nn.Module, path: pl.Path | str) -> dict[str, Tensor]:
    """Add an adapter into the dit's linear weights (fp32 sum, stored in the weight dtype); returns its state."""
    from safetensors.torch import load_file

    mods = model.load_adapter(dit, path)
    for m in mods.values():
        w = m.base.weight
        w.copy_((w.float() + m.B.float() @ m.A.float() * m.scale).to(w.dtype))
    model.detach(dit, mods)
    return load_file(str(path))


def set_delta(mods: dict[str, model.LoraLinear], scale: float) -> None:
    """0 = reference policy, alpha/rank = trained policy."""
    for m in mods.values():
        m.scale = scale


def concat_state(first: dict[str, Tensor], second: dict[str, Tensor]) -> dict[str, Tensor]:
    """One adapter equal to the sum of two with alpha = rank: A rows and B columns are concatenated in fp32."""
    if first.keys() != second.keys():
        raise ValueError(f"adapters target different modules: {len(first)} vs {len(second)} tensors")
    return {k: torch.cat([first[k].float().cpu(), second[k].float().cpu()], dim=0 if ".lora_A." in k else 1).contiguous()
            for k in first}


def step_file(name: str, step: int | None) -> str:
    """`name` with a step suffix."""
    return name if step is None else name.replace(".safetensors", f"_step{step}.safetensors")


def export(mods: dict[str, model.LoraLinear], v5_state: dict[str, Tensor], cfg: DpoTrainConfig, out: pl.Path,
           step: int | None = None) -> None:
    """Write the delta alone and the exact v5 + delta adapter."""
    from safetensors.torch import save_file

    if cfg.alpha != cfg.rank:
        raise ValueError("the concatenated export is only exact with alpha = rank")
    delta = model.lora_state(mods)
    save_file(delta, str(out / step_file(DELTA_FILE, step)))
    save_file(concat_state(v5_state, delta), str(out / step_file(MERGED_FILE, step)))


# ---- loss --------------------------------------------------------------------------------------------------------


def flow_dpo_loss(losses: Losses, beta: float, sft_weight: float) -> tuple[Tensor, Tensor]:
    """(per-sample loss, per-sample delta): -log sigma(-beta/2 delta) + sft * winner loss, with
    delta = (pol - ref)(winner) - (pol - ref)(loser)."""
    delta = (losses.pol_w - losses.ref_w) - (losses.pol_l - losses.ref_l)
    return F.softplus(0.5 * beta * delta) + sft_weight * losses.pol_w, delta


def fm_loss(dit: tp.Any, states: Tensor, lay: tp.Any, ref: Tensor, x0: Tensor, noise: Tensor, t: Tensor,
            checkpointed: bool) -> Tensor:
    """Per-sample fp32 flow-matching mse on the target velocity."""
    x0 = x0.float()
    xt = torch.lerp(x0, noise, t)
    inp = torch.cat([ref.to(states.dtype), xt.to(states.dtype)], dim=1)
    v = train.velocity(dit, inp, states, model.level(t.view(-1)), lay, checkpointed)
    return (v.float() - (noise - x0)).pow(2).mean((1, 2))


def dpo_forward(dit: tp.Any, mods: dict[str, model.LoraLinear], text: tuple[Tensor, Tensor], ref: Tensor,
                winner: Tensor, loser: Tensor, noise: Tensor, t: Tensor, ref_shape: tuple[int, int],
                shape: tuple[int, int], cfg: DpoTrainConfig) -> Losses:
    """Reference then policy on winner and loser, sharing conditioning, noise and timestep; each model sees the pair as
    one batch. the delta stays on when this returns: checkpointed blocks are recomputed during backward and must see
    the policy."""
    states, slots = text
    if int(slots.sum()) * 4 != ref.shape[1]:
        raise ValueError(f"reference slots {int(slots.sum())} x 4 != reference tokens {ref.shape[1]}")
    lay = layout(slots, [ref_shape, shape], dit.cfg)
    n = winner.shape[0]
    x0 = torch.cat([winner, loser])
    states2, ref2, noise2, t2 = (torch.cat([v, v]) for v in (states, ref, noise, t))
    set_delta(mods, 0.0)
    with torch.no_grad():
        base = fm_loss(dit, states2, lay, ref2, x0, noise2, t2, False)
    set_delta(mods, cfg.alpha / cfg.rank)
    pol = fm_loss(dit, states2, lay, ref2, x0, noise2, t2, cfg.grad_checkpoint)
    return Losses(pol[:n], pol[n:], base[:n], base[n:])


# ---- data --------------------------------------------------------------------------------------------------------


def data_root(data: str) -> pl.Path:
    """A build_pairs run folder, or `<hf dataset repo>:<folder>` downloaded."""
    if pl.Path(data).is_dir():
        return pl.Path(data)
    from huggingface_hub import snapshot_download

    repo, _, sub = data.partition(":")
    return pl.Path(snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{sub}/*"])) / sub


def load_rows(root: pl.Path, name: str = CURATED_FILE, allow_unfiltered: bool = False) -> list[dict]:
    """The pair rows of a build; refuses any row the curation did not keep unless `allow_unfiltered`."""
    rows = [json.loads(x) for x in (root / name).read_text().splitlines() if x.strip()]
    bad = sum(r.get("keep") is not True for r in rows)
    if bad and not allow_unfiltered:
        raise ValueError(f"{name}: {bad} of {len(rows)} rows are not curated (keep != true)")
    if not rows:
        raise ValueError(f"{name}: no pairs")
    return rows


def loser_kinds(rows: list[dict]) -> dict[str, int]:
    """Pair counts per loser kind."""
    return dict(sorted(collections.Counter(r.get("loser_kind", "v5") for r in rows).items()))


def encode_items(core: tp.Any, root: pl.Path, rows: list[dict]) -> list[Item]:
    """Winner and loser latents at the pair's training bucket."""
    out = []
    for r in rows:
        w, h = r["train_size"]
        with Image.open(root / r["winner_path"]) as a, Image.open(root / r["loser_path"]) as b:
            z = qm.to_latents(core, [fit(a, (w, h)), fit(b, (w, h))])
        with Image.open(root / r["ref_path"]) as c:
            out.append(Item(r["pair_id"], r["caption"], c.convert("RGB"), z[0].clone(), z[1].clone(),
                            (h // 16, w // 16)))
    return out


def schedule(shapes: list[tuple[int, int]], cfg: DpoTrainConfig) -> list[list[list[int]]]:
    """steps -> microbatches of one latent shape -> pair indices, from seeded shuffled epochs."""
    rng = random.Random(cfg.seed)
    order: list[int] = []
    while len(order) < cfg.steps * cfg.eff_batch:
        epoch = list(range(len(shapes)))
        rng.shuffle(epoch)
        order += epoch
    out = []
    for s in range(cfg.steps):
        groups: dict[tuple[int, int], list[int]] = {}
        for i in order[s * cfg.eff_batch:(s + 1) * cfg.eff_batch]:
            groups.setdefault(shapes[i], []).append(i)
        out.append([g[k:k + cfg.micro_bs] for g in groups.values() for k in range(0, len(g), cfg.micro_bs)])
    return out


def micro_batch(core: tp.Any, enc: tp.Any, proc: tp.Any, mods: dict, items: list[Item], key: str,
                gen: torch.Generator, ids: tuple[int, int], cfg: DpoTrainConfig) -> Losses:
    """Augment and encode the references, draw one (t, noise) per pair and run both policies."""
    refs = [train.augment_ref(it.ref, random.Random(f"{cfg.seed}:{key}:{k}"), cfg.ref_px, cfg.ref_scale)
            for k, it in enumerate(items)]
    with torch.no_grad():
        text = model.encode_batch(enc, proc, [TRIGGER + it.caption for it in items], refs, ids)
        z_ref = qm.to_latents(core, refs)
    winner = torch.stack([it.winner for it in items])
    loser = torch.stack([it.loser for it in items])
    shape = items[0].shape
    t = train.draw_t(len(items), shape, gen, cfg).view(-1, 1, 1)
    noise = torch.randn(winner.shape, device=winner.device, generator=gen)
    return dpo_forward(core.dit, mods, text, z_ref, winner, loser, noise, t, (cfg.ref_px // 16,) * 2, shape, cfg)


# ---- training ----------------------------------------------------------------------------------------------------


def preflight(core: tp.Any, enc: tp.Any, proc: tp.Any, mods: dict, items: list[Item], cfg: DpoTrainConfig) -> float:
    """At zero delta the two policies must agree, and the loss must reach every delta B."""
    big = max(items, key=lambda it: (it.shape[0] * it.shape[1], len(it.caption)))
    gen = torch.Generator(qm.DEV).manual_seed(cfg.seed)
    losses = micro_batch(core, enc, proc, mods, [big] * cfg.micro_bs, "preflight", gen, model.slot_ids(proc), cfg)
    loss, delta = flow_dpo_loss(losses, cfg.beta, cfg.sft_weight)
    loss.sum().backward()
    dead = [k for k, m in mods.items() if m.B.grad is None or not float(m.B.grad.norm()) > 0]
    for m in mods.values():
        m.A.grad = m.B.grad = None
    peak = train.peak_gib()
    say(f"preflight: loss {float(loss.mean().detach()):.4f} delta {float(delta.abs().max().detach()):.2e} "
        f"peak {peak:.1f}gib checkpointing {cfg.grad_checkpoint} bucket {big.shape} dead {dead[:3]}")
    if not (torch.isfinite(loss).all() and float(delta.abs().max().detach()) < 1e-5 and not dead):
        raise RuntimeError("preflight: reference and policy differ at zero delta, or a target has no gradient")
    if peak >= PEAK_MAX_GIB:
        raise RuntimeError(f"preflight: peak {peak:.1f} gib is not below {PEAK_MAX_GIB}")
    return peak


def reset_memory() -> None:
    """Free cached memory and restart the peak counter."""
    if qm.DEV == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def gpu_gib() -> float:
    """Memory of the gpu (0 on cpu)."""
    return torch.cuda.get_device_properties(0).total_memory / 2**30 if qm.DEV == "cuda" else 0.0


def choose_checkpointing(core: tp.Any, enc: tp.Any, proc: tp.Any, mods: dict, items: list[Item],
                         cfg: DpoTrainConfig) -> DpoTrainConfig:
    """Run the preflight without checkpointing on the largest bucket and keep it off if it fits; else checkpoint."""
    if 0 < gpu_gib() < SMALL_GPU_GIB:
        safe = dc.replace(cfg, grad_checkpoint=True)
        preflight(core, enc, proc, mods, items, safe)
        reset_memory()
        return safe
    fast = dc.replace(cfg, grad_checkpoint=False)
    try:
        if preflight(core, enc, proc, mods, items, fast) < CKPT_OFF_GIB:
            reset_memory()
            return fast
        say("preflight: too close to the memory limit without checkpointing")
    except torch.cuda.OutOfMemoryError:
        say("preflight: out of memory without checkpointing")
    except RuntimeError as e:
        if "preflight: peak" not in str(e):
            raise
        say(str(e))
    for m in mods.values():
        m.A.grad = m.B.grad = None
    reset_memory()
    safe = dc.replace(cfg, grad_checkpoint=True)
    preflight(core, enc, proc, mods, items, safe)
    reset_memory()
    return safe


def push_run(repo: str | None, folder: str, out: pl.Path, message: str, wait: bool = False) -> None:
    """Upload the run's adapters and records to `folder` of the public dataset repo; a failed mid-run push only warns."""
    if repo is None:
        return
    from huggingface_hub import HfApi

    try:
        job = HfApi().upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(out), path_in_repo=folder,
                                    allow_patterns=list(PUSH_PATTERNS), commit_message=f"flow-dpo {folder}: {message}",
                                    run_as_future=not wait)
        if not wait:
            job.add_done_callback(lambda f: say(f"pushed {message}" if f.exception() is None
                                                else f"warning: push failed ({type(f.exception()).__name__})"))
        else:
            say(f"pushed {message}")
    except Exception as error:  # noqa: BLE001 - a network flake must not kill a run
        if wait:
            raise
        say(f"warning: push failed ({type(error).__name__})")


def fit_delta(core: tp.Any, enc: tp.Any, proc: tp.Any, mods: dict, v5_state: dict[str, Tensor], items: list[Item],
              cfg: DpoTrainConfig, out: pl.Path, push_repo: str | None = None,
              push_folder: str = "runs/m2") -> list[dict]:
    """Accumulated adamw steps; resumes from out/ckpt and exports every `save_every` steps."""
    from safetensors.torch import load_file, save_file

    params = [p for m in mods.values() for p in (m.A, m.B)]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, fused=qm.DEV == "cuda")
    ckpt = out / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    start, history = 0, []
    if (ckpt / "state.pt").exists():
        state = torch.load(ckpt / "state.pt", map_location=qm.DEV, weights_only=True)
        start = int(state["step"])
        model.load_lora(mods, load_file(ckpt / f"delta_step_{start:04d}.safetensors"))
        opt.load_state_dict(state["opt"])
        history = [h for h in json.loads((out / "train_history.json").read_text()) if h["step"] <= start]
        say(f"resumed at step {start}")
    plan = schedule([it.shape for it in items], cfg)
    ids = model.slot_ids(proc)
    t0 = time.time()
    for step in range(start + 1, cfg.steps + 1):
        lr = train.lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        gen = torch.Generator(qm.DEV).manual_seed(cfg.seed + step)
        n = sum(len(mb) for mb in plan[step - 1])
        sums = dict(loss=0.0, delta=0.0, margin=0.0, dpo_acc=0.0, loss_pol_w=0.0, gap_w=0.0, gap_l=0.0)
        for j, sub in enumerate(plan[step - 1]):
            losses = micro_batch(core, enc, proc, mods, [items[i] for i in sub], f"{step}:{j}", gen, ids, cfg)
            loss, delta = flow_dpo_loss(losses, cfg.beta, cfg.sft_weight)
            (loss.sum() / n).backward()
            with torch.no_grad():
                for k, v in (("loss", loss), ("delta", delta), ("margin", -delta), ("dpo_acc", (delta < 0).float()),
                             ("loss_pol_w", losses.pol_w), ("gap_w", losses.pol_w - losses.ref_w),
                             ("gap_l", losses.pol_l - losses.ref_l)):
                    sums[k] += float(v.sum()) / n
        if not math.isfinite(sums["loss"]):
            raise RuntimeError(f"non-finite loss at step {step}")
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip))
        opt.step()
        opt.zero_grad(set_to_none=True)
        history.append(dict(step=step, **{k: round(v, 6) for k, v in sums.items()}, lr=lr, grad_norm=round(gnorm, 4),
                            s_per_step=round((time.time() - t0) / (step - start), 3),
                            peak_gib=round(train.peak_gib(), 1)))
        left = (cfg.steps - step) * history[-1]["s_per_step"]
        late = step < cfg.steps and time.time() + 1.5 * history[-1]["s_per_step"] > render_deadline()
        if step == start + 5:
            say(f"projection: {history[-1]['s_per_step']} s/step, {left / 60:.0f} min left")
        if step % 10 == 0 or step in (start + 1, cfg.steps) or late:
            say(f"step {step}/{cfg.steps} " + " ".join(f"{k} {v}" for k, v in history[-1].items() if k != "step"))
        if step % cfg.save_every == 0 or step == cfg.steps or late:
            save_file(model.lora_state(mods), str(ckpt / f"delta_step_{step:04d}.safetensors"))
            export(mods, v5_state, cfg, out, step)
            write_json(out / "train_history.json", history)
            torch.save(dict(step=step, opt=opt.state_dict()), ckpt / "state.tmp")
            (ckpt / "state.tmp").replace(ckpt / "state.pt")  # last: its step names a complete checkpoint
            push_run(push_repo, push_folder, out, f"step {step}", wait=step == cfg.steps or late)
        if late:
            say(f"deadline: stopped at step {step}/{cfg.steps}")
            break
    return history


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="build_pairs folder or <hf dataset repo>:<folder>")
    ap.add_argument("--out", type=pl.Path, required=True)
    ap.add_argument("--pairs", default=CURATED_FILE, help="pair file inside --data")
    ap.add_argument("--allow-unfiltered", action="store_true", help="also train on rows the curation rejected")
    ap.add_argument("--v5", help="v5 adapter file (default: the published step 800)")
    ap.add_argument("--steps", type=int, default=DpoTrainConfig.steps)
    ap.add_argument("--push-repo", help="public hf dataset repo to mirror the adapters and records to")
    ap.add_argument("--push-folder", default="runs/m2", help="folder inside --push-repo")
    return ap.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    """Data -> base with merged v5 -> zero delta -> preflight -> train."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    cfg = DpoTrainConfig(steps=args.steps)
    build = BuildConfig()
    args.out.mkdir(parents=True, exist_ok=True)
    root = data_root(args.data)
    rows = load_rows(root, args.pairs, args.allow_unfiltered)
    say(f"pairs: {len(rows)} {loser_kinds(rows)}")
    pin_base(build)
    v5 = infer.adapter_path(args.v5)
    v5_sha = hashlib.sha256(v5.read_bytes()).hexdigest()
    built = json.loads((root / "config.json").read_text()) if (root / "config.json").exists() else {}
    if args.v5 is None and built.get("lora_sha256", v5_sha) != v5_sha:
        raise ValueError("the v5 adapter is not the one the losers were rendered with")
    core, enc, proc = model.load_models()
    core.dit.eval()
    v5_state = merge_adapter(core.dit, v5)
    names = model.lora_names(len(core.dit.transformer_blocks))
    mods = model.attach(core.dit, names, cfg.rank, cfg.alpha, cfg.seed)
    items = encode_items(core, root, rows)
    rev = qm.snapshot(("vae",), build.base).name
    dtype = next(iter(mods.values())).base.weight.dtype
    if rev != build.base_rev or dtype != torch.bfloat16:
        raise RuntimeError(f"wrong base: revision {rev}, dtype {dtype}")
    cfg = choose_checkpointing(core, enc, proc, mods, items, cfg)
    write_json(args.out / "config.json", dict(cfg=dc.asdict(cfg), base=build.base, base_rev=rev, dtype=str(dtype),
                                              v5=v5.name, v5_sha256=v5_sha, pairs=len(items),
                                              loser_kinds=loser_kinds(rows), pair_file=args.pairs,
                                              by_source=dict(collections.Counter(r.get("source") for r in rows)),
                                              allow_unfiltered=args.allow_unfiltered, data=args.data,
                                              torch=torch.__version__, git_sha=os.environ.get("GIT_SHA"),
                                              argv=sys.argv))
    fit_delta(core, enc, proc, mods, v5_state, items, cfg, args.out, args.push_repo, args.push_folder)
    say("done")


if __name__ == "__main__":
    run(parse_args())
