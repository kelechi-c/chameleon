"""Text-to-image Flow-DPO of a zero-init rank-16 lora on the frozen base: delta scale 0 is the reference policy, scale 1
the trained one. captions and latents are encoded once, then the encoder and vae are freed. each micro-batch runs
[winners, losers] as one batch: one reference and one policy forward.

    PYTHONPATH=src:. python -m experiments.tastedpo.train_taste_dpo [--compile]

resumes from ckpt/state.pt on disk or on the hub (runs/dpo), pushed with the adapter at every step of `save_steps`.
the schedule, the loop, the resume and the preflight search are shared with train_taste_sft.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses as dc
import math
import pathlib as pl
import random
import sys
import time
import typing as tp

import torch
from PIL import Image
from torch import Tensor, nn

from chameleon.qport import model as qm
from chameleon.v5 import model, train
from chameleon.v5.common import fit, say, write_json
from experiments.flowdpo.dpo_train import Losses, flow_dpo_loss, gpu_gib, reset_memory, set_delta
from experiments.tastedpo.build_losers import PAIRS
from experiments.tastedpo.common import OUT, balanced_weights, check_base, pin, pull, push, read_jsonl
from experiments.tastedpo.config import DPO_ADAPTER, TasteDpoConfig, TasteSftConfig
from experiments.tastedpo.forward import context, pad_states, t2i_velocity

STATE: str = "ckpt/state.pt"
Config = TasteDpoConfig | TasteSftConfig
# one micro-batch -> per-sample loss (n,) and per-sample statistics to average over the step
MicroStep = tp.Callable[[list, torch.Generator], tuple[Tensor, dict[str, Tensor]]]
PEAK_FRACTION: float = 0.9  # checkpointing stays off only below this share of the gpu


@dc.dataclass(frozen=True)
class Pair:
    """One preference pair: caption states (1, T, d) and both latents (h*w, 64) of one bucket."""

    pair_id: str
    group: str
    states: Tensor
    winner: Tensor
    loser: Tensor
    shape: tuple[int, int]  # latent (h, w)


def draws(groups: list[str], n: int, rng: random.Random) -> list[int]:
    """`n` shuffled pair indices by systematic sampling with inverse-frequency weights: every group gets n/G +- 1."""
    weights = balanced_weights(groups)
    order = sorted(range(len(groups)), key=lambda i: (groups[i], rng.random()))
    step = sum(weights) / n
    point, total, out = rng.random() * step, 0.0, []
    for i in order:
        total += weights[i]
        while point < total and len(out) < n:
            out.append(i)
            point += step
    out += [order[-1]] * (n - len(out))
    rng.shuffle(out)
    return out


def schedule(shapes: list[tuple[int, int]], lengths: list[int], groups: list[str], cfg: Config,
             micro_bs: int) -> list[list[list[int]]]:
    """steps -> micro-batches of one latent shape -> pair indices. which pairs a step holds does not depend on
    micro_bs, so a resume on another gpu trains on the same draws."""
    rng = random.Random(cfg.seed)
    order = draws(groups, cfg.steps * cfg.eff_batch, rng)
    mixed: list[int] = []
    for a in range(0, len(order), cfg.window):
        keyed: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
        for i in order[a:a + cfg.window]:
            keyed[shapes[i]].append(i)
        chunks = []
        for g in keyed.values():
            g.sort(key=lambda i: lengths[i])
            chunks += [g[k:k + 4] for k in range(0, len(g), 4)]
        rng.shuffle(chunks)
        mixed += [i for c in chunks for i in c]
    out = []
    for s in range(cfg.steps):
        step: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
        for i in mixed[s * cfg.eff_batch:(s + 1) * cfg.eff_batch]:
            step[shapes[i]].append(i)
        micro = []
        for g in step.values():
            g.sort(key=lambda i: lengths[i])
            micro += [g[k:k + micro_bs] for k in range(0, len(g), micro_bs)]
        out.append(micro)
    return out


def dpo_forward(velocity: tp.Callable, dit: nn.Module, mods: dict[str, model.LoraLinear], items: list[Pair],
                noise: Tensor, t: Tensor, cfg: TasteDpoConfig) -> Losses:
    """Per-pair fp32 flow-matching mse of both policies on winner and loser, sharing text, noise (B, N, 64) and time
    (B,). the delta stays on when this returns: checkpointed blocks are recomputed during backward."""
    n, shape = len(items), items[0].shape
    states, lengths = pad_states([it.states for it in items])
    x0 = torch.stack([it.winner for it in items] + [it.loser for it in items]).float()
    states, noise, t = torch.cat([states, states]), torch.cat([noise, noise]).float(), torch.cat([t, t])
    rope, keys = context(lengths * 2, states.shape[1], shape, dit.cfg, states.device)
    xt = torch.lerp(x0, noise, t.float().view(-1, 1, 1)).to(states.dtype)
    sigma = model.level(t)

    def mse(checkpointed: bool) -> Tensor:
        v = velocity(dit, xt, states, rope, keys, sigma, checkpointed)
        return (v.float() - (noise - x0)).pow(2).mean((1, 2))

    set_delta(mods, 0.0)
    with torch.inference_mode():
        ref = mse(False)
    ref = ref.clone()  # an inference tensor cannot be saved for backward
    set_delta(mods, cfg.alpha / cfg.rank)
    pol = mse(cfg.grad_checkpoint)
    return Losses(pol[:n], pol[n:], ref[:n], ref[n:])


def micro_batch(velocity: tp.Callable, dit: nn.Module, mods: dict, items: list[Pair], gen: torch.Generator,
                cfg: TasteDpoConfig) -> Losses:
    """Draw one (t, noise) per pair and run both policies."""
    t = train.draw_t(len(items), items[0].shape, gen, cfg)
    noise = torch.randn((len(items), *items[0].winner.shape), device=gen.device, generator=gen)
    return dpo_forward(velocity, dit, mods, items, noise, t, cfg)


def preflight(velocity: tp.Callable, dit: nn.Module, mods: dict, items: list[Pair], cfg: TasteDpoConfig,
              micro_bs: int) -> float:
    """On the largest bucket: both policies agree at zero delta and the loss reaches every B. returns peak gib."""
    big = max(items, key=lambda it: (it.shape[0] * it.shape[1], it.states.shape[1]))
    gen = torch.Generator(qm.DEV).manual_seed(cfg.seed)
    losses = micro_batch(velocity, dit, mods, [big] * micro_bs, gen, cfg)
    loss, delta = flow_dpo_loss(losses, cfg.beta, cfg.sft_weight)
    loss.sum().backward()
    dead = [k for k, m in mods.items() if m.B.grad is None or not float(m.B.grad.norm()) > 0]
    for m in mods.values():
        m.A.grad = m.B.grad = None
    peak, gap = train.peak_gib(), float(delta.abs().max().detach())
    say(f"preflight: delta {gap:.2e} peak {peak:.1f}gib checkpointing {cfg.grad_checkpoint} bucket {big.shape}")
    if not (torch.isfinite(loss).all() and gap < 1e-4 and not dead):
        raise RuntimeError(f"preflight: reference and policy differ at zero delta, or no gradient in {dead[:3]}")
    return peak


def choose(dit: nn.Module, mods: dict, items: list, cfg: Config, micro_bs: int,
           check: tp.Callable = preflight) -> tuple[Config, tp.Callable]:
    """Compiled forward if asked for and it passes the preflight; checkpointing off only if the run fits without it."""
    options = [torch.compile(t2i_velocity, dynamic=True), t2i_velocity] if cfg.compile else [t2i_velocity]
    for velocity in options:
        try:
            for checkpointed in (False, True):
                cfg2 = dc.replace(cfg, grad_checkpoint=checkpointed, compile=velocity is not t2i_velocity)
                reset_memory()
                try:
                    peak = check(velocity, dit, mods, items, cfg2, micro_bs)
                except torch.cuda.OutOfMemoryError:
                    say("preflight: out of memory")
                    for m in mods.values():
                        m.A.grad = m.B.grad = None
                    if checkpointed:
                        raise
                    continue
                if checkpointed or peak < PEAK_FRACTION * gpu_gib():
                    reset_memory()
                    return cfg2, velocity
        except Exception as error:  # noqa: BLE001 - compile is optional
            if velocity is t2i_velocity:
                raise
            say(f"warning: compile failed ({type(error).__name__}), training without it")
    raise RuntimeError("preflight found no setting that runs")


def save_state(path: pl.Path, step: int, mods: dict, opt: torch.optim.Optimizer, history: list[dict],
               micro_bs: int) -> None:
    """Atomic resume state: step, delta, optimizer and history in one file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(step=step, lora=model.lora_state(mods), opt=opt.state_dict(), history=history, micro_bs=micro_bs),
               tmp)
    tmp.replace(path)


def pushed_files(adapter: str) -> list[str]:
    """What a training run uploads."""
    return ["config.json", "train_history.json", adapter.replace(".safetensors", "*.safetensors"), STATE]


def pull_state(cfg: Config, data: pl.Path, out: pl.Path, push_repo: str | None) -> int:
    """Fetch this run's resume state from the hub if the disk has none; returns the step to resume from."""
    if push_repo and not (out / STATE).exists():
        resume = data / cfg.push_folder
        pull(cfg.repo, [f"{cfg.push_folder}/{STATE}"], data)
        if (resume / STATE).exists():
            (out / STATE).parent.mkdir(parents=True, exist_ok=True)
            (resume / STATE).replace(out / STATE)
    if not (out / STATE).exists():
        return 0
    return int(torch.load(out / STATE, map_location="cpu", weights_only=True)["step"])


def fit_lora(micro: MicroStep, items: list, mods: dict, cfg: Config, out: pl.Path, push_repo: str | None,
             micro_bs: int, adapter: str) -> list[dict]:
    """Accumulated adamw steps with local resume state, adapter exports and hub pushes."""
    from safetensors.torch import save_file

    params = [p for m in mods.values() for p in (m.A, m.B)]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, fused=qm.DEV == "cuda")
    start, history = 0, []
    if (out / STATE).exists():
        state = torch.load(out / STATE, map_location="cpu", weights_only=True)
        start, history = int(state["step"]), state["history"]
        model.load_lora(mods, state["lora"])
        opt.load_state_dict(state["opt"])
        say(f"resumed at step {start}")
        push(push_repo, out, pushed_files(adapter), f"resume at step {start}", cfg.push_folder)
    plan = schedule([it.shape for it in items], [it.states.shape[1] for it in items], [it.group for it in items], cfg,
                    micro_bs)
    t0 = time.time()
    for step in range(start + 1, cfg.steps + 1):
        lr = train.lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        gen = torch.Generator(qm.DEV).manual_seed(cfg.seed + step)
        n = sum(len(mb) for mb in plan[step - 1])
        sums: dict[str, float] = collections.defaultdict(float)
        for sub in plan[step - 1]:
            loss, stats = micro([items[i] for i in sub], gen)
            (loss.sum() / n).backward()
            for k, v in dict(loss=loss.detach(), **stats).items():
                sums[k] += float(v.sum()) / n
        if not math.isfinite(sums["loss"]):
            raise RuntimeError(f"non-finite loss at step {step}")
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip))
        opt.step()
        opt.zero_grad(set_to_none=True)
        history.append(dict(step=step, **{k: round(v, 6) for k, v in sums.items()}, lr=lr, grad_norm=round(gnorm, 4),
                            s_per_step=round((time.time() - t0) / (step - start), 3),
                            peak_gib=round(train.peak_gib(), 1)))
        if step % 10 == 0 or step in (start + 1, cfg.steps):
            say(f"step {step}/{cfg.steps} " + " ".join(f"{k} {v}" for k, v in history[-1].items() if k != "step"))
        export = step in cfg.save_steps or step == cfg.steps
        if export:  # the adapter goes to disk before the state that would skip this step on a resume
            delta_state = model.lora_state(mods)
            save_file(delta_state, str(out / adapter.replace(".safetensors", f"_step{step}.safetensors")))
            save_file(delta_state, str(out / adapter))
        if export or step % cfg.local_every == 0:
            save_state(out / STATE, step, mods, opt, history, micro_bs)
            write_json(out / "train_history.json", history)
        if export:
            push(push_repo, out, pushed_files(adapter), f"{cfg.push_folder} step {step}", cfg.push_folder,
                 required=step == cfg.steps)
    return history


def dpo_step(velocity: tp.Callable, dit: nn.Module, mods: dict, cfg: TasteDpoConfig) -> MicroStep:
    """Flow-dpo loss and its statistics for one micro-batch of pairs."""

    def micro(items: list[Pair], gen: torch.Generator) -> tuple[Tensor, dict[str, Tensor]]:
        losses = micro_batch(velocity, dit, mods, items, gen, cfg)
        loss, delta = flow_dpo_loss(losses, cfg.beta, cfg.sft_weight)
        delta = delta.detach()
        return loss, dict(delta=delta, dpo_acc=(delta < 0).float(), loss_pol_w=losses.pol_w.detach(),
                          gap_w=(losses.pol_w - losses.ref_w).detach(), gap_l=(losses.pol_l - losses.ref_l).detach())

    return micro


def encode_pairs(cfg: TasteDpoConfig, data: pl.Path, rows: list[dict]) -> tuple[tp.Any, list[Pair]]:
    """Every caption and latent once; the encoder and vae are freed before the dit is returned."""
    enc, proc = qm.load_encoder(cfg.base)
    model.fast_patch_embed(enc)
    ids = model.slot_ids(proc)
    with torch.no_grad():
        states = [model.encode_batch(enc, proc, [r["caption"]], None, ids)[0] for r in rows]
    del enc, proc
    reset_memory()
    core = qm.load_core(cfg.base)
    check_base(core.dit, cfg.base, cfg.base_rev)
    items = []
    for r, s in zip(rows, states, strict=True):
        size = (r["width"], r["height"])
        with Image.open(data / r["winner_path"]) as a, Image.open(data / r["loser_path"]) as b:
            z = qm.to_latents(core, [fit(a, size), fit(b, size)])
        items.append(Pair(r["id"], r["subject_group"], s, z[0].clone(), z[1].clone(),
                          (size[1] // 16, size[0] // 16)))
    dit = core.dit
    del core
    reset_memory()
    return dit, items


def run(cfg: TasteDpoConfig, data: pl.Path, out: pl.Path, push_repo: str | None) -> None:
    """Data -> latents -> zero-init delta -> preflight -> train."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    done = pull_state(cfg, data, out, push_repo)
    if done >= cfg.steps:
        say(f"dpo already at step {done}")
        push(push_repo, out, pushed_files(DPO_ADAPTER), f"{cfg.push_folder} step {done}", cfg.push_folder,
             required=True)
        return
    pull(cfg.repo, [PAIRS, "winners/*", "losers/*"], data)
    every = read_jsonl(data / PAIRS)
    rows = [r for r in every if r["keep"]]
    if not rows:
        raise RuntimeError("no kept pairs")
    groups = dict(collections.Counter(r["subject_group"] for r in rows))
    say(f"pairs: {len(rows)} kept of {len(every)} {groups}")
    pin(cfg.base, cfg.base_rev)
    dit, items = encode_pairs(cfg, data, rows)
    dit.eval()
    mods = model.attach(dit, model.lora_names(len(dit.transformer_blocks)), cfg.rank, cfg.alpha, cfg.seed)
    micro_bs = cfg.micro_bs or (4 if gpu_gib() >= 100 else 2)
    cfg, velocity = choose(dit, mods, items, cfg, micro_bs)
    write_json(out / "config.json", dict(cfg=dc.asdict(cfg), micro_bs=micro_bs, pairs=len(items), by_group=groups,
                                         torch=torch.__version__, gpu_gib=round(gpu_gib(), 1), argv=sys.argv))
    fit_lora(dpo_step(velocity, dit, mods, cfg), items, mods, cfg, out, push_repo, micro_bs, DPO_ADAPTER)
    say("done")


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=pl.Path, default=OUT)
    ap.add_argument("--out", type=pl.Path, default=OUT / "dpo")
    ap.add_argument("--steps", type=int, default=TasteDpoConfig.steps)
    ap.add_argument("--micro-bs", type=int, default=0, help="pairs per forward (0: by gpu memory)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = TasteDpoConfig(steps=args.steps, micro_bs=args.micro_bs, compile=args.compile)
    run(cfg, args.data, args.out, None if args.no_push else cfg.repo)


if __name__ == "__main__":
    main()
