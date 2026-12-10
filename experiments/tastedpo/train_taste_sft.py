"""Control of the dpo run: plain flow-matching mse of a zero-init rank-16 lora on the winners and their neutral
captions, no losers. captions and latents are encoded once, then the encoder and vae are freed.

    PYTHONPATH=src:. python -m experiments.tastedpo.train_taste_sft [--compile]

resumes from ckpt/state.pt on disk or on the hub (runs/sft), pushed with the adapter at every step of `save_steps`.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses as dc
import pathlib as pl
import sys
import typing as tp

import torch
from PIL import Image
from torch import Tensor, nn

from chameleon.qport import model as qm
from chameleon.v5 import model, train
from chameleon.v5.common import fit, say, write_json
from experiments.flowdpo.dpo_train import gpu_gib, reset_memory
from experiments.tastedpo.caption import FILE as CAPTIONS
from experiments.tastedpo.common import (MANIFEST, OUT, bucket, check_base, load_manifest, pin, pull, push,
                                         read_jsonl)
from experiments.tastedpo.config import SFT_ADAPTER, TasteSftConfig
from experiments.tastedpo.forward import context, pad_states, t2i_velocity
from experiments.tastedpo.train_taste_dpo import MicroStep, choose, fit_lora, pull_state, pushed_files


@dc.dataclass(frozen=True)
class Winner:
    """One training image: caption states (1, T, d) and its latents (h*w, 64)."""

    image_id: str
    group: str
    states: Tensor
    latent: Tensor
    shape: tuple[int, int]  # latent (h, w)


def sft_loss(velocity: tp.Callable, dit: nn.Module, items: list[Winner], noise: Tensor, t: Tensor,
             checkpointed: bool) -> Tensor:
    """Per-image fp32 flow-matching mse; noise (B, N, 64), t (B,)."""
    states, lengths = pad_states([it.states for it in items])
    x0, noise = torch.stack([it.latent for it in items]).float(), noise.float()
    rope, keys = context(lengths, states.shape[1], items[0].shape, dit.cfg, states.device)
    xt = torch.lerp(x0, noise, t.float().view(-1, 1, 1)).to(states.dtype)
    v = velocity(dit, xt, states, rope, keys, model.level(t), checkpointed)
    return (v.float() - (noise - x0)).pow(2).mean((1, 2))


def sft_step(velocity: tp.Callable, dit: nn.Module, cfg: TasteSftConfig) -> MicroStep:
    """Draw one (t, noise) per image and score one micro-batch."""

    def micro(items: list[Winner], gen: torch.Generator) -> tuple[Tensor, dict[str, Tensor]]:
        t = train.draw_t(len(items), items[0].shape, gen, cfg)
        noise = torch.randn((len(items), *items[0].latent.shape), device=gen.device, generator=gen)
        return sft_loss(velocity, dit, items, noise, t, cfg.grad_checkpoint), {}

    return micro


def preflight(velocity: tp.Callable, dit: nn.Module, mods: dict, items: list[Winner], cfg: TasteSftConfig,
              micro_bs: int) -> float:
    """On the largest bucket: a finite loss whose gradient reaches every B. returns peak gib."""
    big = max(items, key=lambda it: (it.shape[0] * it.shape[1], it.states.shape[1]))
    gen = torch.Generator(qm.DEV).manual_seed(cfg.seed)
    loss, _ = sft_step(velocity, dit, cfg)([big] * micro_bs, gen)
    loss.sum().backward()
    dead = [k for k, m in mods.items() if m.B.grad is None or not float(m.B.grad.norm()) > 0]
    for m in mods.values():
        m.A.grad = m.B.grad = None
    peak = train.peak_gib()
    say(f"preflight: peak {peak:.1f}gib checkpointing {cfg.grad_checkpoint} bucket {big.shape}")
    if not torch.isfinite(loss).all() or dead:
        raise RuntimeError(f"preflight: non-finite loss, or no gradient in {dead[:3]}")
    return peak


def encode_winners(cfg: TasteSftConfig, data: pl.Path, rows: list[dict]) -> tuple[tp.Any, list[Winner]]:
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
        size = bucket(r["width"], r["height"])
        with Image.open(data / r["hf_path"]) as im:
            z = qm.to_latents(core, [fit(im, size)])
        items.append(Winner(r["id"], r["subject_group"], s, z[0].clone(), (size[1] // 16, size[0] // 16)))
    dit = core.dit
    del core
    reset_memory()
    return dit, items


def run(cfg: TasteSftConfig, data: pl.Path, out: pl.Path, push_repo: str | None) -> None:
    """Data -> latents -> zero-init delta -> preflight -> train."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    done = pull_state(cfg, data, out, push_repo)
    if done >= cfg.steps:
        say(f"sft already at step {done}")
        push(push_repo, out, pushed_files(SFT_ADAPTER), f"{cfg.push_folder} step {done}", cfg.push_folder,
             required=True)
        return
    pull(cfg.repo, [MANIFEST, "winners/*", CAPTIONS], data)
    caps = {r["id"]: r["caption"] for r in read_jsonl(data / CAPTIONS)}
    images = load_manifest(data)
    missing = [r["id"] for r in images if r["id"] not in caps]
    if missing:
        raise RuntimeError(f"{len(missing)} winners without a caption: run experiments.tastedpo.caption")
    rows = [r | dict(caption=caps[r["id"]]) for r in images]
    groups = dict(collections.Counter(r["subject_group"] for r in rows))
    say(f"winners: {len(rows)} {groups}")
    pin(cfg.base, cfg.base_rev)
    dit, items = encode_winners(cfg, data, rows)
    dit.eval()
    mods = model.attach(dit, model.lora_names(len(dit.transformer_blocks)), cfg.rank, cfg.alpha, cfg.seed)
    micro_bs = cfg.micro_bs or (4 if gpu_gib() >= 100 else 2)
    cfg, velocity = choose(dit, mods, items, cfg, micro_bs, preflight)
    write_json(out / "config.json", dict(cfg=dc.asdict(cfg), micro_bs=micro_bs, images=len(items), by_group=groups,
                                         torch=torch.__version__, gpu_gib=round(gpu_gib(), 1), argv=sys.argv))
    fit_lora(sft_step(velocity, dit, cfg), items, mods, cfg, out, push_repo, micro_bs, SFT_ADAPTER)
    say("done")


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=pl.Path, default=OUT)
    ap.add_argument("--out", type=pl.Path, default=OUT / "sft")
    ap.add_argument("--steps", type=int, default=TasteSftConfig.steps)
    ap.add_argument("--micro-bs", type=int, default=0, help="images per forward (0: by gpu memory)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = TasteSftConfig(steps=args.steps, micro_bs=args.micro_bs, compile=args.compile)
    run(cfg, args.data, args.out, None if args.no_push else cfg.repo)


if __name__ == "__main__":
    main()
