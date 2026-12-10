"""Batched text-to-image forward of the qport dit. captions of different lengths are right padded; each sample gets the
rope of its own length and the padding keys are masked, so a padded batch equals the single forwards."""
from __future__ import annotations

import functools

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from chameleon.qport.dit import Block, Dit, DitConfig, layout, rms, sdpa


@functools.lru_cache(maxsize=4096)
def _rope(length: int, shape: tuple[int, int], cfg: DitConfig) -> Tensor:
    """(length + h*w, head_dim / 2) rotations of one unpadded request."""
    return layout(torch.zeros(length, dtype=torch.bool), [shape], cfg).rope


def context(lengths: list[int], pad_to: int, shape: tuple[int, int], cfg: DitConfig,
            device: torch.device | str) -> tuple[Tensor, Tensor | None]:
    """Per-sample rope (B, pad_to + h*w, head_dim / 2) and the target queries' key mask (None without padding)."""
    ropes = []
    for n in lengths:
        r = _rope(n, shape, cfg)
        ropes.append(torch.cat([r[:n], r.new_ones(pad_to - n, r.shape[1]), r[n:]]))
    rope = torch.stack(ropes).to(device)
    if all(n == pad_to for n in lengths):
        return rope, None
    real = torch.arange(pad_to)[None] < torch.tensor(lengths)[:, None]
    keys = torch.cat([real, torch.ones(len(lengths), shape[0] * shape[1], dtype=torch.bool)], dim=1)
    return rope, keys[:, None, None].to(device)


def _rotate(x: Tensor, rope: Tensor) -> Tensor:
    """qport.dit.rotate with one rope table per sample."""
    pairs = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * rope[:, :, None]).flatten(3).type_as(x)


def _block(block: Block, x: Tensor, mod: tuple, rope: Tensor, keys: Tensor | None, n_text: int) -> Tensor:
    """Block.prefill without the kv cache: causal text rows, then target rows over every unpadded key."""
    attn = block.attn
    n = block._norm(x, mod[0])
    q, k, v = (lin(n).unflatten(-1, (attn.heads, -1)) for lin in (attn.to_q, attn.to_k, attn.to_v))
    q = _rotate(rms(q, attn.norm_q.weight, attn.eps), rope)
    k = _rotate(rms(k, attn.norm_k.weight, attn.eps), rope)
    causal = q.new_ones(n_text, n_text, dtype=torch.bool).tril()
    att = torch.cat([sdpa(q[:, :n_text], k[:, :n_text], v[:, :n_text], causal), sdpa(q[:, n_text:], k, v, keys)], 1)
    x = x + mod[1] * attn.to_out[0](att.flatten(2))
    return block._mlp(x, mod)


def t2i_velocity(dit: Dit, latents: Tensor, states: Tensor, rope: Tensor, keys: Tensor | None, sigma: Tensor,
                 checkpointed: bool = False) -> Tensor:
    """Target velocity (B, N, 64): latents (B, N, 64), text states (B, T, 4096) and sigma (B,)."""
    n_text = states.shape[1]
    x = torch.cat([dit.text_embed(states), dit.img_in(latents)], dim=1)
    temb = dit.time_embed(torch.cat([sigma, sigma.new_zeros(1)]))
    mod, final = dit.modulate(temb, torch.arange(x.shape[1], device=x.device) >= n_text)
    for block in dit.transformer_blocks:
        if checkpointed and torch.is_grad_enabled():
            x = checkpoint(_block, block, x, mod, rope, keys, n_text, use_reentrant=False)
        else:
            x = _block(block, x, mod, rope, keys, n_text)
    return dit.head(x[:, n_text:], final[:, n_text:])


def pad_states(states: list[Tensor]) -> tuple[Tensor, list[int]]:
    """Right pad (1, T_i, d) states to one (B, max T, d) batch; also their lengths."""
    lengths = [s.shape[1] for s in states]
    top = max(lengths)
    return torch.cat([torch.nn.functional.pad(s, (0, 0, 0, top - s.shape[1])) for s in states]), lengths
