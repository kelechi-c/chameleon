"""Position-decoupled reference keys (pdr). reference image tokens keep their rope frame and lose their 2d (y, x)
rotations, so the dit sees the reference latents as a set: no target token can address one by its place. patch content
and the qwen3-vl text states (which carry that encoder's own positions) are untouched.

upstream builds every request with `qport.dit.layout`, imported by name into `v5.train` (training forward) and
`qport.model` (sampling), so those two names are what gets replaced.
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses as dc
import typing as tp

from torch import Tensor

from chameleon.qport import dit
from chameleon.qport import model as qm
from chameleon.v5 import train

LAYOUT: tp.Callable = dit.layout  # upstream, captured before anything is replaced


def decouple(lay: dit.Layout, cfg: dit.DitConfig) -> dit.Layout:
    """The layout with identity rotations on the height and width axes of every reference token."""
    rope = lay.rope.clone()
    rope[lay.ref_idx, cfg.rope_axes[0] // 2:] = 1  # complex 1: position 0 on both axes
    return dc.replace(lay, rope=rope)


def pdr_layout(slots: Tensor, shapes: list[tuple[int, int]], cfg: dit.DitConfig,
               hooks: dit.Hooks = dit.Hooks()) -> dit.Layout:
    """`qport.dit.layout` followed by `decouple`."""
    return decouple(LAYOUT(slots, shapes, cfg, hooks), cfg)


@contextlib.contextmanager
def pdr() -> tp.Iterator[collections.Counter]:
    """Turn pdr on for training and sampling; counts the layouts built, and those that held reference tokens."""
    seen: collections.Counter = collections.Counter()

    def counted(slots: Tensor, shapes: list[tuple[int, int]], cfg: dit.DitConfig,
                hooks: dit.Hooks = dit.Hooks()) -> dit.Layout:
        lay = pdr_layout(slots, shapes, cfg, hooks)
        seen["layouts"] += 1
        seen["with_ref"] += len(shapes) > 1
        return lay

    plain = train.layout, qm.layout
    train.layout = qm.layout = counted
    try:
        yield seen
    finally:
        train.layout, qm.layout = plain
