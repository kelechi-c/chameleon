"""cpu check of the probe's unmerged adapter stack: one wrapper must add the sum of both deltas."""
from __future__ import annotations

import torch
from torch import nn

from test_tastedpo import eval_taste  # noqa: F401, I001 - sets the paths

from chameleon.v5 import model
from experiments.tastedpo.probe_taste import attach_stack, stacked


def test_stack_is_additive() -> None:
    dit = nn.Module()
    dit.a, dit.b = nn.Linear(6, 5), nn.Linear(6, 5)
    x = torch.randn(3, 6)

    def adapter(name: str, rank: int) -> dict[str, torch.Tensor]:
        return {f"transformer.{name}.lora_A.weight": torch.randn(rank, 6),
                f"transformer.{name}.lora_B.weight": torch.randn(5, rank)}

    style, taste = adapter("a", 4), adapter("a", 2) | adapter("b", 2)
    delta = {n: sum(k * (s[f"transformer.{n}.lora_B.weight"] @ s[f"transformer.{n}.lora_A.weight"])
                    for s, k in ((style, 1.0), (taste, 0.4)) if f"transformer.{n}.lora_A.weight" in s)
             for n in ("a", "b")}
    want = {n: getattr(dit, n)(x) + x @ delta[n].T for n in delta}
    mods = attach_stack(dit, stacked([(style, 1.0), (taste, 0.4)]))
    for n in delta:
        torch.testing.assert_close(getattr(dit, n)(x), want[n])
    model.detach(dit, mods)
    assert type(dit.a) is nn.Linear and type(dit.b) is nn.Linear
