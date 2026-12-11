"""Style, copying, prompt following and cost of the cfg / apg and taste eval: one chart, one point or bar per arm.

    uv run --no-project --with matplotlib python experiments/v6_pdr/chart_cfg.py

reads out/eval_cfg_taste/summary.json; writes out/eval_cfg_taste/tradeoff_cfg_taste.png.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt

from chart import HERE, HERO, INK, MUTED, PAPER, TASTE, Point, panel  # also selects the agg backend

OUT = HERE / "out/eval_cfg_taste"
BARS: tuple[tuple[str, str], ...] = (("clip_t", "CLIP-T prompt similarity (higher is better)"),
                                     ("latency_s", "seconds per 768 px image (lower is better)"))


def label(name: str) -> str:
    """Short arm name."""
    return (name.replace("_s800", "").replace("_s100", "").replace("fcfg_apg_taper", "cfg taper")
            .replace("fcfg_apg", "cfg flat").replace("+", " + "))


def point(name: str, means: dict[str, float]) -> Point:
    """Colour: style adapter. shape: diamond with guidance. hollow: without taste."""
    return Point(label(name), means, TASTE if name.startswith("m2") else HERO, "taste" not in name,
                 "D" if "fcfg" in name else "o")


def bars(ax: plt.Axes, arms: dict[str, dict], key: str, title: str) -> None:
    """One bar per arm, in render order, labelled with its value."""
    ax.set_facecolor(PAPER)
    ax.tick_params(colors=MUTED, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    values = [arm["means"][key] for arm in arms.values()]
    for i, (name, value) in enumerate(zip(arms, values, strict=True)):
        p = point(name, arms[name]["means"])
        ax.barh(i, value, height=0.62, color=PAPER if p.hollow else p.color, edgecolor=p.color, linewidth=1.6)
        ax.annotate(f"{value:.3f}" if key == "clip_t" else f"{value:.1f}", (value, i), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(arms)), [label(n) for n in arms], color=INK, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.12)
    ax.xaxis.set_visible(False)
    ax.set_title(title, color=INK, fontsize=12.5, loc="left")


def main() -> None:
    """Two style-against-copying scatters, then prompt following and cost."""
    arms = json.loads((OUT / "summary.json").read_text())["arms"]
    pts = [point(name, arm["means"]) for name, arm in arms.items()]
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), dpi=160, height_ratios=(1.5, 1))
    fig.patch.set_facecolor(PAPER)
    for ax, key, title in zip(axes[0], ("oneig", "csd"), ("OneIG style similarity (higher is better)",
                                                          "CSD style similarity (higher is better)"), strict=True):
        panel(ax, pts, key, title)
    for ax, (key, title) in zip(axes[1], BARS, strict=True):
        bars(ax, arms, key, title)
    handles = [plt.Line2D([], [], marker=m, ls="", ms=9, markerfacecolor=face, markeredgecolor=edge, label=text)
               for m, face, edge, text in (("s", HERO, HERO, "v5 step 800"), ("s", TASTE, TASTE, "m2 step 100"),
                                           ("o", PAPER, MUTED, "cfg 1"), ("D", PAPER, MUTED, "3-branch cfg + apg"),
                                           ("o", MUTED, MUTED, "filled: + Taste-DPO v2"))]
    fig.legend(handles=handles, loc="upper right", ncol=5, frameon=False, labelcolor=INK, fontsize=10)
    fig.suptitle("Chameleon: guidance and taste on the two style adapters", x=0.015, ha="left", color=INK, fontsize=16)
    fig.text(0.015, 0.008, "locked12 (12 cases, one seed), Qwen-Image 2.1 base, 768 px, 20 Euler steps, one H100 job. "
             "scatter labels: style / leak (DINO similarity to the reference).", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.025, 1, 0.955))
    fig.savefig(OUT / "tradeoff_cfg_taste.png", facecolor=PAPER)
    print(OUT / "tradeoff_cfg_taste.png")


if __name__ == "__main__":
    main()
