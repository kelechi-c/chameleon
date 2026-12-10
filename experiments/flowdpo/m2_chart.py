"""Style against copying on locked12 for v3, v4, v5 and the m2 checkpoints.

    uv run --no-project --with matplotlib python experiments/flowdpo/m2_chart.py

reads runs/qwen_v5/eval_summary.json (the published v3-v5 numbers) and out/m2/eval_summary.json.
"""
from __future__ import annotations

import json
import pathlib as pl

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pl.Path(__file__).resolve().parent
OLD = HERE.parents[1] / "runs/qwen_v5/eval_summary.json"
OUT = HERE / "out/m2"
PAPER, INK, MUTED, HERO, PEER, GRID = "#f7f5f0", "#2b2420", "#7a6f66", "#b5532f", "#8d857d", "#e6e1d8"
PUBLISHED: tuple[tuple[str, str], ...] = (("v3", "v3"), ("v4_s800", "v4"), ("v5_s600", "v5 step 600"),
                                          ("v5_s800", "v5 step 800"))


def points() -> tuple[dict[str, dict], dict[str, dict]]:
    """(published locked12 means, this run's locked12 means) by label."""
    old = json.loads(OLD.read_text())["means"]
    new = json.loads((OUT / "eval_summary.json").read_text())["arms"]
    name = lambda a: "v5 800 (rerun)" if a == "v5_s800" else "m2 " + a.split("_s")[1]  # noqa: E731
    return ({label: old[a]["locked12"] for a, label in PUBLISHED},
            {name(a): s["means"]["locked12"] for a, s in new.items()})


def panel(ax: plt.Axes, old: dict, new: dict, key: str, title: str) -> None:
    """One scatter with every point labelled; up and left is better."""
    ax.set_facecolor(PAPER)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for group, color, marker in ((old, PEER, "o"), (new, HERO, "o")):
        for label, m in group.items():
            hollow = label.endswith("(rerun)")
            ax.scatter(m["dino_leakage"], m[key], s=90, marker=marker, zorder=3,
                       facecolor=PAPER if hollow else color, edgecolor=PEER if hollow else color, linewidth=1.8)
    m2 = [m for label, m in new.items() if label.startswith("m2")]
    path = [new["v5 800 (rerun)"], *m2]
    ax.plot([m["dino_leakage"] for m in path], [m[key] for m in path], color=HERO, lw=1.2, alpha=0.5, zorder=2)
    # labels are nudged apart vertically where points sit close together
    ymin, ymax = ax.get_ylim()
    gap = (ymax - ymin) * 0.045
    placed: list[tuple[float, float]] = []
    xmin, xmax = ax.get_xlim()
    for label, m in sorted((old | new).items(), key=lambda kv: kv[1][key]):
        x, y = m["dino_leakage"], m[key]
        ty = y
        while any(abs(x - px) < (xmax - xmin) * 0.2 and abs(ty - py) < gap for px, py in placed):
            ty += gap
        placed.append((x, ty))
        ax.annotate(f"{label}  {m[key]:.3f} / {x:.3f}", (x, y), xytext=(x + (xmax - xmin) * 0.018, ty), va="center",
                    fontsize=9.5, color=HERO if label.startswith("m2") else INK,
                    arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8) if ty != y else None)
    ax.set_title(title, color=INK, fontsize=12.5, loc="left")
    ax.set_xlabel("copying from the reference, locked12 (DINO leak, lower is better)", color=MUTED, fontsize=10.5)


def main() -> None:
    """Draw both panels."""
    old, new = points()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), dpi=170)
    fig.patch.set_facecolor(PAPER)
    xs = [m["dino_leakage"] for m in (old | new).values()]
    for ax, key, title in zip(axes, ("oneig", "csd"), ("OneIG style similarity (higher is better)",
                                                      "CSD style similarity (higher is better)"), strict=True):
        ys = [m[key] for m in (old | new).values()]
        pad = (max(ys) - min(ys) or 0.1) * 0.18
        ax.set_xlim(min(xs) - 0.008, max(xs) + (max(xs) - min(xs)) * 0.45)
        ax.set_ylim(min(ys) - pad, max(ys) + pad)
        panel(ax, old, new, key, title)
    fig.suptitle("Chameleon Flow-DPO (m2): style against copying", x=0.015, ha="left", color=INK, fontsize=17)
    fig.text(0.015, 0.012, "locked12 (12 cases), Qwen-Image 2.1 base, 768 px, 20 Euler steps, cfg 1. labels: style / "
             "leak. v3 to v5 are the published H100 numbers; the hollow point is v5 step 800 re-rendered with m2. "
             "v1 and v2 were measured on another protocol and are not shown.", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "tradeoff_v1_to_m2.png", facecolor=PAPER)


if __name__ == "__main__":
    main()
