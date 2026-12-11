"""Style against copying on locked12: the published releases, m2, v6-pdr and v6-pdr + taste-dpo v2.

    uv run --no-project --with matplotlib python experiments/v6_pdr/chart.py

reads runs/qwen_v5/eval_summary.json (published v3-v5), experiments/flowdpo/out/m2/eval_summary.json (m2 step 100) and
out/v6_pdr/eval/summary.json (this run); writes out/tradeoff_v1_to_v6.png.
"""
from __future__ import annotations

import dataclasses as dc
import json
import pathlib as pl

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER, INK, MUTED, GRID = "#f7f5f0", "#2b2420", "#7a6f66", "#e6e1d8"
PEER, HERO, TASTE = "#8d857d", "#b5532f", "#2f6f9f"
PANELS: tuple[tuple[str, str], ...] = (("oneig", "OneIG style similarity (higher is better)"),
                                       ("csd", "CSD style similarity (higher is better)"))


@dc.dataclass(frozen=True)
class Point:
    """One adapter: label, locked12 means, group colour, and whether it is a re-render of a published point."""

    label: str
    means: dict[str, float]
    color: str
    hollow: bool = False
    marker: str = "o"


def points() -> list[Point]:
    """Every plotted adapter, from the stored summaries."""
    old = json.loads((ROOT / "runs/qwen_v5/eval_summary.json").read_text())["means"]
    m2 = json.loads((ROOT / "experiments/flowdpo/out/m2/eval_summary.json").read_text())["arms"]
    new = json.loads((HERE / "out/v6_pdr/eval/summary.json").read_text())["arms"]
    out = [Point(label, old[key]["locked12"], PEER) for key, label in
           (("v3", "v3"), ("v4_s800", "v4"), ("v5_s600", "v5 600"), ("v5_s800", "v5 800"))]
    out.append(Point("m2 100 (A40)", m2["m2_s100"]["means"]["locked12"], PEER))
    for name, arm in new.items():
        locked = arm["means"]["locked12"]
        if name == "v5_s800":
            out.append(Point("v5 800, same GPU as v6", locked, PEER, True))
        elif "+taste" in name:
            step, alpha = name.removeprefix("v6_s").split("+taste")
            out.append(Point(f"v6 {step} + taste {alpha}", locked, TASTE))
        else:
            out.append(Point(f"v6-PDR {name.removeprefix('v6_s')}", locked, HERO))
    return out


def panel(ax: plt.Axes, pts: list[Point], key: str, title: str) -> None:
    """One scatter, every point labelled with style / leak; up and left is better."""
    ax.set_facecolor(PAPER)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    xs, ys = [p.means["dino_leakage"] for p in pts], [p.means[key] for p in pts]
    wx, wy = (max(xs) - min(xs)) or 0.05, (max(ys) - min(ys)) or 0.05
    ax.set_xlim(min(xs) - wx * 0.08, max(xs) + wx * 0.75)
    ax.set_ylim(min(ys) - wy * 0.12, max(ys) + wy * 0.12)
    for p in pts:
        ax.scatter(p.means["dino_leakage"], p.means[key], s=95, zorder=3, linewidth=1.8, marker=p.marker,
                   facecolor=PAPER if p.hollow else p.color, edgecolor=p.color)
    gap = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.043
    placed: list[tuple[float, float]] = []
    for p in sorted(pts, key=lambda p: p.means[key]):  # nudge labels apart where points sit close
        x, y = p.means["dino_leakage"], p.means[key]
        ty = y
        while any(abs(x - px) < wx * 0.42 and abs(ty - py) < gap for px, py in placed):
            ty += gap
        placed.append((x, ty))
        ax.annotate(f"{p.label}  {y:.3f} / {x:.3f}", (x, y), xytext=(x + wx * 0.035, ty), va="center", fontsize=9.5,
                    color=INK, arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8) if abs(ty - y) > gap / 2 else None)
    ax.set_title(title, color=INK, fontsize=12.5, loc="left")
    ax.set_xlabel("copying from the reference (DINO leak, lower is better)", color=MUTED, fontsize=10.5)


def main() -> None:
    """Draw both panels."""
    pts = points()
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), dpi=170)
    fig.patch.set_facecolor(PAPER)
    for ax, (key, title) in zip(axes, PANELS, strict=True):
        panel(ax, pts, key, title)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=9, color=color, label=label) for color, label in
               ((PEER, "earlier adapters (hollow: re-rendered in this run)"), (HERO, "v6-PDR"),
                (TASTE, "v6-PDR + Taste-DPO v2"))]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, labelcolor=INK, fontsize=10)
    fig.suptitle("Chameleon style reference: style against copying", x=0.015, ha="left", color=INK, fontsize=16)
    fig.text(0.015, 0.012, "locked12 (12 cases, one seed), Qwen-Image 2.1 base, 768 px, 20 Euler steps, cfg 1. labels: "
             "style / leak. v3 to v5 are the published H100 numbers; m2 was rendered on an A40. v1 and v2 used another "
             "protocol and are not shown.", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 0.92))
    out = HERE / "out/tradeoff_v1_to_v6.png"
    fig.savefig(out, facecolor=PAPER)
    print(out)


if __name__ == "__main__":
    main()
