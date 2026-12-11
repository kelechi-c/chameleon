"""Two figures: style against copying (every adapter), and what more references do (v5 against v6-multi at k = 1, 2, 3).

    python -m experiments.v6_multi.chart --history <checkout holding runs/ and the older experiments' out/>

reads out/v6_multi/eval/summary.json (this run) and, for the grey earlier points, runs/qwen_v5/eval_summary.json and
experiments/v6_pdr/out/v6_pdr/eval/summary.json; writes out/tradeoff_v1_to_v6multi.png and out/multiref_tradeoff.png.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import json
import pathlib as pl

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pl.Path(__file__).resolve().parent
PAPER, INK, MUTED, GRID = "#f7f5f0", "#2b2420", "#7a6f66", "#e6e1d8"
PEER, HERO, BASELINE = "#8d857d", "#b5532f", "#2f6f9f"
NAMES: dict[str, str] = {"v5_s800": "v5 800", "m2_s100": "m2 100", "v6_multi_s600": "v6-multi 600",
                         "v6_multi_s800": "v6-multi 800"}


@dc.dataclass(frozen=True)
class Point:
    """One adapter: label, locked12 means and colour."""

    label: str
    means: dict[str, float]
    color: str
    hollow: bool = False


def points(history: pl.Path, summary: dict) -> list[Point]:
    """Published releases (hollow grey), v6-pdr (grey), then this run's arms rendered on one gpu."""
    out = []
    old = history / "runs/qwen_v5/eval_summary.json"
    if old.exists():
        means = json.loads(old.read_text())["means"]
        out += [Point(label, means[key]["locked12"], PEER, True) for key, label in
                (("v3", "v3"), ("v4_s800", "v4"), ("v5_s600", "v5 600"))]
    pdr = history / "experiments/v6_pdr/out/v6_pdr/eval/summary.json"
    if pdr.exists():
        out.append(Point("v6-PDR 800", json.loads(pdr.read_text())["arms"]["v6_s800"]["means"]["locked12"], PEER))
    for arm, row in summary["single"].items():
        color = HERO if arm.startswith("v6_multi") else BASELINE
        out.append(Point(NAMES.get(arm, arm), row, color))
    return out


def style(ax: plt.Axes) -> None:
    """Recessive grid, no spines."""
    ax.set_facecolor(PAPER)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def scatter(ax: plt.Axes, pts: list[Point], key: str, title: str) -> None:
    """Style (or preference) against leak; every point is labelled, nudged apart where they sit close."""
    style(ax)
    pts = [p for p in pts if p.means.get(key) is not None]
    xs, ys = [p.means["dino_leakage"] for p in pts], [p.means[key] for p in pts]
    wx, wy = (max(xs) - min(xs)) or 0.05, (max(ys) - min(ys)) or 0.05
    ax.set_xlim(min(xs) - wx * 0.8, max(xs) + wx * 0.55)
    ax.set_ylim(min(ys) - wy * 0.14, max(ys) + wy * 0.14)
    for p in pts:
        ax.scatter(p.means["dino_leakage"], p.means[key], s=90, zorder=3, linewidth=1.8,
                   facecolor=PAPER if p.hollow else p.color, edgecolor=p.color)
    gap = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.052
    placed: list[tuple[bool, float, float]] = []
    for p in sorted(pts, key=lambda p: p.means[key]):  # this run's v6 is labelled leftwards, the rest rightwards
        x, y, left = p.means["dino_leakage"], p.means[key], p.color == HERO
        ty = y
        while any(side == left and abs(x - px) < wx * 0.5 and abs(ty - py) < gap for side, px, py in placed):
            ty += gap
        placed.append((left, x, ty))
        value = f"{y:.2f}" if key == "hpsv3" else f"{y:.3f}"
        ax.annotate(f"{p.label}  {value}", (x, y), xytext=(x + wx * (-0.07 if left else 0.07), ty), va="center",
                    ha="right" if left else "left", fontsize=9, color=INK,
                    arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8) if abs(ty - y) > gap / 2 else None)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.set_xlabel("DINO leak (lower copies less)", color=MUTED, fontsize=10)


def figure(n: int, size: tuple[float, float]) -> tuple[plt.Figure, list[plt.Axes]]:
    """A paper figure of n panels."""
    fig, axes = plt.subplots(1, n, figsize=size, dpi=170)
    fig.patch.set_facecolor(PAPER)
    return fig, list(axes)


def finish(fig: plt.Figure, title: str, note: str, out: pl.Path) -> None:
    """Title, footnote, save."""
    fig.suptitle(title, x=0.012, ha="left", color=INK, fontsize=15)
    fig.text(0.012, 0.014, note, color=MUTED, fontsize=8.8)
    fig.tight_layout(rect=(0, 0.075, 1, 0.9))
    fig.savefig(out, facecolor=PAPER)
    plt.close(fig)
    print(out)


def tradeoff(history: pl.Path, summary: dict, out: pl.Path) -> None:
    """OneIG, CSD and HPSv3 against leak."""
    pts = points(history, summary)
    fig, axes = figure(3, (18, 6.6))
    for ax, (key, title) in zip(axes, (("oneig", "OneIG style similarity"), ("csd", "CSD style similarity"),
                                       ("hpsv3", "HPSv3 preference (this run only)")), strict=True):
        scatter(ax, pts, key, title)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=9, color=color, label=label, markerfacecolor=face) for
               color, face, label in ((PEER, PAPER, "published releases"), (PEER, PEER, "v6-PDR (earlier job)"),
                                      (BASELINE, BASELINE, "baselines, this run"), (HERO, HERO, "v6-multi, this run"))]
    fig.legend(handles=handles, loc="upper right", ncol=4, frameon=False, labelcolor=INK, fontsize=10)
    finish(fig, "Style reference: style and preference against copying",
           "locked12 (12 cases, one seed), one reference, Qwen-Image 2.1 base, 768 px, 20 Euler steps, cfg 1. higher is "
           "better on the y axes. grey points come from earlier runs; blue and terracotta were rendered together on one "
           "H100.", out / "tradeoff_v1_to_v6multi.png")


def multiref(summary: dict, out: pl.Path) -> None:
    """Set style, leak and HPSv3 as the number of references grows."""
    fig, axes = figure(3, (15, 5.2))
    arms = (("v5_s800", BASELINE), ("v6_multi_s800", HERO))
    panels = (("set_csd", "CSD to the style's 3 images (higher)"), ("set_dino_leakage", "DINO leak, mean over the same 3 (lower)"),
              ("hpsv3", "HPSv3 (higher)"))
    for ax, (key, title) in zip(axes, panels, strict=True):
        style(ax)
        ends = []
        for arm, color in arms:
            ks = sorted(summary["multi"].get(arm, {}), key=int)
            ys = [summary["multi"][arm][k].get(key) for k in ks]
            if not ks or any(y is None for y in ys):
                continue
            ax.plot([int(k) for k in ks], ys, color=color, lw=2, marker="o", ms=8, label=NAMES[arm])
            ends.append((ys[-1], NAMES[arm]))
            for k, y in zip(ks, ys, strict=True):
                above = y >= max(summary["multi"][a][k].get(key) or y for a, _ in arms if a in summary["multi"])
                ax.annotate(f"{y:.2f}" if key == "hpsv3" else f"{y:.3f}", (int(k), y), xytext=(0, 9 if above else -15),
                            textcoords="offset points", ha="center", fontsize=9, color=INK)
        ax.set_xticks([1, 2, 3])
        ax.set_xlim(0.75, 3.25)
        ax.margins(y=0.22)
        if key == "set_dino_leakage":
            ax.set_ylim(0, 0.12)  # from zero: the gaps are tiny
        ax.set_title(title, color=INK, fontsize=11.5, loc="left")
        ax.set_xlabel("references given", color=MUTED, fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, labelcolor=INK,
               fontsize=10)
    finish(fig, "What more references do", "12 held-out styles, same prompts and seeds at every k; reference side 512 / "
           "352 / 288 px (constant token budget). one seed, 768 px, 20 steps, cfg 1. n = 12: read small gaps as noise.", out / "multiref_tradeoff.png")


def main(argv: list[str] | None = None) -> None:
    """Draw both."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--history", type=pl.Path, default=HERE.parents[1])
    ap.add_argument("--out", type=pl.Path, default=HERE / "out")
    args = ap.parse_args(argv)
    summary = json.loads((args.out / "v6_multi/eval/summary.json").read_text())
    tradeoff(args.history, summary, args.out)
    multiref(summary, args.out)


if __name__ == "__main__":
    main()
