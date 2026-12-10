"""Manifest, buckets, subject balance, hub transfers and the pinned base."""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib as pl
import typing as tp

from chameleon.v5.common import say
from chameleon.v5.train import ASPECTS
from experiments.flowdpo.build_pairs import render_size
from experiments.tastedpo.config import TIER

ROOT: pl.Path = pl.Path(__file__).resolve().parent
OUT: pl.Path = ROOT / "out"
MANIFEST: str = "winners_manifest.json"


def bucket(width: int, height: int, tier: int = TIER) -> tuple[int, int]:
    """(width, height) of about tier**2 pixels at the nearest v5 aspect, in multiples of 32."""
    ar = min(ASPECTS, key=lambda a: abs(a / (width / height) - 1))
    return render_size((ar, 1), tier)


def balanced_weights(groups: list[str]) -> list[float]:
    """Inverse-frequency weights with mean 1: every group has the same total."""
    count = collections.Counter(groups)
    return [len(groups) / (len(count) * count[g]) for g in groups]


def stable_seed(key: str) -> int:
    """A 31-bit seed from a string."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 2**31


def read_jsonl(path: pl.Path) -> list[dict]:
    """Rows of a jsonl file ([] if it is not there)."""
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def write_jsonl(path: pl.Path, rows: list[dict]) -> None:
    """Atomic jsonl write."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)


def load_manifest(root: pl.Path) -> list[dict]:
    """The image rows of the winners manifest."""
    return json.loads((root / MANIFEST).read_text())["images"]


def pull(repo: str, patterns: list[str], dest: pl.Path) -> pl.Path:
    """Download the matching files of the public dataset repo into `dest` (files already there are kept)."""
    from huggingface_hub import snapshot_download

    snapshot_download(repo, repo_type="dataset", allow_patterns=patterns, local_dir=dest)
    return dest


def push(repo: str | None, folder: pl.Path, patterns: list[str], message: str, path_in_repo: str = "",
         required: bool = False) -> None:
    """Upload the matching files in one commit; unless `required`, a failure only warns."""
    if repo is None:
        return
    from huggingface_hub import HfApi

    try:
        HfApi().upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(folder), path_in_repo=path_in_repo,
                              allow_patterns=patterns, commit_message=f"[taste-dpo] {message}")
        say(f"pushed {message}")
    except Exception as error:  # noqa: BLE001 - a network flake must not kill a run
        if required:
            raise
        say(f"warning: push failed ({type(error).__name__})")


def pin(base: str, rev: str) -> None:
    """Make the shared loaders take `base` at `rev` instead of main."""
    from experiments.flowdpo.build_pairs import pin_base
    from experiments.flowdpo.config import BuildConfig

    pin_base(BuildConfig(base=base, base_rev=rev))


def check_base(dit: tp.Any, base: str, rev: str) -> None:
    """Fail unless the loaded dit is the pinned revision in bf16."""
    import torch

    from chameleon.qport import model as qm

    got, dtype = qm.snapshot(("vae",), base).name, next(dit.parameters()).dtype
    if got != rev or dtype != torch.bfloat16:
        raise RuntimeError(f"wrong base: revision {got}, dtype {dtype}")
