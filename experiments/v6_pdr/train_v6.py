"""Train v6-pdr: the upstream v5 trainer with its default (release) config on the release pairs, with pdr active.

    PYTHONPATH=src:. python -m experiments.v6_pdr.train_v6

what differs from `chameleon.v5.train`: the layout (pdr.py); the gates are the release's stored pair list instead of a
re-scoring; the resume state goes to the private repo; only the step 600 / 800 adapters, the history and the config are
published. relaunch the same command to resume.
"""
from __future__ import annotations

import io
import json
import pathlib as pl
import shutil
import typing as tp

import torch

from chameleon.v5 import model, train
from chameleon.v5.common import BASE, BASE_REV, say, write_json
from experiments.tastedpo.common import check_base, pin
from experiments.v6_pdr import config as c
from experiments.v6_pdr.pdr import pdr

PDR_NOTE: dict = dict(pdr=True, note="reference tokens: rope frame kept, (y, x) = (0, 0), in training and inference")
PUSHED: list[str] = ["ckpt/state.pt", "ckpt/lora_step_*.safetensors", "*.safetensors", "config.json", "gates.json",
                     "train_history.json"]


def api() -> tp.Any:
    """A hub client."""
    from huggingface_hub import HfApi

    return HfApi()


def published() -> bool:
    """Both adapters are already public."""
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        files = set(api().list_repo_files(c.PUBLIC_REPO))
    except RepositoryNotFoundError:
        return False
    return {c.ADAPTER.format(step=s) for s in c.STEPS} <= files


def publish(out: pl.Path) -> None:
    """Adapters under their v6 names, the history and the config (marked pdr) to the public model repo."""
    done = [s for s in c.STEPS if (out / c.UPSTREAM_ADAPTER.format(step=s)).exists()]
    if not done:
        return
    hub = api()
    hub.create_repo(c.PUBLIC_REPO, private=False, exist_ok=True)
    have = set(hub.list_repo_files(c.PUBLIC_REPO))
    for step in done:
        name = c.ADAPTER.format(step=step)
        if name not in have:
            hub.upload_file(path_or_fileobj=str(out / c.UPSTREAM_ADAPTER.format(step=step)), path_in_repo=name,
                            repo_id=c.PUBLIC_REPO, commit_message=f"v6-pdr step {step}")
    cfg = json.loads((out / "config.json").read_text()) | dict(pdr=PDR_NOTE)
    hub.upload_file(path_or_fileobj=io.BytesIO(json.dumps(cfg, indent=1).encode()), path_in_repo="config.json",
                    repo_id=c.PUBLIC_REPO, commit_message="v6-pdr config")
    hub.upload_file(path_or_fileobj=str(out / "train_history.json"), path_in_repo="train_history.json",
                    repo_id=c.PUBLIC_REPO, commit_message="v6-pdr history")
    say(f"published steps {done} to {c.PUBLIC_REPO}")


def push(repo: str | None, out: pl.Path, message: str, strict: bool = False) -> None:
    """Replaces `train.push`: resume state and adapters to the private repo, then publish; mid-run failures warn."""
    if repo is None:
        return
    try:
        api().upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(out), path_in_repo=c.TRAIN_DIR,
                            allow_patterns=PUSHED, commit_message=f"[v6-pdr] {message}")
        publish(out)
    except Exception as error:  # noqa: BLE001 - a network flake must not kill a run
        if strict:
            raise
        say(f"warning: push failed ({type(error).__name__}: {str(error)[:160]})")


def pull(repo: str | None, out: pl.Path) -> None:
    """Replaces `train.pull`: fetch the mirrored run folder on a machine without a local checkpoint."""
    if repo is None or (out / "ckpt" / "state.pt").exists():
        return
    from huggingface_hub import snapshot_download

    root = out.parents[len(pl.PurePath(c.TRAIN_DIR).parts) - 1]
    snapshot_download(repo, repo_type="dataset", local_dir=root, allow_patterns=[f"{c.TRAIN_DIR}/*"])


def release_pairs(pairs: list[dict], images: dict, ims: dict, sha: str, cfg: train.Config, out: pl.Path,
                  allow_collapse: bool = False) -> list[dict]:
    """Replaces `train.gates_stage`: exactly the pairs the release trained on, in manifest order."""
    from huggingface_hub import hf_hub_download

    if sha != train.RELEASE_SHA or len(pairs) != c.PAIRS_FETCHED:
        raise RuntimeError(f"not the release data: manifest {sha[:12]}, {len(pairs)} readable pairs")
    path = hf_hub_download(c.PRIVATE_REPO, c.RELEASE_GATES, repo_type="dataset")
    shutil.copyfile(path, out / "gates.json")
    keep = {(a, b) for a, b in json.loads(pl.Path(path).read_text())["kept"]}
    kept = [p for p in pairs if (p["ref"], p["target"]) in keep]
    if len(kept) != c.PAIRS_KEPT:
        raise RuntimeError(f"expected {c.PAIRS_KEPT} release pairs, got {len(kept)}")
    say(f"release pairs: {len(kept)} of {len(pairs)}")
    return kept


LOAD: tp.Callable = model.load_models


def load_pinned() -> tuple[tp.Any, tp.Any, tp.Any]:
    """The pinned base, checked."""
    core, enc, proc = LOAD()
    check_base(core.dit, BASE, BASE_REV)
    return core, enc, proc


def run(out: pl.Path, extra: tp.Sequence[str] = ()) -> None:
    """Patch the upstream trainer's data, hub and layout hooks, train, publish."""
    out.mkdir(parents=True, exist_ok=True)
    plain = train.pull, train.push, train.gates_stage, model.load_models
    train.pull, train.push, train.gates_stage, model.load_models = pull, push, release_pairs, load_pinned
    torch.backends.cudnn.benchmark = True
    try:
        pin(BASE, BASE_REV)
        with pdr() as seen:
            train.run(train.parse_args(["--out", str(out), "--push-repo", c.PRIVATE_REPO, *extra]))
    finally:
        train.pull, train.push, train.gates_stage, model.load_models = plain
    if not seen["with_ref"]:
        raise RuntimeError("pdr never saw a reference layout: the hook is not on the training path")
    write_json(out / "pdr.json", dict(PDR_NOTE, layouts=dict(seen)))
    publish(out)
    api().upload_folder(repo_id=c.PRIVATE_REPO, repo_type="dataset", folder_path=str(out), path_in_repo=c.TRAIN_DIR,
                        allow_patterns=["pdr.json", "train_history.json", "config.json"],
                        commit_message="[v6-pdr] done")


def main() -> None:
    """Train unless both adapters are already public."""
    if published():
        say(f"{c.PUBLIC_REPO} already holds every adapter: nothing to train")
        return
    run(c.OUT / c.TRAIN_DIR)


if __name__ == "__main__":
    main()
