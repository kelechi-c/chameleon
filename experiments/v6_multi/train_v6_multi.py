"""Train v6-multi: the upstream v5 trainer with its default config on the release pairs plus the 640_n groups, with one
to four references per sample.

    PYTHONPATH=src:. python -m experiments.v6_multi.train_v6_multi

what differs from `chameleon.v5.train`: the references of a sample (dataset.py) and their size (area 512^2 / k), the
extra pairs, the release's stored pair list instead of a re-scoring, resume state in the private repo, and only the
step 600 / 800 adapters, history and config published. the rope is upstream's, untouched. relaunch to resume.
"""
from __future__ import annotations

import collections
import functools
import gc
import io
import json
import pathlib as pl
import random
import typing as tp

import torch
from PIL import Image
from torch import Tensor

from chameleon.qport import model as qm
from chameleon.qport.dit import SLOT, layout
from chameleon.v5 import captions, model, train
from chameleon.v5.common import BASE, BASE_REV, say, write_json
from experiments.tastedpo.common import check_base, pin
from experiments.v6_multi import config as c
from experiments.v6_multi import dataset as ds
from experiments.v6_pdr.train_v6 import release_pairs

PUSHED: list[str] = ["ckpt/state.pt", "ckpt/lora_step_*.safetensors", "*.safetensors", "config.json", "gates.json",
                     "train_history.json", "partners.json", "ksplit.json"]


def api() -> tp.Any:
    """A hub client."""
    from huggingface_hub import HfApi

    return HfApi()


# ---- multi-reference forward ---------------------------------------------------------------------------------------


def micro_loss(dit: tp.Any, text: tuple[Tensor, Tensor], ref: Tensor | None, tgt: Tensor, t: Tensor, noise: Tensor,
               ref_shapes: list[tuple[int, int]], tgt_shape: tuple[int, int], cfg: train.Config) -> Tensor:
    """`train.micro_loss` for a list of reference images (latents concatenated in slot order)."""
    states, slots = text
    tokens = sum(h * w for h, w in ref_shapes)
    if int(slots.sum()) * SLOT != tokens or (0 if ref is None else ref.shape[1]) != tokens:
        raise ValueError(f"reference slots {int(slots.sum())} x {SLOT} != reference tokens {tokens}")
    lay = layout(slots, [*ref_shapes, tgt_shape], dit.cfg)
    x0 = tgt.float()
    xt = torch.lerp(x0, noise, t)
    inp = xt.to(states.dtype) if ref is None else torch.cat([ref.to(states.dtype), xt.to(states.dtype)], dim=1)
    v = train.velocity(dit, inp, states, model.level(t.view(-1)), lay, cfg.grad_checkpoint)
    return (v.float() - (noise - x0)).pow(2).mean((1, 2)).sum()


def sample_refs(data: train.Data, sample: train.Sample, step: int, cfg: train.Config,
                partners: tp.Mapping[str, list[str]]) -> tuple[list[str], list[Image.Image]]:
    """Reference ids of a sample and their augmented pictures (the first draws its augmentation as v5 does)."""
    if sample.mode == train.NOREF:
        return [], []
    pair = data.pairs[sample.pair]
    names = ds.pick_refs(pair["ref"], partners[pair["target"]], ds.k_rng(cfg.seed, step, sample.slot))
    if pair["target"] in names:
        raise RuntimeError(f"target {pair['target']} among its own references")
    px = ds.ref_side(len(names))
    ims = [train.augment_ref(data.ims[n], random.Random(f"{cfg.seed}:{step}:{sample.slot}" + (f":{i}" if i else "")),
                             px, cfg.ref_scale) for i, n in enumerate(names)]
    return names, ims


def micro_batch(core: tp.Any, enc: tp.Any, proc: tp.Any, data: train.Data, sub: list[train.Sample], step: int,
                gen: torch.Generator, ids: tuple[int, int], cfg: train.Config, *,
                partners: tp.Mapping[str, list[str]]) -> Tensor:
    """Replaces `train.micro_batch`: qwen3-vl and the vae both see the same k resized references."""
    if len(sub) != 1:
        raise ValueError("v6-multi trains with micro_bs 1: samples differ in reference count")
    sample = sub[0]
    target = data.pairs[sample.pair]["target"]
    names, refs = sample_refs(data, sample, step, cfg, partners)
    prompt = train.prompt_for(sample.mode, data.captions[target])
    with torch.no_grad():
        text = qm.encode(enc, proc, prompt, refs)  # the same call inference makes
        z_ref = qm.to_latents(core, refs).reshape(1, -1, 64) if refs else None
    tgt = data.latents[target][None]
    shape = data.shapes[target]
    t = train.draw_t(1, shape, gen, cfg).view(-1, 1, 1)
    noise = torch.randn(tgt.shape, device=qm.DEV, generator=gen)
    side = ds.ref_side(len(names)) // 16 if names else 0
    return micro_loss(core.dit, text, z_ref, tgt, t, noise, [(side, side)] * len(names), shape, cfg)


# ---- data hooks ----------------------------------------------------------------------------------------------------


def with_extra(load: tp.Callable, root: pl.Path, data: str) -> tuple:
    """`train.load_dataset` with the 640_n captions added (their pairs join after the release gate)."""
    pairs, images, caps, sha, folder = load(data)
    extra = {k: v["caption"] for k, v in json.loads((root / ds.CAPTIONS).read_text()).items()}
    missing = sorted({r["id"] for r in ds.load_extra(root)} - set(extra))
    if missing:
        raise RuntimeError(f"extra_640n without a caption: {missing[:3]}")
    return pairs, images, caps | extra, sha, folder


def embeddings(ids: list[str], ims: dict[str, Image.Image]) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Dino and csd rows of every image, then the judges are dropped."""
    from chameleon.v5.judges import Judges

    judges = Judges(qm.DEV)
    dino = dict(zip(ids, judges.embed("dino", [ims[i] for i in ids], bs=32), strict=True))
    csd = dict(zip(ids, judges.embed("csd", [ims[i] for i in ids], bs=32), strict=True))
    del judges
    gc.collect()
    torch.cuda.empty_cache()
    return dino, csd


def gates(pairs: list[dict], images: dict[str, dict], ims: dict[str, Image.Image], sha: str, cfg: train.Config,
          out: pl.Path, allow_collapse: bool = False, *, root: pl.Path, partners: dict[str, list[str]],
          embed: tp.Callable = embeddings) -> list[dict]:
    """Replaces `train.gates_stage`: the release pairs plus the 640_n pairs; fills `partners`. images and ims grow in
    place, since upstream keeps using them."""
    release = release_pairs(pairs, images, ims, sha, cfg, out)
    rows = ds.load_extra(root)
    images.update(ds.extra_images(rows))
    for r in rows:
        with Image.open(root / r["file"]) as im:
            ims[r["id"]] = im.convert("RGB")
    extra = ds.extra_pairs(rows)
    path = out / "partners.json"
    if path.exists():
        partners.update(json.loads(path.read_text()))
    else:
        report = json.loads((out / "gates.json").read_text())["thresholds"]
        floors = {s: report["coherence_human" if s in train.HUMAN else "coherence_generated"]
                  for s in {p["source"] for p in release}}
        dino, csd = embed(sorted({i for p in release for i in (p["ref"], p["target"])}), ims)
        partners.update(ds.partner_map(release, extra, dino, csd, floors, report["dino_pair_max"]))
        write_json(path, partners)
    n = collections.Counter(min(len(partners[p["target"]]), c.K_MAX) for p in release + extra)
    say(f"data: {len(release)} release + {len(extra)} extra pairs; pairs by eligible references {dict(sorted(n.items()))}")
    return release + extra


def k_split(plan: list, pairs: list[dict], partners: tp.Mapping[str, list[str]], seed: int) -> dict:
    """The realised reference counts of a schedule: k over samples with references, and per source."""
    total: collections.Counter = collections.Counter()
    by_source: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for step, micro in enumerate(plan, 1):
        for sample in (s for sub in micro for s in sub):
            pair = pairs[sample.pair]
            k = 0 if sample.mode == train.NOREF else len(
                ds.pick_refs(pair["ref"], partners[pair["target"]], ds.k_rng(seed, step, sample.slot)))
            total[k] += 1
            by_source[pair["source"]][k] += 1
    return dict(samples=sum(total.values()), k={str(k): v for k, v in sorted(total.items())},
                by_source={s: {str(k): v for k, v in sorted(n.items())} for s, n in sorted(by_source.items())})


def logged_schedule(schedule: tp.Callable, out: pl.Path, partners: tp.Mapping[str, list[str]], pairs: list[dict],
                    sizes: list, lengths: list[int], cfg: train.Config) -> list:
    """The upstream schedule; also writes the k histogram it will produce (0 = no reference)."""
    plan = schedule(pairs, sizes, lengths, cfg)
    split = k_split(plan, pairs, partners, cfg.seed)
    write_json(out / "ksplit.json", split)
    say(f"k split over {split['samples']} samples (0 = no reference): {split['k']}")
    return plan


# ---- hub -------------------------------------------------------------------------------------------------------------


def published() -> bool:
    """Both adapters are already public."""
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        files = set(api().list_repo_files(c.PUBLIC_REPO))
    except RepositoryNotFoundError:
        return False
    return {c.ADAPTER.format(step=s) for s in c.STEPS} <= files


def publish(out: pl.Path) -> None:
    """Adapters under their v6 names, the history, config and k split to the public model repo."""
    done = [s for s in c.STEPS if (out / c.UPSTREAM_ADAPTER.format(step=s)).exists()]
    if not done:
        return
    hub = api()
    have = set(hub.list_repo_files(c.PUBLIC_REPO))
    for step in done:
        name = c.ADAPTER.format(step=step)
        if name not in have:
            hub.upload_file(path_or_fileobj=str(out / c.UPSTREAM_ADAPTER.format(step=step)), path_in_repo=name,
                            repo_id=c.PUBLIC_REPO, commit_message=f"v6-multi step {step}")
    cfg = json.loads((out / "config.json").read_text())
    cfg |= dict(multi=dict(p_single=c.P_SINGLE, k_max=c.K_MAX, ref_side={k: ds.ref_side(k) for k in range(1, 5)},
                           ksplit=json.loads((out / "ksplit.json").read_text())))
    for name, body in (("config.json", json.dumps(cfg, indent=1).encode()),
                       ("train_history.json", (out / "train_history.json").read_bytes())):
        hub.upload_file(path_or_fileobj=io.BytesIO(body), path_in_repo=name, repo_id=c.PUBLIC_REPO,
                        commit_message=f"v6-multi {name}")
    say(f"published steps {done} to {c.PUBLIC_REPO}")


def push(repo: str | None, out: pl.Path, message: str, strict: bool = False) -> None:
    """Replaces `train.push`: resume state to the private repo, then publish; mid-run failures warn."""
    if repo is None:
        return
    try:
        api().upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(out), path_in_repo=c.TRAIN_DIR,
                            allow_patterns=PUSHED, commit_message=f"[v6-multi] {message}")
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


# ---- run -------------------------------------------------------------------------------------------------------------


def fetch_extra(data: pl.Path) -> pl.Path:
    """The published extra_640n folder."""
    from huggingface_hub import snapshot_download

    snapshot_download(c.PUBLIC_REPO, local_dir=data, allow_patterns=[f"{c.EXTRA_DIR}/*"])
    return data / c.EXTRA_DIR


def ensure_captions(root: pl.Path, push_repo: str | None = c.PUBLIC_REPO) -> None:
    """Content-only captions of the 640_n images, as v5 captions its targets (before the dit is loaded)."""
    path = root / ds.CAPTIONS
    rows = ds.load_extra(root)
    if path.exists() and {r["id"] for r in rows} <= set(json.loads(path.read_text())):
        return
    ims = {}
    for r in rows:
        with Image.open(root / r["file"]) as im:
            ims[r["id"]] = im.convert("RGB")
    enc, proc = captions.load_captioner()
    done = captions.caption(enc, proc, ims, sorted(ims))
    del enc, proc
    gc.collect()
    torch.cuda.empty_cache()
    write_json(path, done)
    for i, row in sorted(done.items()):
        say(f"caption {i}: {row['caption']}")
    if push_repo:
        api().upload_file(path_or_fileobj=str(path), path_in_repo=f"{c.EXTRA_DIR}/{ds.CAPTIONS}", repo_id=push_repo,
                          commit_message="v6-multi extra_640n captions")


LOAD: tp.Callable = model.load_models


def load_pinned() -> tuple[tp.Any, tp.Any, tp.Any]:
    """The pinned base, checked."""
    core, enc, proc = LOAD()
    check_base(core.dit, BASE, BASE_REV)
    return core, enc, proc


def run(out: pl.Path, root: pl.Path, extra: tp.Sequence[str] = ()) -> None:
    """Patch the upstream trainer's data, hub, sampler and forward hooks, train, publish."""
    out.mkdir(parents=True, exist_ok=True)
    partners: dict[str, list[str]] = {}
    plain = (train.pull, train.push, train.gates_stage, train.load_dataset, train.micro_batch, train.schedule,
             model.load_models)
    train.pull, train.push = pull, push
    train.gates_stage = functools.partial(gates, root=root, partners=partners)
    train.load_dataset = functools.partial(with_extra, train.load_dataset, root)
    train.micro_batch = functools.partial(micro_batch, partners=partners)
    train.schedule = functools.partial(logged_schedule, train.schedule, out, partners)
    model.load_models = load_pinned
    torch.backends.cudnn.benchmark = True
    try:
        pin(BASE, BASE_REV)
        train.run(train.parse_args(["--out", str(out), "--push-repo", c.PRIVATE_REPO, *extra]))
    finally:
        (train.pull, train.push, train.gates_stage, train.load_dataset, train.micro_batch, train.schedule,
         model.load_models) = plain
    publish(out)


def main() -> None:
    """Caption the extras, then train unless both adapters are already public."""
    if published():
        say(f"{c.PUBLIC_REPO} already holds every adapter: nothing to train")
        return
    root = fetch_extra(c.OUT)
    ensure_captions(root)
    run(c.OUT / c.TRAIN_DIR, root)


if __name__ == "__main__":
    main()
