"""Stage the curated winners under deterministic ids (ordered by original filename) and publish them in one commit.

    PYTHONPATH=src:. python -m experiments.tastedpo.stage_winners --audit taste_winners.json --staging /tmp/new_dir --push

bytes are copied unchanged and re-hashed; the source folder is only read.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib as pl
import re
import shutil
import tempfile

from PIL import Image

from chameleon.v5.common import say, write_json
from experiments.tastedpo.common import MANIFEST, OUT, balanced_weights, push
from experiments.tastedpo.config import HF_REPO

EMAIL: re.Pattern[str] = re.compile(r"[A-Za-z0-9.+@-]*(?:gmail|hotmail|yahoo|outlook|icloud)\.com", re.I)
CARD: str = """---
viewer: false
---
# chameleon taste-dpo

curated winner set for a preference (flow-dpo) lora on Qwen-Image-2.1, for non-commercial research.
`winners/` + `winners_manifest.json`; later stages add captions, base-model losers, runs and eval sheets.
most pictures are midjourney renders and the rest are posts by individual creators; their handles are kept in
`original_filename`. rights stay with the creators. open an issue to have a picture removed.
"""


def build_manifest(images: list[dict]) -> list[dict]:
    """Manifest rows with ids in filename order; sampling_weight is inverse subject frequency, audit_weight the cap."""
    rows = sorted(images, key=lambda r: r["filename"])
    weights = balanced_weights([r["subject_group"] for r in rows])
    out = []
    for n, (r, w) in enumerate(zip(rows, weights, strict=True), 1):
        ident = f"taste_{n:04d}"
        out.append(dict(id=ident, original_filename=EMAIL.sub("redacted", r["filename"]), sha256=r["sha256"], width=r["width"],
                        height=r["height"], subject_group=r["subject_group"], medium=r["medium"],
                        sampling_weight=round(w, 6), audit_weight=r["sampling_weight"],
                        hf_path=f"winners/{ident}{pl.Path(r['filename']).suffix.lower()}"))
    return out


def sha256(path: pl.Path) -> str:
    """Hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(source: pl.Path, names: list[str], rows: list[dict], staging: pl.Path) -> list[dict]:
    """Copy every winner and check its hash. a png whose handle is an email address loses its text metadata (same
    pixels) and gets a new hash."""
    (staging / "winners").mkdir(parents=True, exist_ok=True)
    out = []
    for name, r in zip(names, rows, strict=True):
        dest = staging / r["hf_path"]
        shutil.copyfile(source / name, dest)
        if sha256(dest) != r["sha256"]:
            raise RuntimeError(f"{r['id']}: sha256 differs from the audit")
        if EMAIL.search(name):
            with Image.open(dest) as im:
                clean = im.copy()
            clean.info = {k: v for k, v in clean.info.items() if k == "icc_profile"}
            clean.save(dest)
            r = r | dict(sha256=sha256(dest))
        out.append(r)
    rows = out
    if len({r["sha256"] for r in rows}) != len(rows):
        raise RuntimeError("duplicate pictures in the winner set")
    return rows


def publish(repo: str, staging: pl.Path, rows: list[dict]) -> None:
    """Create the public repo, upload once, then check the listing and one download without a token."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
    if api.repo_info(repo, repo_type="dataset").private:
        raise RuntimeError(f"{repo} exists but is private; it must be public")
    push(repo, staging, ["README.md", MANIFEST, "winners/*"], f"{len(rows)} winners and manifest", required=True)
    files = HfApi(token=False).list_repo_files(repo, repo_type="dataset", token=False)
    missing = {MANIFEST, *(r["hf_path"] for r in rows)} - set(files)
    if missing:
        raise RuntimeError(f"{len(missing)} files are not on the hub, e.g. {sorted(missing)[:3]}")
    with tempfile.TemporaryDirectory() as cache:
        got = pl.Path(hf_hub_download(repo, rows[0]["hf_path"], repo_type="dataset", token=False, cache_dir=cache))
        if sha256(got) != rows[0]["sha256"]:
            raise RuntimeError("the public download differs from the source")
    say(f"public: {sum(f.startswith('winners/') for f in files)} winners + manifest, tokenless download of "
        f"{rows[0]['hf_path']} matches")


def main(argv: list[str] | None = None) -> None:
    """Audit file -> staging folder -> hub."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--audit", type=pl.Path, required=True)
    ap.add_argument("--staging", type=pl.Path, help="empty folder outside git (default: a new temp dir)")
    ap.add_argument("--repo", default=HF_REPO)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args(argv)
    audit = json.loads(args.audit.read_text())
    staging = args.staging or pl.Path(tempfile.mkdtemp(prefix="tastedpo_"))
    rows = build_manifest(audit["images"])
    names = sorted(r["filename"] for r in audit["images"])
    rows = stage(pl.Path(audit["source_dir"]), names, rows, staging)
    groups = dict(sorted(collections.Counter(r["subject_group"] for r in rows).items()))
    manifest = dict(schema="taste_winners_manifest.v1", n=len(rows), order="original_filename", groups=groups,
                    images=rows)
    write_json(staging / MANIFEST, manifest)
    write_json(OUT / MANIFEST, manifest)
    (staging / "README.md").write_text(CARD)
    say(f"staged {len(rows)} winners in {staging} {groups}")
    if args.push:
        publish(args.repo, staging, rows)


if __name__ == "__main__":
    main()
