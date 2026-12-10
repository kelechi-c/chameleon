"""Neutral content-only captions of the winners (qwen3-vl). the caption names only what is there, so the taste lora has
to supply colour, light, mood and style by itself.

    PYTHONPATH=src:. python -m experiments.tastedpo.caption

resumes from captions.jsonl on disk or on the hub, which is pushed every `push_every` captions.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import pathlib as pl
import re
import typing as tp

from PIL import Image

from chameleon.v5 import captions
from chameleon.v5.common import say, write_json
from experiments.tastedpo.common import MANIFEST, OUT, load_manifest, pull, push, read_jsonl, write_jsonl
from experiments.tastedpo.config import CaptionConfig

FILE: str = "captions.jsonl"
INSTRUCTION: str = (
    "Describe only what is in front of you, plainly and literally, in one or two short sentences: the camera distance "
    "(close-up, medium shot or wide view), the subject, its pose or action, and the setting. Use concrete nouns and "
    "verbs. Never mention art style, medium or technique, colors or color grading, mood or atmosphere, lighting, or "
    "quality. Never use adjectives such as beautiful, detailed, elegant, serene or dramatic. Do not use the words "
    "image, illustration, painting, drawing, picture, photo, poster or artwork. Start directly with the camera "
    "distance or the subject."
)
TASTE_WORDS: re.Pattern[str] = re.compile(
    r"\b(?:beautiful(?:ly)?|stunning|gorgeous|elegant(?:ly)?|majestic|serene|serenity|tranquil\w*|peaceful(?:ly)?|"
    r"intricate(?:ly)?|detailed|exquisite|masterpiece|striking|captivating|enchanting|ethereal|dreamy|dreamlike|"
    r"whimsical|nostalgic|nostalgia|epic|breathtaking|picturesque|lush|sleek|aesthetic|evocative|mysterious|"
    r"melanchol\w*|eerie|cozy|charming|delicate(?:ly)?|graceful(?:ly)?|ornate|rich(?:ly)?|surreal|magical|iconic|"
    r"stylish|artful|expressive|lively|gentle|gently|softly)\b",
    re.I,
)


def hits(text: str) -> list[str]:
    """Style, colour, medium, mood and quality words in a caption."""
    return sorted(set(captions.style_hits(text)) | {m[0].lower() for m in TASTE_WORDS.finditer(text)})


def scrub(text: str) -> str:
    """Drop every flagged word and tidy the sentence."""
    return captions.scrub(TASTE_WORDS.sub("", text))


def caption_batch(enc: tp.Any, proc: tp.Any, ims: list[Image.Image], cfg: CaptionConfig) -> list[dict]:
    """One batch of captions; flagged ones are sampled again, then scrubbed."""
    out: list[dict] = [dict() for _ in ims]
    todo = list(range(len(ims)))
    for attempt in range(cfg.retries + 1):
        ins = [INSTRUCTION + (f" Do not use these words: {', '.join(out[i]['hits'])}." if out[i].get("hits") else "")
               for i in todo]
        texts = captions.generate(enc, proc, [ims[i] for i in todo], ins, attempt > 0)
        for i, text in zip(todo, texts, strict=True):
            out[i] = dict(caption=text, hits=hits(text), attempts=attempt + 1, scrubbed=False)
        todo = [i for i in todo if out[i]["hits"] or len(out[i]["caption"].split()) < 5]
        if not todo:
            break
    return [r | dict(caption=scrub(r["caption"]), scrubbed=True) if r["hits"] else r for r in out]


def small(path: pl.Path, side: int) -> Image.Image:
    """An rgb thumbnail for the captioner."""
    with Image.open(path) as im:
        out = im.convert("RGB")
    out.thumbnail((side, side), Image.Resampling.LANCZOS)
    return out


def run(cfg: CaptionConfig, out: pl.Path, push_repo: str | None) -> list[dict]:
    """Caption every winner that has none yet."""
    pull(cfg.repo, [MANIFEST, "winners/*", FILE], out)
    images = load_manifest(out)
    rows = read_jsonl(out / FILE)
    done = {r["id"] for r in rows}
    todo = [r for r in images if r["id"] not in done]
    write_json(out / "caption_config.json", dc.asdict(cfg) | dict(instruction=INSTRUCTION))
    say(f"captions: {len(done)} done, {len(todo)} to go")
    if not todo:
        return rows
    enc, proc = captions.load_captioner()
    pushed = len(rows)
    for a in range(0, len(todo), cfg.bs):
        chunk = todo[a:a + cfg.bs]
        got = caption_batch(enc, proc, [small(out / r["hf_path"], cfg.side) for r in chunk], cfg)
        rows += [dict(id=r["id"], **g) for r, g in zip(chunk, got, strict=True)]
        write_jsonl(out / FILE, rows)
        say(f"captioned {len(rows)}/{len(images)}: {got[0]['caption'][:90]}")
        if len(rows) - pushed >= cfg.push_every:
            push(push_repo, out, [FILE, "caption_config.json"], f"{len(rows)} captions")
            pushed = len(rows)
    say(f"scrubbed {sum(r['scrubbed'] for r in rows)} of {len(rows)} captions")
    push(push_repo, out, [FILE, "caption_config.json"], "all captions", required=True)
    return rows


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=pl.Path, default=OUT)
    ap.add_argument("--bs", type=int, default=CaptionConfig.bs)
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = CaptionConfig(bs=args.bs)
    run(cfg, args.out, None if args.no_push else cfg.repo)


if __name__ == "__main__":
    main()
