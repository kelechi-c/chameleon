"""Content-only qwen3-vl captions: the caption never names the style, so the style has to come from the reference."""
from __future__ import annotations

import pathlib as pl
import re
import typing as tp

import torch
from PIL import Image

from chameleon.v5.common import BASE, BASE_REV, say
from chameleon.v5.model import fast_patch_embed

CAPTION_INSTRUCTION: str = (
    "Describe only the content of this image in one or two sentences: the shot framing (close-up, medium shot, wide view), "
    "the subject, its pose or action, and the setting. Use plain concrete nouns. Never mention art style, medium, "
    "technique, brushstrokes, lines, texture, colors, tones, photography, camera, lighting, shadows or mood. "
    "Do not use words such as image, illustration, painting, drawing, picture or artwork. Start directly with the framing "
    "or the subject."
)
STYLE_WORDS: re.Pattern[str] = re.compile(
    r"\b(?:risograph|anime|cel|gouache|watercolou?r|sepia|ink|print\w*|illustrat\w*|paint\w*|render\w*|"
    r"grainy|halftone|crosshatch\w*|artistic|artwork|style|styliz\w*|vintage|retro|monochrom\w*|colou?r\w*|"
    r"crimson|scarlet|red|black|white|cream|blue|green|yellow|orange|purple|pink|brown|gr[ae]y|beige|"
    r"amber|golden|sunlit|glowing|illuminat\w*|backlit|dimly lit|well lit|moody|atmospheric|"
    r"dramatic|chiaroscuro|shadows?|muted|pastel|vibrant|soft light|warm light|cool light|"
    r"drawn|drawing|depict\w*|lighting|cast(?:s|ing)? light|"
    r"photograph\w*|photo|photoreal\w*|sketch\w*|comic\w*|cartoon\w*|linework|line art|pixel art|collage|"
    r"typograph\w*|lithograph\w*|linocut\w*|etchings?|woodblocks?|woodcut\w*|screen[- ]?print\w*|stippl\w*|cinemat\w*|"
    r"low[- ]poly|dither\w*|pointillis\w*|cross[- ]hatch\w*|graphite|charcoal|brush\s?strokes?|brushwork|"
    r"acrylic|textured?|canvas|silhouett\w*|multicolou?r\w*|gr[ae]yscale|tones?|duotone|fluorescent|neon|turquoise|"
    r"teal|cyan|magenta|violet|lavender|maroon|indigo|fuchsia|ivory|emerald|azure|ochre|cerulean|tint\w*|hues?|palette|"
    r"saturat\w*|highlights?|glow\w*|sunlight|moonlight|spotlight\w*|shimmer\w*|luminous|radiant|glare|"
    r"bright(?:ly|ness)?|contrast\w*|vivid|colorful|colourful|camera|lens|bokeh|blurr?\w*|image|picture|poster)\b",
    re.I,
)


def style_hits(text: str) -> list[str]:
    """Unique style / colour / medium words in a caption."""
    return sorted({m[0].lower() for m in STYLE_WORDS.finditer(text)})


def scrub(text: str) -> str:
    """Last-resort caption cleanup: drop flagged words and tidy spaces, articles and punctuation."""
    out = STYLE_WORDS.sub("", text)
    out = re.sub(r"\s+", " ", out)
    out = re.sub(r"\b(a|an|the|and|with|in|of)\s+(?=[,.;]|$)", "", out, flags=re.I)
    out = re.sub(r"\s+([,.;])", r"\1", out)
    out = re.sub(r"([,;])\s*(?=[,.;])", "", out)
    out = re.sub(r"\b(a)\s+(?=[aeio])", r"an ", out, flags=re.I)
    return out.strip(" ,;")


def load_captioner() -> tuple[tp.Any, tp.Any]:
    """Qwen3-vl (the base repo's text encoder, with its lm head) and its processor, on the gpu."""
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    snap = pl.Path(snapshot_download(BASE, revision=BASE_REV,
                                     allow_patterns=["text_encoder/*", "processor/*", "tokenizer/*"]))
    enc = Qwen3VLForConditionalGeneration.from_pretrained(snap / "text_encoder", dtype=torch.bfloat16).to("cuda").eval()
    fast_patch_embed(enc)
    return enc, AutoProcessor.from_pretrained(snap / "processor")


@torch.no_grad()
def generate(enc: tp.Any, proc: tp.Any, ims: list[tp.Any], instructions: list[str], sample: bool) -> list[str]:
    """Batched qwen3-vl captions (left padded)."""
    texts = [proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ins}]}],
        tokenize=False, add_generation_prompt=True) for ins in instructions]
    side = proc.tokenizer.padding_side
    proc.tokenizer.padding_side = "left"
    try:
        inputs = proc(text=texts, images=ims, padding=True, return_tensors="pt").to("cuda")
    finally:
        proc.tokenizer.padding_side = side
    kw: dict[str, tp.Any] = dict(do_sample=True, temperature=0.7, top_p=0.9) if sample else dict(do_sample=False)
    out = enc.generate(**inputs, max_new_tokens=90, **kw)
    new = out[:, inputs.input_ids.shape[1]:]
    return [" ".join(t.split()) for t in proc.tokenizer.batch_decode(new, skip_special_tokens=True)]


def caption(enc: tp.Any, proc: tp.Any, ims: dict[str, tp.Any], ids: list[str], bs: int = 16) -> dict[str, dict]:
    """Content-only captions; flagged ones are resampled twice, then scrubbed."""
    small = {}
    for i in ids:
        im = ims[i].copy()
        im.thumbnail((448, 448), Image.Resampling.LANCZOS)
        small[i] = im
    out: dict[str, dict] = {}
    todo = list(ids)
    for attempt in range(3):
        bad = []
        for a in range(0, len(todo), bs):
            chunk = todo[a:a + bs]
            ins = [CAPTION_INSTRUCTION + (f" Do not use these words: {', '.join(out[i]['hits'])}." if i in out else "")
                   for i in chunk]
            for i, text in zip(chunk, generate(enc, proc, [small[i] for i in chunk], ins, attempt > 0), strict=True):
                hits = style_hits(text)
                out[i] = dict(caption=text, hits=hits, attempts=attempt + 1, scrubbed=False)
                if hits or len(text.split()) < 5:
                    bad.append(i)
        say(f"caption attempt {attempt + 1}: {len(todo)} generated, {len(bad)} flagged")
        todo = bad
        if not todo:
            break
    for i in todo:
        out[i] = out[i] | dict(caption=scrub(out[i]["caption"]), scrubbed=True)
    return out
