# chameleon

Style transfer from a single reference image for **Qwen-Image 2.1**: give the model one image for the visual style and a text prompt that describes only what to draw.

Chameleon v5 is a rank-32 LoRA (a small adapter trained on top of the frozen [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1) base model, run at 20 steps without classifier-free guidance, or CFG). The reference image passes through the model's built-in condition-image path: the `Qwen3-VL` encoder reads it in an image slot, and its compressed VAE latents sit in front of the generated image's tokens.

Weights: [`tensorkelechi/qwen-image-2.1-styleref-lora`](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora) (`qwen_image21_style_lora_v5_step800.safetensors`, 169 MB, bf16, rank 32, alpha 32). This repository contains our inference, dataset-building, training, and evaluation code.

![v5 text to image on six held-out style references](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_v5_t2i_sheet_heldout.jpg)

## Quickstart

You need a CUDA GPU. The base diffusion transformer (DiT) and text encoder weigh about 32 GB together, and our loader keeps both in GPU memory. We have only run v5 on an 80 GB H100; smaller GPUs have not been measured.

```bash
git clone https://github.com/kelechi-c/chameleon && cd chameleon
pip install -r requirements.txt
export PYTHONPATH=src
```

Text to image with a style reference:

```bash
python -m chameleon.v5.infer --ref style.png --prompt "a wolf howling on a snowy ridge under a full moon" --out wolf.png
```

Restyle an existing image (not a trained mode; see [limits](#known-limits)):

```bash
python -m chameleon.v5.infer --ref style.png --source panel.png --out restyled.png \
  --keep "its subject, pose and composition"
```

From Python:

```python
from PIL import Image
from chameleon.v5 import infer

m = infer.load()  # base + the published v5 adapter
ref = Image.open("style.png")
infer.generate(m, ref, "a red fox on a stone bridge", seed=1234).save("fox.png")
infer.restyle(m, Image.open("panel.png"), ref, seed=1234).save("restyled.png")
```

By default, the inference script generates a 768×768 image, center-crops the reference to 512×512, runs 20 Euler steps on the base schedule with CFG off, and prepends `qwen_styleref_transfer, Use image 1 as the exact style reference. `. Keep your prompt focused on content only, with no style, medium, lighting, or quality words. We have not evaluated this adapter on Qwen-Image 2.1 Turbo.

## Showcase

None of the six style references above and below were part of the training set. For the text-to-image grid, one rater picked the better render from two random seeds per prompt. Across those six styles, 6 of the 24 renders failed review and were rejected (because of copied reference objects, missing subjects, or broken shapes).

Here is a single manga panel restyled by each of those six references (again showing the better of two seeds):

![one panel restyled by six references](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_v5_edit_sheet.jpg)

The same panel edit without and with the LoRA, at seed 1234 (uncurated):

![edit without and with the v5 adapter](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_v5_edit_base_comparison.jpg)

Videos: [text to image, with failures](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_image21_chameleon_v5_t2i_showcase.mp4) ·
[panel edits, with and without the LoRA](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_image21_chameleon_v5_edit_showcase.mp4)

## Method

### Data

Each training example is a `(reference, target)` pair: two different images drawn from the same style group (an artist and movement, a book, a Krea style prompt, a Midjourney grid, or a moodboard). We caption the target images using `Qwen3-VL` with content-only descriptions, removing or resampling away any words about style, colour, medium, or lighting so the model must read the style from the reference image.

| source | what | pairs trained on |
|---|---|---:|
| Krea 2 generations ([k1](https://huggingface.co/datasets/tensorkelechi/krea2-style-refs-k1)) | non-photographic style prompts | 332 |
| hand-picked moodboards (not released) | Krea 2 and Midjourney images | 138 |
| [CoMix pages](https://huggingface.co/datasets/emanuelevivoli/comix-v0_1-pages-tiny) | vintage comic panels | 109 |
| Midjourney grid tiles | one grid per style | 84 |
| [WikiArt](https://huggingface.co/datasets/huggan/wikiart) | stylised movements only (cubism, expressionism, ukiyo-e, ...) | 76 |
| [oldbookillustrations](https://huggingface.co/datasets/gigant/oldbookillustrations) | book illustrations | 47 |
| **total** | 407 style units | **786** |

During dataset construction ([`dataset.py`](src/chameleon/v5/dataset.py)), we filter candidates through five gates:

- **Stylisation ("weirdness"):** Using CLIP, we compare how closely an image matches stylised prompts versus realistic prompts ("photograph / realistic oil painting / 3d render"). Each source family drops its bottom 30% and any image below zero (moodboards only drop scores below zero).
- **Face realism:** If a face detector finds a face, we drop the image when CLIP scores that face closer to a photo than a drawing or painting.
- **Held-out overlap:** We drop images and style groups too close to any of our 26 benchmark references (checked by perceptual hash and mean CSD style similarity ≥ 0.70, where CSD is a pretrained style-similarity encoder).
- **Near duplicates:** We drop pairs whose DINOv2 image similarity is above 0.60 so the model does not train on near-identical crops.
- **Manual cleanup:** We remove realist, photographic, and unsafe items using curated drop lists ([`sources.py`](src/chameleon/v5/sources.py)).

At training start ([`train.py`](src/chameleon/v5/train.py)), we apply four stricter checks that narrow the 945 curated pairs down to 786:

- **Held-out and near-duplicate checks:** Re-run the filters dropping style units with mean CSD above 0.70 and pairs with DINOv2 above 0.60.
- **Style coherence (CSD):** Reference and target must actually share a visual style, requiring CSD ≥ 0.45 for human artwork and ≥ 0.40 for generated images.
- **Moodboard cap:** Limit each board to at most 8 pairs, and allow each image as a target at most twice.

### Training

| setting | value |
|---|---|
| trained | LoRA rank 32 on 7 linear layers in each of the 32 DiT blocks plus 2 text-input linear layers (84.4M params) |
| loss | standard flow-matching velocity MSE only (no latent AdaIN colour-statistics loss) |
| reference | 512 px square, randomly scaled to 0.85-1.0 with padding and horizontal flip |
| targets | grouped by native aspect ratio up to ~768 px (Midjourney tiles 320×480, small moodboards 352×512) |
| dropout | no reference 0.15, empty caption 0.10 |
| timesteps | noise level `t` sampled from a logit-normal distribution with mean +0.15, then shifted by the base resolution schedule |
| optimiser | AdamW from 1e-4 to 1e-5 (cosine schedule), 40 warmup steps, weight decay 0.01, grad clip 1.0 |
| length | 800 steps, effective batch size 8 (Midjourney pairs sampled at half weight) |
| cost | 3.1 s/step, 54 GiB peak VRAM on one H100 (about 40 minutes of training steps) |

### Evaluation

All rows below are evaluated on the base model at 20 steps, 768 px output, 512 px reference, with one render per cell. We report two benchmarks: **`locked12`** (12 fixed reference-and-prompt test cases) and **`handpicked`** (14 held-out references crossed with 4 subjects).

Metrics: **CSD** and **OneIG** measure style similarity to the reference (higher is closer); **leak** measures DINOv2 similarity to the reference (lower means less copying of reference objects or layout); **CLIP-T** measures text-prompt following (higher is better). Earlier adapters **v3** and **v4** from this project are included for comparison.

| version | locked12 CSD ↑ | locked12 OneIG ↑ | locked12 leak ↓ | locked12 CLIP-T ↑ | handpicked CSD ↑ | handpicked leak ↓ | face similarity ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| v3 | **0.701** | **0.663** | 0.180 | 0.224 | **0.596** | 0.145 | 0.518 |
| v4 | 0.626 | 0.546 | 0.124 | **0.257** | 0.584 | **0.128** | 0.485 |
| **v5 (step 800)** | 0.547 | 0.537 | **0.097** | 0.240 | 0.583 | 0.143 | **0.415** |

- **Lower copying, softer style score on `locked12`:** v5 leaks less reference content than v3 and v4, while scoring lower on `locked12` style similarity. None of the v5 checkpoints reached the pre-set 0.60 CSD threshold (our automatic fallback rule picked step 600); we chose step 800 by eye for release.
- **Face similarity is weak evidence:** `face similarity` is DINOv2 similarity between the styled face crop and the plain base model's face at the same seed. Because 14 of the 17 face crops come from a single woman prompt, and by eye v5 changes face geometry no more than v4, this drop reflects surface shading rather than true shape restyling.
- **Short-prompt copy test:** On an external 40-cell short-prompt stress test (not included in this repo), one rater counted reference objects or layouts leaking into 23 cells for v3, 12 for v4, and 6 for v5 at step 600 (step 800 was not evaluated on this test).

## Known limits

- **Realistic anatomy can persist:** Faces and bodies often keep realistic proportions, with the reference style applied mainly as surface colour and linework.
- **Reference leakage:** Objects from the reference image can still appear in the output (such as a hoop, an animal, birds, or a silhouette).
- **Artifacting in loose styles:** Busy scenes can break apart in abstract or loose styles, and ink styles occasionally invent stray signatures or lettering.
- **Image-to-image editing is seed-sensitive:** Passing a source image alongside a style reference uses a conditioning path that v5 was never trained on. On the showcase manga panel, seed 1234 mostly kept the character's pose while seed 4321 redrew the scene from the text. Averaged across 13 restyles, coarse edge-map correlation with the source panel was 0.48 at seed 1234 and 0.13 at seed 4321 (compared to 0.80 for the plain base model at seed 1234). Try a few seeds if an edit drifts; some restyles also place a red patch over the mouth.

## Training

Run training on the published pair manifest (the same defaults used for the release):

```bash
python -m chameleon.v5.train --out runs/v5
```

Because the curated moodboard images are private, training without access to them skips their pairs with a warning and keeps about 650 pairs after the gates. That produces a similar model, though not identical to the released weights.

Useful flags:

- `--data DIR` or `--data <hf dataset repo>:<subfolder>`: train on a custom pair set.
- `--config overrides.json`: override any field in `train.Config`, for example `{"rank": 16, "steps": 1200}`.
- `--grad-checkpoint`: trade speed for lower GPU memory usage.
- `--push-repo you/your-private-repo`: back up checkpoints to a private Hugging Face dataset so preempted runs can resume on a new machine (otherwise files stay in `--out`).
- `--gates-only`: compute dataset gates and exit without training.

Relaunching with the same `--out` directory resumes from the latest checkpoint. Each run writes `config.json`, `gates.json`, `train_history.json`, `ckpt/`, and bf16 adapters at steps 400, 600, and 800.

To build a fresh pair dataset from the underlying sources on one GPU:

```bash
python -m chameleon.v5.dataset --out data/v5                      # public sources
python -m chameleon.v5.dataset --out data/v5 --moodboards boards/  # plus your own boards
python -m chameleon.v5.train --out runs/mine --data data/v5
```

A custom moodboard folder needs a `meta.jsonl` file next to `<moodboard>/<file>`, with one JSON row per image (`moodboard`, `file`, `has_figure`, `photographic`). Running `dataset` applies the same automated rules as the release, though it will not reproduce the exact released pair list because the published set also had manual edits afterward.

Evaluate an adapter (defaults to the published weights):

```bash
python -m chameleon.v5.evaluate --out runs/v5_eval --lora runs/v5/qwen_image21_style_lora_v5_step800.safetensors
```

Run the CPU unit tests (uses tiny dummy models, no weight downloads):

```bash
pip install pytest && pytest tests/
```

```
src/chameleon/qport/   lean Qwen-Image 2.1 DiT and sampler
src/chameleon/v5/      infer, train, dataset, sources, captions, evaluate, benchmark, judges, faces, model
```

## Licences and credits

The training dataset is restricted to **non-commercial research**. Review the underlying terms before using the weights or rebuilding the dataset.

| data | licence | note |
|---|---|---|
| [oldbookillustrations](https://huggingface.co/datasets/gigant/oldbookillustrations) | CC BY-NC 4.0 | **non-commercial** |
| [WikiArt](https://huggingface.co/datasets/huggan/wikiart) | not stated | **treat as non-commercial**; some works are still in copyright |
| Midjourney grid tiles and moodboard images | not stated | **research use only**; subject to the generator's terms |
| [CoMix pages](https://huggingface.co/datasets/emanuelevivoli/comix-v0_1-pages-tiny) (Digital Comic Museum scans) | CC0-1.0 on its dataset card (the v5 model card lists CC BY-SA 4.0) | panels are crops of those pages |
| [krea2-style-refs-k1](https://huggingface.co/datasets/tensorkelechi/krea2-style-refs-k1) | other | Krea 2 Turbo generations, subject to Krea's terms |

Evaluation and filtering models: CSD, OneIG-StyleEncoder, CLIP ViT-L/14, and DINOv2-base; face detection via OpenCV YuNet.

Our code is released under the MIT licence, and the v5 adapter weights are published under Apache-2.0. `Qwen/Qwen-Image-2.1` is governed by the Qwen research licence, which applies to anything run with it.

## Earlier versions

- [`v3`](../../tree/v3): native style-reference LoRA with latent AdaIN. Those weights have been archived and removed from the Hugging Face repo, so that branch's quickstart will not download them.
- [`v2`](../../tree/v2): `--sref` style cartridges for FLUX.2-klein-4B and Qwen-Image 2.1 Turbo.
- [`v1`](../../tree/v1): autoregressive style describer and style head.
- Krea 2 style experiments live in [`krea2-style`](https://github.com/kelechi-c/krea2-style).
