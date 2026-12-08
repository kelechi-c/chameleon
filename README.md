# chameleon

Style reference for **Qwen-Image 2.1**: one reference image sets the style, the prompt only names the content.
Chameleon v5 is a rank-32 LoRA for the undistilled [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1)
(20 steps, no CFG). The reference goes in through the model's own condition-image path: the Qwen3-VL encoder sees it in
an image slot and its VAE latents sit in front of the image being generated.

Weights: [`tensorkelechi/qwen-image-2.1-styleref-lora`](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora)
(`qwen_image21_style_lora_v5_step800.safetensors`, 169 MB, bf16, rank 32, alpha 32). This repo holds the inference code,
the dataset builder, the trainer and the eval.

![v5 text to image on six held-out style references](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_v5_t2i_sheet_heldout.jpg)

## Quickstart

Needs a CUDA GPU. The base DiT and text encoder weights are about 32 GB and this loader keeps both on the GPU. v5 has
only been run on an 80 GB H100; smaller cards were not measured.

```bash
git clone https://github.com/kelechi-c/chameleon && cd chameleon
pip install -r requirements.txt
export PYTHONPATH=src
```

Text to image with a style reference:

```bash
python -m chameleon.v5.infer --ref style.png --prompt "a wolf howling on a snowy ridge under a full moon" --out wolf.png
```

Restyle an image (not a trained mode, see [limits](#known-limits)):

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

The settings the code applies: 768×768 output, reference center-cropped to 512×512, 20 Euler steps on the base
schedule, CFG off, and the prompt prefix `qwen_styleref_transfer, Use image 1 as the exact style reference. `. Name the
content only: no style, medium, lighting or quality words. The adapter was not evaluated on Qwen-Image 2.1 Turbo.

## Showcase

The six style references shown here were not used in training. Text-to-image cells are picked by one rater from two
seeds; for these six styles 6 of the 24 renders were rejected (copied reference objects, missing subjects, broken
shapes).

One manga panel restyled by each reference, the better of two seeds:

![one panel restyled by six references](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_v5_edit_sheet.jpg)

The same edit without and with the LoRA, seed 1234, uncurated:

![edit without and with the v5 adapter](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_v5_edit_base_comparison.jpg)

Videos: [text to image, with failures](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_image21_chameleon_v5_t2i_showcase.mp4) ·
[panel edits, with and without the LoRA](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_image21_chameleon_v5_edit_showcase.mp4)

## Method

### Data

Training samples are (reference, target) pairs: two different images of one style unit (an artist and movement, a book,
a Krea style prompt, a Midjourney grid, a moodboard). Targets are captioned by Qwen3-VL with their content only; style,
colour, medium and lighting words are resampled away or removed, so the style has to come from the reference.

| source | what | pairs trained on |
|---|---|---:|
| Krea 2 generations ([k1](https://huggingface.co/datasets/tensorkelechi/krea2-style-refs-k1)) | non-photographic style prompts | 332 |
| hand-picked moodboards (not released) | Krea 2 and Midjourney images | 138 |
| [CoMix pages](https://huggingface.co/datasets/emanuelevivoli/comix-v0_1-pages-tiny) | vintage comic panels | 109 |
| Midjourney grid tiles | one grid per style | 84 |
| [WikiArt](https://huggingface.co/datasets/huggan/wikiart) | stylised movements only (cubism, expressionism, ukiyo-e, ...) | 76 |
| [oldbookillustrations](https://huggingface.co/datasets/gigant/oldbookillustrations) | book illustrations | 47 |
| **total** | 407 style units | **786** |

Gates at build time ([`dataset.py`](src/chameleon/v5/dataset.py)):

- **weirdness:** CLIP margin of "stylised" prompts over "photograph / realistic oil painting / 3d render"; each family
  drops its bottom 30% and everything below zero (moodboards: below zero only).
- **face realism:** drop images with a detected face that CLIP reads as a photo rather than a drawing or painting.
- **held out:** drop images and style units close to any of the 26 benchmark references (perceptual hash, mean CSD ≥ 0.70).
- **near duplicates:** drop pairs with DINOv2 similarity above 0.60.
- by-eye drop lists for realist, photographic and unsafe items ([`sources.py`](src/chameleon/v5/sources.py)).

Gates at training start ([`train.py`](src/chameleon/v5/train.py)), 945 pairs → 786:

- **held out** (unit mean CSD above 0.70) and **near duplicates** (DINOv2 above 0.60) again.
- **CSD coherence:** reference and target must share a style, CSD ≥ 0.45 for human art and ≥ 0.40 for generated images.
- **moodboard cap:** at most 8 pairs per board, each image a target at most twice.

### Training

| setting | value |
|---|---|
| trained | LoRA rank 32 on 7 linears in each of the 32 DiT blocks plus the 2 text-entrance linears (84.4M params) |
| loss | flow matching on the target velocity only (no latent AdaIN) |
| reference | 512 px square, scaled 0.85–1.0 with padding, random flip |
| targets | aspect-bucketed up to ~768 px (Midjourney tiles 320×480, small moodboards 352×512) |
| dropout | no reference 0.15, empty caption 0.10 |
| timesteps | logit-normal with mean +0.15, then the base resolution shift |
| optimiser | AdamW 1e-4 → 1e-5 cosine, 40 warmup steps, weight decay 0.01, clip 1.0 |
| length | 800 steps, effective batch 8 (Midjourney sampled at half weight) |
| cost | 3.1 s/step, 54 GiB peak on one H100 (about 40 minutes of steps) |

### Evaluation

Base model, 20 steps, 768 px, reference 512, one run per cell. `locked12` is 12 fixed reference and caption cases;
`handpicked` is 14 held-out references × 4 subjects. CSD and OneIG measure style similarity to the reference, leak is
DINOv2 similarity to the reference (content copying), CLIP-T is prompt following. v3 and v4 are older adapters from the
same project, shown for comparison.

| version | locked12 CSD ↑ | locked12 OneIG ↑ | locked12 leak ↓ | locked12 CLIP-T ↑ | handpicked CSD ↑ | handpicked leak ↓ | face similarity ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| v3 | **0.701** | **0.663** | 0.180 | 0.224 | **0.596** | 0.145 | 0.518 |
| v4 | 0.626 | 0.546 | 0.124 | **0.257** | 0.584 | **0.128** | 0.485 |
| **v5 (step 800)** | 0.547 | 0.537 | **0.097** | 0.240 | 0.583 | 0.143 | **0.415** |

- v5 copies the reference less, and on `locked12` it also follows its style less closely. No v5 checkpoint reached the
  CSD 0.60 bar set before the run (the rule picked step 600); step 800 was chosen by eye.
- Face similarity is DINOv2 between the styled face and the plain-base face at the same seed. It is weak evidence: 17
  crops, 14 of them from one prompt, and by eye v5 does not change face shape more than v4.
- On a short-prompt copy test, counted by eye by one rater over 40 cells, reference content appeared in 23 (v3), 12 (v4)
  and 6 (v5 at step 600; step 800 was not run). That test is not part of this repo.

## Known limits

- Faces and bodies can keep realistic proportions, with the style laid over them.
- Objects from the reference can leak into the output (a hoop, an animal, birds, a silhouette).
- Busy subjects can break apart in loose or abstract styles, and ink styles can add invented signatures or lettering.
- **Editing depends on the seed.** The source is only a condition image and the LoRA was never trained on edits. On the
  showcase panel, seed 1234 mostly kept the pose while seed 4321 redrew the figure: edge-map correlation with the source,
  averaged over 13 restyles, was 0.48 at seed 1234 and 0.13 at 4321 (0.80 for the plain base at 1234). Try a few seeds.
  Some restyles add a red patch over the mouth.

## Training

Train on the published pair set (the one the release used; same defaults):

```bash
python -m chameleon.v5.train --out runs/v5
```

The moodboard images are private. Without access to them their pairs are dropped with a warning, which leaves about 650
pairs after the gates, so that run is close to the release but not the same.

Useful flags:

- `--data DIR` or `--data <hf dataset repo>:<subfolder>`: another pair set.
- `--config overrides.json`: any field of `train.Config`, for example `{"rank": 16, "steps": 1200}`.
- `--grad-checkpoint`: less memory, slower.
- `--push-repo you/your-private-repo`: mirror checkpoints to a private HF dataset, so a preempted job can resume on a new
  machine. Without it everything stays in `--out`.
- `--gates-only`: score the gates and stop.

A relaunch with the same `--out` resumes from the last checkpoint. The run folder holds `config.json`, `gates.json`,
`train_history.json`, `ckpt/` and bf16 adapters at steps 400, 600 and 800.

Build a pair set from the sources (one GPU):

```bash
python -m chameleon.v5.dataset --out data/v5                      # public sources
python -m chameleon.v5.dataset --out data/v5 --moodboards boards/  # plus your own boards
python -m chameleon.v5.train --out runs/mine --data data/v5
```

A board folder holds `meta.jsonl` (one row per image: `moodboard`, `file`, `has_figure`, `photographic`) next to
`<moodboard>/<file>`. A fresh build applies the same rules as the release but does not reproduce its pair list: the
published set was also edited by hand after its build.

Evaluate an adapter (default: the published one):

```bash
python -m chameleon.v5.evaluate --out runs/v5_eval --lora runs/v5/qwen_image21_style_lora_v5_step800.safetensors
```

CPU tests (tiny models, no weights):

```bash
pip install pytest && pytest tests/
```

```
src/chameleon/qport/   lean Qwen-Image 2.1 DiT and sampler
src/chameleon/v5/      infer, train, dataset, sources, captions, evaluate, benchmark, judges, faces, model
```

## Licences and credits

The training data is for **non-commercial research**. Check these terms before you use the weights or a rebuilt set.

| data | licence | note |
|---|---|---|
| [oldbookillustrations](https://huggingface.co/datasets/gigant/oldbookillustrations) | CC BY-NC 4.0 | **non-commercial** |
| [WikiArt](https://huggingface.co/datasets/huggan/wikiart) | not stated | **treat as non-commercial**; some works are still in copyright |
| Midjourney grid tiles and moodboard images | not stated | **research use only**; subject to the generator's terms |
| [CoMix pages](https://huggingface.co/datasets/emanuelevivoli/comix-v0_1-pages-tiny) (Digital Comic Museum scans) | CC0-1.0 on its dataset card (the v5 model card lists CC BY-SA 4.0) | panels are crops of those pages |
| [krea2-style-refs-k1](https://huggingface.co/datasets/tensorkelechi/krea2-style-refs-k1) | other | Krea 2 Turbo generations, subject to Krea's terms |

Judges used for gates and eval: CSD, OneIG-StyleEncoder, CLIP ViT-L/14, DINOv2-base; faces by OpenCV YuNet.

Code is MIT. The adapter weights are published as Apache-2.0. `Qwen/Qwen-Image-2.1` is under the Qwen research licence,
which applies to anything you run it with.

## Earlier versions

- [`v3`](../../tree/v3): native style-reference LoRA with latent AdaIN. Its weights were archived and are no longer in the
  Hugging Face repo, so that branch's quickstart does not download them.
- [`v2`](../../tree/v2): `--sref` style cartridges for FLUX.2-klein-4B and Qwen-Image 2.1 Turbo.
- [`v1`](../../tree/v1): autoregressive describer and style head.
- Krea 2 style work lives in [`krea2-style`](https://github.com/kelechi-c/krea2-style).
