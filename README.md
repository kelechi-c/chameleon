# chameleon

Style transfer from a single reference image for **Qwen-Image 2.1**: and a text prompt that describes only what to draw.

Chameleon (v5) is a trained adapter/loRA model trained on the [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1) base model, run at 20 steps with/without classifier-free guidance. The reference image is fed via the model's own native image reference path: encoded via `Qwen3-VL-8B` and also as Qwen-Image VAE latents.

Weights: [`tensorkelechi/qwen-image-2.1-styleref-lora`](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora) (`qwen_image21_style_lora_v5_step800.safetensors`, 169 MB, bf16, rank 32, alpha 32). This repository contains our inference, dataset-building, training, and evaluation code.

![v5 text to image on six held-out style references](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_v5_t2i_sheet_heldout.jpg)

## Quickstart
needs a CUDA GPU with at least 32gb vram. The base diffusion transformer (DiT) and text encoder weigh about 32 GB together (bf16), and our loader keeps both in GPU memory. For smaller GPUs (6 GB and up), see [low-VRAM setups with sparrow](#low-vram-setups-with-sparrow) below. (for rtx 50+ series users with ~32gb vram, check out [magpie](https://github.com/kelechi-c/magpie)!.

```bash
git clone https://github.com/kelechi-c/chameleon && cd chameleon
pip install -r requirements.txt
export PYTHONPATH=src
```

Text to image with a style reference:

```bash
python -m chameleon.v5.infer --ref style.png --prompt "a wolf howling on a snowy ridge under a full moon" --out wolf.png
```

Restyle an existing image (see caveats and limitations section):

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
infer.generate(m, ref, "owl resting on a pole", seed=1234).save("out.png")
infer.restyle(m, Image.open("panel.png"), ref, seed=1234).save("restyled.png")
```

By default, the inference script generates a 768×768 image, center-crops the reference to 512×512, runs 20 Euler steps on the base schedule with cfg off, and prepends `qwen_styleref_transfer, Use image 1 as the exact style reference. `. Keep your prompt focused on content only, with no style, medium, lighting, or quality words. We have not fully evaluated this adapter on Qwen-Image 2.1 Turbo (compute reasons).

### low-VRAM setups with sparrow

[sparrow](https://github.com/kelechi-c/sparrow) runs the same bf16 base on GPUs much smaller than the model by streaming weights from disk (NVMe, Linux), with no quantization. Install it in its own environment (it needs a newer torch; see its README), point Chameleon at it, and pass a local `Qwen/Qwen-Image-2.1` folder (without `--base`, it downloads the release revision):

```bash
git clone https://github.com/kelechi-c/sparrow ../sparrow
python -m chameleon.v5.infer --backend sparrow --sparrow ../sparrow --base /path/to/Qwen-Image-2.1 --vram 6 \
  --ref style.png --prompt "a wolf howling on a snowy ridge under a full moon" --out wolf.png
```

`--vram` is the GiB budget (default: all free VRAM). In Python: `infer.load(backend="sparrow", sparrow_dir="../sparrow", base="/path/to/Qwen-Image-2.1", vram=6)`, then `generate` / `restyle` as above. On an RTX 3050 6 GB with 7.5 GB RAM, the default 768×768 text-to-image takes about 77 s (5.2 GB peak VRAM) and a 544×832 restyle about 67 s. Style matches the H100 renders, but the same seed gives a different composition on a different GPU and sampler.

## Showcase

We use style references from the heldout set. For the text-to-image grid, I picked the better render from two random seeds per prompt.
Here is a single manga panel(Akemura Soga, _Kagurabachi_) restyled by each reference:

![one panel restyled by six references](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_v5_edit_sheet.jpg)

The same panel edit without and with the LoRA:

![edit without and with the v5 adapter](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_v5_edit_base_comparison.jpg)

Videos: [text to image, with failures](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_image21_chameleon_v5_t2i_showcase.mp4) ·
[panel edits, with and without the LoRA](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora/resolve/main/assets/v5/qwen_image21_chameleon_v5_edit_showcase.mp4)

## how I got here

### Training

| setting | value |
|---|---|
| trained | LoRA, rank=32 on the linear layers in each of the 32 DiT blocks plus 2 text-input linear layers (84.4M params) |
| loss | standard flow-matching loss |
| reference | 512 px square (randomly scaled to 0.85-1.0 with padding and horizontal flip) |
| targets | grouped by native aspect ratio up to ~768 px |
| dropout | no reference 0.15, empty caption 0.10 |
| timesteps | noise level `t` sampled from a logit-normal distribution with mean +0.15, then shifted by the base resolution schedule |
| optimiser | AdamW from 1e-4 to 1e-5 (cosine schedule), 40 warmup steps, weight decay 0.01, grad clip 1.0 |
| length | 800 steps, effective batch size 8 (moodboard pairs sampled at half weight) |
| cost | 3.1 s/step, 54 GiB peak VRAM on one H100 (about 40 minutes of training) |

### training data
I used ~800 diverse training samples across 407 styles, where each training sample is a (style reference, target) pair from the same style group. We caption the target images using `Qwen3-VL-8B` with content-only descriptions, removing any words about style, colour, medium, or lighting so the model learns to imitate the style in the reference image.

the training dataset was curated from multiple sources including [oldbookillustrations](https://huggingface.co/datasets/gigant/oldbookillustrations) (50),[WikiArt](https://huggingface.co/datasets/huggan/wikiart) (80), Midjourney and Krea moodboard images (210+, personally curated), [CoMix pages and comic panels](https://huggingface.co/datasets/emanuelevivoli/comix-v0_1-pages-tiny) (110), and my personal collection of Krea 2 generations [krea2-style-refs-k1](https://huggingface.co/datasets/tensorkelechi/krea2-style-refs-k1) (330).

Evaluation and filtering models: CSD, OneIG-StyleEncoder, CLIP ViT-L/14, and DINOv2-base; face detection and removal done with OpenCV YuNet.


During dataset construction ([`dataset.py`](src/chameleon/v5/dataset.py)), we filter candidates through multiple gates:
- **Stylisation ("weirdness"):** To preserve weird and unique styles, we used CLIP to compare how closely an image matches stylised prompts versus realistic prompts ("photograph / realistic / 3d render"). Each source family drops those that score below 30% and any image below zero (moodboards only drop scores below zero).
- **Face realism:** we drop an image when CLIP scores that face closer to a photo than a drawing or painting.
- **Held-out overlap:** dropped images and style groups with high CSD style similarity to any of our eval samples.  
- **Near duplicates:** discard pairs whose DINOv2 image similarity is above 0.60 so the model does not train on near-identical samples, to maintain diversity/variety.
- **Held-out and near-duplicate checks:** Re-run the filters dropping style units with mean CSD above 0.70 and pairs with DINOv2 above 0.60.
- **Style coherence (CSD):** Reference and target must strongly share a visual style, requiring CSD ≥ 0.45 for human artwork and ≥ 0.40 for generated images.
- **Moodboard cap:** Limit each board to at most 8 pairs, and allow each image as a target at most twice.
- I also removed realistic and photographic items to give the model/lora artistic freedom and wider style range ([`sources.py`](src/chameleon/v5/sources.py)).


### Evaluation

All rows below are evaluated on the base model at 20 steps, 768 px output, 512 px reference.

Metrics: **CSD** and **OneIG** measure style similarity to the reference (higher is closer/better); **leak** measures DINOv2 similarity to the reference (lower means less copying of reference objects or layout); **CLIP-T** measures text-prompt following (higher is better). Earlier adapters **v3** and **v4** from this project are included for comparison.

| version | CSD ↑ | OneIG ↑ | leak ↓ | CLIP-T ↑ | 
|---|---:|---:|---:|---:|
| v3 | **0.701** | **0.663** | 0.180 | 0.224 |
| v4 | 0.626 | 0.546 | 0.124 | **0.257** |
| **v5 (step 800)** | 0.547 | 0.537 | **0.097** | 0.240 |

Note that some style similarity was sacrificed for better prompt adherence and to avoid leakage. 

## caveats and limitations

- **Realistic anatomy can persist:** Faces and bodies often keep realistic proportions, with the reference style applied mainly as surface recolour and linework.
- **Reference leakage:** Objects from the reference image can still appear in the output. However, I managed to reduce this a lot; most of the remaining problem is from Qwen's intrinsic image editing/reference mode, which combines image elements.
- **Artifacting in loose styles:** Busy scenes can break apart in abstract or loose styles, and ink styles may invent stray signatures/lettering.
- **Image-to-image restyling/editing is seed-sensitive:** different seeds yield different noise levels, and can change the final image to either preserve the structure or be largely redrawn.

code is released under the MIT licence. `Qwen/Qwen-Image-2.1` is governed by the Qwen research licence, which applies to anything run with it. Thanks to Nebius' AI builder's program for the compute credits used for this project o7.

## earlier versions

- [`v3`](../../tree/v3): native style-reference LoRA with latent AdaLN.
- [`v2`](../../tree/v2): `--sref` style cartridges for FLUX.2-klein-4B and Qwen-Image 2.1 Turbo.
- [`v1`](../../tree/v1): autoregressive style describer and style head.
- Krea 2 style experiments live in [`krea2-style`](https://github.com/kelechi-c/krea2-style).
