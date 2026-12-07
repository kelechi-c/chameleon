# chameleon

Native style-reference LoRA for **Qwen-Image 2.1** (`v3`), trained on undistilled `Qwen/Qwen-Image-2.1` with flow-matching MSE + spatially-agnostic **Latent AdaIN** (`adain_weight = 0.08`, `t < 0.6`) and transferred **zero-shot to 8-step `Qwen/Qwen-Image-2.1-Turbo`** (`0.40–0.56 s/img` at `512 px` on H200).

Feeds a reference image directly through Qwen-Image 2.1's native VLM + packed VAE reference stream (`ref_px = 384`), using early-step anti-copying CFG (`early_cfg = 2.0` on steps `0..2`, single-pass `cfg = 1.0` on steps `3..7`) to transfer palette, lighting, brushwork, and medium without copying the reference's layout.

[Qwen-Image 2.1 Style-Ref LoRA (HF)](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora) · [Krea-2 Style Repo](https://github.com/kelechi-c/krea2-style) · Training cost: **`~$0.43`** (32 min on spot H200)

![Chameleon v3: Vanilla Turbo vs Restyled across styles 1-8 (early_cfg=2.0, 8 steps)](assets/v3/showcase_turbo_1.jpg)

> **Earlier versions:** **v2** (zero-describer `--sref` cartridges for FLUX.2-klein-4B & Qwen-Image 2.1 Turbo) lives on the [`v2`](../../tree/v2) branch; **v1** (AR describer + `head_grid.pt`) lives on [`v1`](../../tree/v1). Krea-2 style-LoRA & `--sref` work lives in [`krea2-style`](https://github.com/kelechi-c/krea2-style).

## How it works

```
reference image (384 px) ─┬─► Qwen3-VL image slots ──┐
                          └─► packed VAE latents ────┼─► Qwen-Image-2.1-Turbo + r32 Style LoRA (8 steps, 0.56 s) ─► image
prompt + trigger ───────────► Qwen3-VL text tokens ──┘
```

1. **Train on undistilled Base, run zero-shot on 8-step Turbo.** Training on undistilled `Qwen/Qwen-Image-2.1` avoids fighting step-distillation with continuous-time MSE; attaching the resulting LoRA directly to `Qwen/Qwen-Image-2.1-Turbo` gives **2.25× speedup** (`0.40–0.56 s/img`) with equal sharpness and style fidelity.
2. **Latent AdaIN style alignment.** On training steps with `t < 0.6`, the one-step clean latent estimate `x0_hat = x_t - t * v` matches its per-channel spatial mean and standard deviation (`fp32`) to the reference VAE latent (`adain_loss`). Discarding spatial coordinates aligns palette and brushwork without copying composition — at zero extra forward passes.
3. **Anti-copying knobs (`early_cfg` & `ref_start_step`).** Default `early_cfg = 2.0` on steps `0..2` (then single-pass `cfg = 1.0` on steps `3..7`) cuts layout leakage nearly in half (`0.272 → 0.148`) and lifts CLIP-T (`0.229 → 0.274`) without washing out style. For stubborn copying traps, `ref_start_step = 1` sketches layout from the prompt alone on step `0` before introducing the reference (`0.41 s/img`).
4. **Native 2-image photo restyle:** Pass **`[photo, style_ref]`** (photo first, never style first — Qwen-Image treats image 1 as the canvas) with style-ref block window `(10, 27)` for strong style (`0.618` OneIG) and high identity preservation (`0.802` DINO-photo).

![Chameleon v3: Vanilla Turbo vs Restyled across styles 9-16 (early_cfg=2.0, 8 steps)](assets/v3/showcase_turbo_2.jpg)

## Results (5-judge panel)

### 16 Handpicked OOD Styles × 4 Diverse Subjects (`n = 64`, 8-step Turbo, `512 px`)
| Arm | CSD ↑ | OneIG ↑ | DINO-Gram ↑ | DINO Leak ↓ | CLIP-T ↑ | Latency (H200) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **Chameleon v3 Turbo (`early_cfg = 2.0`)** | **`.5808`** | **`.5275`** | **`.8045`** | `.1853` | `.2647` | **`0.56 s`** |
| Vanilla Turbo (no LoRA, no ref) | `.1014` | `.1174` | `.7359` | `.0507` | `.2799` | `0.30 s` |

### `locked12` (`n = 12`, Base 20-step Euler)
| Model / Arm | CSD ↑ | OneIG ↑ | DINO-Gram ↑ | DINO Leak ↓ | CLIP-T ↑ | Latency (H200) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **Chameleon v3 (`512 px, cfg = 1.0`)** | **`.6141`** | **`.6046`** | `.7877` | `.1087` | `.2399` | **`0.90 s`** |
| **Chameleon v3 (`768 px, cfg = 1.0`)** | **`.6837`** | `.5999` | **`.8232`** | `.1676` | `.2109` | `1.99 s` |
| Chameleon v3 (`512 px, cfg = 4.0`) | `.4974` | `.6107` | `.7816` | **`.0831`** | **`.2687`** | `1.75 s` |
| *Ostris Krea-2-Turbo LoRA (baseline)* | *`.6048`* | *`.6315`* | *`.8001`* | *`.0937`* | *`.2295`* | *~`2.10 s`* |

## Quickstart

Needs a CUDA GPU (`24 GB` VRAM) and `torch`, `diffusers` (with `AutoencoderKLQwenImage21`), `transformers==5.19.0`, `huggingface_hub`, `safetensors`, `pillow`.

Weights: [`tensorkelechi/qwen-image-2.1-styleref-lora`](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora) (`qwen_image21_style_lora_v1.safetensors`, `168 MB`, `bf16`, rank `32`, alpha `32`).

```python
from PIL import Image
from huggingface_hub import hf_hub_download
from chameleon import v3

lora = hf_hub_download(v3.LORA_REPO, v3.LORA_FILE)
core, enc, proc, _ = v3.load_v3(v3.TURBO, lora)  # 8-step Qwen-Image-2.1-Turbo default

ref = Image.open("style_ref.png")
# Default: 8-step Turbo with early_cfg=2.0 (steps 0..2), 0.56 s/img
im, lat_s, _ = v3.render_ref(core, enc, proc, ref, "a red fox sitting on a snowy stone bridge", seed=42)
im.save("out.png")

# Optional: fastest single-pass cfg=1.0 (0.40 s/img) or delayed ref start (ref_start_step=1) for copying traps
im_fast, _, _ = v3.render_ref(core, enc, proc, ref, "a red fox sitting on a snowy stone bridge", seed=42, early_cfg=1.0)
im_delay, _, _ = v3.render_ref(core, enc, proc, ref, "a hummingbird beside a hibiscus flower", seed=42, ref_start_step=1)
```

## Links & Licences

- **v3 LoRA:** [`tensorkelechi/qwen-image-2.1-styleref-lora`](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora)
- **v2 `--sref` cartridges (on [`v2`](../../tree/v2) branch):** [FLUX.2-klein-4B](https://huggingface.co/tensorkelechi/flux2-klein-styleref-adapter) · [Qwen-Image 2.1 Turbo](https://huggingface.co/tensorkelechi/qwen21-styleref-adapter) · [Krea 2 (`fisher k=4` fix)](https://huggingface.co/tensorkelechi/krea2-style-adapter-fix)

Code is **MIT**. Adapter weights are **Apache-2.0**; `Qwen/Qwen-Image-2.1` and `Qwen/Qwen-Image-2.1-Turbo` are under their own licences.
