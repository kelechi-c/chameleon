# chameleon

Native style-reference LoRA for **Qwen-Image 2.1** (`v3`), trained with flow-matching MSE + spatially-agnostic **Latent AdaIN** (`adain_weight = 0.08`, `t < 0.6`).

Feeds a reference image directly through Qwen-Image 2.1's native VLM + packed VAE reference stream (`ref_px = 384`) at **`cfg = 1.0`** (`20`-step Euler, `0.90 s/img` at `512 px` on H200) — transferring palette, lighting, brushwork, and medium without leaking the reference's scene layout.

[Qwen-Image 2.1 Style-Ref LoRA (HF)](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora) · [Krea-2 Style Repo](https://github.com/kelechi-c/krea2-style) · Training cost: **`~$0.43`** (32 min on spot H200)

![Chameleon v3: 16 handpicked style references x 2 subjects at cfg=1.0 (styles 1-8)](assets/v3/showcase_sheet_1.jpg)

> **Earlier versions:** **v2** (zero-describer `--sref` cartridges for FLUX.2-klein-4B & Qwen-Image 2.1 Turbo) lives on the [`v2`](../../tree/v2) branch; **v1** (AR describer + `head_grid.pt`) lives on [`v1`](../../tree/v1). Krea-2 style-LoRA & `--sref` work lives in [`krea2-style`](https://github.com/kelechi-c/krea2-style).

## How it works

```
reference image (384 px) ─┬─► Qwen3-VL image slots ──┐
                          └─► packed VAE latents ────┼─► Qwen-Image 2.1 DiT + r32 Style LoRA (cfg = 1.0, 20 steps) ─► image
prompt + trigger ───────────► Qwen3-VL text tokens ──┘
```

1. **Native reference conditioning.** Unlike text-only `--sref` blocks (which bottleneck through a single final VLM layer on Qwen-Image 2.1), passing the reference through both Qwen3-VL image slots and packed VAE latents gives the DiT full visual bandwidth for texture, color grading, and brushwork.
2. **Latent AdaIN style alignment.** On training steps with `t < 0.6`, we take the one-step clean latent estimate `x0_hat = x_t - t * v` and match its per-channel spatial mean and standard deviation (`fp32`) to the reference VAE latent (`adain_loss`). Because it discards all spatial coordinates, it aligns palette and texture without copying composition — at zero extra forward passes.
3. **Single-pass `cfg = 1.0` inference.** True CFG (`cfg = 4`) suppresses leakage slightly further but washes out fine brushwork and doubles latency (`1.75 s` vs `0.90 s`); `cfg = 1.0` is the default.

![Chameleon v3: 16 handpicked style references x 2 subjects at cfg=1.0 (styles 9-16)](assets/v3/showcase_sheet_2.jpg)

## Results (5-judge `locked12`, n = 12)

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
core, enc, proc, _ = v3.load_v3(v3.BASE, lora)

ref = Image.open("style_ref.png")
im, lat_s, _ = v3.render_ref(core, enc, proc, ref, "a red fox sitting on a snowy stone bridge", seed=42)
im.save("out.png")
```

- **Trigger prefix:** `"Use image 1 as the exact style reference. "` (applied automatically by `v3.render_ref`).
- **Fast Qwen3-VL patch embed:** `v3.load_v3` swaps `Qwen3-VL`'s `stride == kernel` `Conv3d` patch embedding for an equivalent `Linear` (`v3.fast_patch_embed`), avoiding PyTorch's `slow_conv_dilated3d` fallback.

## Links & Licences

- **v3 LoRA:** [`tensorkelechi/qwen-image-2.1-styleref-lora`](https://huggingface.co/tensorkelechi/qwen-image-2.1-styleref-lora)
- **v2 `--sref` cartridges (on [`v2`](../../tree/v2) branch):** [FLUX.2-klein-4B](https://huggingface.co/tensorkelechi/flux2-klein-styleref-adapter) · [Qwen-Image 2.1 Turbo](https://huggingface.co/tensorkelechi/qwen21-styleref-adapter) · [Krea 2 (`fisher k=4` fix)](https://huggingface.co/tensorkelechi/krea2-style-adapter-fix)

Code is **MIT**. Adapter weights are **Apache-2.0**; `Qwen/Qwen-Image-2.1` is under its own licence.
