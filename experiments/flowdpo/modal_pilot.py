"""Run build_pairs on a Modal A100-80GB (m0 built the pilot with it; m1 ran on runpod, see runpod_runner.py). a cpu step
first downloads every weight into a volume and loads each judge, so the gpu is only booked once that works. outputs go to
the public hf dataset repo and the chameleon-flowdpo-out volume.

    modal run --detach experiments/flowdpo/modal_pilot.py
"""

import pathlib as pl

import modal

HERE = pl.Path(__file__).resolve().parent
R = "/root/chameleon"
DIFFUSERS = "diffusers @ https://github.com/huggingface/diffusers/archive/85c9fa4caee33d1c5b473395784471d2d7957c1b.zip"
TOKEN = pl.Path.home() / ".cache/huggingface/token"

image = (
    modal.Image.debian_slim("3.12")
    .uv_pip_install("torch==2.9.1", "torchvision==0.24.1", "transformers==5.19.0", DIFFUSERS,
                    "huggingface_hub[hf_xet]>=1.5,<2", "accelerate", "safetensors", "sentencepiece", "protobuf",
                    "pillow", "numpy", "open_clip_torch", "opencv-python-headless>=4.10,<5")
    .env({"HF_HOME": "/hf", "PYTHONUNBUFFERED": "1", "PYTHONPATH": f"{R}/src:{R}",
          "HF_XET_HIGH_PERFORMANCE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
if modal.is_local():
    ROOT = HERE.parents[1]
    image = (image
             .add_local_dir(ROOT / "src", f"{R}/src", ignore=["**/__pycache__"])
             .add_local_dir(HERE, f"{R}/experiments/flowdpo", ignore=["out/**", "**/__pycache__"]))
    for name in ("dataset/manifest.json", "dataset/captions.json", "gates.json"):
        image = image.add_local_file(ROOT / "runs/qwen_v5" / name, f"{R}/runs/qwen_v5/{name}")

app = modal.App("chameleon-flowdpo-pilot")
hf = modal.Volume.from_name("chameleon-flowdpo-hf", create_if_missing=True)
out_vol = modal.Volume.from_name("chameleon-flowdpo-out", create_if_missing=True)
secret = modal.Secret.from_dict({"HF_TOKEN": TOKEN.read_text().strip()} if modal.is_local() else {})


@app.function(image=image, cpu=8, memory=16384, volumes={"/hf": hf}, secrets=[secret], timeout=3600)
def prefetch() -> None:
    """Download every weight and load each judge once on the cpu."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from PIL import Image

    from chameleon.v5 import benchmark
    from chameleon.v5.faces import Faces
    from chameleon.v5.judges import Judges
    from experiments.flowdpo.config import BuildConfig
    from experiments.flowdpo.siglip import SigLip

    cfg = BuildConfig()
    parts = ["transformer", "vae", "text_encoder", "processor", "tokenizer"]
    snapshot_download(cfg.base, revision=cfg.base_rev, allow_patterns=["model_index.json", *(f"{p}/*" for p in parts)])
    hf_hub_download(cfg.lora_repo, cfg.lora_file)
    ref = next(iter(benchmark.handpicked_refs().values()))
    benchmark.locked_cases()
    judges = Judges("cpu")
    for name in ("oneig", "csd", "clip", "dino", "dino_gram"):
        judges.embed(name, [ref])
    judges.text(["a fox"])
    siglip = SigLip(cfg.siglip, dev="cpu")
    flat = Image.new("RGB", (384, 384), (128, 128, 128))
    print(f"siglip check: ref {siglip.prompt_score(ref, 'a picture'):.3f} flat {siglip.prompt_score(flat, 'a fox'):.3f} "
          f"face {siglip.face_stylization_margin(ref):.3f}", flush=True)
    Faces()(ref)
    hf.commit()


@app.function(image=image, gpu="A100-80GB", cpu=8, memory=65536, volumes={"/hf": hf, "/out": out_vol},
              secrets=[secret], timeout=2700)
def build() -> None:
    """Render, score and upload the pilot pairs."""
    from experiments.flowdpo import build_pairs

    try:
        build_pairs.main(["--out", "/out/m1", "--push"])
    finally:
        out_vol.commit()


@app.function(image=image, cpu=4, memory=12288, volumes={"/hf": hf}, secrets=[secret], timeout=900)
def face_margins(files: dict[str, bytes]) -> dict[str, float | None]:
    """The face margin of the largest face of each image (positive = stylized)."""
    import io

    from PIL import Image

    from chameleon.v5.faces import Faces, face_crop
    from experiments.flowdpo.siglip import SigLip

    faces, siglip, out = Faces(), SigLip(dev="cpu"), {}
    for name, raw in files.items():
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        found = faces(im)
        out[name] = round(siglip.face_stylization_margin(face_crop(im, found[0])), 4) if found else None
    return out


@app.local_entrypoint()
def control(images: str) -> None:
    """Positive control of the face metric on comma-separated local images (use photo faces: expect margins < 0)."""
    for name, value in face_margins.remote({pl.Path(p).name: pl.Path(p).read_bytes() for p in images.split(",")}).items():
        print(f"face margin {name}: {value}")


@app.local_entrypoint()
def main(skip_prefetch: bool = False) -> None:
    """Prefetch, then build."""
    if not skip_prefetch:
        prefetch.remote()
    build.remote()
