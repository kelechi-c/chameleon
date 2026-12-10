#!/usr/bin/env bash
# runs on the pod (started once over ssh by runpod_runner.py): hard self-removal timer, deps, previous renders, build.
# env: GIT_SHA. files: /root/.hf_token, and the unix times /root/hard_deadline and /root/render_deadline, both
# re-read while running so the launcher can give the job more time.
set -uo pipefail
cd /root/chameleon
eval "$(tr '\0' '\n' </proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')"
out=/root/out/m1
mkdir -p "$out/images"
remove() { runpodctl remove pod "$RUNPOD_POD_ID" >/dev/null 2>&1; }
(while [ "$(date +%s)" -lt "$(cat /root/hard_deadline)" ]; do sleep 20; done; remove) >/dev/null 2>&1 &
export RENDER_DEADLINE_FILE=/root/render_deadline
if command -v runpodctl >/dev/null && [ -n "${RUNPOD_API_KEY:-}" ]; then echo "self-removal: available"
else echo "self-removal: unavailable, the local watchdog has to remove the pod"; fi

fail() { echo "failed: $1"; touch /root/FAILED; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || fail "no gpu"
# the image's python refuses system installs (pep 668): a venv on top of it keeps the preinstalled torch
if python -m venv --system-site-packages /root/venv; then . /root/venv/bin/activate
else export PIP_BREAK_SYSTEM_PACKAGES=1; fi
python -m pip install -q --root-user-action=ignore "torch==2.9.1" "torchvision==0.24.1" "transformers==5.19.0" \
  "diffusers @ https://github.com/huggingface/diffusers/archive/85c9fa4caee33d1c5b473395784471d2d7957c1b.zip" \
  "huggingface_hub[hf_xet]>=1.5,<2" accelerate safetensors sentencepiece protobuf pillow numpy open_clip_torch \
  "opencv-python-headless>=4.10,<5" || fail "pip"
PYTHONPATH=src:. python -c 'import sys, torch, open_clip, cv2, torchvision
from diffusers import AutoencoderKLQwenImage21
from transformers import Qwen3VLForConditionalGeneration
import experiments.flowdpo.build_pairs
print("torch", torch.__version__); sys.exit(not torch.cuda.is_available())' || fail "imports or cuda"

export HF_HOME=/root/hf HF_TOKEN_PATH=/root/.hf_token HF_XET_HIGH_PERFORMANCE=1 PYTHONUNBUFFERED=1
export PYTHONPATH=src:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
# renders of an earlier, interrupted pod are reused
python - <<'PY' || echo "no earlier renders pulled"
import pathlib, shutil
from huggingface_hub import snapshot_download
got = snapshot_download("tensorkelechi/chameleon-flowdpo-data", repo_type="dataset", allow_patterns=["m1/images/loser_*", "m1/probe.json"],
                        local_dir="/root/previous")
for p in pathlib.Path(got, "m1").rglob("*"):
    if p.is_file():
        shutil.move(p, pathlib.Path("/root/out", p.relative_to(got)))
PY

if python -m experiments.flowdpo.build_pairs --out "$out" --gates runs/qwen_v5/gates.json --push; then
  touch /root/DONE
  echo "done"
else
  fail "build"
fi
