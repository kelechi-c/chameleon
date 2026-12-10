#!/usr/bin/env bash
# runs on the pod (started once over ssh by runpod_runner.py --milestone m2): hard self-removal timer, deps, then
# top-up -> flow-dpo training -> eval. env: GIT_SHA. files: /root/.hf_token, /root/base (the v5 eval's plain-base face
# renders), and the unix times /root/hard_deadline and /root/render_deadline (training saves and stops at the latter).
set -uo pipefail
cd /root/chameleon
eval "$(tr '\0' '\n' </proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')"
remove() { runpodctl remove pod "$RUNPOD_POD_ID" >/dev/null 2>&1; }
(while [ "$(date +%s)" -lt "$(cat /root/hard_deadline)" ]; do sleep 20; done; remove) >/dev/null 2>&1 &
export RENDER_DEADLINE_FILE=/root/render_deadline
if command -v runpodctl >/dev/null && [ -n "${RUNPOD_API_KEY:-}" ]; then echo "self-removal: available"
else echo "self-removal: unavailable, the local watchdog has to remove the pod"; fi

fail() { echo "failed: $1"; touch /root/FAILED; exit 1; }
stage() { echo "stage $1 at $(date +%s)"; }
stage setup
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
import experiments.flowdpo.topup, experiments.flowdpo.dpo_train, experiments.flowdpo.m2_eval
print("torch", torch.__version__); sys.exit(not torch.cuda.is_available())' || fail "imports or cuda"

export HF_HOME=/root/hf HF_TOKEN_PATH=/root/.hf_token HF_XET_HIGH_PERFORMANCE=1 PYTHONUNBUFFERED=1
export PYTHONPATH=src:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
repo=tensorkelechi/chameleon-flowdpo-data

stage A
python -m experiments.flowdpo.topup --out /root/data/m1 --push || fail "topup"
stage B
python -m experiments.flowdpo.dpo_train --data /root/data/m1 --pairs m1_train_v5only.jsonl --out /root/out/m2 \
  --push-repo "$repo" || fail "train"
stage C
python -m experiments.flowdpo.m2_eval --run /root/out/m2 --out /root/out/m2/eval --base-renders /root/base \
  --push-repo "$repo" || fail "eval"
stage end
touch /root/DONE
echo "done"
