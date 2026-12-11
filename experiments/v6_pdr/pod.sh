#!/usr/bin/env bash
# the stages of the sprint on one gpu, from anywhere:
#   HF_TOKEN=... STAGES="taste v6train single" bash experiments/v6_pdr/pod.sh
# every stage resumes from the hub, so after a preemption run the same command again. a failed taste stage does not stop
# the v6 stages; the exit code says whether any stage failed.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
[ -n "${HF_TOKEN:-}" ] || HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
export HF_TOKEN
: "${STAGES:?}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
if [ ! -f .venv-v6/ready ]; then
  [ -x .venv-v6/bin/pip ] || python3 -m venv --system-site-packages .venv-v6
  .venv-v6/bin/pip install -q "torch==2.9.1" "torchvision==0.24.1" "transformers==5.19.0" \
    "diffusers @ https://github.com/huggingface/diffusers/archive/85c9fa4caee33d1c5b473395784471d2d7957c1b.zip" \
    "huggingface_hub[hf_xet]>=1.5,<2" accelerate safetensors sentencepiece protobuf pillow numpy open_clip_torch \
    "opencv-python-headless>=4.10,<5"
  touch .venv-v6/ready
fi
. .venv-v6/bin/activate
export PYTHONPATH=src:. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
python -c 'import sys, torch; from diffusers import AutoencoderKLQwenImage21; sys.exit(not torch.cuda.is_available())'
mkdir -p experiments/v6_pdr/out
log="experiments/v6_pdr/out/pod_$(date -u +%Y%m%dT%H%M%SZ).log"  # private: it can name private refs
upload() { hf upload tensorkelechi/chameleon-private-eval "$log" "v6_pdr/logs/${log##*/}" --repo-type dataset >/dev/null 2>&1 || true; }
trap upload EXIT
failed=""
{
  echo "start $(date -u +%FT%TZ) commit ${COMMIT:-$(git rev-parse --short HEAD)} stages $STAGES"
  for stage in $STAGES; do
    echo "stage $stage $(date -u +%FT%TZ)"
    case "$stage" in
      taste)
        python -m experiments.tastedpo.dpo_v2 --stage train && python -m experiments.tastedpo.dpo_v2 --stage eval ||
          { echo "stage taste failed"; failed="$failed taste"; } ;;
      v6train) python -m experiments.v6_pdr.train_v6 ;;
      single) python -m experiments.v6_pdr.eval_v6 --stage single ;;
      compose) python -m experiments.v6_pdr.eval_v6 --stage compose --v6-step "${V6_STEP:-0}" --taste-step "${TASTE_STEP:-100}" ;;
      cfgtaste) python -m experiments.v6_pdr.eval_cfg_taste ;;
      *) echo "unknown stage $stage"; exit 2 ;;
    esac
    upload
  done
  echo "done $(date -u +%FT%TZ) failed:${failed:- none}"
  [ -z "$failed" ]
} 2>&1 | tee -a "$log"
