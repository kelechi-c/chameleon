#!/usr/bin/env bash
# the stages of the run on one gpu:   HF_TOKEN=... STAGES="train render hps report" bash experiments/v6_multi/pod.sh
# the cfg 1 against cfg 2 eval:       HF_TOKEN=... STAGES="cfg2 hps cfg2push" (report runs afterwards, anywhere)
# training and renders resume from the hub, so after a preemption run the same command again. a failed hpsv3 stage does
# not stop the report; the exit code says whether any stage failed.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
[ -n "${HF_TOKEN:-}" ] || HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
export HF_TOKEN
: "${STAGES:?}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
export PYTHONPATH=src:. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_PROGRESS_BARS=1

# qwen-image's environment
if [ ! -f .venv-v6/ready ]; then
  [ -x .venv-v6/bin/pip ] || python3 -m venv --system-site-packages .venv-v6
  .venv-v6/bin/pip install -q "torch==2.9.1" "torchvision==0.24.1" "transformers==5.19.0" \
    "diffusers @ https://github.com/huggingface/diffusers/archive/85c9fa4caee33d1c5b473395784471d2d7957c1b.zip" \
    "huggingface_hub[hf_xet]>=1.5,<2" accelerate safetensors sentencepiece protobuf pillow numpy open_clip_torch \
    "opencv-python-headless>=4.10,<5"
  touch .venv-v6/ready
fi
# hpsv3's own environment: the wheel pins transformers 4.45.2. built first so a broken install shows at minute 5.
hps() {
  [ -f .venv-hps/ready ] && return 0
  python3 -m venv --system-site-packages .venv-hps &&
    .venv-hps/bin/pip install -q "torch==2.9.1" "torchvision==0.24.1" "transformers==4.45.2" "huggingface_hub<1.0" \
      "accelerate==1.2.1" "peft==0.13.2" "trl==0.11.4" "datasets<4" "qwen-vl-utils==0.0.8" fire omegaconf pyyaml \
      tensorboard matplotlib pandas requests pillow numpy safetensors rich &&
    .venv-hps/bin/pip install -q --no-deps "hpsv3==1.0.0" &&
    .venv-hps/bin/python -c 'import hpsv3, transformers; print("hpsv3 imports on transformers", transformers.__version__)' &&
    touch .venv-hps/ready
}
hps || echo "warning: hpsv3 environment failed to install"
. .venv-v6/bin/activate
python -c 'import sys, torch; from diffusers import AutoencoderKLQwenImage21; sys.exit(not torch.cuda.is_available())'

data=experiments/v6_multi/out
mkdir -p "$data"
hps_root="$data/v6_multi/eval"
case " $STAGES " in *" cfg2 "*) hps_root="$data/v6_multi/eval_cfg2" ;; esac
log="$data/pod_$(date -u +%Y%m%dT%H%M%SZ).log"  # private: it can name private refs
upload() { hf upload tensorkelechi/chameleon-private-eval "$log" "v6_multi/logs/${log##*/}" --repo-type dataset >/dev/null 2>&1 || true; }
trap upload EXIT
prefetch=""
case " $STAGES " in
  *" hps "*)  # ~33 gb, while training runs
    { hf download Qwen/Qwen2-VL-7B-Instruct && hf download MizzenAI/HPSv3 HPSv3.safetensors; } >"$data/prefetch.log" 2>&1 &
    prefetch=$! ;;
esac
failed=""
{
  echo "start $(date -u +%FT%TZ) commit ${COMMIT:-$(git rev-parse --short HEAD)} stages $STAGES"
  for stage in $STAGES; do
    echo "stage $stage $(date -u +%FT%TZ)"
    case "$stage" in
      train) python -m experiments.v6_multi.train_v6_multi ;;
      render) python -m experiments.v6_multi.eval_v6_multi --stage render ;;
      hps)
        [ -z "$prefetch" ] || while kill -0 "$prefetch" 2>/dev/null; do sleep 5; done
        .venv-hps/bin/python -m experiments.v6_multi.hpsv3_score --root "$hps_root" ||
          { echo "stage hps failed"; failed="$failed hps"; } ;;
      report) python -m experiments.v6_multi.eval_v6_multi --stage report ;;
      cfg2) python -m experiments.v6_multi.eval_cfg2 --stage render ;;
      cfg2push) python -m experiments.v6_multi.eval_cfg2 --stage push ;;
      *) echo "unknown stage $stage"; exit 2 ;;
    esac
    upload
  done
  echo "done $(date -u +%FT%TZ) failed:${failed:- none}"
  [ -z "$failed" ]
} 2>&1 | tee -a "$log"
