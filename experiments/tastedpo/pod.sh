#!/usr/bin/env bash
# the whole sft vs dpo ablation on one gpu vm (h100 or h200), from anywhere:
#   HF_TOKEN=... bash experiments/tastedpo/pod.sh
# every stage resumes from the public hf repo, so after a preemption run the same command again.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
[ -n "${HF_TOKEN:-}" ] || HF_TOKEN="$(cat "$HOME/.hf_token")"
export HF_TOKEN
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
if [ ! -f .venv-taste/ready ]; then
  [ -x .venv-taste/bin/pip ] || python3 -m venv .venv-taste || { sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv && python3 -m venv .venv-taste; }
  .venv-taste/bin/pip install -q "torch==2.9.1" "torchvision==0.24.1" "transformers==5.19.0" \
    "diffusers @ https://github.com/huggingface/diffusers/archive/85c9fa4caee33d1c5b473395784471d2d7957c1b.zip" \
    "huggingface_hub[hf_xet]>=1.5,<2" accelerate safetensors sentencepiece protobuf pillow numpy open_clip_torch \
    "opencv-python-headless>=4.10,<5"
  touch .venv-taste/ready
fi
. .venv-taste/bin/activate
export PYTHONPATH=src:. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
python -c 'import sys, torch; from diffusers import AutoencoderKLQwenImage21; sys.exit(not torch.cuda.is_available())'
mkdir -p experiments/tastedpo/out
log="experiments/tastedpo/out/pod_$(date -u +%Y%m%dT%H%M%SZ).log"  # one per attempt, none overwritten on the hub
trap 'hf upload tensorkelechi/chameleon-taste-dpo "$log" "runs/logs/${log##*/}" --repo-type dataset >/dev/null || true' EXIT
{
  echo "start $(date -u +%FT%TZ) commit ${COMMIT:-$(git rev-parse --short HEAD)}"
  if [ "${RANK48:-0}" = 1 ]; then
    # the probe (skipped once its summary is on the hub), then rank 4 and 8. a failed probe must not cost the retrain
    probed() { python -c 'import sys; from huggingface_hub import file_exists; sys.exit(not file_exists("tensorkelechi/chameleon-taste-dpo", "eval/probe/probe_summary.json", repo_type="dataset"))'; }
    echo "stage probe $(date -u +%FT%TZ)"
    probed || python -m experiments.tastedpo.probe_taste || echo "probe failed"
    echo "stage train $(date -u +%FT%TZ)"
    python -m experiments.tastedpo.rank_taste --stage train
    echo "stage eval $(date -u +%FT%TZ)"
    python -m experiments.tastedpo.rank_taste --stage eval
  elif [ "${PROBE:-0}" = 1 ]; then
    python -m experiments.tastedpo.probe_taste  # eval only: strength and light composition
  else
  if [ "${EVAL_ONLY:-0}" != 1 ]; then
    python -m experiments.tastedpo.caption
    python -m experiments.tastedpo.train_taste_sft  # a: the winners alone, 400 steps, saves every 100
    python -m experiments.tastedpo.build_losers
    python -m experiments.tastedpo.train_taste_dpo --steps 100  # b: 100 steps, saves every 25
  fi
  python -m experiments.tastedpo.eval_taste
  fi
  echo "done $(date -u +%FT%TZ)"
} 2>&1 | tee -a "$log"
