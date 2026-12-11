#!/usr/bin/env bash
# the whole ablation as one preemptible serverless job: it stops billing by itself when pod.sh exits, crashes or hits
# the timeout, whatever happens to this laptop, and leaves no disk.
#   bash experiments/tastedpo/nebius_job.sh [--dry-run]   # costs money; COMMIT must be on github
# needs a subnet and a mysterybox secret with the key HF_TOKEN. after a preemption run it again: every stage resumes
# from the hub. EVAL_ONLY=1 skips straight to eval (every checkpoint must be on the hub).
# strength probe only: PROBE=1 TIMEOUT=30m MAX=25m bash experiments/tastedpo/nebius_job.sh
# probe, then rank 4 / 8 sft and their eval: RANK48=1 TIMEOUT=2h MAX=110m bash experiments/tastedpo/nebius_job.sh
set -euo pipefail
export AI_AGENT="${AI_AGENT:-claude-code}"
PROFILE="${PROFILE:-kelechi2}"
SECRET="${SECRET:-tastedpo-hf}"
PLATFORM="${PLATFORM:-gpu-h100-sxm}"
COMMIT="${COMMIT:-$(git rev-parse HEAD)}"
IMAGE="docker.io/pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime"
HERE="$(dirname "$(readlink -f "$0")")"
NAME="${NAME:-tastedpo-${COMMIT:0:7}}"
nebius -p "$PROFILE" ai job create --parent-id "$(nebius config get parent-id -p "$PROFILE")" --name "$NAME" \
  --image "$IMAGE" --platform "$PLATFORM" --preset 1gpu-16vcpu-200gb --timeout "${TIMEOUT:-3h}" --preemptible \
  --follows-spot-price --restart-policy never --disk-size 250Gi \
  --env "COMMIT=$COMMIT" --env "EVAL_ONLY=${EVAL_ONLY:-0}" --env "PROBE=${PROBE:-0}" --env "RANK48=${RANK48:-0}" --env "MAX=${MAX:-165m}" \
  --env-secret "HF_TOKEN=$SECRET" \
  --inject-file "$HERE/job.sh:/opt/job.sh" --container-command bash --args /opt/job.sh \
  --async --format json "$@"
