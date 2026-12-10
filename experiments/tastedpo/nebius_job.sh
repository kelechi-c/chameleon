#!/usr/bin/env bash
# the whole ablation as one preemptible serverless job: it stops billing by itself when pod.sh exits, crashes or hits
# the timeout, whatever happens to this laptop, and leaves no disk.
#   bash experiments/tastedpo/nebius_job.sh [--dry-run]   # costs money; COMMIT must be on github
# needs a subnet and a mysterybox secret with the key HF_TOKEN. after a preemption run it again: every stage resumes
# from the hub. SMOKE=1 runs only the setup checks on a small cpu vm.
set -euo pipefail
export AI_AGENT="${AI_AGENT:-claude-code}"
PROFILE="${PROFILE:-kelechi2}"
SECRET="${SECRET:-tastedpo-hf}"
PLATFORM="${PLATFORM:-gpu-h100-sxm}"
COMMIT="${COMMIT:-$(git rev-parse HEAD)}"
IMAGE="docker.io/pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime"
HERE="$(dirname "$(readlink -f "$0")")"
if [ "${SMOKE:-0}" = 1 ]; then
  NAME="${NAME:-tastedpo-smoke-${COMMIT:0:7}}"
  RES=(--platform cpu-d3 --preset 4vcpu-16gb --timeout 30m)
else
  NAME="${NAME:-tastedpo-${COMMIT:0:7}}"
  RES=(--platform "$PLATFORM" --preset 1gpu-16vcpu-200gb --timeout 3h --preemptible --follows-spot-price)
fi
nebius -p "$PROFILE" ai job create --parent-id "$(nebius config get parent-id -p "$PROFILE")" --name "$NAME" \
  --image "$IMAGE" "${RES[@]}" --restart-policy never --disk-size 250Gi \
  --env "COMMIT=$COMMIT" --env "SMOKE=${SMOKE:-0}" --env-secret "HF_TOKEN=$SECRET" \
  --inject-file "$HERE/job.sh:/opt/job.sh" --container-command bash --args /opt/job.sh \
  --async --format json "$@"
