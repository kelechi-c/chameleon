#!/usr/bin/env bash
# one preemptible serverless job: it stops billing by itself when pod.sh exits, crashes or hits the timeout, whatever
# happens to this laptop, and leaves no disk.
#   STAGES="taste v6train single" bash experiments/v6_pdr/nebius_job.sh [--dry-run]    # costs money; COMMIT on github
#   STAGES=compose V6_STEP=800 TASTE_STEP=100 TIMEOUT=1h MAX=50m bash experiments/v6_pdr/nebius_job.sh
#   STAGES=cfgtaste TIMEOUT=45m MAX=40m bash experiments/v6_pdr/nebius_job.sh
# after a preemption run it again: every stage resumes from the hub.
set -euo pipefail
export AI_AGENT="${AI_AGENT:-antigravity}"
PROFILE="${PROFILE:-kelechi2-sa}"
PARENT="${PARENT:-project-e00hp7trpr00p25q3f7e4d}"
SECRET="${SECRET:-mbsec-e00pbr8yx7dhy5mzan}"  # mysterybox secret with the key HF_TOKEN
PLATFORM="${PLATFORM:-gpu-h100-sxm}"
COMMIT="${COMMIT:-$(git rev-parse HEAD)}"
STAGES="${STAGES:?}"
IMAGE="docker.io/pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime"
HERE="$(dirname "$(readlink -f "$0")")"
NAME="${NAME:-v6pdr-${STAGES// /-}-${COMMIT:0:7}}"
nebius -p "$PROFILE" ai job create --parent-id "$PARENT" --name "$NAME" \
  --image "$IMAGE" --platform "$PLATFORM" --preset 1gpu-16vcpu-200gb --timeout "${TIMEOUT:-2h30m}" --preemptible \
  --follows-spot-price --restart-policy never --disk-size 250Gi \
  --env "COMMIT=$COMMIT" --env "STAGES=$STAGES" --env "V6_STEP=${V6_STEP:-0}" --env "TASTE_STEP=${TASTE_STEP:-100}" \
  --env "MAX=${MAX:-140m}" --env-secret "HF_TOKEN=$SECRET" \
  --inject-file "$HERE/job.sh:/opt/job.sh" --container-command bash --args /opt/job.sh \
  --async --format json "$@"
