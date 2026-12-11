#!/usr/bin/env bash
# one preemptible serverless job: it stops billing by itself when pod.sh exits, crashes or hits the timeout, whatever
# happens to this laptop, and leaves no disk.
#   PLATFORM=gpu-h100-sxm bash experiments/v6_multi/nebius_job.sh [--dry-run]    # costs money; COMMIT must be pushed
# after a preemption run it again: training and renders resume from the hub.
set -euo pipefail
export AI_AGENT="${AI_AGENT:-antigravity}"
PROFILE="${PROFILE:-kelechi2-sa}"
PARENT="${PARENT:-project-e00hp7trpr00p25q3f7e4d}"
SECRET="${SECRET:-mbsec-e00pbr8yx7dhy5mzan}"  # mysterybox secret with the key HF_TOKEN
PLATFORM="${PLATFORM:-gpu-h100-sxm}"
COMMIT="${COMMIT:-$(git rev-parse HEAD)}"
STAGES="${STAGES:-train render hps report}"
IMAGE="docker.io/pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime"
HERE="$(dirname "$(readlink -f "$0")")"
NAME="${NAME:-v6multi-${COMMIT:0:7}}"
nebius -p "$PROFILE" ai job create --parent-id "$PARENT" --name "$NAME" \
  --image "$IMAGE" --platform "$PLATFORM" --preset 1gpu-16vcpu-200gb --timeout "${TIMEOUT:-2h}" --preemptible \
  --follows-spot-price --restart-policy never --disk-size 250Gi \
  --env "COMMIT=$COMMIT" --env "STAGES=$STAGES" --env "MAX=${MAX:-112m}" --env-secret "HF_TOKEN=$SECRET" \
  --inject-file "$HERE/job.sh:/opt/job.sh" --container-command bash --args /opt/job.sh \
  --async --format json "$@"
