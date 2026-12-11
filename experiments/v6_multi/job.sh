#!/usr/bin/env bash
# entrypoint of the serverless job (nebius_job.sh injects it): fetch the pinned commit of exp/v6-multi, then run pod.sh
# on the image's torch. the container, and with it the gpu, ends when this script exits.
set -euo pipefail
: "${COMMIT:?}" "${HF_TOKEN:?}" "${STAGES:?}"
MAX="${MAX:-112m}"  # inside the job's own 120 min timeout
mkdir -p /workspace && cd /workspace
python3 - "$COMMIT" <<'PY'
import io, sys, tarfile, urllib.request

url = f"https://codeload.github.com/kelechi-c/chameleon/tar.gz/{sys.argv[1]}"
with urllib.request.urlopen(url, timeout=120) as r:
    tarfile.open(fileobj=io.BytesIO(r.read())).extractall(".", filter="data")
PY
mv "chameleon-$COMMIT" chameleon && cd chameleon
python3 -m venv --system-site-packages .venv-v6 ||
  { apt-get update -qq && apt-get install -y -qq python3-venv && python3 -m venv --system-site-packages .venv-v6; }
exec timeout -k 60 "$MAX" bash experiments/v6_multi/pod.sh
