#!/usr/bin/env bash
# entrypoint of the serverless job (nebius_job.sh injects it): fetch the pinned commit, then run pod.sh on the image's
# torch. the container, and with it the gpu, ends when this script exits. SMOKE=1 only checks the setup, on a cpu.
set -euo pipefail
: "${COMMIT:?}" "${HF_TOKEN:?}"
MAX="${MAX:-165m}"  # inside the job's own 3 h timeout
mkdir -p /workspace && cd /workspace
python3 - "$COMMIT" <<'PY'
import io, sys, tarfile, urllib.request

url = f"https://codeload.github.com/kelechi-c/chameleon/tar.gz/{sys.argv[1]}"
with urllib.request.urlopen(url, timeout=120) as r:
    tarfile.open(fileobj=io.BytesIO(r.read())).extractall(".", filter="data")
PY
mv "chameleon-$COMMIT" chameleon && cd chameleon
python3 -m venv --system-site-packages .venv-taste ||
  { apt-get update -qq && apt-get install -y -qq python3-venv && python3 -m venv --system-site-packages .venv-taste; }
if [ "${SMOKE:-0}" = 1 ]; then
  # pod.sh's own install lines, then every import and the token's access
  sed -n '/ready ]; then/,/^fi$/p' experiments/tastedpo/pod.sh > /tmp/install.sh
  bash -euo pipefail /tmp/install.sh
  PYTHONPATH=src:. .venv-taste/bin/python - <<'PY'
import torch, torchvision, transformers
from diffusers import AutoencoderKLQwenImage21
from huggingface_hub import HfApi
from experiments.tastedpo import build_losers, caption, eval_taste, train_taste_dpo, train_taste_sft
from experiments.flowdpo import siglip

for repo in ("tensorkelechi/chameleon-taste-dpo", "tensorkelechi/chameleon-private-eval"):
    HfApi().auth_check(repo, repo_type="dataset", write=True)
print("smoke ok", torch.__version__, torchvision.__version__, transformers.__version__)
PY
  exit 0
fi
exec timeout -k 60 "$MAX" bash experiments/tastedpo/pod.sh
