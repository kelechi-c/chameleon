#!/usr/bin/env bash
# one command from the laptop: a preemptible h200 vm (nebius profile kelechi2) runs pod.sh, then the vm is stopped.
#   bash experiments/tastedpo/nebius_run.sh          # costs money until the vm is stopped
# creates what is missing: the project's default network and the vm with a 250 gib disk. the hf token goes over ssh
# only, never into cloud-init. after a preemption run the same command again: it starts the vm and every stage resumes.
# keep the laptop awake: this script is what stops the vm. delete the vm and its disk by hand when done.
set -euo pipefail
export AI_AGENT="${AI_AGENT:-claude-code}"
PROFILE="${PROFILE:-kelechi2}"
NAME="${NAME:-tastedpo-h200}"
KEY="${KEY:-$HOME/.ssh/id_ed25519}"
TOKEN_FILE="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
MAX_HOURS="${MAX_HOURS:-8}"  # hard stop of a hung run
POLL="${POLL:-60}"
CODE_URL="https://github.com/kelechi-c/chameleon.git"
[ -s "$TOKEN_FILE" ] && [ -s "$KEY.pub" ] || { echo "missing $TOKEN_FILE or $KEY.pub" >&2; exit 2; }

n() { nebius -p "$PROFILE" "$@"; }
field() { python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }
PROJECT="$(nebius config get parent-id -p "$PROFILE")"
first_subnet() { n vpc subnet list --parent-id "$PROJECT" --format json | field '(d.get("items") or [{"metadata":{"id":""}}])[0]["metadata"]["id"]'; }
find_vm() { n compute instance list --parent-id "$PROJECT" --format json | field "next((i['metadata']['id'] for i in d.get('items',[]) if i['metadata']['name']=='$NAME'), '')"; }
state() { n compute instance get --id "$ID" --format json | field 'd["status"].get("state","")'; }

ID="$(find_vm)"
launched=0
finish() {
  [ "$launched" != 3 ] || return 0  # already stopped by the platform
  [ -n "$ID" ] || ID="$(find_vm || true)"  # a create that failed half way may still have left a vm
  [ -n "$ID" ] || return 0
  if [ "$launched" = 2 ]; then
    echo "left the vm running (the run goes on). stop it: nebius -p $PROFILE compute instance stop --id $ID" >&2
  else
    echo "stopping $NAME ($ID)"
    n compute instance stop --id "$ID" >/dev/null || echo "STOP FAILED: stop $ID in the console" >&2
  fi
}
trap finish EXIT

if [ -z "$ID" ]; then
  SUBNET="$(first_subnet)"
  if [ -z "$SUBNET" ]; then
    n vpc network create-default --parent-id "$PROJECT" >/dev/null
    SUBNET="$(first_subnet)"
  fi
  USERDATA="$(printf '#cloud-config\nusers:\n  - name: user\n    sudo: ALL=(ALL) NOPASSWD:ALL\n    shell: /bin/bash\n    ssh_authorized_keys:\n      - %s\n' "$(cat "$KEY.pub")")"
  n compute instance create --parent-id "$PROJECT" --name "$NAME" \
    --resources-platform gpu-h200-sxm --resources-preset 1gpu-16vcpu-200gb \
    --preemptible-on-preemption stop --follows-spot-price --recovery-policy fail \
    --boot-disk-managed-disk-name "$NAME-boot" --boot-disk-managed-disk-type network_ssd \
    --boot-disk-managed-disk-size-gibibytes 250 --boot-disk-attach-mode read_write \
    --boot-disk-managed-disk-source-image-family-image-family ubuntu24.04-cuda13-latest \
    --network-interfaces "[{\"name\":\"eth0\",\"ip_address\":{},\"public_ip_address\":{},\"subnet_id\":\"$SUBNET\"}]" \
    --cloud-init-user-data "$USERDATA" >/dev/null
  ID="$(find_vm)"
  [ -n "$ID" ] || { echo "no vm after create" >&2; exit 1; }
elif [ "$(state)" != RUNNING ]; then
  n compute instance start --id "$ID" >/dev/null
fi

IP="$(n compute instance get --id "$ID" --format json | field 'd["status"]["network_interfaces"][0]["public_ip_address"]["address"].split("/")[0]')"
SSH=(ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o StrictHostKeyChecking=no
     -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR "user@$IP")
echo "vm $ID at $IP, waiting for ssh"
for _ in $(seq 60); do "${SSH[@]}" true 2>/dev/null && break; sleep 10; done
"${SSH[@]}" 'cloud-init status --wait >/dev/null || true'
"${SSH[@]}" 'umask 077; cat > ~/.hf_token' < "$TOKEN_FILE"
"${SSH[@]}" "CODE_URL=$CODE_URL bash -s" <<'REMOTE'
set -euo pipefail
command -v git >/dev/null || { sudo apt-get update -qq && sudo apt-get install -y -qq git; }
[ -d chameleon ] || git clone -q "$CODE_URL" chameleon
git -C chameleon pull -q --ff-only
flock -n ~/pod.lock true || exit 0  # already running
rm -f ~/pod.rc
setsid -f flock -n ~/pod.lock bash -c 'bash ~/chameleon/experiments/tastedpo/pod.sh > ~/pod.out 2>&1; echo $? > ~/pod.rc' </dev/null >/dev/null 2>&1
REMOTE
launched=2
echo "running; log on the vm: ~/pod.out"

deadline=$(($(date +%s) + MAX_HOURS * 3600))
while :; do
  rc="$("${SSH[@]}" 'cat ~/pod.rc 2>/dev/null; true' </dev/null 2>/dev/null)" || rc=""
  [ -z "$rc" ] || break
  if [ "$(date +%s)" -ge "$deadline" ]; then echo "over $MAX_HOURS h" >&2; rc=124; break; fi
  if [ "$(state || true)" = STOPPED ]; then
    launched=3
    echo "the vm was stopped (preempted?): run the same command again to resume" >&2
    exit 3
  fi
  "${SSH[@]}" 'tail -n 1 ~/pod.out' </dev/null 2>/dev/null | cut -c1-160 || true
  sleep "$POLL"
done
launched=1
"${SSH[@]}" 'tail -n 20 ~/pod.out; rm -f ~/.hf_token' </dev/null || true
echo "pod.sh exit code $rc"
exit "$rc"
