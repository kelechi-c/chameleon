"""Run one milestone (m1 or m2) on one runpod gpu: create, ship the inputs, start runpod_<milestone>.sh, watch, remove.

    python3 -m experiments.flowdpo.runpod_runner up      # create the pod and start the job
    python3 -m experiments.flowdpo.runpod_runner watch   # follow the log, remove the pod when done, failed or late
    python3 -m experiments.flowdpo.runpod_runner extend --budget 1.2   # more time for the running pod
    python3 -m experiments.flowdpo.runpod_runner down    # remove the pod now
    python3 -m experiments.flowdpo.runpod_runner up --milestone m2 --cloud SECURE --gpu "NVIDIA A40" \
        --max-price 0.62 --budget 2.9 --tail 3300

run from the repo root with -m (select.py in this folder would shadow the stdlib otherwise).
the pod clones the public repo at a pushed commit. the hf token is copied over ssh as a file, never as pod env.
talks to runpod's graphql api (rest.runpod.io, which runpodctl uses for pods, did not resolve on 2026-12-10).
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import json
import pathlib as pl
import subprocess
import sys
import time
import tomllib
import urllib.request

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STATE = HERE / "out/m1/pod.json"
LOG = HERE / "out/m1/run.log"
TOKEN = pl.Path.home() / ".cache/huggingface/token"
KEY = pl.Path.home() / ".runpod/ssh/runpodctl-ssh-key"
RUNPOD_CONFIG = pl.Path.home() / ".runpod/config.toml"
API = "https://api.runpod.io/graphql"
INPUTS: dict[str, tuple[tuple[str, str], ...]] = {  # milestone -> (path under the repo, path on the pod)
    "m1": tuple((n, f"/root/chameleon/{n}") for n in ("runs/qwen_v5/dataset/manifest.json",
                                                      "runs/qwen_v5/dataset/captions.json", "runs/qwen_v5/gates.json")),
    "m2": (("runs/qwen_v5/eval/base", "/root/base"),),  # plain-base face renders of the v5 eval
}


def use_milestone(milestone: str) -> None:
    """Point the pod state and log at the milestone's output folder."""
    global STATE, LOG
    STATE, LOG = HERE / f"out/{milestone}/pod.json", HERE / f"out/{milestone}/run.log"


@dc.dataclass(frozen=True)
class PodConfig:
    """What to rent and for how long."""

    gpus: tuple[str, ...] = ("NVIDIA RTX A6000", "NVIDIA L40S", "NVIDIA A100 80GB PCIe")
    cloud: str = "COMMUNITY"
    max_price: float = 1.19  # a pod offered above this is removed at once
    cuda: tuple[str, ...] = ("12.8", "12.9", "13.0", "13.1", "13.2")
    image: str = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
    repo: str = "https://github.com/kelechi-c/chameleon.git"
    disk_gb: int = 150
    budget: float = 0.80  # dollars for the whole pod life
    tail_s: int = 780  # kept after the render deadline for scoring, curation and upload
    milestone: str = "m1"

    @property
    def name(self) -> str:
        """Pod name."""
        return f"chameleon-flowdpo-{self.milestone}"


def run(cmd: list[str], timeout: float = 600, check: bool = True) -> subprocess.CompletedProcess:
    """A captured command; its output is never printed unless the caller does."""
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and done.returncode:
        raise RuntimeError(f"{cmd[0]} {cmd[1]} failed: {(done.stderr or done.stdout)[-600:]}")
    return done


def api(query: str, **variables: object) -> dict:
    """One graphql call with the local runpodctl api key (sent only as a header)."""
    key = tomllib.loads(RUNPOD_CONFIG.read_text())["apikey"]
    body = json.dumps(dict(query=query, variables=variables)).encode()
    req = urllib.request.Request(API, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                             "User-Agent": "runpod-runner"})
    with urllib.request.urlopen(req, timeout=60) as res:
        got = json.load(res)
    if got.get("errors"):
        raise RuntimeError("; ".join(e["message"] for e in got["errors"])[:300])
    return got["data"]


def pods() -> list[dict]:
    """Every pod of the account, with its public ports."""
    return api("query { myself { pods { id name desiredStatus costPerHr "
               "runtime { ports { ip isIpPublic privatePort publicPort } } } } }")["myself"]["pods"]


def balance() -> float:
    """Remaining account credit in dollars."""
    return float(api("query { myself { clientBalance } }")["myself"]["clientBalance"])


def remove(pod_id: str) -> None:
    """Delete the pod and make sure it is gone."""
    for _ in range(8):
        try:
            api("mutation($id: String!) { podTerminate(input: {podId: $id}) }", id=pod_id)
        except (OSError, RuntimeError) as e:
            print(f"terminate: {e}")
        try:
            if not any(p["id"] == pod_id for p in pods()):
                print(f"pod {pod_id} removed")
                return
        except (OSError, RuntimeError) as e:
            print(f"pod list: {e}")
        time.sleep(10)
    raise RuntimeError(f"pod {pod_id} may still be running: remove it by hand")


def create(cfg: PodConfig) -> tuple[str, str, float]:
    """The first gpu type that provisions: (pod id, gpu, dollars per hour)."""
    env = [dict(key="PUBLIC_KEY", value=KEY.with_suffix(".pub").read_text().strip())]
    for gpu in cfg.gpus:
        want = dict(cloudType=cfg.cloud, gpuCount=1, gpuTypeId=gpu, name=cfg.name, imageName=cfg.image,
                    containerDiskInGb=cfg.disk_gb, volumeInGb=0, ports="22/tcp", supportPublicIp=True, startSsh=True,
                    allowedCudaVersions=list(cfg.cuda), env=env)
        try:
            got = api("mutation($in: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $in) "
                      "{ id costPerHr } }", **{"in": want})["podFindAndDeployOnDemand"]
        except RuntimeError as e:
            print(f"{gpu}: not provisioned: {e}")
            continue
        if got and float(got["costPerHr"]) <= cfg.max_price:
            return got["id"], gpu, float(got["costPerHr"])
        if got:
            remove(got["id"])
        print(f"{gpu}: not provisioned" + (f" below ${cfg.max_price}/h (offered ${got['costPerHr']})" if got else ""))
    raise RuntimeError("no gpu type could be provisioned")


def ssh_target(pod_id: str, timeout: float = 600) -> tuple[str, str]:
    """(ip, port) once ssh answers."""
    end = time.time() + timeout
    while time.time() < end:
        mine = next((p for p in pods() if p["id"] == pod_id), None)
        if mine is None:
            raise RuntimeError("the pod is gone")
        for port in (mine["runtime"] or {}).get("ports") or []:
            if port["privatePort"] == 22 and port["isIpPublic"]:
                ip, public = str(port["ip"]), str(port["publicPort"])
                if run(ssh(ip, public, "true"), timeout=40, check=False).returncode == 0:
                    return ip, public
        time.sleep(10)
    raise RuntimeError("ssh never became reachable")


OPTS: list[str] = ["-i", str(KEY), "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                   "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "LogLevel=ERROR", "-o", "BatchMode=yes"]


def ssh(ip: str, port: str, command: str) -> list[str]:
    """An ssh command line."""
    return ["ssh", *OPTS, "-p", port, f"root@{ip}", command]


def scp(ip: str, port: str, src: pl.Path, dst: str, tries: int = 3) -> None:
    """Copy one file, or the files of one flat folder, to the pod. no `scp -r`: it closed the connection on a pod."""
    sources = [str(src)]
    if src.is_dir():
        run(ssh(ip, port, f"mkdir -p {dst}"), timeout=60)
        sources, dst = sorted(str(p) for p in src.iterdir() if p.is_file()), f"{dst}/"
    for n in range(tries):
        got = run(["scp", *OPTS, "-P", port, *sources, f"root@{ip}:{dst}"], check=False)
        if not got.returncode:
            return
        print(f"scp {src.name} failed ({got.stderr.strip()[-200:]}), try {n + 1} of {tries}")
        time.sleep(10)
    raise RuntimeError(f"scp {src.name} failed {tries} times")


def deadline_command(hard: float, tail_s: int) -> str:
    """Shell that sets the pod's removal time and the time rendering stops."""
    return (f"echo {int(hard)} > /root/hard_deadline.tmp && mv /root/hard_deadline.tmp /root/hard_deadline && "
            f"echo {int(hard - tail_s)} > /root/render_deadline")


def extend(cfg: PodConfig) -> None:
    """Give the running pod the life that `cfg.budget` dollars pay for, counted from its creation."""
    state = json.loads(STATE.read_text())
    hard = state["created"] + cfg.budget / state["price"] * 3600
    run(ssh(state["ip"], state["port"], deadline_command(hard, cfg.tail_s)), timeout=60)
    STATE.write_text(json.dumps(state | dict(hard_deadline=hard), indent=1))
    print(f"pod {state['pod_id']} now lives {(hard - state['created']) / 60:.0f} min (${cfg.budget})")


def up(cfg: PodConfig) -> None:
    """Create the pod, ship token and inputs, clone the pushed commit and start the job detached."""
    sha = run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.strip()
    if sha != run(["git", "-C", str(ROOT), "rev-parse", "origin/main"]).stdout.strip():
        raise RuntimeError("HEAD is not pushed: the pod clones from origin")
    if mine := [p for p in pods() if p["name"] == cfg.name]:
        raise RuntimeError(f"a pod named {cfg.name} already exists: {[p['id'] for p in mine]}")
    STATE.parent.mkdir(parents=True, exist_ok=True)
    pod_id, gpu, price = create(cfg)
    created = time.time()
    hard = int(cfg.budget / price * 3600)
    state = dict(pod_id=pod_id, gpu=gpu, price=price, cloud=cfg.cloud, created=created, hard_deadline=created + hard,
                 git_sha=sha)
    STATE.write_text(json.dumps(state, indent=1))
    print(f"pod {pod_id} {gpu} ${price}/h, hard limit {hard / 60:.0f} min")
    try:
        ip, port = ssh_target(pod_id)
        STATE.write_text(json.dumps(state | dict(ip=ip, port=port), indent=1))
        run(ssh(ip, port, f"git clone -q {cfg.repo} /root/chameleon && git -C /root/chameleon checkout -q {sha} && "
                          "mkdir -p /root/chameleon/runs/qwen_v5/dataset"))
        for name, dst in INPUTS[cfg.milestone]:
            scp(ip, port, ROOT / name, dst)
        scp(ip, port, TOKEN, "/root/.hf_token")
        run(ssh(ip, port, deadline_command(created + hard, cfg.tail_s)), timeout=60)
        # `;` and `setsid -f` with every stream redirected: nothing of the job may hold the ssh channel open
        run(ssh(ip, port, f"chmod 600 /root/.hf_token; export GIT_SHA={sha}; setsid -f bash "
                          f"/root/chameleon/experiments/flowdpo/runpod_{cfg.milestone}.sh > /root/run.log 2>&1 "
                          "< /dev/null"), timeout=60)
        print(f"job started at {sha[:8]} after {time.time() - created:.0f}s")
    except BaseException:
        if state := json.loads(STATE.read_text()):
            if "ip" in state:
                LOG.write_text(run(ssh(state["ip"], state["port"], "cat /root/run.log"), timeout=60, check=False).stdout)
        down()
        raise


def watch(every: float = 45.0) -> None:
    """Print new log lines until the job ends, then remove the pod."""
    state = json.loads(STATE.read_text())
    ip, port, seen, silent = state["ip"], state["port"], 0, 0
    try:
        while time.time() < json.loads(STATE.read_text())["hard_deadline"]:
            got = run(ssh(ip, port, "cat /root/run.log; echo; ls /root/DONE /root/FAILED 2>/dev/null"), timeout=90,
                      check=False)
            if got.returncode not in (0, 2):
                silent += 1
                if not any(p["id"] == state["pod_id"] for p in pods()) or silent > 10:
                    print("pod unreachable or gone")
                    return
            else:
                silent = 0
                LOG.write_text(got.stdout)
                lines = got.stdout.splitlines()
                end = [x for x in lines if x in ("/root/DONE", "/root/FAILED")]
                body = [x for x in lines if x and x not in end]
                print("\n".join(body[seen:]), flush=True)
                seen = len(body)
                if end:
                    print(f"job ended: {end}")
                    return
            time.sleep(every)
        print("hard deadline reached")
    finally:
        down()


def down() -> None:
    """Remove the pod and record how long it lived."""
    state = json.loads(STATE.read_text())
    remove(state["pod_id"])
    if "removed" not in state:
        state |= dict(removed=time.time())
        state["minutes"] = round((state["removed"] - state["created"]) / 60, 1)
        state["cost_estimate"] = round(state["price"] * state["minutes"] / 60, 3)
        STATE.write_text(json.dumps(state, indent=1))
    print(f"lived {state['minutes']} min, about ${state['cost_estimate']}; balance ${balance():.3f}, {len(pods())} pods")


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("up", "watch", "extend", "down"))
    ap.add_argument("--milestone", choices=tuple(INPUTS), default=PodConfig.milestone)
    ap.add_argument("--budget", type=float, default=PodConfig.budget)
    ap.add_argument("--cloud", choices=("COMMUNITY", "SECURE", "ALL"), default=PodConfig.cloud)
    ap.add_argument("--max-price", type=float, default=PodConfig.max_price)
    ap.add_argument("--tail", type=int, default=PodConfig.tail_s, help="seconds kept after the render deadline")
    ap.add_argument("--gpu", action="append", help="gpu type id, repeatable (default: A6000, L40S, A100 PCIe)")
    args = ap.parse_args(argv)
    cfg = PodConfig(budget=args.budget, cloud=args.cloud, max_price=args.max_price, tail_s=args.tail,
                    gpus=tuple(args.gpu or PodConfig.gpus), milestone=args.milestone)
    use_milestone(cfg.milestone)
    {"up": lambda: up(cfg), "watch": watch, "extend": lambda: extend(cfg), "down": down}[args.step]()


if __name__ == "__main__":
    sys.exit(main())
