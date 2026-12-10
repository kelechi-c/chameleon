"""Build the m1 set on one runpod community gpu: create, ship the inputs, start runpod_m1.sh, watch, remove.

    python experiments/flowdpo/runpod_runner.py up      # create the pod and start the job
    python experiments/flowdpo/runpod_runner.py watch   # follow the log, remove the pod when done, failed or late
    python experiments/flowdpo/runpod_runner.py down    # remove the pod now

the pod clones the public repo at a pushed commit. the hf token is copied over ssh as a file, never as pod env.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import json
import pathlib as pl
import subprocess
import sys
import time

HERE = pl.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STATE = HERE / "out/m1/pod.json"
LOG = HERE / "out/m1/run.log"
TOKEN = pl.Path.home() / ".cache/huggingface/token"
KEY = pl.Path.home() / ".runpod/ssh/runpodctl-ssh-key"
INPUTS: tuple[str, ...] = ("runs/qwen_v5/dataset/manifest.json", "runs/qwen_v5/dataset/captions.json",
                           "runs/qwen_v5/gates.json")


@dc.dataclass(frozen=True)
class PodConfig:
    """What to rent and for how long."""

    gpus: tuple[str, ...] = ("NVIDIA RTX A6000", "NVIDIA L40S", "NVIDIA A100 80GB PCIe")
    image: str = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
    repo: str = "https://github.com/kelechi-c/chameleon.git"
    disk_gb: int = 150
    budget: float = 0.80  # dollars for the whole pod life
    tail_s: int = 900  # kept after the render deadline for scoring, curation and upload
    name: str = "chameleon-flowdpo-m1"


def run(cmd: list[str], timeout: float = 600, check: bool = True) -> subprocess.CompletedProcess:
    """A captured command; its output is never printed unless the caller does."""
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and done.returncode:
        raise RuntimeError(f"{cmd[0]} {cmd[1]} failed: {(done.stderr or done.stdout)[-600:]}")
    return done


def find(value: object, key: str) -> object:
    """The first non-empty `key` anywhere in a runpodctl json answer."""
    if isinstance(value, dict):
        if value.get(key):
            return value[key]
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            if (got := find(item, key)) is not None:
                return got
    return None


def pods() -> list[dict]:
    """Running and stopped pods."""
    return json.loads(run(["runpodctl", "pod", "list", "--all"]).stdout or "[]")


def remove(pod_id: str) -> None:
    """Delete the pod and make sure it is gone."""
    for _ in range(5):
        run(["runpodctl", "pod", "delete", pod_id], check=False)
        if not any(p.get("id") == pod_id for p in pods()):
            print(f"pod {pod_id} removed")
            return
        time.sleep(10)
    raise RuntimeError(f"pod {pod_id} is still listed: remove it by hand")


def create(cfg: PodConfig) -> tuple[str, str, float]:
    """The first gpu type that provisions: (pod id, gpu, dollars per hour)."""
    for gpu in cfg.gpus:
        done = run(["runpodctl", "pod", "create", "--name", cfg.name, "--image", cfg.image, "--gpu-id", gpu,
                    "--cloud-type", "COMMUNITY", "--public-ip", "--ports", "22/tcp", "--min-cuda-version", "12.8",
                    "--container-disk-in-gb", str(cfg.disk_gb)], check=False)
        if done.returncode:
            print(f"{gpu}: not provisioned: {(done.stderr or done.stdout).strip()[:200]}")
            continue
        got = json.loads(done.stdout)
        pod_id, price = str(find(got, "id")), find(got, "costPerHr")
        if price is None:
            price = find(json.loads(run(["runpodctl", "pod", "get", pod_id]).stdout), "costPerHr")
        return pod_id, gpu, float(price)
    raise RuntimeError("no gpu type could be provisioned")


def ssh_target(pod_id: str, timeout: float = 600) -> tuple[str, str]:
    """(ip, port) once ssh answers."""
    end = time.time() + timeout
    while time.time() < end:
        got = json.loads(run(["runpodctl", "ssh", "info", pod_id], check=False).stdout or "{}")
        ip, port = find(got, "ip"), find(got, "port")
        if ip and port and run(ssh(str(ip), str(port), "true"), timeout=40, check=False).returncode == 0:
            return str(ip), str(port)
        time.sleep(10)
    raise RuntimeError("ssh never became reachable")


OPTS: list[str] = ["-i", str(KEY), "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                   "-o", "ConnectTimeout=20", "-o", "LogLevel=ERROR", "-o", "BatchMode=yes"]


def ssh(ip: str, port: str, command: str) -> list[str]:
    """An ssh command line."""
    return ["ssh", *OPTS, "-p", port, f"root@{ip}", command]


def scp(ip: str, port: str, src: pl.Path, dst: str) -> None:
    """Copy one file to the pod."""
    run(["scp", *OPTS, "-P", port, str(src), f"root@{ip}:{dst}"])


def up(cfg: PodConfig) -> None:
    """Create the pod, ship token and inputs, clone the pushed commit and start the job detached."""
    sha = run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.strip()
    if sha != run(["git", "-C", str(ROOT), "rev-parse", "origin/main"]).stdout.strip():
        raise RuntimeError("HEAD is not pushed: the pod clones from origin")
    if mine := [p for p in pods() if p.get("name") == cfg.name]:
        raise RuntimeError(f"a pod named {cfg.name} already exists: {[p['id'] for p in mine]}")
    STATE.parent.mkdir(parents=True, exist_ok=True)
    pod_id, gpu, price = create(cfg)
    created = time.time()
    hard = int(cfg.budget / price * 3600)
    state = dict(pod_id=pod_id, gpu=gpu, price=price, created=created, hard_deadline=created + hard, git_sha=sha)
    STATE.write_text(json.dumps(state, indent=1))
    print(f"pod {pod_id} {gpu} ${price}/h, hard limit {hard / 60:.0f} min")
    try:
        ip, port = ssh_target(pod_id)
        STATE.write_text(json.dumps(state | dict(ip=ip, port=port), indent=1))
        run(ssh(ip, port, f"git clone -q {cfg.repo} /root/chameleon && git -C /root/chameleon checkout -q {sha} && "
                          "mkdir -p /root/chameleon/runs/qwen_v5/dataset"))
        for name in INPUTS:
            scp(ip, port, ROOT / name, f"/root/chameleon/{name}")
        scp(ip, port, TOKEN, "/root/.hf_token")
        left = int(created + hard - time.time())
        env = f"GIT_SHA={sha} HARD_SECONDS={left} RENDER_DEADLINE={int(created + hard - cfg.tail_s)}"
        run(ssh(ip, port, f"chmod 600 /root/.hf_token && {env} setsid nohup bash "
                          "/root/chameleon/experiments/flowdpo/runpod_m1.sh > /root/run.log 2>&1 < /dev/null &"))
        print(f"job started at {sha[:8]} after {time.time() - created:.0f}s")
    except BaseException:
        remove(pod_id)
        raise


def watch(every: float = 45.0) -> None:
    """Print new log lines until the job ends, then remove the pod."""
    state = json.loads(STATE.read_text())
    ip, port, seen, silent = state["ip"], state["port"], 0, 0
    try:
        while time.time() < state["hard_deadline"]:
            got = run(ssh(ip, port, "cat /root/run.log; echo; ls /root/DONE /root/FAILED 2>/dev/null"), timeout=90,
                      check=False)
            if got.returncode not in (0, 2):
                silent += 1
                if not any(p.get("id") == state["pod_id"] for p in pods()) or silent > 10:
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
    print(f"lived {state['minutes']} min, about ${state['cost_estimate']}")


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("up", "watch", "down"))
    ap.add_argument("--budget", type=float, default=PodConfig.budget)
    args = ap.parse_args(argv)
    {"up": lambda: up(PodConfig(budget=args.budget)), "watch": watch, "down": down}[args.step]()


if __name__ == "__main__":
    sys.exit(main())
