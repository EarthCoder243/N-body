#!/usr/bin/env python3
#Fault agent: runs in WSL on every node, injects faults on this node and reports local state
#Usage (repo root): NBODY_TOKEN=<secret> python3 bench/agent.py
import json
import os
import socket
import struct
import subprocess
import sys
import time
from array import array
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

PORT = int(os.environ.get("AGENT_PORT", "8700"))
TOKEN = os.environ.get("NBODY_TOKEN", "")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAULTS = os.path.join(ROOT, "bench", "faults.sh")
UP = os.path.join(ROOT, "deploy", "up.sh")
CKPT_DIR = "/var/lib/nbody/ckpt"
EVENTS = CKPT_DIR + "/supervisor-events.csv"
SAMPLE = 20000 #Particles sent to the dashboard
VPN_PREFIXES = ("nordlynx", "wg", "tun", "tailscale")
cache = {"key": None, "data": None}

def run(cmd, timeout=10):
    #Runs a shell command, returns its output ("timed out" on timeout)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return "timed out\n"

def run_rc(cmd, timeout=10):
    #Runs a shell command, returns its exit code (-1 on timeout)
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        return -1

def later(cmd, delay=1.0):
    #Runs a command after the reply has gone out, for faults that kill this agent
    subprocess.Popen(f"sleep {delay}; {cmd}", shell=True, start_new_session=True)

def inject(fault, run_no):
    sh = f"sh {FAULTS}"
    if fault == "F1": #Kills the first nbody_worker container on this node
        return run(f"{sh} F1 {run_no}")
    if fault == "F4":
        return run(f"{sh} F4 {run_no}")
    if fault == "F4-stop":
        return run("docker stop nbody-burner", 30)
    if fault in ("F2", "F5"): #Records the time, then shuts WSL down (takes this agent with it)
        out = run(f"{sh} {fault} {run_no}")
        later("wsl.exe --shutdown")
        return out + "wsl --shutdown in 1 s\n"
    if fault == "F6": #Needs NOPASSWD sudo for systemctl
        return run(f"{sh} F6 {run_no}", 30)
    if fault == "F6-restore":
        return run("sudo systemctl start docker docker.socket", 30)
    return f"unknown fault {fault}\n"

def supervisor():
    return run("docker ps -q -f name=nbody_supervisor").strip()

def status():
    start = time.time()
    st = {
        "host": socket.gethostname(),
        "containers": run("docker ps --format '{{.Names}} {{.Status}}' -f name=nbody").splitlines(),
        "nodes": run("docker node ls --format '{{.Hostname}} {{.Status}} {{.ManagerStatus}}'", 5).splitlines(),
        "supervisor_here": bool(supervisor()),
    }
    st["time"] = (start + time.time()) / 2
    return st

def runlog():
    #Supervisor events, supervisor log and node list, for saving a fault run (supervisor's node only)
    sup = supervisor()
    return {
        "events": run(f"docker exec {sup} cat {EVENTS}", 30) if sup else "",
        "log": run("docker service logs nbody_supervisor 2>&1", 60),
        "nodes": run("docker node ls", 10),
    }

def events(since):
    #New supervisor events, only on the node running the supervisor
    sup = supervisor()
    if not sup:
        return []
    out = []
    for line in run(f"docker exec {sup} tail -n 400 {EVENTS}").splitlines():
        try:
            if float(line.split(",", 1)[0]) > since:
                out.append(line)
        except ValueError:
            pass
    return out

def preflight():
    #Raw facts about this node; the dashboard decides what each node is expected to have
    docker = run("docker info --format '{{.ServerVersion}}' 2>/dev/null").strip()
    try:
        labels = json.loads(run("docker node inspect self --format '{{json .Spec.Labels}}' 2>/dev/null") or "{}") or {}
    except ValueError:
        labels = {}
    links = []
    for line in run("ip -o link show").splitlines():
        parts = line.split(":")
        if len(parts) >= 3:
            links.append(parts[1].strip().split("@")[0])
    gpu = run("(command -v nvidia-smi >/dev/null && nvidia-smi -L) || /usr/lib/wsl/lib/nvidia-smi -L 2>/dev/null").strip()
    return {
        "host": socket.gethostname(),
        "time": time.time(),
        "docker": docker if docker and "error" not in docker.lower() else "",
        "swarm": run("docker info --format '{{.Swarm.LocalNodeState}} {{.Swarm.ControlAvailable}}' 2>/dev/null").strip(),
        "labels": labels,
        "images": run("docker images --format '{{.Repository}}:{{.Tag}}' 2>/dev/null").split(),
        "secrets": run("docker secret ls --format '{{.Name}}' 2>/dev/null").split(),
        "gpu": gpu.splitlines()[0] if gpu.startswith("GPU") else "",
        "vpn": [n for n in links if n.lower().startswith(VPN_PREFIXES)],
        "stack": "nbody" in run("docker stack ls --format '{{.Name}}' 2>/dev/null").split(),
        "burner": bool(run("docker ps -q -f name=nbody-burner").strip()),
        "head": run(f"git -C '{ROOT}' rev-parse --short HEAD 2>/dev/null").strip(),
        "sudo_f6": run_rc("sudo -n -l /usr/bin/systemctl stop docker docker.socket") == 0,
    }

def deploy(body):
    #Runs deploy/up.sh with the host-network stack; values go in the environment, never into a shell line
    env = dict(os.environ, HOSTNET="1", MANAGER_IPS=body["managers"], LAN_SUBNET=body["subnet"],
               MIN_WORKERS=str(int(body["min"])), JOB_ARGS=body["args"], TAG=body["tag"],
               RANK0_NODE=body.get("rank0", ""))
    try:
        r = subprocess.run(["sh", UP], env=env, capture_output=True, text=True, timeout=120)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return "up.sh timed out\n"

def stop():
    return run("docker stack rm nbody 2>&1", 60)

def wipe():
    #Waits for this node's nbody containers to go, then removes the checkpoint volume
    for _ in range(60):
        if not run("docker ps -aq -f name=nbody_").strip():
            break
        time.sleep(1)
    else:
        return "nbody containers still present after 60 s, volume kept\n"
    out = run("docker volume rm nbody_ckpt 2>&1", 30)
    if "No such volume" in out:
        return "no checkpoint volume (already clean)\n"
    if out.strip() == "nbody_ckpt":
        return "checkpoint volume removed\n"
    return out

def newest_checkpoint():
    #Newest checkpoint in any nbody container on this node -> (container, path)
    best_c, best_path = None, None
    for c in run("docker ps -q -f name=nbody_").split():
        path = run(f"docker exec {c} sh -c 'ls {CKPT_DIR}/ckpt-*.bin 2>/dev/null | tail -n 1'").strip()
        if path.endswith(".bin") and (best_path is None or os.path.basename(path) > os.path.basename(best_path)):
            best_c, best_path = c, path
    return best_c, best_path

def particles():
    #Downsampled x, y of the newest checkpoint, scaled to -1000..1000
    c, path = newest_checkpoint()
    if not path:
        return {"step": None}
    if cache["key"] == (c, path):
        return cache["data"]
    raw = subprocess.run(["docker", "exec", c, "cat", path], capture_output=True, timeout=20).stdout
    if len(raw) < 48:
        return {"step": None}
    magic, version, n, step, seed, dt, eps2, g, reserved = struct.unpack_from("<4sIQQQfffI", raw, 0)
    if magic != b"NBCK" or len(raw) < 48 + 32 * n + 4:
        return {"step": None}
    pos = array("f")
    pos.frombytes(raw[48:48 + 16 * n]) #x, y, z, mass per particle
    stride = max(1, n // SAMPLE)
    xs = pos[0::4][::stride]
    ys = pos[1::4][::stride]
    radii = sorted(max(abs(x), abs(y)) for x, y in zip(xs, ys))
    r = radii[int(len(radii) * 0.98)] or 1.0 #Fit 98% of particles in view
    clamp = lambda v: int(max(-1000, min(1000, v / r * 1000)))
    data = {"step": step, "n": n, "stride": stride, "file": os.path.basename(path),
            "x": [clamp(x) for x in xs], "y": [clamp(y) for y in ys]}
    cache["key"] = (c, path)
    cache["data"] = data
    return data

class Handler(BaseHTTPRequestHandler):
    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        if self.headers.get("X-Token") != TOKEN:
            self.send_error(403)
            return False
        return True

    def body(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        if not self.allowed():
            return
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/status":
            self.reply(status())
        elif url.path == "/events":
            self.reply(events(float(query.get("since", ["0"])[0])))
        elif url.path == "/particles":
            self.reply(particles())
        elif url.path == "/preflight":
            self.reply(preflight())
        elif url.path == "/runlog":
            self.reply(runlog())
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.allowed():
            return
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/fault":
            self.reply(inject(query["f"][0], query.get("run", ["1"])[0]))
        elif url.path == "/deploy":
            self.reply(deploy(self.body()))
        elif url.path == "/stop":
            self.reply(stop())
        elif url.path == "/wipe":
            self.reply(wipe())
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass

if __name__ == "__main__":
    if not TOKEN:
        sys.exit("Set NBODY_TOKEN: this agent runs fault commands, it must not be open")
    print(f"Agent on {socket.gethostname()}:{PORT}")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
