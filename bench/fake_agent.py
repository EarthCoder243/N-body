#!/usr/bin/env python3
#Fake agent for testing the dashboard without a cluster: replays a recorded fault run as live events,
#serves a synthetic rotating disk as particles, and answers preflight, deploy, stop and wipe as a dry run
#Usage (repo root): python bench/fake_agent.py [events.csv]
import json
import math
import os
import random
import socket
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

FILE = sys.argv[1] if len(sys.argv) > 1 else "bench/results/faults/F1-gpu-run1-events.csv"
PORT = int(os.environ.get("AGENT_PORT", "8700"))

def load():
    rows = []
    for line in open(FILE):
        t, rest = line.rstrip("\n").split(",", 1)
        rows.append((float(t), rest))
    return rows

def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""

ROWS = load()
FIRST = ROWS[0][0]
START = time.time()
HEAD = git_head() or "0000000"
random.seed(23)
DISK = [(random.random() ** 0.5, random.random() * 2 * math.pi) for _ in range(20000)]

def events(since):
    #Recorded events up to now, timestamps shifted so the run appears to start when this script did
    now = time.time()
    out = []
    for t, rest in ROWS:
        shifted = START + (t - FIRST)
        if since < shifted <= now:
            out.append(f"{shifted:.3f},{rest}")
    return out

def status():
    host = socket.gethostname()
    return {"host": host, "time": time.time(),
            "containers": ["nbody_worker-cpu.1 Up (fake)", "nbody_supervisor.1 Up (fake)"],
            "nodes": [f"{host} Ready Leader"],
            "supervisor_here": True}

def preflight():
    #Plays a GPU manager node: on the desktop column, Labels fails and F6 sudo warns, to show both states
    return {"host": socket.gethostname(), "time": time.time(), "docker": "29.1.0 (fake)", "swarm": "active true",
            "labels": {"compute": "gpu", "infra": "true"}, "images": [f"nbody-cpu:{HEAD}", f"nbody-gpu:{HEAD}"],
            "secrets": ["mpi_ssh_key", "mpi_ssh_pub"], "gpu": "GPU 0: NVIDIA GeForce RTX 5060 Laptop GPU (fake)",
            "vpn": [], "stack": True, "burner": False, "head": HEAD, "sudo_f6": False}

def particles():
    #Synthetic rotating disk at the newest replayed progress step, rounded down to a checkpoint
    now = time.time()
    step = 0
    for t, rest in ROWS:
        if START + (t - FIRST) > now:
            break
        if rest.startswith("progress,"):
            step = int(rest.rsplit("=", 1)[1])
    step = step // 100 * 100
    pts = [(r, a + step * 0.002 / (r + 0.1)) for r, a in DISK]
    return {"step": step, "n": 100000, "stride": 5, "file": f"ckpt-{step:012d}.bin (fake)",
            "x": [int(1000 * r * math.cos(a)) for r, a in pts],
            "y": [int(1000 * r * math.sin(a)) for r, a in pts]}

class Handler(BaseHTTPRequestHandler):
    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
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
        else:
            self.send_error(404)

    def do_POST(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/fault":
            self.reply(f"dry run: would run faults.sh {query['f'][0]} {query.get('run', ['1'])[0]}\n")
        elif url.path == "/deploy":
            b = self.body()
            self.reply(f"dry run: would run deploy/up.sh with HOSTNET=1 TAG={b['tag']} MIN_WORKERS={b['min']} "
                       f"MANAGER_IPS={b['managers']} RANK0_NODE={b.get('rank0', '')} JOB_ARGS='{b['args']}'\n")
        elif url.path == "/stop":
            self.reply("dry run: would run docker stack rm nbody\n")
        elif url.path == "/wipe":
            self.reply("dry run: would remove volume nbody_ckpt\n")
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass

if __name__ == "__main__":
    print(f"Replaying {FILE} ({len(ROWS)} events, {ROWS[-1][0] - FIRST:.0f} s)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
