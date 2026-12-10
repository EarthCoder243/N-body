#!/usr/bin/env python3
#Cluster dashboard: preflight checks, job controls, job state, nodes, events, particles, and fault buttons
#Usage (repo root): NBODY_TOKEN=<secret> python3 bench/dashboard.py, then open http://localhost:8800
import json
import os
import subprocess
import threading
import time
import re

import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

TOKEN = os.environ.get("NBODY_TOKEN", "")
AGENTS = dict(p.split("=") for p in os.environ.get(
    "AGENTS", "desktop=192.168.73.10,5060=192.168.73.11,3050=192.168.73.12").split(","))
AGENT_PORT = int(os.environ.get("AGENT_PORT", "8700"))
PORT = int(os.environ.get("DASHBOARD_PORT", "8800"))
MANAGER_IPS = os.environ.get("MANAGER_IPS", ",".join(dict.fromkeys(AGENTS.values())))
SUBNET = os.environ.get("LAN_SUBNET", "192.168.73.0/24")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESSION = os.environ.get("SESSION", time.strftime("%m%d")) #Results folder for this session: bench/results/<SESSION>/faults

#What each node should have; a node not listed here gets only the common checks
EXPECT = {
    "desktop": {"labels": {"compute": "cpu"}, "image": "nbody-cpu", "gpu": False, "f6": True},
    "5060": {"labels": {"compute": "gpu", "infra": "true"}, "image": "nbody-gpu", "gpu": True, "f6": False},
    "3050": {"labels": {"compute": "gpu"}, "image": "nbody-gpu", "gpu": True, "f6": True},
}
CLOCK_WARN = 0.1 #Seconds of offset from the supervisor's node before the clock check warns

state = {"agents": {}, "events": [], "last_event": 0.0, "f6_node": None}
offsets = {} #Agent name -> recent clock offset samples (agent minus dashboard, seconds)
lock = threading.Lock()

def git_head():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""

HEAD = git_head()

def call(ip, path, method="GET", timeout=1.5, body=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"X-Token": TOKEN, "Content-Type": "application/json"}
    req = urllib.request.Request(f"http://{ip}:{AGENT_PORT}{path}", data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def each_agent(path, method="GET", timeout=30, body=None):
    #Calls path on every agent at once -> {name: reply, or None if it failed}
    out = {}
    def one(name, ip):
        try:
            out[name] = call(ip, path, method, timeout, body)
        except Exception:
            out[name] = None
    threads = [threading.Thread(target=one, args=(n, ip)) for n, ip in AGENTS.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out

def poll():
    #Every second: status and clock offset from each agent, new events from the one running the supervisor
    while True:
        for name, ip in AGENTS.items():
            try:
                t0 = time.time()
                st = call(ip, "/status", timeout=4)
                t1 = time.time()
                samples = offsets.setdefault(name, [])
                samples.append(st["time"] - (t0 + t1) / 2)
                del samples[:-15]
                st["offset"] = sorted(samples)[len(samples) // 2] #Median of the last 15
                st["rtt"] = t1 - t0
                st["up"] = True
            except Exception:
                st = {"up": False}
            with lock:
                state["agents"][name] = st
            if st.get("supervisor_here"):
                try:
                    new = call(ip, f"/events?since={state['last_event']}")
                    with lock:
                        state["events"] = (state["events"] + new)[-3000:]
                        if new:
                            state["last_event"] = float(new[-1].split(",", 1)[0])
                except Exception:
                    pass
        time.sleep(1)

def leader(agents):
    #Agent whose host is the current Raft leader
    for a in agents.values():
        for line in a.get("nodes", []):
            parts = line.split()
            if "Leader" in parts[1:]:
                return next((n for n, b in agents.items() if b.get("host") == parts[0]), None)
    return None

def manager_agent():
    #Agent to run stack commands on: the 5060 if it answers, else any agent that does
    with lock:
        agents = dict(state["agents"])
    order = (["5060"] if "5060" in AGENTS else []) + [n for n in AGENTS if n != "5060"]
    return next((n for n in order if agents.get(n, {}).get("up")), None)

def target(fault):
    #Button -> (agent, fault name for faults.sh)
    with lock:
        agents = dict(state["agents"])
    if fault == "F1-GPU":
        return "3050", "F1"
    if fault == "F1-CPU":
        return "desktop", "F1"
    if fault == "F2":
        return "3050", "F2"
    if fault in ("F4", "F4-stop"):
        return "desktop", fault
    if fault == "F5":
        return next((n for n, a in agents.items() if a.get("supervisor_here")), "5060"), "F5"
    if fault == "F6":
        name = leader(agents)
        with lock:
            state["f6_node"] = name
        return name, "F6"
    if fault == "F6-restore":
        return state["f6_node"], "F6-restore"
    return None, None

def particles():
    #Newest checkpoint, from the supervisor's node first, else any node that answers
    with lock:
        agents = sorted(state["agents"].items(), key=lambda kv: not kv[1].get("supervisor_here"))
    for name, a in agents:
        if not a.get("up"):
            continue
        try:
            data = call(AGENTS[name], "/particles", timeout=20)
            if data.get("step") is not None:
                data["node"] = name
                return data
        except Exception:
            pass
    return {"step": None}

def evaluate(facts, tag):
    #Turns each node's raw facts into ok / warn / fail / na cells, one row per check
    rows = {}
    def put(check, node, status, detail):
        rows.setdefault(check, {})[node] = [status, detail]
    with lock:
        agents = dict(state["agents"])
    sup = next((n for n, a in agents.items() if a.get("supervisor_here")), "5060" if "5060" in AGENTS else None)
    ref = agents.get(sup, {}).get("offset") or 0.0
    for node in AGENTS:
        f = facts.get(node)
        exp = EXPECT.get(node, {})
        if not f:
            put("Agent", node, "fail", "unreachable")
            continue
        put("Agent", node, "ok", f["host"])
        put("Docker", node, "ok" if f["docker"] else "fail", f["docker"] or "daemon not running")
        put("Swarm", node, "ok" if f["swarm"] == "active true" else "fail",
            "manager" if f["swarm"] == "active true" else (f["swarm"] or "not in a swarm"))
        want = exp.get("labels", {})
        missing = {k: v for k, v in want.items() if f["labels"].get(k) != v}
        put("Labels", node, "fail" if missing else "ok",
            ("missing " if missing else "") + ", ".join(f"{k}={v}" for k, v in (missing or want).items()) or "none expected")
        image = f"{exp.get('image', 'nbody-cpu')}:{tag}"
        nbody = [i for i in f["images"] if i.startswith("nbody-")]
        put("Image", node, "ok" if image in f["images"] else "fail",
            image if image in f["images"] else f"no {image}; have {', '.join(nbody) or 'none'}")
        put("Repo commit", node, "ok" if f["head"] == tag else "warn", f["head"] or "no repo")
        have = {"mpi_ssh_key", "mpi_ssh_pub"} & set(f["secrets"])
        put("Secrets", node, "ok" if len(have) == 2 else "fail", "both present" if len(have) == 2 else "missing mpi_ssh_key/pub")
        if exp.get("gpu"):
            put("GPU", node, "ok" if f["gpu"] else "fail", f["gpu"] or "nvidia-smi sees no GPU")
        else:
            put("GPU", node, "na", "not needed")
        put("VPN", node, "warn" if f["vpn"] else "ok", ", ".join(f["vpn"]) or "none")
        left = (["nbody stack running"] if f["stack"] else []) + (["burner running"] if f["burner"] else [])
        put("Leftovers", node, "warn" if left else "ok", ", ".join(left) or "clean")
        if exp.get("f6"):
            put("F6 sudo", node, "ok" if f["sudo_f6"] else "warn",
                "NOPASSWD set" if f["sudo_f6"] else "systemctl needs a password")
        else:
            put("F6 sudo", node, "na", "not an F6 target")
        off = agents.get(node, {}).get("offset")
        if off is None:
            put("Clock", node, "warn", "not measured yet")
        elif node == sup:
            put("Clock", node, "ok", "reference (supervisor's node)")
        else:
            rel = off - ref
            hint = f"; CLOCK_OFFSET['{node}'] = {-rel:.2f}" if abs(rel) >= 0.02 else ""
            put("Clock", node, "ok" if abs(rel) < CLOCK_WARN else "warn", f"{rel:+.3f} s vs {sup}{hint}")
    return {"tag": tag, "nodes": list(AGENTS), "rows": [{"check": k, "cells": v} for k, v in rows.items()]}

def deploy(body):
    name = manager_agent()
    if not name:
        return "no reachable agent to deploy from"
    payload = {"args": body.get("args", ""), "min": int(body.get("min", 3)), "tag": body.get("tag") or HEAD,
               "rank0": body.get("rank0", ""), "managers": MANAGER_IPS, "subnet": SUBNET}
    try:
        out = call(AGENTS[name], "/deploy", "POST", 150, payload)
    except Exception as e:
        return f"deploy via {name} failed ({e})"
    with lock:
        state["events"] = [] #New run, new event history
        state["f6_node"] = None
    return f"deploy via {name}:\n{out.strip()}"

def stop():
    #Removes the stack on a manager, then wipes the checkpoint volume on every node
    lines = []
    name = manager_agent()
    if name:
        try:
            lines.append(f"{name}: " + call(AGENTS[name], "/stop", "POST", 60).strip())
        except Exception as e:
            lines.append(f"{name}: stack rm failed ({e})")
    for n, out in each_agent("/wipe", "POST", 90).items():
        lines.append(f"{n}: " + (out.strip() if out else "agent unreachable"))
    return "\n".join(lines)

def save_run(name):
    #Saves the supervisor's events, its log and the node list as bench/results/<SESSION>/faults/<name>*
    if not re.fullmatch(r"[\w.-]+", name):
        return f"bad run name '{name}'"
    with lock:
        agents = dict(state["agents"])
    sup = next((n for n, a in agents.items() if a.get("supervisor_here")), None)
    if not sup:
        return "no supervisor running: deploy first, or wait for it to come back after F5"
    folder = os.path.join(ROOT, "bench", "results", SESSION, "faults")
    files = {f"{name}-events.csv": "events", f"{name}.log": "log", f"{name}-nodes.txt": "nodes"}
    if any(os.path.exists(os.path.join(folder, f)) for f in files):
        return f"{name} is already saved in bench/results/{SESSION}/faults: change the name"
    try:
        data = call(AGENTS[sup], "/runlog", timeout=90)
    except Exception as e:
        return f"reading the run from {sup} failed ({e})"
    if not data["events"].strip():
        return f"{sup} returned no events: nothing saved"
    os.makedirs(folder, exist_ok=True)
    for f, key in files.items():
        with open(os.path.join(folder, f), "w", newline="\n") as out:
            out.write(data[key])
    events = data["events"].count("\n")
    lines = data["log"].count("\n")
    return f"saved {name} from {sup} to bench/results/{SESSION}/faults ({events} events, {lines} log lines)"

class Handler(BaseHTTPRequestHandler):
    def reply(self, body, kind="application/json"):
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/":
            self.reply(PAGE, "text/html")
        elif url.path == "/api/state":
            with lock:
                self.reply(json.dumps(state))
        elif url.path == "/api/particles":
            self.reply(json.dumps(particles()))
        elif url.path == "/api/config":
            self.reply(json.dumps({"tag": HEAD, "managers": MANAGER_IPS, "subnet": SUBNET}))
        elif url.path == "/api/preflight":
            tag = query.get("tag", [""])[0] or HEAD
            self.reply(json.dumps(evaluate(each_agent("/preflight", "GET", 30), tag)))
        else:
            self.send_error(404)

    def do_POST(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/api/deploy":
            return self.reply(json.dumps(deploy(self.body())))
        if url.path == "/api/stop":
            return self.reply(json.dumps(stop()))
        if url.path == "/api/save":
            return self.reply(json.dumps(save_run(query.get("name", [""])[0])))
        if url.path != "/api/fault":
            return self.send_error(404)
        fault = query.get("id", [""])[0]
        run_no = query.get("run", ["1"])[0]
        name, agent_fault = target(fault)
        if not name:
            return self.reply(json.dumps(f"{fault}: no target node found"))
        try:
            out = call(AGENTS[name], f"/fault?f={agent_fault}&run={run_no}", "POST", 40)
        except Exception as e:
            out = f"agent unreachable ({e})"
        self.reply(json.dumps(f"{fault} on {name}: {out}"))

    def log_message(self, *args):
        pass

PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>N-body Swarm</title>
<style>
*{box-sizing:border-box}
body{margin:0;padding:14px;background:#0f1218;color:#d7dce4;font:13px system-ui,sans-serif}
.wrap{max-width:1400px;margin:auto;display:grid;gap:12px;grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
.full{grid-column:1/-1}
.card{background:#171b23;border:1px solid #262c38;border-radius:10px;padding:12px 14px;min-width:0}
h2,details.card>summary{display:flex;justify-content:space-between;align-items:center;gap:8px;margin:0 0 10px;
   font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:#8a93a3;font-weight:600}
h2 small,summary small{text-transform:none;letter-spacing:0;font-weight:400}
details.card>summary{cursor:pointer;list-style:none;justify-content:flex-start;margin:0}
details.card>summary::-webkit-details-marker{display:none}
details.card>summary::before{content:'\25B8'}
details[open].card>summary::before{content:'\25BE'}
details[open].card>summary{margin-bottom:10px}
.muted{color:#8a93a3}
.tiles{display:flex;gap:10px;flex-wrap:wrap}
.tile{flex:1;min-width:120px;background:#1d222c;border-radius:8px;padding:8px 12px}
.tile .l{font-size:11px;color:#8a93a3}
.tile .v{font-size:20px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tile .v small{font-size:12px;font-weight:400;color:#8a93a3}
.ok{color:#3ecf8e}.bad{color:#ef5b5b}.done{color:#8a93a3}.warnc{color:#f0b429}
.node{display:flex;flex-wrap:wrap;align-items:center;gap:6px;background:#1d222c;border-left:3px solid #3ecf8e;
      border-radius:8px;padding:8px 10px;margin-bottom:8px}
.node.down{border-left-color:#ef5b5b;opacity:.7}
.node .cs{width:100%;font:12px ui-monospace,monospace;color:#8a93a3;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#3ecf8e;flex:none}
.node.down .dot{background:#ef5b5b}
.tag{font-size:11px;padding:1px 7px;border-radius:10px;background:#262c38;color:#b8c0cc}
.tag.lead{background:#1f3b2e;color:#3ecf8e}.tag.sup{background:#1e2f4d;color:#7fb0ff}.tag.warn{background:#4a3818;color:#f0b429}
#sky{display:block;width:100%;max-width:340px;aspect-ratio:1;margin:0 auto;background:#0b1020;border-radius:8px}
.legend{text-align:center;margin-top:6px;font-size:12px}
#chart{display:block;width:100%;height:220px}
#events{height:220px;overflow:auto;font:12px ui-monospace,monospace}
.ev{display:flex;align-items:center;gap:8px;padding:2px 0;white-space:nowrap}
.ev .t{color:#5c6678}
.chip{font:11px system-ui;padding:2px 8px;border-radius:10px;border:1px solid #262c38;background:none;color:#8a93a3;cursor:pointer}
.chip.on{background:#262c38;color:#d7dce4}
input,select{background:#1d222c;color:#d7dce4;border:1px solid #262c38;border-radius:6px;padding:5px 7px;font:12px system-ui}
.ctrl{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:10px 0}
.ctrl:first-child{margin-top:0}
button.act,button.danger{font:12px system-ui;padding:6px 12px;border-radius:6px;cursor:pointer}
button.act{border:1px solid #2e3a4d;background:#1a2230;color:#a9c4ef}
button.danger{border:1px solid #5a2a2a;background:#2a1a1d;color:#f3a5a5}
button.act:hover,button.danger:hover{filter:brightness(1.3)}
#pf{border-collapse:collapse;width:100%;font-size:12px;table-layout:fixed}
#pf th{text-align:left;color:#8a93a3;font-weight:600;padding:4px 8px;border-bottom:1px solid #262c38}
#pf th:first-child{width:110px}
#pf td{padding:3px 8px;border-bottom:1px solid #1d222c;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#pf .ic{display:inline-block;width:14px;font-weight:700}
#pf td.ok .ic{color:#3ecf8e}#pf td.warn .ic{color:#f0b429}#pf td.fail .ic{color:#ef5b5b}#pf td.na{color:#5c6678}
#pf td.fail{color:#f3a5a5}
.faults{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.faults button{font:12px system-ui;padding:6px 10px;border-radius:6px;border:1px solid #5a2a2a;background:#2a1a1d;color:#f3a5a5;cursor:pointer}
.faults button.safe{border-color:#2e3a4d;background:#1a2230;color:#a9c4ef}
.faults button:hover{filter:brightness(1.3)}
.faults input{width:48px}
#log,#slog{margin-top:8px;max-height:90px;overflow:auto;font:12px ui-monospace,monospace;color:#8a93a3;white-space:pre-wrap}
</style></head><body><div class="wrap">

<details class="card full" open>
  <summary>Cluster setup <small id="pfsum" class="muted">preflight not run yet</small></summary>
  <div class="ctrl">
    <button class="act" onclick="preflight()">Run preflight</button>
    <span class="muted">Image tag</span><input id="tag" size="9">
  </div>
  <table id="pf"></table>
  <div class="ctrl">
    <span class="muted">Preset</span>
    <select id="preset" onchange="applyPreset()"></select>
    <span class="muted">JOB_ARGS</span><input id="args" style="flex:1;min-width:320px">
    <span class="muted">Ranks</span><input id="min" type="number" value="3" style="width:48px">
    <span class="muted">Rank 0 node</span><input id="rank0" placeholder="any" size="12">
    <button class="act" onclick="deploy()">Deploy</button>
    <button class="danger" onclick="stopWipe()">Stop &amp; wipe</button>
  </div>
  <div id="slog"></div>
</details>

<div class="card full"><h2>Job</h2><div class="tiles" id="job"></div></div>

<div class="card"><h2>Nodes <small id="cluster" class="muted"></small></h2><div id="nodes"></div></div>

<div class="card"><h2>Particles <small id="pinfo" class="muted">waiting for a checkpoint</small></h2>
  <canvas id="sky" width="680" height="680"></canvas>
  <div class="legend"><span style="color:#e8962c">&#9632;</span> rank 0's slice &nbsp; <span style="color:#6fa8ff">&#9632;</span> other ranks</div>
</div>

<div class="card"><h2>Step time <small class="muted">last 3 min · red = stalled</small></h2><canvas id="chart"></canvas></div>

<div class="card"><h2>Events
  <span><button class="chip on" data-f="recovery" onclick="setFilter('recovery')">Recovery</button>
        <button class="chip" data-f="rebalance" onclick="setFilter('rebalance')">Rebalances</button>
        <button class="chip" data-f="all" onclick="setFilter('all')">All</button></span></h2>
  <div id="events"></div></div>

<div class="card full"><h2>Inject fault</h2>
  <div class="faults">
    <span class="muted">Run</span><input id="run" type="number" value="1">
    <button onclick="fault('F1-GPU')">F1-GPU kill 3050 worker</button>
    <button onclick="fault('F1-CPU')">F1-CPU kill desktop worker</button>
    <button onclick="fault('F2')">F2 shut down 3050</button>
    <button onclick="fault('F4')">F4 burn desktop CPU</button>
    <button class="safe" onclick="fault('F4-stop')">F4 stop burner</button>
    <button onclick="fault('F5')">F5 shut down supervisor node</button>
    <button onclick="fault('F6')">F6 stop Docker on leader</button>
    <button class="safe" onclick="fault('F6-restore')">F6 restart Docker</button>
    <span class="muted">Save as</span><input id="save" style="width:120px" placeholder="F1-gpu-run1">
    <button class="act" onclick="saveRun()">Save run</button>
  </div>
  <div id="log"></div>
</div>

</div><script>
const $ = id => document.getElementById(id);
const COLOURS = {exit:'#ef5b5b', worker_lost:'#ef5b5b', launch:'#f0b429', stop:'#f0b429', resume:'#4c9aff',
                 worker_seen:'#3ecf8e', job_done:'#3ecf8e', supervisor_start:'#b48cff', rebalance:'#5c6678'};
const PRESETS = {
  'Fault matrix (100k, 5000 steps)': ['-n 100000 --steps 5000 --ckpt-every 100 --rebalance-every 20 --rebalance-threshold 1.05', 3],
  'Smoke test (20k, 500 steps)': ['-n 20000 --steps 500 --ckpt-every 50 --rebalance-every 20', 3],
  'Scaling 1M, rebalanced': ['-n 1000000 --steps 40 --rebalance-every 5 --rebalance-threshold 1.05', 3],
  'Custom': null,
};
let rank0 = 0, busy = false, filter = 'recovery', lastEvents = [];
function parse(l){const i=l.indexOf(','),j=l.indexOf(',',i+1);return {t:+l.slice(0,i),e:l.slice(i+1,j),d:l.slice(j+1)};}
function clock(t){return new Date(t*1000).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit',second:'2-digit'});}
function ago(s){return s < 60 ? `${s.toFixed(0)} s ago` : `${(s/60).toFixed(0)} min ago`;}
function esc(s){return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
function detail(x){return x.d.startsWith(x.e + ' ') ? x.d.slice(x.e.length + 1) : x.d;}
function tile(label, value, cls=''){return `<div class="tile"><div class="l">${label}</div><div class="v ${cls}">${value}</div></div>`;}
function niceStep(v){const p = 10 ** Math.floor(Math.log10(v)); for (const m of [1, 2, 5, 10]) if (m * p >= v) return m * p;}
function stepOf(x){return +x.d.split('=')[1];}
function slog(t){$('slog').textContent = `${new Date().toLocaleTimeString()} ${t}\n` + $('slog').textContent;}

//Setup: preflight, presets, deploy, stop and wipe
async function preflight(){
  $('pfsum').textContent = 'checking every node...'; $('pfsum').className = 'muted';
  let p;
  try { p = await (await fetch(`/api/preflight?tag=${encodeURIComponent($('tag').value)}`)).json(); }
  catch (e) { $('pfsum').textContent = 'preflight failed'; $('pfsum').className = 'bad'; return; }
  const icon = {ok:'✓', warn:'!', fail:'✗', na:'–'};
  let fails = 0, warns = 0;
  let h = '<tr><th></th>' + p.nodes.map(n => `<th>${esc(n)}</th>`).join('') + '</tr>';
  for (const r of p.rows){
    h += `<tr><td class="muted">${esc(r.check)}</td>` + p.nodes.map(n => {
      const c = r.cells[n];
      if (!c) return '<td class="na">–</td>';
      if (c[0] === 'fail') fails++;
      if (c[0] === 'warn') warns++;
      return `<td class="${c[0]}" title="${esc(c[1])}"><span class="ic">${icon[c[0]]}</span>${esc(c[1])}</td>`;
    }).join('') + '</tr>';
  }
  $('pf').innerHTML = h;
  $('pfsum').textContent = `${fails ? fails + ' failing' : 'all required checks pass'}${warns ? ' · ' + warns + ' warnings' : ''} · tag ${p.tag} · checked ${clock(Date.now() / 1000)}`;
  $('pfsum').className = fails ? 'bad' : (warns ? 'warnc' : 'ok');
}
function applyPreset(){
  const p = PRESETS[$('preset').value];
  if (p){ $('args').value = p[0]; $('min').value = p[1]; }
}
async function deploy(){
  const body = {args: $('args').value, min: +$('min').value, tag: $('tag').value, rank0: $('rank0').value};
  if (!confirm(`Deploy the stack with ${body.min} ranks, image tag ${body.tag}?\n\n${body.args}`)) return;
  slog('deploying...');
  const r = await fetch('/api/deploy', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  slog(await r.json());
}
async function stopWipe(){
  if (!saved && !confirm(`${$('save').value} hasn't been saved. Stop and wipe anyway?`)) return;
  if (!confirm('Remove the nbody stack and delete the checkpoint volume on every node?')) return;
  slog('stopping the stack and wiping checkpoints...');
  const r = await fetch('/api/stop', {method: 'POST'});
  slog(await r.json());
}

async function tick(){
  let s;
  try { s = await (await fetch('/api/state')).json(); } catch (e) { return; }
  const now = Date.now() / 1000;
  const ev = s.events.map(parse);
  const prog = ev.filter(x => x.e === 'progress');
  const rebs = ev.filter(x => x.e === 'rebalance');
  const reb = rebs.at(-1), last = prog.at(-1);
  const other = ev.filter(x => x.e !== 'progress' && x.e !== 'rebalance').at(-1);
  if (reb){ const m = reb.d.match(/rank0_count=(\d+)/); if (m) rank0 = +m[1]; }

  //Step time per progress interval; gaps over 3 s are stalls
  const pts = [], stalls = [];
  for (let i = 1; i < prog.length; i++){
    const dt = prog[i].t - prog[i-1].t;
    if (dt >= 3) stalls.push([prog[i-1].t, prog[i].t]);
    else if (stepOf(prog[i]) - stepOf(prog[i-1]) === 10) pts.push([prog[i].t, dt * 100]);
  }
  let state = 'WAITING', cls = '', end = now;
  if (other && other.e === 'job_done'){ state = 'DONE'; cls = 'done'; end = other.t + 5; }
  else if (last && now - last.t < 3){ state = 'RUNNING'; cls = 'ok'; }
  else if (last){ state = 'STALLED'; cls = 'bad'; stalls.push([last.t, now]); }

  const recent = pts.slice(-5).map(p => p[1]);
  const msNow = recent.length ? (recent.reduce((a, b) => a + b) / recent.length).toFixed(1) : '–';
  const imb = reb ? (reb.d.match(/imbalance=([\d.]+)/) || [])[1] : null;
  $('job').innerHTML =
    tile('State', state, cls) +
    tile('Step', last ? stepOf(last).toLocaleString() : '–') +
    tile('Step time', `${msNow}<small> ms</small>`) +
    tile('Imbalance', imb || '–') +
    tile('Rank 0 slice', rank0 ? `${rank0.toLocaleString()}<small> particles</small>` : '–') +
    tile('Rebalances', rebs.length) +
    tile('Last event', other ? `${other.e}<small> ${ago(now - other.t)}</small>` : '–');

  nodes(s.agents);
  chart(pts, stalls, ev, end);
  lastEvents = ev;
  events();
}

function nodes(agents){
  const roles = {};
  const src = Object.values(agents).find(a => a.up && a.nodes && a.nodes.length);
  if (src) for (const line of src.nodes){ const p = line.split(' '); roles[p[0]] = p.slice(1).join(' '); }
  const managers = Object.values(roles).filter(r => /Leader|Reachable/.test(r));
  const reachable = managers.filter(r => /Ready/.test(r) && !/Unreachable/.test(r)).length;
  $('cluster').textContent = src
    ? `${reachable}/${managers.length} managers reachable · quorum ${reachable > managers.length / 2 ? 'OK' : 'LOST'}`
    : 'control plane unavailable';
  const sup = Object.values(agents).find(a => a.up && a.supervisor_here);
  const ref = sup && sup.offset != null ? sup.offset : 0;
  $('nodes').innerHTML = Object.entries(agents).map(([name, a]) => {
    if (!a.up) return `<div class="node down"><span class="dot"></span><b>${name}</b><span class="muted">agent unreachable</span></div>`;
    const role = (roles[a.host] || (src ? 'not in swarm' : 'unknown')).replace(/^Ready /, '');
    let tags = `<span class="tag ${role.includes('Leader') ? 'lead' : ''}">${role}</span>`;
    if (a.supervisor_here) tags += '<span class="tag sup">supervisor</span>';
    if (a.containers.some(c => c.startsWith('nbody-burner'))) tags += '<span class="tag warn">burner</span>';
    if (a.offset != null && !a.supervisor_here){
      const rel = a.offset - ref;
      tags += `<span class="tag ${Math.abs(rel) >= 0.1 ? 'warn' : ''}" title="clock vs the supervisor's node, round trip ${(a.rtt * 1000).toFixed(0)} ms">clock ${rel >= 0 ? '+' : ''}${rel.toFixed(3)} s</span>`;
    }
    const cs = a.containers.filter(c => c.startsWith('nbody_'))
      .map(c => c.replace(/^nbody_/, '').replace(/\.(\d+)\.\w+/, '.$1')).join(' · ');
    return `<div class="node"><span class="dot"></span><b>${name}</b><span class="muted">${a.host}</span>${tags}
            <div class="cs">${cs || 'no nbody containers'}</div></div>`;
  }).join('');
}

function chart(pts, stalls, ev, end){
  const c = $('chart'), dpr = window.devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
  if (c.width !== Math.round(W * dpr)){ c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
  const g = c.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const span = 180, t0 = end - span, L = 44, R = 8, T = 14, B = 20;
  const x = t => L + (t - t0) / span * (W - L - R);
  const vis = pts.filter(p => p[0] >= t0);
  const stepv = niceStep(Math.max(10, ...vis.map(p => p[1])) / 4);
  const top = Math.ceil(Math.max(10, ...vis.map(p => p[1])) / stepv) * stepv;
  const y = v => H - B - v / top * (H - B - T);
  g.font = '11px system-ui'; g.lineWidth = 1;
  for (let v = 0; v <= top + 1e-9; v += stepv){
    g.strokeStyle = '#262c38'; g.beginPath(); g.moveTo(L, y(v)); g.lineTo(W - R, y(v)); g.stroke();
    g.fillStyle = '#8a93a3'; g.fillText(`${v} ms`, 2, y(v) + 4);
  }
  for (let sec = 0; sec <= span; sec += 30){
    g.fillStyle = '#5c6678'; g.textAlign = 'center';
    g.fillText(sec === span ? 'now' : `−${span - sec}s`, x(t0 + sec), H - 5);
  }
  g.textAlign = 'left';
  g.fillStyle = 'rgba(239,91,91,0.15)';
  for (const [a, b] of stalls) if (b > t0) g.fillRect(x(Math.max(a, t0)), T, x(b) - x(Math.max(a, t0)), H - B - T);
  for (const m of ev) if (m.t >= t0 && (m.e === 'exit' || m.e === 'resume')){
    g.strokeStyle = COLOURS[m.e]; g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(x(m.t), T); g.lineTo(x(m.t), H - B); g.stroke(); g.setLineDash([]);
    g.fillStyle = COLOURS[m.e]; g.fillText(m.e, x(m.t) + 3, T + 8);
  }
  g.strokeStyle = '#4c9aff'; g.lineWidth = 1.5; g.beginPath();
  vis.forEach((p, i) => {
    const gap = i > 0 && p[0] - vis[i-1][0] > 3;
    (i === 0 || gap) ? g.moveTo(x(p[0]), y(p[1])) : g.lineTo(x(p[0]), y(p[1]));
  });
  g.stroke();
}

function events(){
  let list = lastEvents.filter(x => x.e !== 'progress');
  if (filter === 'recovery') list = list.filter(x => x.e !== 'rebalance');
  if (filter === 'rebalance') list = list.filter(x => x.e === 'rebalance');
  $('events').innerHTML = list.slice(-80).reverse().map(x =>
    `<div class="ev"><span class="t">${clock(x.t)}</span><span class="dot" style="background:${COLOURS[x.e] || '#8a93a3'}"></span>` +
    `<b>${x.e}</b><span class="muted">${esc(detail(x))}</span></div>`).join('') || '<div class="muted">none yet</div>';
}
function setFilter(f){
  filter = f;
  document.querySelectorAll('.chip').forEach(b => b.classList.toggle('on', b.dataset.f === f));
  events();
}

async function particles(){
  if (busy) return;
  busy = true;
  try {
    const p = await (await fetch('/api/particles')).json();
    if (p.step === null){ $('pinfo').textContent = 'no checkpoint yet'; return; }
    const c = $('sky'), g = c.getContext('2d'), h = c.width / 2;
    g.fillStyle = '#0b1020'; g.fillRect(0, 0, c.width, c.height);
    for (const [colour, mine] of [['rgba(111,168,255,0.65)', false], ['rgba(232,150,44,0.85)', true]]){
      g.fillStyle = colour;
      for (let k = 0; k < p.x.length; k++){
        if ((k * p.stride < rank0) !== mine) continue;
        g.fillRect(h + p.x[k] / 1000 * h * 0.95, h - p.y[k] / 1000 * h * 0.95, 1.6, 1.6);
      }
    }
    $('pinfo').textContent = `step ${p.step.toLocaleString()} · ${p.x.length.toLocaleString()} of ${p.n.toLocaleString()} shown · from ${p.node}`;
  } catch (e) {
    $('pinfo').textContent = 'particles unavailable';
  } finally { busy = false; }
}

const SAVE_NAMES = {'F1-GPU':'F1-gpu', 'F1-CPU':'F1-cpu', 'F2':'F2', 'F4':'F4', 'F5':'F5', 'F6':'F6'};
let saved = true;
async function fault(id){
  if (!id.endsWith('stop') && !id.endsWith('restore') && !confirm(`Inject ${id}, run ${$('run').value}?`)) return;
  if (SAVE_NAMES[id]){ $('save').value = `${SAVE_NAMES[id]}-run${$('run').value}`; saved = false; }
  const r = await fetch(`/api/fault?id=${id}&run=${$('run').value}`, {method: 'POST'});
  $('log').textContent = `${new Date().toLocaleTimeString()} ${await r.json()}\n` + $('log').textContent;
}
async function saveRun(){
  const r = await fetch(`/api/save?name=${encodeURIComponent($('save').value)}`, {method: 'POST'});
  const msg = await r.json();
  if (msg.startsWith('saved')) saved = true;
  $('log').textContent = `${new Date().toLocaleTimeString()} ${msg}\n` + $('log').textContent;
}

async function init(){
  $('preset').innerHTML = Object.keys(PRESETS).map(k => `<option>${k}</option>`).join('');
  applyPreset();
  try { const c = await (await fetch('/api/config')).json(); $('tag').value = c.tag; } catch (e) {}
}

init();
setInterval(tick, 1000); tick();
setInterval(particles, 3000); particles();
</script></body></html>"""

if __name__ == "__main__":
    threading.Thread(target=poll, daemon=True).start()
    print(f"Dashboard on http://localhost:{PORT} (image tag {HEAD or 'unknown'})")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
