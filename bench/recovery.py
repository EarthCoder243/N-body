#!/usr/bin/env python3
"""Recovery times per fault run from the supervisor event logs. Usage: python3 bench/recovery.py
Reads bench/results/faults/*-events.csv and faults-<machine>.csv, writes bench/results/recovery.csv"""
import csv, glob, os, re, statistics, sys

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FAULTS = os.path.join(RES, "faults")
CLOCK_OFFSET = {"3050": -0.05} #Seconds added to a machine's fault times to match the 5060's clock
DELAYED = ("F2", "F6") #Faults where the node goes down a few seconds after faults.sh records the time

def loadFaults():
    #Every injected fault as (time, code), clocks corrected to the 5060
    faults = []
    for path in glob.glob(os.path.join(FAULTS, "faults-*.csv")):
        machine = os.path.basename(path)[len("faults-"):-len(".csv")]
        for row in csv.reader(open(path)):
            if len(row) >= 2 and re.match(r"^\d", row[0]):
                faults.append((float(row[0]) + CLOCK_OFFSET.get(machine, 0.0), row[1]))
    return faults

def loadEvents(path):
    #Supervisor events as (time, kind, detail)
    events = []
    for row in csv.reader(open(path)):
        if len(row) >= 2 and re.match(r"^\d", row[0]):
            events.append((float(row[0]), row[1], row[2] if len(row) > 2 else ""))
    return events

def findFault(faults, code, trigger, window):
    #Latest fault of this type recorded at most window seconds before the trigger event
    hits = [f[0] for f in faults if f[1] == code and trigger - window <= f[0] <= trigger]
    return max(hits) if hits else None

def number(detail, key):
    m = re.search(key + r"[= ](\d+)", detail)
    return int(m.group(1)) if m else None

def firstAfter(events, kind, t):
    for e in events:
        if e[1] == kind and e[0] > t:
            return e
    return None

def rel(e, t0):
    return round(e[0] - t0, 2) if e else ""

def restartRun(name, code, events, faults):
    #Faults that restart the job: F1, F2, F5, F6
    exits = [e for e in events if e[1] == "exit"]
    trigger = events[0][0] if code == "F5" else exits[0][0] #F5 events come from the new supervisor
    t0 = findFault(faults, code, trigger, 180.0)
    if t0 is None:
        return None
    progress = [e for e in events if e[1] == "progress" and e[0] < trigger]
    last = progress[-1] if progress and code != "F5" else None
    down = max(t0, last[0]) if last and code in DELAYED else t0
    resume = firstAfter(events, "resume", trigger)
    firstProgress = firstAfter(events, "progress", resume[0]) if resume else None
    row = {"run": name, "fault_time": round(t0, 3),
           "node_down": rel((down, "", ""), t0),
           "supervisor_start": rel(firstAfter(events, "supervisor_start", t0 - 1), t0) if code == "F5" else "",
           "exit": rel(firstAfter(events, "exit", t0), t0),
           "worker_lost": rel(firstAfter(events, "worker_lost", t0), t0),
           "launch": rel(firstAfter(events, "launch", t0), t0),
           "resume": rel(resume, t0),
           "first_progress": rel(firstProgress, t0),
           "first_progress_from_down": rel(firstProgress, down),
           "resume_step": number(resume[2], "step") if resume else "",
           "steps_lost": number(last[2], "step") - number(resume[2], "step") if last and resume else ""}
    seen = firstAfter(events, "worker_seen", resume[0]) if resume else None
    if seen:
        #Scale-out when a lost node rejoins
        resume2 = firstAfter(events, "resume", seen[0])
        progress2 = firstAfter(events, "progress", resume2[0]) if resume2 else None
        row["scaleout_resume"] = rel(resume2, seen[0])
        row["scaleout_first_progress"] = rel(progress2, seen[0])
        row["scaleout_resume_step"] = number(resume2[2], "step") if resume2 else ""
    return row

def contentionRun(name, events, faults):
    #F4: no restart, the load balancer moves work off the loaded node
    rebal = [(e[0], number(e[2], "step"), number(e[2], "rank0_count")) for e in events if e[1] == "rebalance"]
    t0 = findFault(faults, "F4", rebal[-1][0], 600.0)
    if t0 is None:
        return None
    pre = [r for r in rebal if r[0] < t0]
    post = [r for r in rebal if r[0] >= t0]
    base = pre[-1][2]
    prev = base
    reaction = None
    for r in post:
        if r[2] < 0.8 * prev: #First rebalance that cuts the node's share by more than 20%
            reaction = r
            break
        prev = r[2]
    low = min(post, key=lambda r: r[2])
    after = [r for r in post if r[0] > low[0]]
    turn = next((r for r in after if r[2] > 2 * low[2]), None) #Burner stopped
    back = next((r for r in after if r[2] >= 0.8 * base), None) #Share back to 80% of normal
    progress = [e[0] for e in events if e[1] == "progress" and t0 <= e[0] <= (turn[0] if turn else t0 + 60)]
    gaps = [b - a for a, b in zip(progress, progress[1:])]
    return {"run": name, "fault_time": round(t0, 3), "reaction": rel(reaction, t0),
            "base_count": base, "min_count": low[2],
            "worst_10_steps_s": round(max(gaps), 3) if gaps else "",
            "rebalances_to_recover": len([r for r in after if turn and back and turn[0] <= r[0] <= back[0]])}

def summarise(rows, group, key, skip=()):
    values = [r[key] for r in rows if r["run"].rsplit("-run", 1)[0] == group and r["run"] not in skip
              and r.get(key) not in ("", None)]
    if not values:
        return ""
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.2f} +- {sd:.2f} (n={len(values)})"

def main():
    faults = loadFaults()
    rows = []
    for path in sorted(glob.glob(os.path.join(FAULTS, "*-events.csv"))):
        name = os.path.basename(path)[:-len("-events.csv")]
        if "-full" in name:
            continue
        code = name.split("-")[0]
        events = loadEvents(path)
        row = contentionRun(name, events, faults) if code == "F4" else restartRun(name, code, events, faults)
        if row is None:
            print(f"{name}: no matching fault time, skipped")
            continue
        rows.append(row)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(RES, "recovery.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(", ".join(f"{k}={v}" for k, v in r.items() if v != ""))
    print()
    for group, key, skip in [("F1-gpu", "first_progress", ()), ("F1-cpu", "first_progress", ()),
                             ("F2-fix", "first_progress_from_down", ()), ("F2-fix", "scaleout_resume", ()),
                             ("F4", "reaction", ()), ("F4", "rebalances_to_recover", ()),
                             ("F5", "first_progress", ("F5-run1",)), ("F6", "first_progress_from_down", ())]:
        label = key + (" (non-leader)" if skip else "")
        print(f"{group:8s} {label:38s} {summarise(rows, group, key, skip)}")

if __name__ == "__main__":
    main()