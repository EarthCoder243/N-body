#!/usr/bin/env python3
"""Benchmark harness (Member C). Appends rows to bench/results/<name>.csv in nbody-mpi's --results format:
label,ranks,backend,n,steps,threads,step_ms,compute_ms,comm_ms,ckpt_ms,imbalance,interactions_per_second,gflops

  --mode baremetal : runs mpirun directly (hostfile via --hosts, or local ranks)
  --mode swarm     : redeploys the stack with JOB_ARGS and waits for job_done in the supervisor log
Examples:
  bench/sweep.py --mode baremetal --kind strong --n 50000 --ranks 1 2 3 --runs 5
  bench/sweep.py --mode swarm --kind strong --n 50000 --min-workers 1 2 3 --runs 5
"""
import argparse, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "bench", "results")
HEADER = ("label,ranks,backend,n,steps,threads,step_ms,compute_ms,comm_ms,ckpt_ms,"
          "imbalance,interactions_per_second,gflops\n")

def baremetal(a, ranks, n, label, out):
    cmd = ["mpirun", "--bind-to", "none", "-np", str(ranks)]
    if a.hosts:
        cmd += ["--hostfile", a.hosts]
    cmd += [a.binary, "--backend", a.backend, "-n", str(n), "--steps", str(a.steps),
            "--results", out, "--label", label]
    if a.threads:
        cmd += ["--threads", str(a.threads)]
    return subprocess.run(cmd).returncode

def swarm(a, ranks, n, label, out):
    env = dict(os.environ, MIN_WORKERS=str(ranks),
               JOB_ARGS=f"-n {n} --steps {a.steps} --results /ckpt/{label}.csv --label {label} {a.extra}")
    subprocess.run([os.path.join(ROOT, "deploy", "down.sh")], check=False)
    time.sleep(10)
    subprocess.run([os.path.join(ROOT, "deploy", "up.sh")], env=env, check=True)
    deadline = time.time() + a.timeout
    while time.time() < deadline:
        logs = subprocess.run(["docker", "service", "logs", "nbody_supervisor"],
                              capture_output=True, text=True).stdout
        if "job_done" in logs:
            rows = [l.split(" ", 1)[-1] for l in logs.splitlines() if f"label={label}," in l]
            if rows:  #nbody-mpi prints key=value summary; convert to CSV row
                kv = dict(p.split("=") for p in rows[-1].split(f"label={label},")[-1].split(","))
                kv["label"] = label
                cols = ["label","ranks","backend","n","steps","threads","step_ms","compute_ms",
                        "comm_ms","ckpt_ms","imbalance","interactions_per_second","gflops"]
                with open(out, "a") as f:
                    f.write(",".join(kv.get(c, "") for c in cols) + "\n")
            return 0
        time.sleep(5)
    return 1

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["baremetal", "swarm"], required=True)
    p.add_argument("--kind", choices=["strong", "weak"], default="strong")
    p.add_argument("--n", type=int, nargs="+", default=[50000], help="N (strong) or N per rank (weak)")
    p.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--min-workers", type=int, nargs="+", help="alias of --ranks in swarm mode")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--backend", default="omp")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--hosts", default="")
    p.add_argument("--binary", default="build/nbody-mpi")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--out", default="")
    p.add_argument("--extra", default="", help="extra nbody-mpi args appended to JOB_ARGS")
    a = p.parse_args()

    os.makedirs(RES, exist_ok=True)
    out = a.out or os.path.join(RES, f"{a.kind}_{a.mode}.csv")
    if not os.path.exists(out):
        open(out, "w").write(HEADER)
    ranks_list = a.min_workers or a.ranks
    run = swarm if a.mode == "swarm" else baremetal
    for n0 in a.n:
        for r in ranks_list:
            n = n0 * r if a.kind == "weak" else n0
            for i in range(a.runs):
                label = f"{a.kind}-{a.mode}-n{n}-r{r}-run{i+1}"
                print("==", label, flush=True)
                if run(a, r, n, label, out) != 0:
                    print("run failed:", label, file=sys.stderr)

if __name__ == "__main__":
    main()
