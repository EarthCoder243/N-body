# Enterprise management plan (Member C)

## Resource scheduling
- Node labels `compute=cpu|gpu`, `infra=true` plus placement constraints in `deploy/stack.yml` decide where each service runs; global mode gives one rank per eligible node.
- The laptop advertises `NVIDIA-GPU` as a Swarm generic resource; `worker-gpu` reserves 1, so Swarm never places it elsewhere.
- `CPU_THREADS` / `GPU_THREADS` set threads per rank; ranks are weighted by measured throughput (Morton slices).
- One job at a time: the supervisor service runs `JOB_ARGS` (N, steps, checkpoint and rebalance cadence).

## Telemetry and monitoring (`deploy/monitoring.yml`)
- Prometheus uses `dockerswarm_sd_configs` (nodes + tasks), so new workers/exporters are scraped with no config edit.
- Ranks push step/compute/comm time, particles owned, interactions/s, imbalance via `core/include/metrics.h` to the Pushgateway; cAdvisor (containers), node_exporter (hosts), nvidia_gpu_exporter (GPU).
- Alerts (`deploy/monitoring/alerts.yml`): imbalance > 1.2, node silent 10 s, stale checkpoint, GPU > 85 C, < 2 managers.
- Limit: Prometheus, Pushgateway, Grafana and the registry run once on the desktop (`infra=true`).

## Dynamic scale-out / scale-in
1. Scale out: `docker swarm join`, label `compute=cpu`; the global service starts a worker, heartbeats reach the supervisor, and it relaunches with `--resume` (`SCALE_OUT=1`).
2. Scale in: `docker node update --availability drain <node>` (F7) or node loss; the supervisor relaunches on the rest.
3. Rolling update: `docker service update --image <registry>/nbody-cpu:<sha> nbody_worker-cpu` (`update_config: parallelism 1, failure_action rollback`), done between runs.

## Runbook
| Task | Command |
| --- | --- |
| Bootstrap | `DESKTOP_IP=... deploy/cluster-init.sh` |
| Build + push | `REGISTRY=<ip>:5000 GPU=1 deploy/build.sh` |
| Monitoring | `deploy/monitoring-up.sh` |
| Deploy job | `REGISTRY=<ip>:5000 JOB_ARGS="-n 50000 --steps 2000 --ckpt-every 50" deploy/up.sh` |
| Network overhead | `bench/network.sh <ip> <node>` |
| Sweeps, fits | `bench/sweep.py ...`, `bench/analyze.py <csv>` |
| Everything | `REGISTRY=<ip>:5000 bench/reproduce.sh` |
