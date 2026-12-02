#!/bin/sh
#Re-creates every table and plot from a fresh clone, on a running Swarm cluster. Usage: bench/reproduce.sh
set -eu
cd "$(dirname "$0")/.."
export REGISTRY="${REGISTRY:?set REGISTRY=<desktop-ip>:5000}"
GPU=1 deploy/build.sh
python3 bench/sweep.py --mode swarm --kind strong --n 50000 200000 --min-workers 1 2 3 --runs 5
python3 bench/sweep.py --mode swarm --kind weak   --n 20000 --min-workers 1 2 3 --runs 5
if [ -x build/nbody-mpi ]; then   #bare-metal baseline for container overhead
    python3 bench/sweep.py --mode baremetal --kind strong --n 50000 200000 --ranks 1 2 3 --runs 5 ${HOSTS:+--hosts "$HOSTS"}
fi
for f in bench/results/strong_*.csv bench/results/weak_*.csv; do python3 bench/analyze.py "$f"; done
echo "Done. Results in bench/results/"
