#!/bin/sh
#Deploys the stack. LOCAL=1 uses stack.local.yml
#JOB_ARGS, MIN_WORKERS, RANK0_NODE, CPU_THREADS are passed to stack.yml
set -eu
cd "$(dirname "$0")"
TAG="${TAG:-$(git rev-parse --short HEAD)}"
if [ -n "${REGISTRY:-}" ]; then
    IMAGE="$REGISTRY/nbody-cpu:$TAG"
    GPU_IMAGE="$REGISTRY/nbody-gpu:$TAG"
else
    IMAGE="nbody-cpu:$TAG"
    GPU_IMAGE="nbody-gpu:$TAG"
fi
export IMAGE GPU_IMAGE
if [ "${HOSTNET:-0}" = "1" ]; then
    : "${MANAGER_IPS:?set MANAGER_IPS=<ip1>,<ip2>,<ip3>}"
    export MANAGER_IPS
    docker stack deploy -c stack-hostnet.yml nbody
elif [ "${LOCAL:-0}" = "1" ]; then
    docker stack deploy -c stack.yml -c stack.local.yml nbody
else
    docker stack deploy -c stack.yml nbody
fi
echo "Deployed $IMAGE, watch with: docker service logs -f nbody_supervisor"
