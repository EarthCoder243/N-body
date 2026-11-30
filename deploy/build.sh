#!/bin/sh
#Builds the image tagged with the git SHA, pushes it if REGISTRY is set
set -eu
cd "$(dirname "$0")/.."
TAG="$(git rev-parse --short HEAD)"
docker build -f deploy/Dockerfile -t nbody-cpu:"$TAG" -t nbody-cpu:latest .
if [ -n "${REGISTRY:-}" ]; then
    docker tag nbody-cpu:"$TAG" "$REGISTRY/nbody-cpu:$TAG"
    docker push "$REGISTRY/nbody-cpu:$TAG"
fi
echo "Built nbody-cpu:$TAG"

#GPU=1 also builds the GPU worker image
if [ "${GPU:-0}" = "1" ]; then
    docker build -f deploy/Dockerfile.gpu -t nbody-gpu:"$TAG" -t nbody-gpu:latest .
    if [ -n "${REGISTRY:-}" ]; then
        docker tag nbody-gpu:"$TAG" "$REGISTRY/nbody-gpu:$TAG"
        docker push "$REGISTRY/nbody-gpu:$TAG"
    fi
    echo "Built nbody-gpu:$TAG"
fi