#!/bin/sh
#One-time cluster bootstrap (Member C). Run on the desktop after every node has Docker Engine in WSL.
#Usage: DESKTOP_IP=192.168.1.10 deploy/cluster-init.sh   then run the printed join command on the other nodes.
set -eu
IP="${DESKTOP_IP:?set DESKTOP_IP}"
docker swarm init --advertise-addr "$IP" --data-path-port 4790 || true
docker network create -d overlay --attachable --subnet 10.20.0.0/24 mpi-net || true
docker service create --name registry --publish 5000:5000 --constraint 'node.labels.infra==true' registry:2 || true
[ -f /tmp/id_ed25519 ] || ssh-keygen -t ed25519 -f /tmp/id_ed25519 -N "" -q
docker secret create mpi_ssh_key /tmp/id_ed25519 || true
docker secret create mpi_ssh_pub /tmp/id_ed25519.pub || true
echo "Join the other nodes as managers with:"; docker swarm join-token manager
echo "Then label them:"
echo "  docker node update --label-add compute=cpu --label-add infra=true desktop"
echo "  docker node update --label-add compute=gpu laptop"
echo "  docker node update --label-add compute=cpu node3"
