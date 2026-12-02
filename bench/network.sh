#!/bin/sh
#Overlay overhead smoke test (Member C). Compares iperf3 host-to-host vs container-to-container over mpi-net.
#Usage: bench/network.sh <other-node-host-ip> <node-name-of-other-node>   (run on the desktop)
set -eu
OTHER_IP="${1:?other node LAN ip}"; OTHER_NODE="${2:?other node hostname}"
OUT="$(dirname "$0")/results/network.csv"; mkdir -p "$(dirname "$OUT")"
[ -f "$OUT" ] || echo "kind,gbit_per_s,rtt_ms" > "$OUT"

#Host to host (iperf3 -s must be running on the other node: iperf3 -s -D)
BW=$(iperf3 -c "$OTHER_IP" -t 10 -J | python3 -c 'import json,sys;print(json.load(sys.stdin)["end"]["sum_received"]["bits_per_second"]/1e9)')
RTT=$(ping -c 20 -q "$OTHER_IP" | awk -F/ '/rtt|round-trip/{print $5}')
echo "host,$BW,$RTT" >> "$OUT"

#Container to container over mpi-net
docker service rm iperf-srv >/dev/null 2>&1 || true
docker service create --name iperf-srv --network mpi-net --constraint "node.hostname==$OTHER_NODE" \
    networkstatic/iperf3 -s >/dev/null
sleep 15
docker run --rm --network mpi-net networkstatic/iperf3 -c iperf-srv -t 10 -J > /tmp/iperf-overlay.json
BW=$(python3 -c 'import json;print(json.load(open("/tmp/iperf-overlay.json"))["end"]["sum_received"]["bits_per_second"]/1e9)')
RTT=$(docker run --rm --network mpi-net alpine ping -c 20 -q iperf-srv | awk -F/ '/round-trip/{print $5}')
echo "overlay,$BW,$RTT" >> "$OUT"
docker service rm iperf-srv >/dev/null
cat "$OUT"
