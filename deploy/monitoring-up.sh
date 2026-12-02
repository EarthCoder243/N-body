#!/bin/sh
#Deploys / removes the monitoring stack. Usage: deploy/monitoring-up.sh [down]
set -eu
cd "$(dirname "$0")"
if [ "${1:-}" = "down" ]; then docker stack rm mon; exit 0; fi
docker stack deploy -c monitoring.yml mon
echo "Prometheus :9090  Pushgateway :9091  Grafana :3000 (admin / \$GRAFANA_PASSWORD, default nbody)"
