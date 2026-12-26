#!/usr/bin/env bash
set -euo pipefail

batch_dir="${1:-$HOME/.local/share/retail-demand-api/batch}"
mount_port="${BATCH_MOUNT_PORT:-39273}"
state="$(mktemp -d)"
control="$state/ssh"
trap 'ssh -S "$control" -O exit 127.0.0.1 >/dev/null 2>&1 || true; rm -r "$state"' EXIT

# Docker Desktop runs the Minikube node behind its published SSH port.
ssh_address="$(docker --context desktop-linux port minikube 22/tcp | head -n 1)"
ssh_port="${ssh_address#127.0.0.1:}"
if [[ "$ssh_port" == "$ssh_address" || ! -d "$batch_dir" ]]; then
    echo "Expected a loopback Minikube SSH port and an existing batch folder." >&2
    exit 1
fi

host_key="$(minikube -p minikube ssh -- 'cat /etc/ssh/ssh_host_ed25519_key.pub' | tr -d '\r')"
printf '[127.0.0.1]:%s %s\n' "$ssh_port" "$host_key" > "$state/known_hosts"
ssh -M -S "$control" -fNT -o ExitOnForwardFailure=yes -o BatchMode=yes \
    -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$state/known_hosts" \
    -i "$(minikube -p minikube ssh-key)" -p "$ssh_port" \
    -R "127.0.0.1:$mount_port:127.0.0.1:$mount_port" docker@127.0.0.1

minikube -p minikube mount "$batch_dir:/mnt/retail-demand-batch" \
    --ip=127.0.0.1 --port="$mount_port" --options ro
