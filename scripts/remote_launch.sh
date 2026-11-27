#!/bin/bash
# remote_launch.sh: Zero-wait headless RunPod launcher via vm-afriat-control on Azure.
#
# Ported and adapted from ../afriat/scripts/remote_launch.sh.
#
# Usage:
#   ./scripts/remote_launch.sh --install-reaper
#       Installs & arms the 24/7 `cain-abel-reaper.timer` (60s) on vm-afriat-control
#       (reuses /etc/afriat/runpod.key; strictly targets `ca-*` pods only).
#
#   ./scripts/remote_launch.sh --status
#       Prints the latest 24/7 `ca-*` reaper heartbeat from Azure Blob + recent launcher logs.
#
#   ./scripts/remote_launch.sh [launch_pod.sh flags...]
#       Syncs code, stimuli, manifests, and locked afriat basis_vectors.npz to vm-afriat-control.
#       - Without --confirm-cost: runs synchronous $0 dry-run on vm-afriat-control and prints worst-case cost.
#       - With --confirm-cost X.XX: starts launch_pod.sh --exfil-azure inside a detached systemd-run unit
#         on vm-afriat-control so your laptop can close immediately (0s wait).

set -euo pipefail
export LC_ALL=C

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

RG="${CA_AZURE_RG:-rg-afriat}"
VM_NAME="${CA_CONTROL_VM:-vm-afriat-control}"
VM_USER="${CA_CONTROL_USER:-ubuntu}"
AZ_ACCOUNT="${CA_AZURE_STORAGE_ACCOUNT:-stafriat5e1ae527}"
AZ_CONTAINER="${CA_AZURE_CONTAINER:-afriat-runs}"
AZ_PREFIX="${CA_AZURE_PREFIX:-cain-and-abel}"
SSH_KEY="${CA_VM_SSH_KEY:-$HOME/.ssh/id_ed25519}"

resolve_vm_ip() {
  if [ -n "${CA_CONTROL_IP:-}" ]; then
    printf '%s' "$CA_CONTROL_IP"
    return 0
  fi
  az vm list-ip-addresses -g "$RG" -n "$VM_NAME" \
    --query "[0].virtualMachine.network.publicIpAddresses[0].ipAddress" -o tsv
}

VM_IP="$(resolve_vm_ip)"
[ -n "$VM_IP" ] || { echo "STOP: could not resolve public IP for $VM_NAME in $RG" >&2; exit 2; }

SSH_OPTS=(-i "$SSH_KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12)

show_heartbeat() {
  local hb_tmp
  hb_tmp="$(mktemp)"
  if az storage blob download --account-name "$AZ_ACCOUNT" --container-name "$AZ_CONTAINER" \
       --name "${AZ_PREFIX}/_reaper/heartbeat.json" --auth-mode login --output none --file "$hb_tmp" 2>/dev/null && [ -s "$hb_tmp" ]; then
    cat "$hb_tmp"
  else
    echo "(no cain-and-abel reaper heartbeat yet)"
  fi
  rm -f "$hb_tmp"
}

if [ "${1:-}" = "--install-reaper" ]; then
  echo "Installing 24/7 cain-abel-reaper.timer (ca-* pods only) on $VM_NAME ($VM_IP)..."
  scp "${SSH_OPTS[@]}" "$HERE/azure/reaper_daemon.py" "${VM_USER}@${VM_IP}:/tmp/ca_reaper_daemon.py"
  ssh "${SSH_OPTS[@]}" "${VM_USER}@${VM_IP}" 'bash -s' < "$HERE/azure/install_reaper_on_vm.sh"
  echo ""
  echo "=== Live Azure Heartbeat (${AZ_PREFIX}/_reaper/heartbeat.json) ==="
  show_heartbeat
  exit 0
fi

if [ "${1:-}" = "--status" ]; then
  echo "=== Azure 24/7 Cain-and-Abel Reaper Heartbeat ($AZ_ACCOUNT/$AZ_CONTAINER/${AZ_PREFIX}/_reaper/heartbeat.json) ==="
  show_heartbeat
  echo ""
  echo "=== Recent Remote Launcher Logs on $VM_NAME ($VM_IP) ==="
  ssh "${SSH_OPTS[@]}" "${VM_USER}@${VM_IP}" "ls -lt ~/cain-and-abel/logs/remote_launch_*.log 2>/dev/null | head -n 5 || echo '(no remote launches yet)'"
  exit 0
fi

echo "1/2 Syncing cain-and-abel code, stimuli, manifests & locked basis to $VM_NAME ($VM_IP)..."
rsync -az --delete \
  -e "ssh ${SSH_OPTS[*]}" \
  --include='/pyproject.toml' \
  --include='/src/***' \
  --include='/stimuli/***' \
  --include='/config/***' \
  --include='/scripts/***' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='*' \
  "$ROOT/" "${VM_USER}@${VM_IP}:~/cain-and-abel/"

# Sync read-only locked afriat basis_vectors.npz files if present
ssh "${SSH_OPTS[@]}" "${VM_USER}@${VM_IP}" "mkdir -p ~/cain-and-abel/assets"
for m in gemma-4-31b-it gemma-4-12b-it; do
  BASIS_LOCAL="$ROOT/../afriat/runs/${m}_20261114T152233Z/basis_vectors.npz"
  if [ -f "$BASIS_LOCAL" ]; then
    rsync -az -e "ssh ${SSH_OPTS[*]}" "$BASIS_LOCAL" "${VM_USER}@${VM_IP}:~/cain-and-abel/assets/basis_${m}.npz"
  fi
done

# Sync Phase 4 episode JSONLs into assets/ if present locally (for Phase 5 microscope)
for tag in phase4_gemma4_12b phase4_qwen3_14b; do
  EP_LOCAL="$ROOT/runs/${tag}/phase4_episodes.jsonl"
  if [ -f "$EP_LOCAL" ]; then
    rsync -az -e "ssh ${SSH_OPTS[*]}" "$EP_LOCAL" "${VM_USER}@${VM_IP}:~/cain-and-abel/assets/${tag}.jsonl"
  fi
done

HAS_CONFIRM=0
for arg in "$@"; do
  [ "$arg" = "--confirm-cost" ] && HAS_CONFIRM=1
done

QUOTED_ARGS=""
for arg in "$@"; do
  QUOTED_ARGS+=" $(printf '%q' "$arg")"
done

if [ "$HAS_CONFIRM" = 0 ]; then
  echo "2/2 Running remote dry-run plan on $VM_NAME..."
  ssh "${SSH_OPTS[@]}" "${VM_USER}@${VM_IP}" \
    "cd ~/cain-and-abel && bash scripts/launch_pod.sh --exfil-azure $QUOTED_ARGS"
  exit 0
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
REMOTE_LOG="logs/remote_launch_${STAMP}.log"
UNIT_NAME="cain-abel-launch-${STAMP}"
echo "2/2 Dispatching detached systemd unit $UNIT_NAME on $VM_NAME ($REMOTE_LOG)..."
ssh "${SSH_OPTS[@]}" "${VM_USER}@${VM_IP}" \
  "mkdir -p ~/cain-and-abel/logs && az login --identity --output none >/dev/null 2>&1 && \
   sudo systemd-run --unit='${UNIT_NAME}' --uid='${VM_USER}' --gid='${VM_USER}' \
     --working-directory=/home/${VM_USER}/cain-and-abel \
     --property=StandardOutput=append:/home/${VM_USER}/cain-and-abel/${REMOTE_LOG} \
     --property=StandardError=append:/home/${VM_USER}/cain-and-abel/${REMOTE_LOG} \
     /bin/bash -lc 'bash scripts/launch_pod.sh --exfil-azure ${QUOTED_ARGS}' >/dev/null && \
   sleep 2 && head -n 25 ~/cain-and-abel/${REMOTE_LOG} || true"

echo ""
echo "✓ Dispatched to $VM_NAME ($VM_IP) — laptop can close immediately (0s wait)."
echo "  Stream log:  ssh ${VM_USER}@${VM_IP} 'tail -f ~/cain-and-abel/$REMOTE_LOG'"
echo "  Check state: ./scripts/remote_launch.sh --status"
