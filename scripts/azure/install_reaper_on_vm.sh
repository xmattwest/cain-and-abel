#!/bin/bash
# install_reaper_on_vm.sh: Idempotently install cain-abel-reaper.timer (60s) on vm-afriat-control.
# Reuses /etc/afriat/runpod.key (0640) and VM Managed Identity — zero new credentials needed.

set -euo pipefail
export LC_ALL=C

sudo install -d -m 0755 /opt/cain-and-abel /var/lib/cain-abel-reaper
sudo install -m 0755 /tmp/ca_reaper_daemon.py /opt/cain-and-abel/reaper_daemon.py

sudo tee /etc/systemd/system/cain-abel-reaper.service >/dev/null <<'EOF'
[Unit]
Description=Cain-and-Abel Out-of-Band RunPod Reaper (ca-* pods only) & Azure Heartbeat
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
User=root
Environment=CA_AZURE_STORAGE_ACCOUNT=stafriat5e1ae527
Environment=CA_AZURE_CONTAINER=afriat-runs
Environment=CA_AZURE_PREFIX=cain-and-abel
Environment=CA_RUNPOD_KEY_FILE=/etc/afriat/runpod.key
ExecStart=/usr/bin/python3 /opt/cain-and-abel/reaper_daemon.py
StandardOutput=journal
StandardError=journal
EOF

sudo tee /etc/systemd/system/cain-abel-reaper.timer >/dev/null <<'EOF'
[Unit]
Description=Run Cain-and-Abel RunPod Reaper every 60 seconds

[Timer]
OnBootSec=15s
OnUnitActiveSec=60s
AccuracySec=5s
Persistent=true

[Install]
WantedBy=timers.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now cain-abel-reaper.timer
sudo systemctl start cain-abel-reaper.service
echo "[control-vm] READY: cain-abel-reaper.timer active"
systemctl status cain-abel-reaper.timer --no-pager | head -n 12
