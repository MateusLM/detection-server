#!/usr/bin/env bash
# Makes the detection server a user service, started with the machine before anyone signs in
# (lingering), and started again 10 s after a crash. Run it once from the checkout, after
# `uv sync` (or `uv venv && uv pip install -e .`); run it again after changing the unit below.
# Options for the server (--gpus 0,1, --models-per-gpu 2, …) go in DETECTION_SERVER_OPTIONS,
# and DETECTION_SERVER_GPU_SHARE, in ~/.config/detection-server/env.
#
#   scripts/install-service.sh
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
unit=detection-server
dir="$HOME/.config/systemd/user"
mkdir -p "$dir" "$HOME/.config/detection-server"
touch "$HOME/.config/detection-server/env"

cat > "$dir/$unit.service" <<UNIT
[Unit]
Description=Detection server (Ultralytics YOLO behind a Unix socket)
StartLimitIntervalSec=10min
StartLimitBurst=3

[Service]
WorkingDirectory=$here
EnvironmentFile=-%h/.config/detection-server/env
ExecStart=/bin/sh -c 'exec $here/.venv/bin/detection-server \$DETECTION_SERVER_OPTIONS'
Restart=on-failure
RestartSec=10s

[Install]
WantedBy=default.target
UNIT

systemctl --user daemon-reload
systemctl --user enable "$unit"
loginctl enable-linger "$USER"
echo "Installed: $dir/$unit.service. Start it with: systemctl --user start $unit"
