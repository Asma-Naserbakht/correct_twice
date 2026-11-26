#!/usr/bin/env bash
# Keeps the QEM campaign alive across the ~20h background-job ceiling and any
# controller crash. Safe because every cell is idempotent and skip-if-done.
#
# Usage: setsid nohup bash run_qem_campaign_watchdog.sh >/dev/null 2>&1 & disown
set -uo pipefail
QDIFF_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="${ROOT:-$QDIFF_DIR/results/qem_campaign}"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [watchdog] $*" | tee -a "$LOG_DIR/watchdog.log"; }
log "started (pid $$)"
while true; do
    if [ -f "$LOG_DIR/controller.log" ] && grep -q "qem campaign complete" "$LOG_DIR/controller.log"; then
        log "campaign complete -- exiting"; touch "$ROOT/CAMPAIGN_COMPLETE"; break
    fi
    if ! pgrep -f "^bash experiments/run_qem_campaign.sh$" >/dev/null 2>&1; then
        log "controller not running -- relaunching"
        cd "$QDIFF_DIR"
        setsid nohup bash experiments/run_qem_campaign.sh >> "$LOG_DIR/nohup.log" 2>&1 < /dev/null &
        disown
        sleep 60
    fi
    sleep 120
done
