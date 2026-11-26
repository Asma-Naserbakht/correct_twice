#!/usr/bin/env bash
# Run every stage of the campaign (1740 cells) and aggregate the results.
#
#   GPUS="0 1" JOBS_PER_GPU=10 PYTHON=.venv/bin/python bash experiments/run_all.sh
#
# Each cell is idempotent and skipped if already complete, so this script can be
# re-launched after an interruption. Results go to $ROOT (default
# results/qem_campaign). It refuses to start if the simulator or experiment code
# has uncommitted changes, so that the hashes recorded in every result file
# identify the code that produced it.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
export PYTHON="${PYTHON:-python}"
export ROOT="${ROOT:-$REPO/results/qem_campaign}"

if [ -n "$(git status --porcelain -- qem_absorb experiments requirements-lock.txt)" ] \
        && [ "${ALLOW_DIRTY:-0}" != "1" ]; then
    echo "qem_absorb/ or experiments/ has uncommitted changes; commit first or set ALLOW_DIRTY=1" >&2; exit 1
fi

STAGES="2 3 4"  bash experiments/run_qem_campaign.sh
STAGES="5 6 7"  bash experiments/run_qem_campaign_extra.sh
STAGES="8 9 10" bash experiments/run_qem_campaign_final.sh
STAGES="11"     bash experiments/run_qem_stage11.sh

"$PYTHON" experiments/aggregate_qem_results.py --results "$ROOT/results" --outdir "$ROOT"
touch "$ROOT/CAMPAIGN_COMPLETE"
