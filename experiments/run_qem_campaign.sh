#!/usr/bin/env bash
# QEM absorption paper campaign.
#
#   Stage 2  Phase A + B fused: channel x severity x seed, every mitigation
#            method evaluated on the SAME trained models (10x cheaper than
#            running the breadth and taxonomy grids separately, and every
#            method is then compared on identical models).
#   Stage 3  Phase C: noise drift. One training run emits a whole test sweep.
#   Stage 4  Threats to validity: qubits, datasets, head, train_traj, shots.
#
# Every cell is one CLI invocation, idempotent, and skipped if already complete,
# so the watchdog can relaunch this script at any point without losing work
# (background jobs on this infra have been observed to hit a ~20h ceiling).
#
# Usage:  bash run_qem_campaign.sh
#         STAGES="2" bash run_qem_campaign.sh
#         GPUS="0 1" JOBS_PER_GPU=4 bash run_qem_campaign.sh
set -uo pipefail   # no -e: a single failed cell must not kill the queue

QDIFF_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV_PY="${PYTHON:-python}"
ROOT="${ROOT:-$QDIFF_DIR/results/qem_campaign}"
LOG_DIR="$ROOT/logs"
MAN_DIR="$ROOT/manifests"
MANIFEST="$ROOT/runs.jsonl"

GPUS=(${GPUS:-0 1 2 3 4 5 6 7})
# Runs are CPU-latency-bound on ~50KB statevectors, not GPU-bound, so many
# processes share a GPU with near-linear throughput. Memory per run is ~100MB.
JOBS_PER_GPU="${JOBS_PER_GPU:-10}"
STAGES="${STAGES:-2 3 4}"

export USE_GPU_SIM=1
export TORCH_COMPILE=0
# With ~80 concurrent processes on a 255-core host, leaving BLAS at its default
# thread count causes catastrophic oversubscription. 2 is deliberate.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

mkdir -p "$ROOT" "$LOG_DIR" "$MAN_DIR"
cd "$QDIFF_DIR"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/controller.log"; }

CHANNELS_ALL="depolarizing amplitude_damping phase_damping phase_flip bit_flip \
bit_phase_flip generalized_amplitude_damping thermal_relaxation readout_error"
SEVERITIES="0.01 0.02 0.03 0.05 0.075 0.10 0.125 0.15 0.20"
SEEDS="0 1 2 3 4 5 6 7 8 9"

COMMON="--outdir $ROOT/results --manifest $MANIFEST --epochs 300 --refit_epochs 600 \
--bv_M 64 --bv_subset 256 --n_traj 64 --fit_traj 512 --traj_batch 64 \
--zne_scaling folding"

# ----------------------------------------------------------------- manifests
build_stage2() {
    local man="$1"; : > "$man"
    for ch in $CHANNELS_ALL; do
        for sev in $SEVERITIES; do
            for sd in $SEEDS; do
                echo "s2_${ch}_${sev//./p}_s${sd}|--train_channel $ch --train_severity $sev --seed $sd" >> "$man"
            done
        done
    done
    log "stage2 manifest: $(wc -l < "$man") cells"
}

build_stage3() {
    local man="$1"; : > "$man"
    local test_sevs="0.01,0.02,0.03,0.05,0.075,0.10,0.15,0.20"
    local test_chans; test_chans="$(echo $CHANNELS_ALL | tr ' ' ',')"
    for ch in depolarizing amplitude_damping; do
        for sev in 0.05 0.10; do
            for sd in $SEEDS; do
                # Severity drift: same channel, mismatched strength.
                echo "s3_sev_${ch}_${sev//./p}_s${sd}|--train_channel $ch --train_severity $sev --seed $sd --test_severity $test_sevs" >> "$man"
                # Channel drift: same strength, wrong channel entirely.
                echo "s3_chan_${ch}_${sev//./p}_s${sd}|--train_channel $ch --train_severity $sev --seed $sd --test_channel $test_chans" >> "$man"
            done
        done
    done
    log "stage3 manifest: $(wc -l < "$man") cells"
}

build_stage4() {
    local man="$1"; : > "$man"
    for sev in 0.05 0.10; do
        for sd in 0 1 2 3 4; do
            local base="--train_channel depolarizing --train_severity $sev --seed $sd"
            local tag="s4_dep${sev//./p}_s${sd}"
            # Scale: threat #1 (toy scale).
            for q in 8 12; do
                echo "${tag}_q${q}|$base --n_qubits $q --n_features $q" >> "$man"
            done
            # Datasets: not a property of one 8x8 image set.
            for ds in fashion_mnist wine; do
                echo "${tag}_ds${ds}|$base --dataset $ds --max_train 1500" >> "$man"
            done
            # Threat #3: absorption must not be an artifact of an affine head.
            echo "${tag}_mlp|$base --head mlp" >> "$man"
            # train_traj ablation: does the 8-vs-64 train/eval mismatch matter?
            for tt in 1 32; do
                echo "${tag}_tt${tt}|$base --train_traj $tt" >> "$man"
            done
            # Shot budget.
            for sh in 256 4096; do
                echo "${tag}_sh${sh}|$base --shots $sh" >> "$man"
            done
        done
    done
    log "stage4 manifest: $(wc -l < "$man") cells"
}

# ------------------------------------------------------------------ dispatch
dispatch() {
    local line="$1" gpu="$2"
    local prefix="${line%%|*}" cell_args="${line#*|}"
    local done_mark="$ROOT/results/.done_${prefix}"
    if [ -f "$done_mark" ]; then
        log "SKIP $prefix (done)"; ( exit 0 ) & LAST_PID=$!; return
    fi
    (
        log "START $prefix gpu=$gpu"
        # shellcheck disable=SC2086
        CUDA_VISIBLE_DEVICES="$gpu" "$VENV_PY" -u experiments/exp_absorption.py \
            $COMMON --prefix "$prefix" $cell_args \
            > "$LOG_DIR/${prefix}.log" 2>&1
        if [ $? -eq 0 ]; then
            touch "$done_mark"; log "DONE $prefix"
        else
            log "FAILED $prefix - see $LOG_DIR/${prefix}.log"
        fi
    ) &
    LAST_PID=$!
}

run_queue() {
    local man="$1"
    mapfile -t QUEUE < <(grep -v '^[[:space:]]*$' "$man")
    local total=${#QUEUE[@]}
    log "run_queue: $total cells from $(basename "$man")"
    [ "$total" -eq 0 ] && return 0

    local -a SLOTS=()
    for ((r = 0; r < JOBS_PER_GPU; r++)); do
        for g in "${GPUS[@]}"; do SLOTS+=("$g"); done
    done
    log "run_queue: ${#SLOTS[@]} concurrent slots over ${#GPUS[@]} GPUs"

    declare -A PID_GPU=()
    local idx=0
    launch_next() {
        local gpu="$1"
        [ "$idx" -lt "$total" ] || return 1
        local line="${QUEUE[$idx]}"; idx=$((idx + 1))
        dispatch "$line" "$gpu"
        PID_GPU[$LAST_PID]="$gpu"
        return 0
    }
    for gpu in "${SLOTS[@]}"; do launch_next "$gpu" || true; done
    while [ "${#PID_GPU[@]}" -gt 0 ] || [ "$idx" -lt "$total" ]; do
        if [ "${#PID_GPU[@]}" -eq 0 ]; then
            for gpu in "${SLOTS[@]}"; do launch_next "$gpu" || true; done
            [ "${#PID_GPU[@]}" -eq 0 ] && break
        fi
        wait -n 2>/dev/null
        for pid in "${!PID_GPU[@]}"; do
            if ! kill -0 "$pid" 2>/dev/null; then
                local gpu="${PID_GPU[$pid]}"
                unset 'PID_GPU[$pid]'
                wait "$pid" 2>/dev/null
                launch_next "$gpu" || true
            fi
        done
    done
    log "run_queue: $(basename "$man") complete ($(ls "$ROOT/results"/.done_* 2>/dev/null | wc -l) cells done overall)"
}

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

# ------------------------------------------------------------------ preflight
log "===== campaign start (stages: $STAGES) ====="
mkdir -p "$ROOT/results"
"$VENV_PY" -c "
import os; os.environ['USE_GPU_SIM']='1'
from qem_absorb import instruments, mitigation
import numpy as np
w = mitigation.richardson_weights([1.,2.,3.])
assert np.allclose(w, [3.,-3.,1.]), w
assert np.isclose(mitigation.variance_factor(w), 19.0)
print('preflight ok')
" || { log "PREFLIGHT FAILED - aborting before spending GPU time"; exit 1; }

if has_stage 2; then
    log "===== STAGE 2: breadth x taxonomy ====="
    build_stage2 "$MAN_DIR/stage2.manifest"; run_queue "$MAN_DIR/stage2.manifest"
fi
if has_stage 3; then
    log "===== STAGE 3: noise drift (Phase C) ====="
    build_stage3 "$MAN_DIR/stage3.manifest"; run_queue "$MAN_DIR/stage3.manifest"
fi
if has_stage 4; then
    log "===== STAGE 4: threats to validity ====="
    build_stage4 "$MAN_DIR/stage4.manifest"; run_queue "$MAN_DIR/stage4.manifest"
fi
log "===== qem campaign complete ====="
