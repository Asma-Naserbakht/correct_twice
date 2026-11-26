#!/usr/bin/env bash
# Final experiment set for the paper.
#
#   Stage 8   Scale (threat #1), done correctly. The earlier stage-4 attempt tied
#             n_features to n_qubits, so 8/12-qubit runs were fed 8/12 PCA
#             components of a 3-class problem -- mostly noise directions -- and
#             never trained (36-43% against a 33% floor). Diagnosed 2026-07-26:
#             with n_features=4 padded onto the extra wires, 8q reaches 86.7% and
#             12q reaches 87.1%, both above the 4-qubit baseline. Two axes here:
#             (a) width at fixed information (n_features=4, pad) -- isolates
#             circuit width, the clean test; (b) a genuinely harder problem
#             (n_features=n_qubits) at the depth that trains (L=6).
#
#   Stage 9   Upper edge of ZNE's benefit window, at the converged trajectory
#             budget. The lower edge is 0.0512 (stage 7, n_traj=256); the upper
#             edge is still only known from the unconverged n_traj=64 grid.
#
#   Stage 10  Proposition 2 test. For depolarizing the noise map is A=cI, so an
#             adapted readout holds W/c and mitigation rescales logits uniformly.
#             argmax is invariant to uniform positive scaling -- so WITHOUT an
#             intercept the double-correction harm should largely vanish, while
#             WITH one it should not. A direct, falsifiable test of the mechanism.
set -uo pipefail

QDIFF_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV_PY="${PYTHON:-python}"
ROOT="${ROOT:-$QDIFF_DIR/results/qem_campaign}"
LOG_DIR="$ROOT/logs"; MAN_DIR="$ROOT/manifests"; MANIFEST="$ROOT/runs.jsonl"

GPUS=(${GPUS:-0 1 2 3 4 5 6 7})
JOBS_PER_GPU="${JOBS_PER_GPU:-10}"
STAGES="${STAGES:-11}"

export USE_GPU_SIM=1 TORCH_COMPILE=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
mkdir -p "$ROOT/results" "$LOG_DIR" "$MAN_DIR"
cd "$QDIFF_DIR"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/controller_s11.log"; }

COMMON="--outdir $ROOT/results --manifest $MANIFEST --refit_epochs 600 \
--bv_M 64 --bv_subset 256 --fit_traj 512 --zne_scaling folding"

build_stage11() {
    # Re-measure the core grid with the corrected Proposition-2 reference:
    # bias against the ADAPTED target E[z_noisy], not against z_ideal.
    local man="$1"; : > "$man"
    for ch in depolarizing amplitude_damping phase_flip bit_flip; do
        for sev in 0.03 0.05 0.075 0.10 0.125; do
            for sd in 0 1 2 3 4; do
                echo "s11_${ch}_${sev//./p}_s${sd}|--train_channel $ch --train_severity $sev --seed $sd --n_qubits 4 --n_layers 3 --epochs 300 --n_traj 64 --traj_batch 64" >> "$man"
            done
        done
    done
    log "stage11 manifest: $(wc -l < "$man") cells"
}

build_stage8() {
    local man="$1"; : > "$man"
    for q in 4 8 12; do
        for sev in 0.03 0.05 0.075 0.10; do
            for sd in 0 1 2 3 4; do
                echo "s8_w${q}_${sev//./p}_s${sd}|--n_qubits $q --n_features 4 --encoding pad --n_layers 3 --epochs 300 --lr 0.05 --train_channel depolarizing --train_severity $sev --seed $sd --n_traj 64 --traj_batch 32" >> "$man"
            done
        done
    done
    for sev in 0.03 0.05 0.075 0.10; do
        for sd in 0 1 2 3 4; do
            echo "s8_hard8_${sev//./p}_s${sd}|--n_qubits 8 --n_features 8 --n_layers 6 --epochs 800 --lr 0.05 --train_channel depolarizing --train_severity $sev --seed $sd --n_traj 64 --traj_batch 32" >> "$man"
        done
    done
    log "stage8 manifest: $(wc -l < "$man") cells"
}

build_stage9() {
    local man="$1"; : > "$man"
    for sev in 0.10 0.11 0.125 0.14 0.15 0.175; do
        for sd in 0 1 2 3 4 5 6 7 8 9; do
            echo "s9_upper_${sev//./p}_s${sd}|--n_qubits 4 --n_layers 3 --epochs 300 --train_channel depolarizing --train_severity $sev --seed $sd --n_traj 256 --traj_batch 128" >> "$man"
        done
    done
    log "stage9 manifest: $(wc -l < "$man") cells"
}

build_stage10() {
    local man="$1"; : > "$man"
    for head in linear linear_nobias; do
        for sev in 0.03 0.05 0.075 0.10; do
            for sd in 0 1 2 3 4 5 6 7 8 9; do
                echo "s10_${head}_${sev//./p}_s${sd}|--head $head --n_qubits 4 --n_layers 3 --epochs 300 --train_channel depolarizing --train_severity $sev --seed $sd --n_traj 256 --traj_batch 128" >> "$man"
            done
        done
    done
    log "stage10 manifest: $(wc -l < "$man") cells"
}

dispatch() {
    local line="$1" gpu="$2"
    local prefix="${line%%|*}" cell_args="${line#*|}"
    local done_mark="$ROOT/results/.done_${prefix}"
    if [ -f "$done_mark" ]; then log "SKIP $prefix"; ( exit 0 ) & LAST_PID=$!; return; fi
    (
        log "START $prefix gpu=$gpu"
        # shellcheck disable=SC2086
        CUDA_VISIBLE_DEVICES="$gpu" "$VENV_PY" -u experiments/exp_absorption.py \
            $COMMON --prefix "$prefix" $cell_args > "$LOG_DIR/${prefix}.log" 2>&1
        if [ $? -eq 0 ]; then touch "$done_mark"; log "DONE $prefix";
        else log "FAILED $prefix"; fi
    ) &
    LAST_PID=$!
}

run_queue() {
    local man="$1"
    mapfile -t QUEUE < <(grep -v '^[[:space:]]*$' "$man")
    local total=${#QUEUE[@]}
    log "run_queue: $total cells"
    [ "$total" -eq 0 ] && return 0
    local -a SLOTS=()
    for ((r = 0; r < JOBS_PER_GPU; r++)); do for g in "${GPUS[@]}"; do SLOTS+=("$g"); done; done
    declare -A PID_GPU=()
    local idx=0
    launch_next() {
        local gpu="$1"
        [ "$idx" -lt "$total" ] || return 1
        local line="${QUEUE[$idx]}"; idx=$((idx + 1))
        dispatch "$line" "$gpu"; PID_GPU[$LAST_PID]="$gpu"; return 0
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
                local gpu="${PID_GPU[$pid]}"; unset 'PID_GPU[$pid]'
                wait "$pid" 2>/dev/null; launch_next "$gpu" || true
            fi
        done
    done
    log "run_queue complete"
}

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }
log "===== final campaign start (stages: $STAGES) ====="
if has_stage 11; then
    log "===== STAGE 11: corrected Prop-2 decomposition ====="
    build_stage11 "$MAN_DIR/stage11.manifest"; run_queue "$MAN_DIR/stage11.manifest"
fi
if has_stage 8; then
    log "===== STAGE 8: scale, corrected ====="
    build_stage8 "$MAN_DIR/stage8.manifest"; run_queue "$MAN_DIR/stage8.manifest"
fi
if has_stage 9; then
    log "===== STAGE 9: upper edge of benefit window (n_traj=256) ====="
    build_stage9 "$MAN_DIR/stage9.manifest"; run_queue "$MAN_DIR/stage9.manifest"
fi
if has_stage 10; then
    log "===== STAGE 10: Proposition 2, no-intercept readout ====="
    build_stage10 "$MAN_DIR/stage10.manifest"; run_queue "$MAN_DIR/stage10.manifest"
fi
log "===== qem final campaign complete ====="
