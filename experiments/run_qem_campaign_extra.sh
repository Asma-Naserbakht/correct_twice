#!/usr/bin/env bash
# Follow-on stages, launched after run_qem_campaign.sh completes.
#
#   Stage 5  Trajectory-count convergence. This is the methodological
#            point: with n_traj=1 a trajectory simulator
#            returns one random realization rather than the channel's
#            expectation, and every downstream quantity then measures trajectory
#            randomness. That inverted the sign of nearly every early result
#            here. Sweeping n_traj shows where the estimator converges and
#            justifies the operating point with evidence rather than assertion.
#
#   Stage 6  Crossover refinement. Stage 2 located the P3 sign change near
#            severity 0.062 on an 0.05->0.075 grid segment. This adds a fine
#            severity grid there plus 10 more seeds, so the paper's central
#            number carries a real confidence interval.
#
# Separate file from the main campaign on purpose: bash reads a script
# incrementally, so editing a running one can corrupt its execution.
set -uo pipefail

QDIFF_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV_PY="${PYTHON:-python}"
ROOT="${ROOT:-$QDIFF_DIR/results/qem_campaign}"
LOG_DIR="$ROOT/logs"; MAN_DIR="$ROOT/manifests"; MANIFEST="$ROOT/runs.jsonl"

GPUS=(${GPUS:-0 1 2 3 4 5 6 7})
JOBS_PER_GPU="${JOBS_PER_GPU:-10}"
STAGES="${STAGES:-5 6}"

export USE_GPU_SIM=1 TORCH_COMPILE=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
mkdir -p "$ROOT/results" "$LOG_DIR" "$MAN_DIR"
cd "$QDIFF_DIR"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/controller_extra.log"; }

COMMON="--outdir $ROOT/results --manifest $MANIFEST --epochs 300 --refit_epochs 600 \
--bv_M 64 --bv_subset 256 --fit_traj 512 --traj_batch 64 --zne_scaling folding"

build_stage5() {
    local man="$1"; : > "$man"
    for ch in depolarizing phase_flip; do
        for sev in 0.05 0.10; do
            for nt in 1 2 4 8 16 32 64 128 256; do
                for sd in 0 1 2 3 4; do
                    echo "s5_ntraj${nt}_${ch}_${sev//./p}_s${sd}|--train_channel $ch --train_severity $sev --seed $sd --n_traj $nt" >> "$man"
                done
            done
        done
    done
    log "stage5 manifest: $(wc -l < "$man") cells"
}

build_stage6() {
    local man="$1"; : > "$man"
    # Fine grid across the located crossover, plus seeds 10-19 on the whole curve.
    for sev in 0.04 0.045 0.055 0.06 0.065 0.07 0.08 0.09; do
        for sd in 0 1 2 3 4 5 6 7 8 9; do
            echo "s6_fine_${sev//./p}_s${sd}|--train_channel depolarizing --train_severity $sev --seed $sd --n_traj 64" >> "$man"
        done
    done
    for sev in 0.01 0.02 0.03 0.05 0.075 0.10 0.125 0.15; do
        for sd in 10 11 12 13 14 15 16 17 18 19; do
            echo "s6_seed_${sev//./p}_s${sd}|--train_channel depolarizing --train_severity $sev --seed $sd --n_traj 64" >> "$man"
        done
    done
    log "stage6 manifest: $(wc -l < "$man") cells"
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

build_stage7() {
    # The n_traj sweep (stage 5) showed n_traj=64 is not fully converged: the
    # clean-trained gain still moves from -1.5 (64) to +2.5 (256). The P3
    # crossover severity therefore needs re-measuring at the converged budget.
    local man="$1"; : > "$man"
    for sev in 0.03 0.04 0.045 0.05 0.055 0.06 0.065 0.07 0.075 0.09; do
        for sd in 0 1 2 3 4 5 6 7 8 9; do
            echo "s7_conv_${sev//./p}_s${sd}|--train_channel depolarizing --train_severity $sev --seed $sd --n_traj 256 --traj_batch 128" >> "$man"
        done
    done
    log "stage7 manifest: $(wc -l < "$man") cells"
}

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }
log "===== extra campaign start (stages: $STAGES) ====="
if has_stage 5; then
    log "===== STAGE 5: n_traj convergence ====="
    build_stage5 "$MAN_DIR/stage5.manifest"; run_queue "$MAN_DIR/stage5.manifest"
fi
if has_stage 6; then
    log "===== STAGE 6: crossover refinement ====="
    build_stage6 "$MAN_DIR/stage6.manifest"; run_queue "$MAN_DIR/stage6.manifest"
fi
if has_stage 7; then
    log "===== STAGE 7: converged crossover (n_traj=256) ====="
    build_stage7 "$MAN_DIR/stage7.manifest"; run_queue "$MAN_DIR/stage7.manifest"
fi
log "===== qem extra campaign complete ====="
