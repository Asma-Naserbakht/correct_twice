#!/usr/bin/env python3
"""Pooling rules for the QEM absorption paper.

This module is the *only* place where "which rows go into which number" is
decided. Every table, figure and in-text macro in the paper routes through it,
so a claim can never be computed one way in a figure and another way in prose.

Background: the campaign ran in stages. Stage 2 is the main grid (9 channels
x 9 severities x 10 seeds); the other stages are targeted sub-grids that answer
one question each. Aggregating across stages would silently reweight the main
grid, so headline numbers pool stage 2 only and every other number names its
stage.
"""
from __future__ import annotations

import csv
from pathlib import Path

# --- stage map -------------------------------------------------------------
# Which stage answers which question. Quoted verbatim in the paper's Methods.
STAGES = {
    "s2": "main grid: 9 channels x 9 severities x 10 seeds, n_traj=64",
    "s3": "drift: train on one channel, test on another",
    "s4": "robustness ablations: dataset / head / train_traj / shots",
    "s5": "trajectory-count convergence, n_traj 1..256",
    "s6": "fine severity grid, n_traj=64",
    "s7": "fine severity grid re-run converged, n_traj=256 (P3 lower edge)",
    "s8": "width scaling, 4/8/12 qubits, corrected encoding",
    "s9": "upper severity edge converged, n_traj=256 (P3 upper edge)",
    "s10": "intercept intervention: linear vs linear_nobias",
    "s11": "theory fit: bias/variance vs the adapted reference",
}

# Severity above which accuracies approach the 3-class chance floor and all
# gains shrink toward zero for reasons unrelated to mitigation.
USABLE_SEVERITY_MAX = 0.15

REGIMES = ("clean_trained", "head_refit", "noise_aware_trained")
REGIME_LABEL = {
    "clean_trained": "clean-trained (un-adapted)",
    "head_refit": "head-refit (adapted readout)",
    "noise_aware_trained": "noise-aware (full retrain)",
}
REGIME_SHORT = {
    "clean_trained": "clean",
    "head_refit": "head-refit",
    "noise_aware_trained": "noise-aware",
}
ADAPTED = ("head_refit", "noise_aware_trained")

# Mitigation methods, in the order they appear in every table and legend.
# zne_poly2 is omitted: a degree-2 polynomial fit through three scales is the
# Richardson extrapolant, and the two agree to every digit in the campaign.
# The campaign nonetheless ran and archived both; see Methods.
METHODS = ("cdr", "pec", "readout_calibration", "zne_linear",
           "zne_exponential", "zne_richardson")
ALL_METHODS = METHODS + ("zne_poly2",)
METHOD_LABEL = {
    "cdr": "CDR",
    "pec": "exact inverse",
    "readout_calibration": "readout cal.",
    "zne_linear": "ZNE linear",
    "zne_exponential": "ZNE exp.",
    "zne_poly2": "ZNE poly-2",
    "zne_richardson": "ZNE Richardson",
    "raw": "raw",
    "raw_matched@3": "shot-matched control",
    "noiseless": "noiseless",
}
METHOD_KIND = {
    "cdr": "learned rescaling",
    "pec": "rescaling",
    "readout_calibration": "rescaling",
    "zne_linear": "extrapolation",
    "zne_exponential": "extrapolation",
    "zne_poly2": "extrapolation",
    "zne_richardson": "extrapolation",
}

CHANNEL_LABEL = {
    "amplitude_damping": "amplitude damping",
    "bit_flip": "bit flip",
    "bit_phase_flip": "bit-phase flip",
    "depolarizing": "depolarizing",
    "generalized_amplitude_damping": "gen.\\ amp.\\ damping",
    "phase_damping": "phase damping",
    "phase_flip": "phase flip",
    "readout_error": "readout error",
    "thermal_relaxation": "thermal relaxation",
}
# Non-unital channels carry a nonzero affine offset b; see Results S5.1.
NON_UNITAL = ("amplitude_damping", "generalized_amplitude_damping",
              "thermal_relaxation")

NUMERIC_EXCLUDE = {"prefix", "dataset", "head", "ansatz", "train_channel",
                   "test_channel", "regime", "method", "kind", "nonconverged",
                   "matched_condition", "bias_resolved", "near_chance"}


def load(csv_path: str | Path) -> list[dict]:
    """Read qem_rows.csv, coercing numeric columns and blanks to None."""
    rows = []
    with open(csv_path) as fh:
        for r in csv.DictReader(fh):
            for k, v in list(r.items()):
                if v in ("", "None"):
                    r[k] = None
                elif k not in NUMERIC_EXCLUDE:
                    try:
                        r[k] = float(v)
                    except ValueError:
                        pass
            r["stage"] = r["prefix"].split("_")[0]
            rows.append(r)
    return rows


# --- the screens -----------------------------------------------------------

def passes_screens(r: dict) -> bool:
    """Trainability and chance-floor screens, applied identically everywhere.

    `near_chance` marks cells whose accuracy sits at the 3-class chance floor;
    `nonconverged` lists the regimes in that cell whose loss pinned at ln(3).
    A row is screened out if its own regime failed to train.
    """
    if r.get("near_chance") == "True":
        return False
    nonconv = r.get("nonconverged") or ""
    return r["regime"] not in nonconv.split(",")


def in_usable_window(r: dict) -> bool:
    sev = r.get("test_severity")
    return sev is not None and sev <= USABLE_SEVERITY_MAX


def headline(rows: list[dict]) -> list[dict]:
    """THE pooling rule for every headline aggregate in the paper.

    Stage 2 only (the main grid), screened, inside the usable severity window.
    """
    return [r for r in rows
            if r["stage"] == "s2" and passes_screens(r) and in_usable_window(r)]


def stage(rows: list[dict], name: str, screened: bool = True, **kw) -> list[dict]:
    """Rows from one named stage, optionally screened and further filtered."""
    out = [r for r in rows if r["stage"] == name]
    if screened:
        out = [r for r in out if passes_screens(r)]
    for k, v in kw.items():
        out = [r for r in out if r.get(k) == v]
    return out
