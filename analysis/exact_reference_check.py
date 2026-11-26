#!/usr/bin/env python3
"""Exact density-matrix reference for the 4-qubit circuits of the main grid.

The trajectory simulator is validated channel by channel on one and two qubits
(experiments/validate_noise_vs_pennylane.py). This script closes the remaining
gap: it checks the *whole* noisy circuit used in the study, at 4 qubits, against
an independent exact simulation, and uses the exact values to measure how close
the noise is to an affine map without any trajectory sampling.

For each channel and seed it

  1. trains the noiseless classifier exactly as the main grid does;
  2. computes the noisy expectation values of the test inputs exactly, with
     PennyLane's density-matrix device (an independent implementation of the
     gates and of the channels);
  3. computes the same values with the trajectory simulator;
  4. fits the affine map z_ideal -> z_noisy on the exact values.

Runs on CPU in a few minutes:

    CUDA_VISIBLE_DEVICES="" python analysis/exact_reference_check.py

Writes data/exact_reference_check.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_GPU_SIM", "1")

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn

from qem_absorb.data import load_dataset
from qem_absorb.model import VQC
from qem_absorb.noise import NoiseCondition, exact_z, measure

REPO = Path(__file__).resolve().parent.parent

# Where inputs and outputs live. The repository holds code only: aggregated
# data, per-run results and the manuscript are kept outside it and located
# through these variables (defaults: ignored folders next to the code).
DATA = Path(os.environ.get("QEM_DATA_DIR", REPO / "data"))
RESULTS = Path(os.environ.get("QEM_RESULTS_DIR", REPO / "results"))
PAPER = Path(os.environ.get("QEM_PAPER_DIR", REPO / "paper"))
THERMAL_POPULATION = 0.05
CHANNELS = ("depolarizing", "bit_flip", "phase_flip", "bit_phase_flip",
            "phase_damping", "amplitude_damping",
            "generalized_amplitude_damping", "thermal_relaxation",
            "readout_error")


def reference_channel(name: str, p: float, wire: int):
    """PennyLane channel(s) equivalent to `name` at severity `p` on one wire."""
    if name == "bit_flip":
        return [qml.BitFlip(p, wires=wire)]
    if name == "phase_flip":
        return [qml.PhaseFlip(p, wires=wire)]
    if name == "bit_phase_flip":
        return [qml.PauliError("Y", p, wires=wire)]
    if name == "depolarizing":
        return [qml.DepolarizingChannel(p, wires=wire)]
    if name == "amplitude_damping":
        return [qml.AmplitudeDamping(p, wires=wire)]
    if name == "phase_damping":
        return [qml.PhaseDamping(p, wires=wire)]
    if name == "generalized_amplitude_damping":
        return [qml.GeneralizedAmplitudeDamping(p, THERMAL_POPULATION, wires=wire)]
    if name == "thermal_relaxation":
        gamma = 1.0 - math.exp(-p)
        return [qml.GeneralizedAmplitudeDamping(gamma, THERMAL_POPULATION, wires=wire),
                qml.PhaseDamping(min(1.0, 0.5 * p), wires=wire)]
    raise ValueError(name)


def exact_noisy_z(theta: np.ndarray, X: np.ndarray, channel: str, p: float,
                  n_qubits: int, n_layers: int) -> np.ndarray:
    """<Z_i> of the noisy circuit for every row of X, by density-matrix simulation."""
    dev = qml.device("default.mixed", wires=n_qubits)
    readout = channel == "readout_error"

    def noise():
        if readout:
            return
        for w in range(n_qubits):
            with qml.QueuingManager.stop_recording():
                ops = reference_channel(channel, p, w)
            for op in ops:
                qml.apply(op)

    @qml.qnode(dev)
    def circuit(x):
        for w in range(n_qubits):
            qml.RY(x[w], wires=w)
        noise()
        for layer in range(n_layers):
            th = theta[layer * n_qubits:(layer + 1) * n_qubits]
            for w in range(n_qubits):
                qml.RX(th[w], wires=w)
            for w in range(n_qubits - 1):
                qml.CNOT(wires=[w, w + 1])
            qml.CNOT(wires=[n_qubits - 1, 0])
            noise()
        return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

    out = np.array([np.asarray(circuit(x), dtype=float) for x in X])
    if readout:
        out = out * (1.0 - 2.0 * p)       # symmetric assignment error on <Z>
    return out


def affine_r2(Z0: np.ndarray, Zn: np.ndarray, diagonal: bool = False):
    """R^2 of the least-squares affine map Z0 -> Zn (full matrix or diagonal)."""
    if diagonal:
        z0c, znc = Z0 - Z0.mean(0), Zn - Zn.mean(0)
        a = (z0c * znc).sum(0) / np.clip((z0c ** 2).sum(0), 1e-30, None)
        b = Zn.mean(0) - a * Z0.mean(0)
        pred = Z0 * a + b
        A = np.diag(a)
    else:
        X1 = np.hstack([Z0, np.ones((len(Z0), 1))])
        coef, *_ = np.linalg.lstsq(X1, Zn, rcond=None)
        A, b = coef[:-1].T, coef[-1]
        pred = X1 @ coef
    ss_res = float(((Zn - pred) ** 2).sum())
    ss_tot = float(((Zn - Zn.mean(0)) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-30), A, b


def train_clean(Xtr, ytr, seed, n_qubits, n_layers, n_classes, epochs, lr):
    torch.manual_seed(seed)
    model = VQC(n_qubits, n_layers, n_classes, "basic_ansatz", "linear")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(model(Xtr), ytr)
        loss.backward()
        opt.step()
    return model, float(loss.item())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--severity", type=float, default=0.05)
    ap.add_argument("--n_traj", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--out", default=str(DATA / "exact_reference_check.json"))
    args = ap.parse_args()
    n_qubits, n_layers, n_classes = 4, 3, 3
    p = args.severity
    t0 = time.time()

    rows = []
    for seed in args.seeds:
        np.random.seed(seed)
        Xtr, ytr, Xte, yte, _ = load_dataset(
            "digits", n_qubits, n_classes, seed, device="cpu", encoding="pad",
            n_qubits=n_qubits)
        model, loss = train_clean(Xtr, ytr, seed, n_qubits, n_layers, n_classes,
                                  args.epochs, args.lr)
        theta = model.theta.detach().double().numpy()
        X = Xte.double().numpy()
        Z0 = exact_z(model, Xte).double().numpy()

        # the two simulators must agree on the noiseless circuit to rounding
        Z0_ref = exact_noisy_z(theta, X, "readout_error", 0.0, n_qubits, n_layers)
        noiseless_gap = float(np.abs(Z0 - Z0_ref).max())

        for ch in CHANNELS:
            Zx = exact_noisy_z(theta, X, ch, p, n_qubits, n_layers)
            cond = NoiseCondition(ch, p, THERMAL_POPULATION)
            half = args.n_traj // 2
            Za = measure(model, Xte, cond, n_traj=half, traj_batch=256,
                         noise_seed=1000 + seed).double().numpy()
            Zb = measure(model, Xte, cond, n_traj=half, traj_batch=256,
                         noise_seed=2000 + seed).double().numpy()
            Zt = 0.5 * (Za + Zb)
            # standard error of the trajectory mean, from the two half-blocks
            mc_sd = math.sqrt(float(((Za - Zb) ** 2).mean()) / 4.0)
            diff = Zt - Zx
            r2_full, A, b = affine_r2(Z0, Zx)
            r2_diag, Ad, bd = affine_r2(Z0, Zx, diagonal=True)
            rows.append({
                "seed": seed, "channel": ch, "severity": p,
                "n_test": int(len(X)), "n_traj": args.n_traj,
                "clean_final_loss": loss, "noiseless_gap": noiseless_gap,
                "traj_vs_exact_rms": float(np.sqrt((diff ** 2).mean())),
                "traj_vs_exact_max": float(np.abs(diff).max()),
                "traj_vs_exact_mean": float(diff.mean()),
                "traj_mc_sd": mc_sd,
                "alpha_exact_full": r2_full, "alpha_exact_diag": r2_diag,
                "diag_A": np.diag(A).tolist(), "norm_b": float(np.linalg.norm(b)),
                "offdiag_over_diag": float(
                    np.linalg.norm(A - np.diag(np.diag(A))) /
                    max(np.linalg.norm(np.diag(A)), 1e-30)),
            })
            r = rows[-1]
            print(f"seed {seed} {ch:30s} alpha={r2_full:.5f} diag={r2_diag:.5f} "
                  f"rms(traj-exact)={r['traj_vs_exact_rms']:.5f} "
                  f"mc_sd={mc_sd:.5f} |b|={r['norm_b']:.4f}", flush=True)

    payload = {
        "description": "Exact density-matrix reference for the 4-qubit main-grid circuit",
        "n_qubits": n_qubits, "n_layers": n_layers, "severity": p,
        "n_traj": args.n_traj, "seeds": args.seeds,
        "pennylane_version": qml.version(), "torch_version": torch.__version__,
        "wall_s": round(time.time() - t0, 1), "rows": rows,
    }
    Path(args.out).write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {args.out}  ({len(rows)} rows, {payload['wall_s']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
