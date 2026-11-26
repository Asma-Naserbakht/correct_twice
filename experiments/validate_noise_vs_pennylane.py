#!/usr/bin/env python3
"""Certify quantum_noise.py channels against PennyLane's exact Kraus channels.

Our noise modules are stochastic statevector trajectories. Their Monte-Carlo
average over many shots MUST converge to the exact channel that PennyLane
computes analytically on default.mixed. This reconstructs the post-noise density
matrix rho = <|psi><psi|> from our trajectories and compares it (Frobenius norm
and <Z>) to PennyLane's exact rho, across channels, severities, and input states.

A discrepancy far above the Monte-Carlo error (~1/sqrt(N)) means our channel is
physically wrong -- which would invalidate any noise-robustness finding, because
the noise being applied would not be the noise we claim.

Coverage: every channel that acts on the statevector, on BOTH a single qubit and
a 2-qubit register with entangled inputs. The 2-qubit cases are what catch wrong
per-qubit branch probabilities and wire-ordering errors, which single-qubit tests
are blind to.

Exits non-zero if any channel misses tolerance. Writes data/noise_certification.json.

Usage:
    python validate_noise_vs_pennylane.py            # full certification run
    python validate_noise_vs_pennylane.py --fast     # quick regression subset
"""
import os
os.environ.setdefault("USE_GPU_SIM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
import argparse
import importlib
import json
import math
import sys
from datetime import datetime, timezone

import numpy as np
import torch
import pennylane as qml

DEV = "cpu"  # exact reconstruction at n<=2 is tiny; keep deterministic/simple
THERMAL_POPULATION = 0.05  # bath excitation used for the generalized/thermal channels


def ry_state(theta):
    return np.array([math.cos(theta / 2), math.sin(theta / 2)], dtype=complex)


def _norm(v):
    return np.asarray(v, dtype=complex) / np.linalg.norm(v)


# ---------------------------------------------------------------- test states
STATES_1Q = {
    "|0>": _norm([1, 0]),
    "|1>": _norm([0, 1]),
    "|+>": _norm([1, 1]),
    "RY(0.4)": _norm(ry_state(0.4)),
    "RY(1.2)": _norm(ry_state(1.2)),
}

STATES_2Q = {
    # Entangled: the cases that expose wrong per-qubit probabilities.
    "bell": _norm([1, 0, 0, 1]),
    "generic-entangled": _norm([0.3, 0.1 + 0.2j, 0.5, 0.8]),
    # Asymmetric product state: exposes wire-ordering mistakes.
    "|0>|+>": _norm([1, 1, 0, 0]),
}


# ------------------------------------------------------- PennyLane references
def pl_ops(name, p, wire, thermal_population=THERMAL_POPULATION):
    """Exact reference channel(s) for `name` at severity `p` on one wire.

    Returned as a list so composed channels (thermal relaxation) can be
    expressed as the same composition our implementation uses.
    """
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
        # PennyLane's `p` weights the *upward* (excitation) Kraus branch --
        # verified from compute_kraus_matrices -- so it maps to our bath
        # excitation directly, not to its complement.
        return [qml.GeneralizedAmplitudeDamping(p, thermal_population, wires=wire)]
    if name == "thermal_relaxation":
        gamma = 1.0 - math.exp(-p)
        return [
            qml.GeneralizedAmplitudeDamping(gamma, thermal_population, wires=wire),
            qml.PhaseDamping(min(1.0, 0.5 * p), wires=wire),
        ]
    if name == "coherent_over_rotation":
        return [qml.RX(p, wires=wire)]
    raise ValueError(name)


CHANNELS = [
    "bit_flip",
    "phase_flip",
    "bit_phase_flip",
    "depolarizing",
    "amplitude_damping",
    "phase_damping",
    "generalized_amplitude_damping",
    "thermal_relaxation",
    "coherent_over_rotation",
]


def pennylane_rho(state_vec, name, p, n_qubits):
    dev = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(dev)
    def circ():
        qml.StatePrep(state_vec, wires=range(n_qubits))
        for wire in range(n_qubits):
            # Building an op inside a QNode queues it; suppress that so each
            # channel is queued exactly once by the explicit qml.apply below.
            with qml.QueuingManager.stop_recording():
                ops = pl_ops(name, p, wire)
            for op in ops:
                qml.apply(op)
        return qml.density_matrix(wires=range(n_qubits))

    return np.array(circ())


def ours_rho(qn, state_vec, name, p, n_qubits, shots):
    cfg = qn.QuantumNoiseConfig(
        noise_type=name,
        severity=p,
        enabled=True,
        seed=None,
        thermal_population=THERMAL_POPULATION,
    )
    sv = torch.tensor(state_vec, dtype=torch.complex64, device=DEV)
    batch = sv.unsqueeze(0).repeat(shots, 1)
    with qn.quantum_noise(cfg):
        out = qn.apply_quantum_noise(batch, n_qubits, stage="layer")
    out = out / torch.linalg.vector_norm(out, dim=1, keepdim=True).clamp_min(1e-12)
    psi = out.cpu().numpy()
    return np.einsum("ni,nj->ij", psi, np.conj(psi)) / shots


def zexp(rho):
    """<Z> on the first qubit (population difference), for readable diagnostics."""
    dim = rho.shape[0]
    half = dim // 2
    return float(np.real(np.trace(rho[:half, :half]) - np.trace(rho[half:, half:])))


# ------------------------------------------------------------------ the check
def certify(module_name="qem_absorb.quantum_noise", shots=40000, severities=(0.1, 0.3, 0.5, 0.8, 1.0),
            include_2q=True, verbose=True):
    qn = importlib.import_module(module_name)
    mc = 1.0 / math.sqrt(shots)
    tol = 8 * mc

    cases = [(1, STATES_1Q)]
    if include_2q:
        cases.append((2, STATES_2Q))

    results = {}
    if verbose:
        print(f"module={module_name}  N={shots} trajectories  MC error ~{mc:.4f}  "
              f"tolerance {tol:.4f}\n")

    for name in CHANNELS:
        if verbose:
            print(f"===== {name} =====")
        worst = 0.0
        worst_at = None
        for n_qubits, states in cases:
            for p in severities:
                for label, sv in states.items():
                    ref = pennylane_rho(sv, name, p, n_qubits)
                    our = ours_rho(qn, sv, name, p, n_qubits, shots)
                    d_f = float(np.linalg.norm(our - ref))
                    d_z = abs(zexp(our) - zexp(ref))
                    if d_f > worst:
                        worst, worst_at = d_f, f"n={n_qubits} p={p} {label}"
                    if verbose and (d_f > tol or (p == 1.0 and n_qubits == 2)):
                        flag = "  <== MISMATCH" if d_f > tol else ""
                        print(f"  n={n_qubits} p={p:<4} {label:18s} "
                              f"||drho||={d_f:.4f}  |dZ|={d_z:.4f}  "
                              f"(ref Z={zexp(ref):+.3f} our Z={zexp(our):+.3f}){flag}")
        ok = worst <= tol
        results[name] = {"worst_frobenius": round(worst, 5), "worst_case": worst_at,
                         "tolerance": round(tol, 5), "certified": ok}
        if verbose:
            print(f"  --> worst ||drho||_F: {worst:.4f} at {worst_at}  "
                  f"[{'OK' if ok else 'WRONG'}]\n")
    return results


def check_readout_error(qn):
    """readout_error never touches the state; it rescales expectations by (1-2p).

    Certified analytically rather than against a density matrix.
    """
    cfg = qn.QuantumNoiseConfig(noise_type="readout_error", severity=0.3, enabled=True)
    ev = torch.tensor([[1.0, -1.0, 0.5]])
    with qn.quantum_noise(cfg):
        out = qn.apply_readout_noise(ev)
        state = torch.tensor([[1.0 + 0j, 0.0 + 0j]])
        untouched = torch.allclose(qn.apply_quantum_noise(state.clone(), 1), state)
    scaled = torch.allclose(out, ev * (1.0 - 2.0 * 0.3))
    return bool(scaled and untouched)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default="qem_absorb.quantum_noise",
                    help="Noise module to certify (e.g. torch_q_diff.noise)")
    ap.add_argument("--shots", type=int, default=40000)
    ap.add_argument("--fast", action="store_true",
                    help="Quick subset: fewer shots and severities")
    ap.add_argument("--output", default="data/noise_certification.json")
    ap.add_argument("--no_write", action="store_true")
    args = ap.parse_args()

    shots = 4000 if args.fast else args.shots
    severities = (0.3, 1.0) if args.fast else (0.1, 0.3, 0.5, 0.8, 1.0)

    results = certify(args.module, shots=shots, severities=severities)
    qn = importlib.import_module(args.module)
    readout_ok = check_readout_error(qn)
    results["readout_error"] = {"worst_frobenius": 0.0, "worst_case": "analytic",
                                "tolerance": 0.0, "certified": readout_ok}

    print("===== SUMMARY (worst Frobenius error per channel) =====")
    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["worst_frobenius"]):
        verdict = "OK" if r["certified"] else "WRONG"
        print(f"  {name:32s} worst={r['worst_frobenius']:.4f}  [{verdict}]")

    n_ok = sum(1 for r in results.values() if r["certified"])
    print(f"\n{n_ok}/{len(results)} channels certified.")

    if not args.no_write:
        payload = {
            "generated": datetime.now(timezone.utc).isoformat(),
            "module": args.module,
            "trajectories": shots,
            "severities": list(severities),
            "thermal_population": THERMAL_POPULATION,
            "qubit_counts": [1, 2],
            "pennylane_version": qml.version(),
            "torch_version": torch.__version__,
            "all_certified": n_ok == len(results),
            "channels": results,
        }
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.output)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"wrote {path}")

    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
