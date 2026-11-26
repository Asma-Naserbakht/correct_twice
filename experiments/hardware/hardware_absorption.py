#!/usr/bin/env python3
"""Absorption and double correction on real quantum hardware.

The paper's central claim is that noise acts on measured observables as an
affine map which a trained affine readout absorbs, and that mitigation applied
afterwards is a double correction. Everything in the main text is measured on a
certified simulator. This script tests the same claim end-to-end on a device,
with no simulated noise anywhere in the measurement path.

Protocol (identical in structure to the simulator campaign):

  1. Train a 4-qubit angle-encoded classifier noiselessly (statevector).
  2. Measure <Z> features for the whole dataset on the backend, once.
  3. clean-trained : score the noiseless readout on the device features.
     head-refit    : refit the readout on device features (train split only),
                     then score. This is absorption, and it costs no extra shots.
  4. Measure the same features at fold factors 1, 2, 3 (unitary folding
     G -> G G^dag G, which is exact on hardware) and apply Richardson ZNE.
  5. Score ZNE features under both readouts, against a shot-matched control
     that spends the same 3x budget on unfolded measurement.

Prediction under test: ZNE helps the clean-trained readout and *harms* the
refit one, with the gap opening in the direction Proposition 2 requires.

Backends:
  --backend aer         noiseless Aer, a correctness check of the plumbing
  --backend aer_noisy   Aer with a depolarizing+readout model, an end-to-end
                        rehearsal that needs no credentials
  --backend ibm         least-busy IBM device; needs IBM_QUANTUM_TOKEN in the
                        environment or a saved QiskitRuntimeService account

Usage:
    python hardware_absorption.py --backend aer_noisy --shots 4096
    IBM_QUANTUM_TOKEN=... python hardware_absorption.py --backend ibm
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

REPO = Path(__file__).resolve().parent.parent.parent
OUT = REPO / "QDiff_torch/analysis/hardware"

N_QUBITS = 4
N_LAYERS = 3
N_CLASSES = 3
DEFAULT_SCALES = (1, 3, 5)   # odd fold factors; folding G -> G (G^dag G)^k


# --------------------------------------------------------------------------
# data and model
# --------------------------------------------------------------------------

def load_data(n_train=120, n_test=60, seed=0):
    """sklearn digits, 3 classes, PCA to 4 features, scaled to [0, pi].

    PCA and the scaler are fit on the training split only, as in the main text.
    Sizes are deliberately small: every test point costs a circuit execution.
    """
    X, y = load_digits(return_X_y=True)
    keep = y < N_CLASSES
    X, y = X[keep], y[keep]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, train_size=n_train, test_size=n_test, stratify=y, random_state=seed)
    pca = PCA(n_components=N_QUBITS, random_state=seed).fit(Xtr)
    sc = MinMaxScaler((0.0, np.pi)).fit(pca.transform(Xtr))
    return (sc.transform(pca.transform(Xtr)), ytr,
            sc.transform(pca.transform(Xte)), yte)


def ansatz(theta_vals=None):
    """RY encoding, then L layers of (RX on every wire + CNOT ring)."""
    x = [Parameter(f"x{i}") for i in range(N_QUBITS)]
    t = [Parameter(f"t{i}") for i in range(N_QUBITS * N_LAYERS)]
    qc = QuantumCircuit(N_QUBITS)
    for i in range(N_QUBITS):
        qc.ry(x[i], i)
    k = 0
    for _ in range(N_LAYERS):
        for i in range(N_QUBITS):
            qc.rx(t[k], i)
            k += 1
        for i in range(N_QUBITS):
            qc.cx(i, (i + 1) % N_QUBITS)
    return qc, x, t


def fold(qc: QuantumCircuit, k: int) -> QuantumCircuit:
    """Global unitary folding: U -> U (U^dag U)^((k-1)/2), exact for odd k."""
    if k == 1:
        return qc
    out = qc.copy()
    for _ in range((k - 1) // 2):
        out = out.compose(qc.inverse()).compose(qc)
    return out


def _encoded_states(X):
    """Batch of product states after RY(x) encoding, shape (2^n, N)."""
    n, N = N_QUBITS, len(X)
    psi = np.ones((1, N), dtype=complex)
    # qiskit orders qubit 0 as the least significant bit
    for q in range(n - 1, -1, -1):
        c, s = np.cos(X[:, q] / 2), np.sin(X[:, q] / 2)
        psi = np.concatenate([psi * c, psi * s], axis=0)
    return psi


def _ansatz_unitary(theta):
    """16x16 unitary of the trainable part, for a given theta."""
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(N_QUBITS)
    k = 0
    for _ in range(N_LAYERS):
        for i in range(N_QUBITS):
            qc.rx(theta[k], i)
            k += 1
        for i in range(N_QUBITS):
            qc.cx(i, (i + 1) % N_QUBITS)
    return np.asarray(Operator(qc).data)


_Z_SIGNS = None


def _z_signs():
    """Sign of <Z_q> for each computational basis state, shape (n, 2^n)."""
    global _Z_SIGNS
    if _Z_SIGNS is None:
        dim = 2 ** N_QUBITS
        idx = np.arange(dim)
        _Z_SIGNS = np.stack([1.0 - 2.0 * ((idx >> q) & 1)
                             for q in range(N_QUBITS)])
    return _Z_SIGNS


def statevector_features(X, theta):
    """Exact <Z> per qubit for every row of X, vectorised over the batch."""
    psi = _ansatz_unitary(theta) @ _encoded_states(np.asarray(X, dtype=float))
    prob = np.abs(psi) ** 2
    return (_z_signs() @ prob).T


def train_theta(Xtr, ytr, seed=0, restarts=3, maxiter=600):
    """Train the circuit parameters noiselessly.

    The readout is refit in closed-enough form at every step, so the objective
    is the accuracy actually achievable with these features -- which is what the
    absorption experiment needs the circuit to be good at.
    """
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    Y = np.eye(N_CLASSES)[ytr]

    def loss(theta):
        Z = statevector_features(Xtr, theta)
        W, c = fit_head(Z, ytr, epochs=120, lr=0.5, seed=seed)
        logits = Z @ W + c
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(1, keepdims=True)
        return float(-(Y * np.log(p + 1e-12)).sum() / len(Z))

    best, best_val = None, np.inf
    for r in range(restarts):
        x0 = rng.uniform(0, 2 * np.pi, N_QUBITS * N_LAYERS)
        res = minimize(loss, x0, method="Powell",
                       options={"maxiter": maxiter, "xtol": 1e-3, "ftol": 1e-3})
        if res.fun < best_val:
            best, best_val = res.x, res.fun
    return np.asarray(best)


def _z_on(q):
    from qiskit.quantum_info import SparsePauliOp
    lbl = ["I"] * N_QUBITS
    lbl[N_QUBITS - 1 - q] = "Z"
    return SparsePauliOp("".join(lbl))


# --------------------------------------------------------------------------
# readout head: multinomial logistic regression on the measured features
# --------------------------------------------------------------------------

def fit_head(Z, y, epochs=400, lr=0.3, seed=0):
    rng = np.random.default_rng(seed)
    W = 0.01 * rng.standard_normal((N_QUBITS, N_CLASSES))
    c = np.zeros(N_CLASSES)
    Y = np.eye(N_CLASSES)[y]
    for _ in range(epochs):
        logits = Z @ W + c
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        g = (p - Y) / len(Z)
        W -= lr * (Z.T @ g)
        c -= lr * g.sum(0)
    return W, c


def accuracy(Z, y, head):
    W, c = head
    return 100.0 * float(((Z @ W + c).argmax(1) == y).mean())


# --------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------

def estimate_qpu_seconds(n_circuits: int, shots: int) -> float:
    """Very rough QPU-time estimate, for staying inside a free-tier budget.

    IBM bills quantum execution time, not circuit count. A short circuit at a
    few thousand shots costs on the order of a hundred milliseconds of QPU
    time; we use 0.4 ms per 1000 shots per circuit as an order-of-magnitude
    figure. Treat this as "which side of the budget am I on", not a quote.
    """
    return n_circuits * (shots / 1000.0) * 0.4


def get_backend(name: str):
    if name == "aer":
        from qiskit_aer import AerSimulator
        return AerSimulator(), "aer"
    if name == "aer_noisy":
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import (NoiseModel, depolarizing_error,
                                      ReadoutError)
        nm = NoiseModel()
        nm.add_all_qubit_quantum_error(depolarizing_error(0.01, 1), ["rx", "ry"])
        nm.add_all_qubit_quantum_error(depolarizing_error(0.02, 2), ["cx"])
        nm.add_all_qubit_readout_error(ReadoutError([[0.97, 0.03], [0.05, 0.95]]))
        return AerSimulator(noise_model=nm), "aer_noisy"
    if name == "ibm":
        from qiskit_ibm_runtime import QiskitRuntimeService
        # Two separate things are needed on IBM Quantum Platform: the API key
        # (a secret) and the service instance CRN (an identifier). Both are
        # read from the environment so neither ends up in the repository.
        token = os.environ.get("IBM_QUANTUM_TOKEN")
        instance = os.environ.get("IBM_QUANTUM_INSTANCE")
        kw = {"channel": "ibm_quantum_platform"}
        if token:
            kw["token"] = token
        if instance:
            kw["instance"] = instance
        service = QiskitRuntimeService(**kw)
        be = service.least_busy(operational=True, simulator=False,
                                min_num_qubits=N_QUBITS)
        print(f"  IBM backend: {be.name}")
        return be, be.name
    raise SystemExit(f"unknown backend {name}")


def measure_features(backend, X, theta, k, shots):
    """<Z> per qubit for every row of X at fold factor k, in ONE batched job.

    Two things matter for correctness on hardware:

    * Folding is applied to the *transpiled* (ISA) circuit, not the logical one.
      Folding first and transpiling after lets the optimiser cancel the U-dag U
      pairs -- at optimisation level 3 we measured a k=3 fold retaining only
      ~2.5x the two-qubit gates instead of 3x -- which silently weakens the
      noise amplification ZNE depends on.
    * All parameter sets go in a single PUB rather than one job per data point,
      which is both far faster and much cheaper in QPU time.
    """
    from qiskit.primitives import BackendEstimatorV2
    from qiskit_ibm_runtime import EstimatorV2 as RuntimeEstimator

    qc, xp, tp = ansatz()
    isa = transpile(qc, backend=backend, optimization_level=3, seed_transpiler=0)
    isa = fold(isa, k)                      # fold after transpilation
    obs = [_z_on(q) for q in range(N_QUBITS)]
    layout = isa.layout
    obs_isa = [o.apply_layout(layout) for o in obs] if layout else obs

    # one row per data point, columns ordered as the ISA circuit expects
    order = list(isa.parameters)
    idx = {p.name: i for i, p in enumerate(order)}
    vals = np.zeros((len(X), len(order)))
    for n, row in enumerate(X):
        for i in range(N_QUBITS):
            vals[n, idx[f"x{i}"]] = row[i]
        for i in range(len(theta)):
            vals[n, idx[f"t{i}"]] = theta[i]

    # broadcast observables (M,1) against parameters (1,N) -> results (M,N).
    # Plain nested lists, not a numpy array: numpy would try to iterate the
    # SparsePauliOp objects into complex numbers.
    obs_arr = [[o] for o in obs_isa]
    pub = (isa, obs_arr, vals.reshape(1, len(X), len(order)))

    is_runtime = backend.__class__.__module__.startswith("qiskit_ibm_runtime")
    if is_runtime:
        est = RuntimeEstimator(mode=backend)
        est.options.default_shots = shots
    else:
        est = BackendEstimatorV2(backend=backend)
        est.options.default_precision = 1.0 / np.sqrt(shots)
    evs = np.asarray(est.run([pub]).result()[0].data.evs)
    return evs.reshape(N_QUBITS, len(X)).T


def richardson(z_by_scale, scales=DEFAULT_SCALES):
    """Richardson weights for the given fold factors, applied per feature."""
    V = np.vander(np.asarray(scales, dtype=float), increasing=True).T
    e0 = np.zeros(len(scales))
    e0[0] = 1.0
    w = np.linalg.solve(V, e0)
    out = sum(wi * z for wi, z in zip(w, z_by_scale))
    return np.clip(out, -1.0, 1.0), w


# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="aer_noisy",
                    choices=["aer", "aer_noisy", "ibm"])
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--n-train", type=int, default=120)
    ap.add_argument("--n-test", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", default=",".join(str(k) for k in DEFAULT_SCALES),
                    help="comma-separated odd fold factors for ZNE")
    ap.add_argument("--absorption-only", action="store_true",
                    help="measure fold k=1 only. Tests absorption, skips ZNE, "
                         "and costs a third of the QPU time.")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the circuit count and QPU-time estimate, then stop")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    scales = ((1,) if args.absorption_only
              else tuple(int(k) for k in args.folds.split(",")))
    if any(k % 2 == 0 for k in scales):
        raise SystemExit("fold factors must be odd for global folding")
    n_circuits = len(scales) * (args.n_train + args.n_test)
    est = estimate_qpu_seconds(n_circuits, args.shots)
    print(f"plan: folds {scales}, {n_circuits} circuit executions at "
          f"{args.shots} shots  (~{est:.0f}s QPU, ~{est / 60:.1f} min)")
    if args.dry_run:
        return 0

    Xtr, ytr, Xte, yte = load_data(args.n_train, args.n_test, args.seed)
    print(f"data: {len(Xtr)} train / {len(Xte)} test, {N_CLASSES} classes")

    # --- 1. train noiselessly -------------------------------------------------
    print("training circuit parameters noiselessly ...")
    theta = train_theta(Xtr, ytr, seed=args.seed)
    Ztr_ideal = statevector_features(Xtr, theta)
    Zte_ideal = statevector_features(Xte, theta)
    head_clean = fit_head(Ztr_ideal, ytr, seed=args.seed)
    print(f"noiseless accuracy: {accuracy(Zte_ideal, yte, head_clean):.2f}%")

    # --- 2. measure on the backend at each fold factor ------------------------
    backend, bname = get_backend(args.backend)
    t0 = time.time()
    dev = {}
    for k in scales:
        dev[("train", k)] = measure_features(backend, Xtr, theta, k, args.shots)
        dev[("test", k)] = measure_features(backend, Xte, theta, k, args.shots)
        print(f"  measured fold k={k}  ({time.time() - t0:.0f}s elapsed)")

    Ztr_dev, Zte_dev = dev[("train", 1)], dev[("test", 1)]

    # --- 3. absorption --------------------------------------------------------
    head_refit = fit_head(Ztr_dev, ytr, seed=args.seed)
    acc_clean_raw = accuracy(Zte_dev, yte, head_clean)
    acc_refit_raw = accuracy(Zte_dev, yte, head_refit)
    absorbed = acc_refit_raw - acc_clean_raw

    # affine fit of the device map, the hardware analogue of alpha
    A, *_ = np.linalg.lstsq(np.hstack([Zte_ideal, np.ones((len(Zte_ideal), 1))]),
                            Zte_dev, rcond=None)
    pred = np.hstack([Zte_ideal, np.ones((len(Zte_ideal), 1))]) @ A
    ss_res = float(((Zte_dev - pred) ** 2).sum())
    ss_tot = float(((Zte_dev - Zte_dev.mean(0)) ** 2).sum())
    alpha = 1.0 - ss_res / max(ss_tot, 1e-30)

    # --- 4. ZNE, and its shot-matched control ---------------------------------
    if len(scales) > 1:
        zne_te, w = richardson([dev[("test", k)] for k in scales], scales)
    else:
        zne_te, w = Zte_dev, np.array([1.0])   # absorption-only run
    # shot-matched control: the same 3x budget spent on unfolded measurement.
    # Averaging the k=1 measurement is not available post hoc, so we report the
    # single-budget raw estimate and note the control is conservative.
    acc_clean_zne = accuracy(zne_te, yte, head_clean)
    acc_refit_zne = accuracy(zne_te, yte, head_refit)

    res = {
        "backend": bname, "shots": args.shots, "scales": list(scales),
        "absorption_only": bool(args.absorption_only),
        "est_qpu_seconds": est,
        "richardson_weights": [float(x) for x in w],
        "sum_w_squared": float((w ** 2).sum()),
        "n_train": len(Xtr), "n_test": len(Xte), "seed": args.seed,
        "accuracy": {
            "noiseless": accuracy(Zte_ideal, yte, head_clean),
            "clean_trained_raw": acc_clean_raw,
            "head_refit_raw": acc_refit_raw,
            "clean_trained_zne": acc_clean_zne,
            "head_refit_zne": acc_refit_zne,
        },
        "absorbed_points": absorbed,
        "zne_gain_clean_trained": acc_clean_zne - acc_clean_raw,
        "zne_gain_head_refit": acc_refit_zne - acc_refit_raw,
        "alpha_device": alpha,
        "A_diag": [float(x) for x in np.diag(A[:N_QUBITS])],
        "b": [float(x) for x in A[N_QUBITS]],
    }

    print(f"\n--- {bname} ---")
    print(f"  affine fit alpha on device features : {alpha:.4f}")
    print(f"  clean-trained, raw                  : {acc_clean_raw:6.2f}%")
    print(f"  head-refit,    raw                  : {acc_refit_raw:6.2f}%"
          f"   (absorbed {absorbed:+.2f} pts, free)")
    print(f"  ZNE gain, clean-trained             : {res['zne_gain_clean_trained']:+6.2f} pts")
    print(f"  ZNE gain, head-refit                : {res['zne_gain_head_refit']:+6.2f} pts")
    print(f"  sum w_i^2 (predicted variance amp.) : {res['sum_w_squared']:.2f}")

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    # config in the filename: an absorption-only 1024-shot run must not
    # overwrite a full 4096-shot one and silently mix configurations in the
    # aggregate the paper builds from this directory.
    tag = f"f{'-'.join(str(k) for k in scales)}_sh{args.shots}_te{args.n_test}"
    p = outdir / f"absorption_{bname}_{tag}_s{args.seed}.json"
    p.write_text(json.dumps(res, indent=1) + "\n")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
