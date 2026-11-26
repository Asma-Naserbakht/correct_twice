#!/usr/bin/env python3
"""Double correction and the intercept intervention, on hardware, at zero extra cost.

PEC and readout calibration are rescaling maps: given the measured affine map
(A, b) they return (z - b)/A, using only the unfolded k=1 measurements. Those
measurements are already on the server from the absorption runs, so the whole
mitigation comparison -- including the intercept intervention that is the
paper's causal test -- can be evaluated post hoc without consuming a single
additional second of quantum processor time.

What this tests on hardware:

  * Proposition 2. Mitigation should help the clean-trained readout and harm the
    refit one, because the refit weights already absorbed the map being undone.
  * Corollary 1. For a rescaling and an intercept-free readout, argmax is
    invariant, so the effect should be exactly zero in every regime.

The affine map is fitted on the training split only and applied to the test
split, so no test information leaks into the mitigation.

Usage:
    IBM_QUANTUM_TOKEN=... IBM_QUANTUM_INSTANCE=<your-instance-crn> \\
      python hardware_mitigation_posthoc.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hardware_absorption as H  # noqa: E402
from collect_hardware_results import identify, split_params  # noqa: E402


def fit_head_nobias(Z, y, epochs=400, lr=0.3, seed=0):
    """Multinomial logistic readout with no intercept term."""
    rng = np.random.default_rng(seed)
    W = 0.01 * rng.standard_normal((H.N_QUBITS, H.N_CLASSES))
    Y = np.eye(H.N_CLASSES)[y]
    for _ in range(epochs):
        logits = Z @ W
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        W -= lr * (Z.T @ ((p - Y) / len(Z)))
    return W, np.zeros(H.N_CLASSES)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--floor", type=float, default=0.05,
                    help="conditioning floor on |diag(A)|. Inverting a nearly "
                         "destroyed observable amplifies it without limit, so a "
                         "real PEC implementation would decline to invert it; "
                         "this is the threshold at which we decline too.")
    ap.add_argument("--out", default=str(H.OUT))
    args = ap.parse_args()

    from qiskit_ibm_runtime import QiskitRuntimeService
    kw = {"channel": "ibm_quantum_platform"}
    if os.environ.get("IBM_QUANTUM_TOKEN"):
        kw["token"] = os.environ["IBM_QUANTUM_TOKEN"]
    if os.environ.get("IBM_QUANTUM_INSTANCE"):
        kw["instance"] = os.environ["IBM_QUANTUM_INSTANCE"]
    svc = QiskitRuntimeService(**kw)

    parts = defaultdict(dict)
    backends = {}
    for job in svc.jobs(limit=args.limit):
        if str(job.status()) != "DONE":
            continue
        try:
            pub = job.inputs["pubs"][0]
            X, theta = split_params(pub[0], pub[2])
            evs = np.asarray(job.result()[0].data.evs)
        except Exception:
            continue
        seed, split, labels, cfg = identify(X)
        if seed is None:
            continue
        parts[seed][split] = (evs.reshape(H.N_QUBITS, len(X)).T, labels, theta, cfg)
        backends[seed] = job.backend().name

    rows = []
    for seed, p in sorted(parts.items()):
        if {"train", "test"} - set(p):
            continue
        Ztr, ytr, theta, cfg = p["train"]
        Zte, yte, _, _ = p["test"]
        n_tr, n_te = cfg
        Xtr, _, Xte, _ = H.load_data(n_tr, n_te, seed=seed)
        Ztr_ideal = H.statevector_features(Xtr, theta)
        Zte_ideal = H.statevector_features(Xte, theta)

        # Fit the affine map on TRAIN only, then invert it on TEST.
        D = np.hstack([Ztr_ideal, np.ones((len(Ztr_ideal), 1))])
        M, *_ = np.linalg.lstsq(D, Ztr, rcond=None)
        a, b = np.diag(M[:H.N_QUBITS]).copy(), M[H.N_QUBITS]
        small = np.abs(a) < args.floor
        a[small] = np.sign(a[small] + 1e-12) * args.floor

        mitigated = np.clip((Zte - b) / a, -1.0, 1.0)

        for head_kind, fit in (("linear", H.fit_head),
                               ("linear_nobias", fit_head_nobias)):
            h_clean = fit(Ztr_ideal, ytr, seed=seed)
            h_refit = fit(Ztr, ytr, seed=seed)
            for regime, head in (("clean_trained", h_clean), ("head_refit", h_refit)):
                raw = H.accuracy(Zte, yte, head)
                mit = H.accuracy(mitigated, yte, head)
                rows.append({"seed": seed, "backend": backends[seed],
                             "head": head_kind, "regime": regime,
                             "raw": raw, "mitigated": mit, "gain": mit - raw})

    if not rows:
        print("no complete seeds found")
        return 1

    out = Path(args.out) / f"hardware_mitigation_posthoc_floor{args.floor:g}.json"
    out.write_text(json.dumps(rows, indent=1) + "\n")

    print(f"PEC-style rescaling on hardware measurements, {len(set(r['seed'] for r in rows))} seeds")
    print(f"\n{'head':>14} {'regime':>14} {'raw':>7} {'mitigated':>10} {'gain':>16}")
    summary = {}
    for head in ("linear", "linear_nobias"):
        for regime in ("clean_trained", "head_refit"):
            sel = [r for r in rows if r["head"] == head and r["regime"] == regime]
            g = np.array([r["gain"] for r in sel])
            raw = np.mean([r["raw"] for r in sel])
            mit = np.mean([r["mitigated"] for r in sel])
            se = g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else 0.0
            summary[(head, regime)] = (g.mean(), se)
            print(f"{head:>14} {regime:>14} {raw:7.2f} {mit:10.2f} "
                  f"{g.mean():+9.2f} +- {se:5.2f}")
    print(f"\nclean-vs-adapted gap, with intercept   : "
          f"{summary[('linear','clean_trained')][0] - summary[('linear','head_refit')][0]:+.2f} pts")
    print(f"clean-vs-adapted gap, without intercept: "
          f"{summary[('linear_nobias','clean_trained')][0] - summary[('linear_nobias','head_refit')][0]:+.2f} pts")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
