#!/usr/bin/env python3
"""Recover hardware absorption results from completed IBM Quantum jobs.

A free-tier queue can run for hours, far longer than the session that submitted
the work. This script makes that irrelevant: IBM stores both the results and the
job *inputs* server-side, so a finished experiment can be reconstructed later
from the job records alone, with no local state and no re-submission.

Reconstruction is exact rather than inferred. Each job carries its transpiled
circuit and its parameter array, so the encoded data rows and the trained circuit
parameters are read straight back out of the job. The seed is then identified by
matching those rows against the deterministic train/test split, and the readout
analysis is redone locally at zero quantum cost.

Usage:
    IBM_QUANTUM_TOKEN=... IBM_QUANTUM_INSTANCE=<your-instance-crn> \\
      python collect_hardware_results.py [--limit 40]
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

OUT = Path(H.OUT)


def split_params(circuit, params):
    """Recover (X, theta) from a job's parameter array via the circuit's order."""
    arr = np.asarray(params)
    arr = arr.reshape(-1, arr.shape[-1])          # (n_points, n_params)
    idx = {p.name: i for i, p in enumerate(circuit.parameters)}
    X = np.stack([arr[:, idx[f"x{i}"]] for i in range(H.N_QUBITS)], axis=1)
    n_theta = sum(1 for n in idx if n.startswith("t"))
    theta = np.array([arr[0, idx[f"t{i}"]] for i in range(n_theta)])
    return X, theta


# Split sizes actually used for hardware runs. The train/test partition depends
# on both sizes, so the candidate configurations have to be tried explicitly
# rather than inferred from the row count alone.
SPLIT_CANDIDATES = ((80, 40), (120, 60), (100, 50), (60, 30))


def identify(X, max_seed=10):
    """Which (seed, split, config) produced these encoded rows?"""
    for n_tr, n_te in SPLIT_CANDIDATES:
        if len(X) not in (n_tr, n_te):
            continue
        for s in range(max_seed):
            Xtr, ytr, Xte, yte = H.load_data(n_tr, n_te, seed=s)
            for name, ref, lab in (("train", Xtr, ytr), ("test", Xte, yte)):
                if ref.shape == X.shape and np.allclose(ref, X, atol=1e-9):
                    return s, name, lab, (n_tr, n_te)
    return None, None, None, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    from qiskit_ibm_runtime import QiskitRuntimeService
    kw = {"channel": "ibm_quantum_platform"}
    if os.environ.get("IBM_QUANTUM_TOKEN"):
        kw["token"] = os.environ["IBM_QUANTUM_TOKEN"]
    if os.environ.get("IBM_QUANTUM_INSTANCE"):
        kw["instance"] = os.environ["IBM_QUANTUM_INSTANCE"]
    svc = QiskitRuntimeService(**kw)

    found = defaultdict(dict)
    meta = {}
    for job in svc.jobs(limit=args.limit):
        if str(job.status()) != "DONE":
            print(f"  skip {job.job_id()[:14]} ({job.status()})")
            continue
        try:
            pub = job.inputs["pubs"][0]
            circuit, params = pub[0], pub[2]
            evs = np.asarray(job.result()[0].data.evs)
        except Exception as e:
            print(f"  skip {job.job_id()[:14]}: {type(e).__name__}")
            continue
        X, theta = split_params(circuit, params)
        seed, split, labels, cfg = identify(X)
        if seed is None:
            print(f"  skip {job.job_id()[:14]}: does not match any known split")
            continue
        Z = evs.reshape(H.N_QUBITS, len(X)).T
        found[seed][split] = (Z, labels, theta)
        meta.setdefault(seed, {})["cfg"] = cfg
        meta.setdefault(seed, {})["backend"] = job.backend().name
        try:
            meta[seed].setdefault("qpu_seconds", 0)
            meta[seed]["qpu_seconds"] += (job.metrics() or {}).get(
                "usage", {}).get("qpu_charge_time_seconds", 0)
        except Exception:
            pass
        print(f"  matched {job.job_id()[:14]} -> seed {seed} {split} "
              f"({len(X)} points, {meta[seed]['backend']})")

    written = 0
    for seed, parts in sorted(found.items()):
        if {"train", "test"} - set(parts):
            print(f"seed {seed}: incomplete ({sorted(parts)}), skipping")
            continue
        Ztr, ytr, theta = parts["train"]
        Zte, yte, _ = parts["test"]
        n_tr, n_te = meta[seed]["cfg"]
        Xtr_ref, _, Xte_ref, _ = H.load_data(n_tr, n_te, seed=seed)
        Ztr_ideal = H.statevector_features(Xtr_ref, theta)
        Zte_ideal = H.statevector_features(Xte_ref, theta)

        head_clean = H.fit_head(Ztr_ideal, ytr, seed=seed)
        head_refit = H.fit_head(Ztr, ytr, seed=seed)
        acc_clean = H.accuracy(Zte, yte, head_clean)
        acc_refit = H.accuracy(Zte, yte, head_refit)

        D = np.hstack([Zte_ideal, np.ones((len(Zte_ideal), 1))])
        A, *_ = np.linalg.lstsq(D, Zte, rcond=None)
        res = float(((Zte - D @ A) ** 2).sum())
        tot = float(((Zte - Zte.mean(0)) ** 2).sum())

        rec = {
            "backend": meta[seed]["backend"], "seed": seed,
            "shots": 1024, "scales": [1], "absorption_only": True,
            "n_train": len(Ztr), "n_test": len(Zte),
            "recovered_from_job_records": True,
            "qpu_seconds": meta[seed].get("qpu_seconds"),
            "accuracy": {
                "noiseless": H.accuracy(Zte_ideal, yte, head_clean),
                "clean_trained_raw": acc_clean, "head_refit_raw": acc_refit,
                "clean_trained_zne": acc_clean, "head_refit_zne": acc_refit,
            },
            "absorbed_points": acc_refit - acc_clean,
            "zne_gain_clean_trained": 0.0, "zne_gain_head_refit": 0.0,
            "alpha_device": 1.0 - res / max(tot, 1e-30),
            "A_diag": [float(x) for x in np.diag(A[:H.N_QUBITS])],
            "b": [float(x) for x in A[H.N_QUBITS]],
            "sum_w_squared": 1.0,
        }
        outdir = Path(args.out)
        outdir.mkdir(parents=True, exist_ok=True)
        p = outdir / (f"absorption_{rec['backend']}_f1_sh1024_te{len(Zte)}"
                      f"_s{seed}.json")
        p.write_text(json.dumps(rec, indent=1) + "\n")
        written += 1
        print(f"seed {seed} [{rec['backend']}]: clean {acc_clean:.2f}%  "
              f"refit {acc_refit:.2f}%  absorbed {rec['absorbed_points']:+.2f} pts "
              f"-> {p.name}")

    print(f"\nrecovered {written} complete seed(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
