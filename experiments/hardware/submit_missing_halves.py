#!/usr/bin/env python3
"""Submit whichever half of each hardware seed is missing, then exit.

Each seed needs two jobs: train features and test features. Submitting them
sequentially means a seed left half-measured if the submitting process dies
while the first job sits in a queue -- and on the free tier queues run for
hours. This script closes that gap: it inspects the jobs already on the server,
works out which halves are missing, submits exactly those, and exits without
waiting. Nothing then depends on a local process staying alive.

Circuit parameters are read back out of the existing job rather than recomputed,
so the two halves of a seed are guaranteed to use identical theta even if the
optimiser is not perfectly reproducible.

Usage:
    IBM_QUANTUM_TOKEN=... IBM_QUANTUM_INSTANCE=<your-instance-crn> \\
      python submit_missing_halves.py [--limit 40] [--dry-run]
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hardware_absorption as H  # noqa: E402
from collect_hardware_results import identify, split_params  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from qiskit_ibm_runtime import QiskitRuntimeService
    kw = {"channel": "ibm_quantum_platform"}
    if os.environ.get("IBM_QUANTUM_TOKEN"):
        kw["token"] = os.environ["IBM_QUANTUM_TOKEN"]
    if os.environ.get("IBM_QUANTUM_INSTANCE"):
        kw["instance"] = os.environ["IBM_QUANTUM_INSTANCE"]
    svc = QiskitRuntimeService(**kw)

    have = defaultdict(dict)     # seed -> {split: (backend, theta, cfg)}
    for job in svc.jobs(limit=args.limit):
        status = str(job.status())
        if status in ("ERROR", "CANCELLED"):
            continue
        try:
            pub = job.inputs["pubs"][0]
            X, theta = split_params(pub[0], pub[2])
        except Exception:
            continue
        seed, split, _, cfg = identify(X)
        if seed is None:
            continue
        have[seed][split] = (job.backend().name, theta, cfg, status)
        print(f"  seed {seed:>2} {split:<5} {status:<8} {job.backend().name}")

    missing = [(s, sp) for s, parts in have.items()
               for sp in ("train", "test") if sp not in parts]
    if not missing:
        print("\nnothing missing -- every seed has both halves on the server")
        return 0

    print(f"\nmissing halves: {missing}")
    if args.dry_run:
        return 0

    for seed, split in sorted(missing):
        backend_name, theta, cfg, _ = next(iter(have[seed].values()))
        n_tr, n_te = cfg
        Xtr, _, Xte, _ = H.load_data(n_tr, n_te, seed=seed)
        X = Xtr if split == "train" else Xte
        backend = svc.backend(backend_name)
        # fire and forget: measure_features blocks on the result, so we rebuild
        # the pub here and submit without waiting
        from qiskit import transpile
        from qiskit_ibm_runtime import EstimatorV2

        qc, xp, tp = H.ansatz()
        isa = transpile(qc, backend=backend, optimization_level=3,
                        seed_transpiler=0)
        obs = [H._z_on(q) for q in range(H.N_QUBITS)]
        layout = isa.layout
        obs_isa = [o.apply_layout(layout) for o in obs] if layout else obs
        order = list(isa.parameters)
        idx = {p.name: i for i, p in enumerate(order)}
        vals = np.zeros((len(X), len(order)))
        for n, row in enumerate(X):
            for i in range(H.N_QUBITS):
                vals[n, idx[f"x{i}"]] = row[i]
            for i in range(len(theta)):
                vals[n, idx[f"t{i}"]] = theta[i]
        est = EstimatorV2(mode=backend)
        est.options.default_shots = args.shots
        job = est.run([(isa, [[o] for o in obs_isa],
                        vals.reshape(1, len(X), len(order)))])
        print(f"submitted seed {seed} {split} -> {job.job_id()} on {backend_name}")

    print("\nall halves are now on the server; no local process is needed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
