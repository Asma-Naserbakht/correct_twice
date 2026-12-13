# Corrected twice

*When error mitigation hurts a trained quantum classifier.*

[Preprint](https://doi.org/10.5281/zenodo.25166618)


Code for a small simulation study of quantum error mitigation applied to a
trained variational quantum classifier. This repository contains code only:
no result files, no data and no manuscript.

## Summary

Error mitigation removes bias from a noisy expectation value and pays for it
with variance. If the expectation values are the input of a *trained* readout,
the readout can compensate for a systematic distortion by itself. We ask what
mitigation does to a model that has already adapted to the noise.

Setting: a 4-qubit, 3-layer variational classifier on a 3-class subset of the
scikit-learn `digits` data, simulated with a quantum-trajectory statevector
simulator under 9 single-qubit noise channels.

What we find in this setting:

1. The noisy expectation values are close to an affine function of the noiseless
   ones (affine R² ≥ 0.99 for every channel at p = 0.05).
2. Refitting only the affine readout on noisy data recovers up to about 12
   accuracy points, with no extra measurements.
3. On models adapted this way, all six mitigation estimators we tested lower
   accuracy on average relative to a control that spends the same measurement
   budget on plain averaging. On models trained without noise the result is
   mixed.
4. For depolarizing noise, removing the readout intercept removes the
   difference between adapted and un-adapted models, as a simple argument
   predicts.
5. A pilot on two IBM Quantum processors (10 seeds, 40 test points) shows the
   refitting effect on real devices.

## What this is not

- Not a new training method. Noise-aware training is prior art (for example
  QuantumNAT). The effect is an instance of train/test distribution shift.
- Not evidence about large circuits or useful tasks. Everything here is 4 to 12
  qubits on toy classification problems.
- Not a benchmark of production mitigation software. The estimators are
  implemented here; three of them use idealised knowledge of the noise, and the
  "exact inverse" is a stand-in for probabilistic error cancellation, not an
  implementation of it.
- Not a claim that published mitigation results are wrong.

## Repository layout

```
qem_absorb/      simulator, noise channels, mitigation estimators, instruments
experiments/     one-cell CLI (exp_absorption.py), grid launchers, aggregation,
                 channel validation, IBM hardware scripts
analysis/        scripts that turn aggregated results into every number, table
                 and figure of the report
tests/           unit tests of the estimators and instruments
```

## Where data and results go

Nothing produced by a run is tracked. By default the scripts read and write
three folders next to the code, all ignored by git:

```
data/            aggregated results (qem_rows.csv), run facts, validation
                 reports, hardware summaries
results/         per-run JSON files and logs
paper/           LaTeX sources; analysis/ writes generated/ and figures/ here
```

The analysis scripts take other locations from the environment variables
`QEM_DATA_DIR`, `QEM_RESULTS_DIR` and `QEM_PAPER_DIR`; the grid launchers take
the campaign folder from `ROOT`.

## Reproducing

**1. Tests and a single grid cell** (one GPU, about a minute):

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e ".[dev]"
pytest
python experiments/exp_absorption.py --train_channel depolarizing \
    --train_severity 0.05 --seed 0 --prefix demo --outdir results/demo \
    --refit_epochs 600 --bv_M 64
```

The result JSON contains accuracies for every estimator and training regime,
the affine fit, and the bias/variance decomposition.

**2. The full grid** (1740 cells; several hours on multiple GPUs):

```bash
python experiments/validate_noise_vs_pennylane.py   # writes data/noise_certification.json
GPUS="0 1" JOBS_PER_GPU=10 PYTHON=.venv/bin/python bash experiments/run_all.sh
python analysis/package_results.py                  # results/ -> data/qem_rows.csv
CUDA_VISIBLE_DEVICES="" python analysis/exact_reference_check.py
```

Runs are seeded; small differences are possible across hardware and library
versions. `validate_noise_vs_pennylane.py` compares every simulator channel
with PennyLane's density-matrix device, and `exact_reference_check.py`
compares the full 4-qubit noisy circuit with an exact simulation (CPU, about
10 minutes).

**3. Numbers, tables and figures** from the aggregated data:

```bash
python analysis/build_paper_assets.py    # -> paper/generated/
python analysis/paper_figures.py         # -> paper/figures/
```

### Hardware experiments

`experiments/hardware/` contains the scripts used for the IBM Quantum pilot.
They need an IBM Quantum account (`IBM_QUANTUM_TOKEN`, `IBM_QUANTUM_INSTANCE`
environment variables). The analysis reads per-seed summaries from
`data/hardware/`.

## Provenance

Every result file records its configuration, library versions, and the git
tree hashes of `qem_absorb/` and `experiments/`, so a result can be tied to
the exact code that produced it.

An AI coding assistant was used substantially for writing and refactoring
code. The authors reviewed the code and analysis and are responsible for the
content.

## Licence

MIT, see `LICENSE`. Third-party notices are in `NOTICE`.
