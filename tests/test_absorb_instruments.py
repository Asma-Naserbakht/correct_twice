"""Certify the mechanism instruments against analytic ground truth.

This is the gate the campaign is not allowed to start without. The paper's
headline quantities -- the absorbable fraction alpha, and ZNE's variance
amplification -- are only worth measuring if the instruments that measure them
reproduce cases whose answers are known in closed form.

Same discipline as validate_noise_vs_pennylane.py, applied one level up.
"""
import os
import sys

os.environ.setdefault("USE_GPU_SIM", "1")
os.environ.setdefault("TORCH_COMPILE", "0")

import math

import numpy as np
import pytest
import torch

from qem_absorb import instruments, mitigation
from qem_absorb.model import VQC
from qem_absorb.noise import (NoiseCondition, NoiseAccountingError, SeedStream,
                          SeverityClipError, exact_z, measure)

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _model(n_qubits=4, n_layers=3, seed=0):
    torch.manual_seed(seed)
    return VQC(n_qubits, n_layers, 3).to(DEV)


def _angles(n=64, n_qubits=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, n_qubits, generator=g) * math.pi).to(DEV)


# ------------------------------------------------- extrapolator weights
def test_richardson_weights_are_the_textbook_values():
    w = mitigation.richardson_weights([1.0, 2.0, 3.0])
    assert np.allclose(w, [3.0, -3.0, 1.0])
    assert np.isclose(w.sum(), 1.0)          # unbiased on a constant
    assert np.isclose(mitigation.variance_factor(w), 19.0)


def test_poly2_on_three_points_equals_richardson():
    """Degree n-1 least squares is exact interpolation, so weights must match."""
    scales = [1.0, 2.0, 3.0]
    assert np.allclose(mitigation.poly_weights(scales, 2),
                       mitigation.richardson_weights(scales))


def test_extrapolator_variance_factors_are_ordered():
    """P5 predicts damage ordering follows sum(w^2); confirm they differ."""
    scales = [1.0, 2.0, 3.0]
    vf = {n: mitigation.variance_factor(f(scales))
          for n, f in mitigation.EXTRAPOLATORS.items()}
    assert vf["zne_linear"] < vf["zne_richardson"]
    assert np.isclose(vf["zne_richardson"], 19.0)


def test_richardson_matches_legacy_implementation():
    """The generic weight path must reproduce the reference richardson()."""
    import exp_absorption
    scales = [1.0, 2.0, 3.0]
    vals = [torch.randn(8, 4) for _ in scales]
    legacy = exp_absorption.richardson(scales, vals)
    new = mitigation.extrapolate(vals, mitigation.richardson_weights(scales))
    assert torch.allclose(legacy, new, atol=1e-5)


# --------------------------------------------- bias/variance instrument
def test_bias_variance_recovers_known_bias_and_variance():
    """Synthetic ground truth: constant bias plus iid Gaussian noise."""
    torch.manual_seed(0)
    N, F = 512, 4
    z_ideal = torch.randn(N, F)
    true_bias, true_sd = 0.3, 0.1
    draw = lambda m: z_ideal + true_bias + true_sd * torch.randn(N, F)

    res = instruments.bias_variance({"raw": draw}, z_ideal, M=200)["raw"]
    assert res["sq_bias"] == pytest.approx(F * true_bias ** 2, rel=0.05)
    assert res["variance"] == pytest.approx(F * true_sd ** 2, rel=0.05)
    assert res["mse"] == pytest.approx(res["mse_direct"], rel=0.05)


def test_bias_correction_removes_small_M_inflation():
    """Zero true bias: the plug-in estimate is pure variance until corrected."""
    torch.manual_seed(0)
    N, F, sd = 512, 4, 0.2
    z_ideal = torch.zeros(N, F)
    draw = lambda m: z_ideal + sd * torch.randn(N, F)

    for M in (8, 16, 64):
        r = instruments.bias_variance({"raw": draw}, z_ideal, M=M)["raw"]
        # Uncorrected estimate is inflated by ~var/M ...
        assert r["sq_bias_raw"] == pytest.approx(r["variance"] / M, rel=0.5)
        # ... and the corrected one sits near zero at every M.
        assert abs(r["sq_bias"]) < 0.3 * r["variance"] / M + 1e-3
        assert not r["bias_resolved"]   # must be quoted as an upper bound


def test_richardson_variance_amplification_is_19x_and_57x():
    """THE headline number: ZNE's cost, measured, against the analytic value.

    Independent shot noise at each scale, Richardson weights (3,-3,1):
      vs raw (same per-point budget)      -> sum(w^2)      = 19
      vs shot-matched (3x budget, var/3)  -> 3 * sum(w^2)  = 57
    """
    torch.manual_seed(0)
    N, F, sd, M = 256, 4, 0.05, 400
    z_ideal = torch.zeros(N, F)
    w = mitigation.richardson_weights([1.0, 2.0, 3.0])

    def raw(m):
        return z_ideal + sd * torch.randn(N, F)

    def zne(m):
        vals = [z_ideal + sd * torch.randn(N, F) for _ in range(3)]
        return mitigation.extrapolate(vals, w)

    def matched(m):
        # 3x the shots on one circuit => standard error divided by sqrt(3).
        return z_ideal + (sd / math.sqrt(3)) * torch.randn(N, F)

    res = instruments.bias_variance(
        {"raw": raw, "zne_richardson": zne, "raw_matched@zne_richardson": matched},
        z_ideal, M=M)

    assert res["zne_richardson"]["vaf_measured_vs_raw"] == pytest.approx(19.0, rel=0.12)
    assert res["zne_richardson"]["vaf_measured_vs_matched"] == pytest.approx(57.0, rel=0.15)


# ---------------------------------------------- absorbability instrument
def test_absorbability_phase_flip_is_the_exact_identity():
    """<Z> is invariant under Z conjugation, so A = I, b = 0 exactly.

    This is the P4 null control: zero bias to correct. If the instrument cannot
    return the identity here, every 'absorbable' claim is suspect.
    """
    model = _model()
    X = _angles(96)
    res = instruments.absorbability(
        model, X, NoiseCondition("phase_flip", 0.2), n_traj=256, traj_batch=64,
        seed_stream=SeedStream(0))
    A = np.asarray(res["A"])
    assert np.abs(A - np.eye(4)).max() < 0.05
    assert res["norm_b"] < 0.05
    assert res["alpha_r2_corrected"] > 0.99


def test_absorbability_readout_error_is_exact_scalar_shrinkage():
    """readout_error multiplies <Z> by (1-2p): A = (1-2p)I, analytically closed."""
    p = 0.1
    model = _model()
    X = _angles(96)
    res = instruments.absorbability(
        model, X, NoiseCondition("readout_error", p), n_traj=64, traj_batch=32,
        seed_stream=SeedStream(0))
    assert res["c_scalar"] == pytest.approx(1.0 - 2 * p, rel=0.02)
    assert res["rel_A_minus_cI"] < 0.05          # pure scalar, no off-diagonal
    assert res["cond_A"] == pytest.approx(1.0, rel=0.05)
    assert res["alpha_r2_corrected"] > 0.99


def test_absorbability_depolarizing_is_shrinkage_within_analytic_bound():
    """Depolarizing contracts every Pauli; entangling layers only contract more.

    So the weight-1 value (1-4p/3)^m is an upper bound on the measured scalar,
    and the shrinkage must be real (well below 1).
    """
    p, layers = 0.05, 3
    model = _model(n_layers=layers)
    X = _angles(96)
    res = instruments.absorbability(
        model, X, NoiseCondition("depolarizing", p), n_traj=256, traj_batch=64,
        seed_stream=SeedStream(0))
    bound = instruments.predicted_shrinkage("depolarizing", p, layers + 1)
    assert 0.0 < res["c_scalar"] <= bound + 0.02
    assert res["c_scalar"] < 1.0
    assert res["alpha_r2_corrected"] > 0.9      # depolarizing is highly absorbable


def test_absorbability_amplitude_damping_is_non_unital():
    """Non-unital channel must produce a nonzero offset b."""
    model = _model()
    X = _angles(96)
    res = instruments.absorbability(
        model, X, NoiseCondition("amplitude_damping", 0.1), n_traj=256,
        traj_batch=64, seed_stream=SeedStream(0))
    assert res["norm_b"] > 0.02


def test_drift_scalar_is_zero_when_train_equals_test():
    model = _model()
    X = _angles(96)
    cond = NoiseCondition("depolarizing", 0.05)
    res = instruments.absorbability(model, X, cond, n_traj=256, traj_batch=64,
                                    cond_ref=cond, seed_stream=SeedStream(0))
    assert res["drift"]["D_fro_minus_I"] < 0.25


# ------------------------------------------------------- measurement core
def test_trajectory_batching_matches_looped_measurement():
    """Batching tiles trajectories into the batch dim; it must be equivalent."""
    model = _model()
    X = _angles(64)
    cond = NoiseCondition("depolarizing", 0.1)
    a = measure(model, X, cond, n_traj=512, traj_batch=512)
    b = measure(model, X, cond, n_traj=512, traj_batch=16)
    se = 1.0 / math.sqrt(512)
    assert (a - b).abs().max().item() < 5 * se


def test_noise_accounting_is_exact():
    model = _model(n_layers=3)
    X = _angles(16)
    # 4 chunks x 1 repeat x (3 layers + 1 embedding) = 16
    measure(model, X, NoiseCondition("depolarizing", 0.1), n_traj=8,
            traj_batch=2, strict=True)
    assert model.noise_sites == 4


def test_noise_accounting_catches_silently_disabled_noise(monkeypatch):
    """A run that claims a severity but applies no noise must fail, not pass."""
    from qem_absorb import quantum_noise
    model = _model()
    X = _angles(16)
    monkeypatch.setattr(quantum_noise, "apply_quantum_noise",
                        lambda state, n, stage="layer": state)
    with pytest.raises(NoiseAccountingError):
        measure(model, X, NoiseCondition("depolarizing", 0.1), n_traj=4,
                strict=True)


def test_severity_scaling_refuses_to_clip():
    cond = NoiseCondition("depolarizing", 0.4)
    with pytest.raises(SeverityClipError):
        cond.scaled(3.0, mode="severity")
    clipped, _ = cond.scaled(3.0, mode="severity", allow_clip=True)
    assert clipped.severity == 1.0


def test_folding_returns_repeats_not_scaled_severity():
    cond = NoiseCondition("depolarizing", 0.1)
    scaled, repeats = cond.scaled(3.0, mode="folding")
    assert scaled.severity == 0.1 and repeats == 3


def test_folding_and_severity_scaling_diverge_as_theory_predicts():
    """Agree to O(p) at small p, diverge measurably at p=0.1.

    This is the bug that sat inside an earlier version of the ZNE code: severity is a per-application
    rate, so scaling it gives (1-4kp/3)^m where Richardson needs (1-4p/3)^(km).
    """
    from qem_absorb import quantum_noise as qn

    n, NT, theta = 2, 400_000, 0.8
    z_ideal = math.cos(theta)

    def contraction(p, k, mode):
        """Measured <Z>/<Z>_ideal for one injection point, vs closed form.

        Done at the channel level, not through the circuit: entangling layers
        map weight-1 Paulis to higher weight, which contract faster, so only
        here is the analytic value an equality rather than a bound.
        """
        state = torch.zeros(1, 1 << n, dtype=torch.complex64)
        state[0, 0] = 1.0
        c, s = math.cos(theta / 2), math.sin(theta / 2)
        ry = torch.tensor([[c, -s], [s, c]], dtype=torch.complex64)
        state = qn._apply_single_qubit_matrix(state, ry, 0, n).repeat(NT, 1)

        cond = NoiseCondition("depolarizing", p)
        scaled, repeats = cond.scaled(k, mode=mode)
        with qn.quantum_noise(scaled.to_config()), qn.noise_repeats(repeats):
            out = qn.apply_quantum_noise(state, n)
        probs = (out.real ** 2 + out.imag ** 2).reshape(NT, 2, 2)
        return ((probs[:, 0, :].sum(1) - probs[:, 1, :].sum(1)).mean().item()
                / z_ideal)

    # Folding is the k-fold composition Richardson assumes: (1 - 4p/3)^k.
    for k in (1, 2, 3):
        assert contraction(0.1, k, "folding") == pytest.approx(
            (1 - 4 * 0.1 / 3) ** k, abs=0.005)

    # Severity scaling instead gives (1 - 4kp/3), which agrees only to O(p).
    fold_small = contraction(0.01, 3, "folding")
    sev_small = contraction(0.01, 3, "severity")
    fold_large = contraction(0.10, 3, "folding")
    sev_large = contraction(0.10, 3, "severity")
    assert sev_small == pytest.approx(1 - 4 * 0.03 / 3, abs=0.005)
    assert sev_large == pytest.approx(1 - 4 * 0.30 / 3, abs=0.005)

    small_gap, large_gap = abs(fold_small - sev_small), abs(fold_large - sev_large)
    # True gap at p=0.10 is (1-4p/3)^3 - (1-4*3p/3) = 0.6510 - 0.60 = 0.051,
    # i.e. ~7.8% of the signal -- a systematic error sitting exactly where the
    # earlier version measured ZNE's sign change.
    assert small_gap < 0.01                      # negligible at p = 0.01
    assert large_gap > 0.04                      # material at p = 0.10
    assert large_gap > 5 * small_gap


def test_seeded_measurement_is_reproducible():
    model = _model()
    X = _angles(32)
    cond = NoiseCondition("depolarizing", 0.1)
    a = measure(model, X, cond, n_traj=16, noise_seed=1234)
    b = measure(model, X, cond, n_traj=16, noise_seed=1234)
    c = measure(model, X, cond, n_traj=16, noise_seed=5678)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_exact_z_is_noiseless_and_deterministic():
    model = _model()
    X = _angles(32)
    a, b = exact_z(model, X), exact_z(model, X)
    assert torch.equal(a, b)
    assert a.abs().max() <= 1.0 + 1e-5
