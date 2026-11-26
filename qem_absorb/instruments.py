"""Direct measurement of the two mechanisms the report describes.

An earlier version measured only downstream accuracy, which leaves both central claims --
that noise acts as an invertible affine map on the measured observables, and
that ZNE trades bias for variance -- as assertions a reader could attribute to
shot noise. These instruments measure them.

Both are validated against analytic ground truth before being trusted; see
``tests/test_absorb_instruments.py``. That is the same discipline
``validate_noise_vs_pennylane.py`` applies to the channels themselves.
"""

from __future__ import annotations

import numpy as np
import torch

from .noise import NoiseCondition, exact_z, measure


# ------------------------------------------------------------ absorbability
def _affine_fit(Z0: np.ndarray, Zn: np.ndarray):
    """Least squares [A|b] mapping Z0 -> Zn. Returns (A, b, residuals)."""
    design = np.concatenate([Z0, np.ones((Z0.shape[0], 1))], axis=1)
    sol, *_ = np.linalg.lstsq(design, Zn, rcond=None)
    A, b = sol[:-1].T, sol[-1]
    pred = Z0 @ A.T + b
    return A, b, Zn - pred


def _r2(residual: np.ndarray, target: np.ndarray) -> float:
    ss_res = float((residual ** 2).sum())
    ss_tot = float(((target - target.mean(axis=0, keepdims=True)) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-30)


@torch.no_grad()
def absorbability(model, X, cond: NoiseCondition, n_traj=512, traj_batch=64,
                  X_holdout=None, cond_ref: NoiseCondition | None = None,
                  seed_stream=None):
    """Fit the affine map the noise induces on measured expectation values.

    ``alpha`` (the R^2 of that fit) is the *absorbable fraction* -- the paper's
    central scalar. It is measured shot-free and heavily trajectory-averaged,
    because we want the channel's action, not sampling noise.

    Finite n_traj puts a ceiling on R^2 that has nothing to do with non-affinity,
    so the trajectory-noise floor is estimated from two independent half-blocks
    and subtracted. Without that correction ``alpha ~ 1`` is not a defensible
    claim, only an under-powered one.
    """
    if not cond.active:
        F = model.n_qubits
        return {"alpha_r2": 1.0, "alpha_r2_corrected": 1.0, "inactive": True,
                "A": np.eye(F).tolist(), "b": np.zeros(F).tolist(),
                "c_scalar": 1.0, "cond_A": 1.0, "norm_b": 0.0}

    half = max(1, n_traj // 2)
    kw = dict(shots=None, traj_batch=traj_batch)
    Z0 = exact_z(model, X).double().cpu().numpy()
    Za = measure(model, X, cond, n_traj=half,
                 noise_seed=seed_stream and seed_stream.derive("absorb", "a"), **kw)
    Zb = measure(model, X, cond, n_traj=half,
                 noise_seed=seed_stream and seed_stream.derive("absorb", "b"), **kw)
    Za, Zb = Za.double().cpu().numpy(), Zb.double().cpu().numpy()
    Zn = 0.5 * (Za + Zb)

    # Var(Zbar_full) = Var(Za - Zb)/4 for independent equal-size half-blocks.
    traj_floor = float(((Za - Zb) ** 2).mean()) / 4.0

    A, b, resid = _affine_fit(Z0, Zn)
    ss_tot = float(((Zn - Zn.mean(axis=0, keepdims=True)) ** 2).sum())
    ss_res = float((resid ** 2).sum())
    ss_res_corr = max(0.0, ss_res - traj_floor * Zn.size)

    F = A.shape[0]
    c = float(np.trace(A) / F)
    svals = np.linalg.svd(A, compute_uv=False)

    # Nested models separate "genuinely pure shrinkage" from "we fit F^2+F
    # parameters to N points".
    c_scalar = float((Z0 * Zn).sum() / max((Z0 * Z0).sum(), 1e-30))
    r2_scalar = _r2(Zn - c_scalar * Z0, Zn)
    a_diag = ((Z0 - Z0.mean(0)) * (Zn - Zn.mean(0))).sum(0) / \
        np.clip(((Z0 - Z0.mean(0)) ** 2).sum(0), 1e-30, None)
    b_diag = Zn.mean(0) - a_diag * Z0.mean(0)
    r2_diag = _r2(Zn - (Z0 * a_diag + b_diag), Zn)

    out = {
        "alpha_r2": 1.0 - ss_res / max(ss_tot, 1e-30),
        "alpha_r2_corrected": 1.0 - ss_res_corr / max(ss_tot, 1e-30),
        "traj_noise_floor": traj_floor,
        "traj_floor_share_of_residual": traj_floor * Zn.size / max(ss_res, 1e-30),
        "A": A.tolist(), "b": b.tolist(),
        "a_diag": a_diag.tolist(), "b_diag": b_diag.tolist(),
        "c_scalar": c,
        "cond_A": float(svals[0] / max(svals[-1], 1e-30)),
        "fro_A_minus_cI": float(np.linalg.norm(A - c * np.eye(F))),
        "rel_A_minus_cI": float(np.linalg.norm(A - c * np.eye(F)) /
                                max(np.linalg.norm(A), 1e-30)),
        "norm_b": float(np.linalg.norm(b)),
        "residual_nonaffine_energy": ss_res_corr / max(Zn.size, 1),
        "nested_r2": {"scalar": r2_scalar, "diag_plus_b": r2_diag,
                      "full_plus_b": 1.0 - ss_res / max(ss_tot, 1e-30)},
        "n_traj_fit": int(n_traj),
    }

    if X_holdout is not None:
        Z0h = exact_z(model, X_holdout).double().cpu().numpy()
        Znh = measure(model, X_holdout, cond, n_traj=n_traj,
                      noise_seed=seed_stream and seed_stream.derive("absorb", "ho"),
                      **kw).double().cpu().numpy()
        out["alpha_r2_heldout"] = _r2(Znh - (Z0h @ A.T + b), Znh)

    if cond_ref is not None and cond_ref.active:
        # Drift scalar: how far the test-time channel's action has moved from the
        # one training absorbed. Predicted to govern P6.
        ref = absorbability(model, X, cond_ref, n_traj=n_traj,
                            traj_batch=traj_batch, seed_stream=seed_stream)
        A_tr = np.asarray(ref["A"])
        D = np.linalg.solve(A_tr, A)
        # ||D - I|| is asymmetric: the channel acts multiplicatively, so drifting
        # DOWN in severity (D > 1, unbounded) scores higher than the equivalent
        # drift UP (D < 1, bounded by 1). The log-singular-value norm is invariant
        # under D -> D^-1 and is therefore the honest mismatch axis.
        svals = np.linalg.svd(D, compute_uv=False)
        svals = np.clip(svals, 1e-12, None)
        out["drift"] = {
            "D_fro_minus_I": float(np.linalg.norm(D - np.eye(F))),
            "D_log_fro": float(np.sqrt((np.log(svals) ** 2).sum())),
            "c_ratio": float(A.trace() / max(A_tr.trace(), 1e-12)),
            "ref_condition": cond_ref.key(),
        }
    return out


def predicted_shrinkage(channel: str, severity: float, sites: int) -> float | None:
    """Analytic per-application <Z> contraction, composed over injection sites.

    Exact for single-qubit Pauli observables. Entangling layers map weight-1
    Paulis to higher weight, which contract faster, so for a circuit with CNOTs
    this is an UPPER bound rather than an equality -- reported as such.
    """
    p = severity
    if channel == "phase_flip":
        return 1.0            # <Z> is invariant under Z conjugation: exact
    if channel == "depolarizing":
        return (1.0 - 4.0 * p / 3.0) ** sites
    if channel in ("bit_flip", "bit_phase_flip"):
        return (1.0 - 2.0 * p) ** sites
    if channel == "readout_error":
        return 1.0 - 2.0 * p  # applied once, at readout
    if channel == "amplitude_damping":
        return (1.0 - p) ** sites
    if channel == "phase_damping":
        return 1.0            # populations, hence <Z>, are invariant: exact
    return None


# --------------------------------------------------------- bias / variance
@torch.no_grad()
def bias_variance_joint(draw_all, z_ideal: torch.Tensor, M: int,
                        accuracy_fn=None, z_adapted: torch.Tensor | None = None) -> dict:
    """Like ``bias_variance`` but ``draw_all(m)`` returns ALL strategies at once.

    This is what lets every ZNE extrapolator share one set of per-scale
    measurements within a replicate. Sharing is not just a cost saving: it makes
    the extrapolators differ *only* in their weights, which is precisely the
    controlled comparison P5's ordering claim needs.
    """
    collected: dict[str, list] = {}
    for m in range(M):
        for name, value in draw_all(m).items():
            collected.setdefault(name, []).append(value.double())
    out = _decompose_all(collected, z_ideal, M, accuracy_fn)

    # Second decomposition against the ADAPTED target (Proposition 2).
    #
    # z_ideal is the right reference for a clean-trained model, and it is the
    # standard QEM metric. It is the WRONG reference for an adapted model: that
    # model was trained on E[z_noisy], so that is the input it expects.
    # Mitigation pulls the estimate toward z_ideal and therefore AWAY from what
    # an adapted model needs -- scoring that as a bias reduction inverts the very
    # effect Proposition 2 is about. Reported additively so both references are
    # available and neither is privileged.
    if z_adapted is not None:
        alt = _decompose_all(collected, z_adapted, M, None)
        for name, entry in out.items():
            if name in alt:
                entry["vs_adapted_target"] = {
                    k: alt[name][k] for k in
                    ("sq_bias", "sq_bias_raw", "variance", "mse", "bias_resolved")}
    return out


@torch.no_grad()
def bias_variance(strategies: dict, z_ideal: torch.Tensor, M: int,
                  accuracy_fn=None) -> dict:
    """Decompose each strategy's estimation error into squared bias and variance.

    ``strategies`` maps name -> callable(replicate_index) -> (N, F) tensor.

    The plug-in squared bias ||mean(z) - z_ideal||^2 is inflated by var/M, which
    matters enormously when the true bias is near zero -- the phase_flip case,
    where the whole point is that there is no bias to correct. Subtracting var/M
    removes it, and ``bias_resolved`` says whether what remains is distinguishable
    from zero at all. When it is not, the paper must report an upper bound.
    """
    collected = {name: [draw(m).double() for m in range(M)]
                 for name, draw in strategies.items()}
    return _decompose_all(collected, z_ideal, M, accuracy_fn)


def _decompose_all(collected: dict, z_ideal: torch.Tensor, M: int,
                   accuracy_fn=None) -> dict:
    z_ideal = z_ideal.double()
    N = z_ideal.shape[0]
    out = {}
    for name, draws in collected.items():
        reps = torch.stack(draws, dim=0)  # (M, N, F)
        zbar = reps.mean(dim=0)
        # Unbiased variance, summed over components, per test point.
        var = float(((reps - zbar) ** 2).sum(dim=(1, 2)).sum() / ((M - 1) * N))
        sq_bias_raw = float(((zbar - z_ideal) ** 2).sum() / N)
        corr = var / M
        sq_bias = sq_bias_raw - corr
        mse_direct = float(((reps - z_ideal) ** 2).sum(dim=(1, 2)).mean() / N)
        entry = {
            "sq_bias": sq_bias,
            "sq_bias_raw": sq_bias_raw,
            "sq_bias_corr_term": corr,
            # Below this threshold the bias estimate is indistinguishable from
            # its own sampling noise and must be quoted as an upper bound.
            "bias_resolved": bool(sq_bias > 3.0 * corr),
            "sq_bias_upper_bound": sq_bias_raw + 2.0 * corr,
            "variance": var,
            "variance_se": var * float(np.sqrt(2.0 / max(M - 1, 1))),
            "mse": sq_bias + var,
            "mse_direct": mse_direct,
            "per_component": {
                "bias": (zbar - z_ideal).mean(dim=0).cpu().tolist(),
                "variance": ((reps - zbar) ** 2).sum(0).div(M - 1)
                            .mean(dim=0).cpu().tolist(),
            },
            "M": M,
        }
        if accuracy_fn is not None:
            accs = [accuracy_fn(reps[m].float()) for m in range(M)]
            entry["accuracy_mean"] = float(np.mean(accs))
            entry["accuracy_sd"] = float(np.std(accs))
            entry["accuracy_per_replicate"] = [float(a) for a in accs]
        out[name] = entry

    _attach_amplification(out)
    return out


def _attach_amplification(entries: dict) -> None:
    """Variance amplification factors, against raw and against shot-matched."""
    base = entries.get("raw", {}).get("variance")
    for name, e in entries.items():
        if base:
            e["vaf_measured_vs_raw"] = e["variance"] / base
        matched = entries.get(f"raw_matched@{name}")
        if matched and matched.get("variance"):
            e["vaf_measured_vs_matched"] = e["variance"] / matched["variance"]
