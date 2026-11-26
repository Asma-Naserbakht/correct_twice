"""Mitigation methods, each declaring its own cost and variance amplification.

The taxonomy this supports (prediction P5): variance-amplifying methods (ZNE in
all its extrapolator flavours, PEC) hurt trained models, while variance-neutral
or learned methods (readout calibration, Clifford-data regression) may still
help. Declaring ``analytic_variance_factor`` per method is what turns that from
a story into a testable ordering.

Every extrapolator here is a set of weights applied to the same per-scale
measurements, so the methods differ ONLY in their weights -- which is exactly
the controlled comparison P5 needs. The variance amplification is then
sum(w_i^2) at equal per-point budget, with no free parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


def richardson_weights(scales) -> np.ndarray:
    """Lagrange basis evaluated at zero noise: exact polynomial extrapolation."""
    s = np.asarray(scales, dtype=float)
    if len(set(s.tolist())) != len(s):
        raise ValueError(f"ZNE scales must be distinct, got {scales}")
    w = np.ones_like(s)
    for i in range(len(s)):
        for j in range(len(s)):
            if i != j:
                w[i] *= s[j] / (s[j] - s[i])
    return w


def poly_weights(scales, degree: int) -> np.ndarray:
    """Least-squares polynomial fit of the given degree, evaluated at zero.

    Row 0 of the pseudo-inverse of the Vandermonde matrix maps measurements to
    the fitted constant term, i.e. the zero-noise value. At degree == n-1 this
    reduces to Richardson, which the tests assert.
    """
    s = np.asarray(scales, dtype=float)
    if degree >= len(s):
        raise ValueError(f"degree {degree} needs more than {len(s)} scales")
    V = np.vander(s, degree + 1, increasing=True)
    return np.linalg.pinv(V)[0]


def linear_weights(scales) -> np.ndarray:
    return poly_weights(scales, 1)


EXTRAPOLATORS = {
    "zne_richardson": lambda s: richardson_weights(s),
    "zne_linear": lambda s: linear_weights(s),
    "zne_poly2": lambda s: poly_weights(s, 2),
}


def variance_factor(weights) -> float:
    """Variance amplification at equal per-point variance: sum(w_i^2).

    For Richardson over [1,2,3] the weights are (3,-3,1), giving 19x a single
    measurement -- and 57x the shot-matched estimator, which spends the same
    budget on one circuit and so has variance/3. That factor is the entire
    mechanism by which ZNE damages a model that had already absorbed the bias.
    """
    w = np.asarray(weights, dtype=float)
    return float((w ** 2).sum())


def extrapolate(values, weights) -> torch.Tensor:
    """Combine per-scale measurements into a zero-noise estimate."""
    out = torch.zeros_like(values[0])
    for w, v in zip(np.asarray(weights, dtype=float), values):
        out = out + float(w) * v
    return out


def exponential_extrapolate(values, scales):
    """Fit z(lambda) = a * exp(-c * lambda) and evaluate at lambda = 0.

    Falls back to a linear fit wherever the measured values cross zero or change
    sign, since the log-fit is undefined there. The fallback count is reported
    rather than hidden, because a method that silently degrades to a different
    estimator would confound the P5 ordering.
    """
    stacked = torch.stack(values, dim=0).double()
    s = torch.tensor(np.asarray(scales, dtype=float), dtype=torch.float64,
                     device=stacked.device).view(-1, 1, 1)
    sign = torch.sign(stacked[0])
    positive = (stacked * sign > 1e-9).all(dim=0)

    logs = torch.log((stacked * sign).clamp_min(1e-9))
    s_mean = s.mean()
    denom = ((s - s_mean) ** 2).sum(dim=0)
    slope = ((s - s_mean) * (logs - logs.mean(dim=0, keepdim=True))).sum(dim=0) / denom
    intercept = logs.mean(dim=0) - slope * s_mean.squeeze()
    expo = sign * torch.exp(intercept)

    lin = extrapolate(values, linear_weights(scales)).double()
    out = torch.where(positive, expo, lin)
    return out.to(values[0].dtype), int((~positive).sum().item())


@dataclass
class Cost:
    """Budget accounting for one method.

    ``budget_mult`` multiplies BOTH shots and trajectories, deliberately. Total
    estimator variance is v_shot/shots + v_traj/n_traj, so matching a k-cost
    method requires scaling both by k to land on exactly var/k. Scaling only one
    would hand the shot-matched control an unfair advantage or handicap, and
    that control is the fairness argument the whole paper rests on.
    """
    budget_mult: float = 1.0
    circuit_evals: float = 1.0
    calibration_budget: float = 0.0


@dataclass
class Method:
    name: str
    kind: str                    # "baseline" | "variance_amplifying" | "variance_neutral" | "learned"
    cost: Cost = field(default_factory=Cost)
    analytic_variance_factor: float | None = None
    scales: tuple = ()
    weights: np.ndarray | None = None

    def apply(self, per_scale_values):
        if self.weights is None:
            return per_scale_values[0], {}
        return extrapolate(per_scale_values, self.weights), {}


def calibrate_readout(model, cond, n_traj=512, traj_batch=128, device="cpu",
                      seed_stream=None):
    """Per-qubit response matrix for the composed channel, from |0> and |1> preps.

    Per-qubit 2x2 matrices rather than one 2^n confusion matrix, so this stays
    affordable at 12 qubits. Calibration deliberately bypasses the ansatz: it
    characterizes what the channel does to the computational basis at readout,
    which is what a readout-calibration method is entitled to know.
    """
    from . import quantum_noise as qn
    from .noise import measure  # noqa: F401  (kept for symmetry / future use)

    n = model.n_qubits
    sites = model.noise_sites
    dim = 1 << n
    out = []
    for prep in (0, 1):
        state = torch.zeros(n_traj, dim, dtype=torch.complex64, device=device)
        # |0...0> or |1...1>
        state[:, dim - 1 if prep else 0] = 1.0
        with qn.quantum_noise(cond.to_config(
                seed_stream and seed_stream.derive("cal", prep))):
            s = state
            for _ in range(sites):
                s = qn.apply_quantum_noise(s, n)
            probs = (s.real ** 2 + s.imag ** 2)
            zs = []
            for q in range(n):
                left, right = 1 << q, 1 << (n - q - 1)
                p = probs.reshape(-1, left, 2, right)
                zs.append((p[:, :, 0, :].sum((1, 2)) - p[:, :, 1, :].sum((1, 2))))
            z = torch.stack(zs, dim=1).mean(dim=0)
            z = qn.apply_readout_noise(z.unsqueeze(0)).squeeze(0)
        out.append(z)

    z_given0, z_given1 = out
    # p(0|prep) from <Z> = p0 - p1, p0 + p1 = 1
    p0_g0 = ((1 + z_given0) / 2).clamp(1e-6, 1 - 1e-6)
    p0_g1 = ((1 + z_given1) / 2).clamp(1e-6, 1 - 1e-6)
    # Invert [[p0|0, p0|1],[p1|0, p1|1]] per qubit; det = p0|0 - p0|1.
    det = (p0_g0 - p0_g1)
    return {"p0_given0": p0_g0, "p0_given1": p0_g1,
            "det": det, "readout_variance_factor": float((1.0 / det ** 2).mean())}


def apply_readout_calibration(z, cal):
    """Undo the measured response matrix. Variance amplification is 1/det^2."""
    p0 = (1 + z) / 2
    p0_true = (p0 - cal["p0_given1"]) / cal["det"]
    return (2 * p0_true - 1).clamp(-1.0, 1.0)


def apply_pec(z, a_diag, b_diag):
    """Best-case PEC: exact inverse of the *known* composed channel.

    A real PEC implementation samples a quasi-probability decomposition and pays
    a sampling overhead on top of this. We give PEC the most favourable possible
    treatment -- perfect channel knowledge, no sampling overhead beyond the
    rescale -- so that when it still loses to the shot-matched control, the
    result cannot be blamed on a weak implementation. Its variance amplification
    is then exactly 1/a^2, the unavoidable cost of dividing by a contraction.
    """
    return ((z - b_diag) / a_diag).clamp(-1.0, 1.0)


def pec_variance_factor(a_diag) -> float:
    a = np.asarray(a_diag, dtype=float)
    return float(np.mean(1.0 / np.clip(a ** 2, 1e-12, None)))


def fit_cdr(model, X, cond, n_traj=256, traj_batch=128, n_points=32,
            n_nonclifford=4, seed=0, seed_stream=None):
    """Clifford-data regression: fit noisy -> ideal on near-Clifford circuits.

    The ansatz scales its angles by 2*pi, so Clifford angles are theta in
    {0, 1/4, 1/2, 3/4}. A few parameters are left un-projected so the training
    points are not perfectly degenerate.

    On a simulator the "ideal" values are exactly computable, which makes this
    the most favourable possible CDR. As with PEC, that is deliberate.
    """
    from .noise import exact_z, measure

    theta0 = model.theta.detach().clone()
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    noisy_rows, ideal_rows = [], []
    for s in range(n_points):
        grid = torch.round(theta0.cpu() * 4.0) / 4.0
        idx = torch.randperm(len(grid), generator=g)[:n_nonclifford]
        grid[idx] = theta0.cpu()[idx]
        jitter = 0.25 * torch.round(
            torch.randn(len(grid), generator=g) * 1.0) / 1.0
        cand = (grid + jitter * (s > 0)).to(theta0.device)

        saved = model.theta.data.clone()
        model.theta.data = cand
        try:
            ideal_rows.append(exact_z(model, X))
            noisy_rows.append(measure(
                model, X, cond, shots=None, n_traj=n_traj, traj_batch=traj_batch,
                noise_seed=seed_stream and seed_stream.derive("cdr", s)))
        finally:
            model.theta.data = saved

    ideal = torch.cat(ideal_rows, 0).double().cpu().numpy()
    noisy = torch.cat(noisy_rows, 0).double().cpu().numpy()
    # Per-component least squares ideal ~ a * noisy + b
    nm, im = noisy.mean(0), ideal.mean(0)
    a = (((noisy - nm) * (ideal - im)).sum(0) /
         np.clip(((noisy - nm) ** 2).sum(0), 1e-30, None))
    b = im - a * nm
    return {"a": a.tolist(), "b": b.tolist(),
            "variance_factor": float(np.mean(a ** 2)),
            "n_points": n_points}


def apply_cdr(z, a, b):
    dev, dt = z.device, z.dtype
    a_t = torch.tensor(a, device=dev, dtype=dt)
    b_t = torch.tensor(b, device=dev, dtype=dt)
    return (z * a_t + b_t).clamp(-1.0, 1.0)


def build_zne_method(name: str, scales) -> Method:
    weights = EXTRAPOLATORS[name](scales)
    k = len(scales)
    return Method(
        name=name, kind="variance_amplifying",
        cost=Cost(budget_mult=k, circuit_evals=k),
        analytic_variance_factor=variance_factor(weights),
        scales=tuple(scales), weights=weights,
    )
