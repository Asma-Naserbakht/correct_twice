"""Measurement under noise: trajectory averaging, shot sampling, seeding, audit.

Three things here are load-bearing for the paper:

1. **Trajectory averaging.** The simulator unravels each channel into stochastic
   trajectories, so ONE call returns a single random realization, not the
   channel's expectation value. With n_traj=1 every downstream quantity measures
   trajectory randomness instead of the channel -- which inverted the sign of
   nearly every early result. Any paper using a trajectory simulator must report
   its trajectory count.
2. **Trajectory batching.** Noise is sampled per batch row independently, so
   n_traj tiles into the batch dimension and runs as one circuit call instead of
   a Python loop. Exactly equivalent, and n_traj is the dominant cost term.
3. **The application-count audit.** We assert the *exact* expected number of
   noise applications, not merely that it is nonzero -- that catches silently
   disabled noise and unintended double application alike.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

import torch

from . import quantum_noise
from .quantum_noise import QuantumNoiseConfig

ZNE_SCALING_MODES = ("folding", "severity")


class SeverityClipError(RuntimeError):
    """Raised when severity scaling would exceed 1.0 and silently bias ZNE."""


class NoiseAccountingError(RuntimeError):
    """Raised when the simulator did not apply the noise we asked it to."""


@dataclass(frozen=True)
class NoiseCondition:
    channel: str = "none"
    severity: float = 0.0
    thermal_population: float = 0.05

    @property
    def active(self) -> bool:
        return self.channel != "none" and self.severity > 0.0

    @property
    def is_readout(self) -> bool:
        return self.channel == "readout_error"

    def key(self) -> str:
        return f"{self.channel}@{self.severity:g}"

    def to_config(self, seed=None) -> QuantumNoiseConfig:
        return QuantumNoiseConfig(
            noise_type=self.channel, severity=self.severity,
            enabled=self.active, seed=seed,
            thermal_population=self.thermal_population)

    def scaled(self, k, mode="folding", allow_clip=False):
        """Amplify noise by factor k. Returns (condition, repeats).

        ``folding`` repeats the channel k times per injection point -- the
        k-fold composition Richardson's polynomial-in-lambda assumption actually
        requires. ``severity`` multiplies the per-application rate, which only
        agrees with folding to O(p) and is kept solely to reproduce earlier runs.
        """
        if mode == "folding":
            if abs(k - round(k)) > 1e-9 or k < 1:
                raise ValueError(f"folding needs a positive integer scale, got {k}")
            return self, int(round(k))
        if mode != "severity":
            raise ValueError(f"unknown zne_scaling '{mode}'; use {ZNE_SCALING_MODES}")
        sev = self.severity * k
        if sev > 1.0 and self.channel != "coherent_over_rotation":
            if not allow_clip:
                raise SeverityClipError(
                    f"severity {self.severity:g} x scale {k:g} = {sev:g} > 1.0. "
                    "Clipping biases the extrapolation while Richardson is still "
                    "handed the nominal scale. Lower the severity, use "
                    "--zne_scaling folding, or pass --allow_severity_clip.")
            sev = 1.0
        return replace(self, severity=sev), 1


class SeedStream:
    """Derives independent, reproducible seeds from labelled call sites.

    Labelling rather than counting means adding a new measurement somewhere does
    not shift every downstream random stream, so results stay comparable across
    code changes.
    """

    def __init__(self, root: int):
        self.root = int(root)

    def derive(self, *labels) -> int:
        payload = f"{self.root}:" + ":".join(str(x) for x in labels)
        digest = hashlib.blake2b(payload.encode(), digest_size=8).digest()
        return int.from_bytes(digest, "big") % (2 ** 63 - 1)

    def generator(self, device, *labels) -> torch.Generator:
        g = torch.Generator(device=device)
        g.manual_seed(self.derive(*labels))
        return g


def add_shot_noise(ev, shots, generator=None):
    """Finite-shot estimate of <Z> by binomial sampling of the |1> probability."""
    if shots is None or shots <= 0:
        return ev
    p1 = ((1.0 - ev) / 2.0).clamp(0.0, 1.0)
    counts = torch.binomial(torch.full_like(p1, float(shots)), p1,
                            generator=generator)
    return 1.0 - 2.0 * counts / shots


@torch.no_grad()
def exact_z(model, x):
    """Exact, noiseless, shot-free expectations -- the reference for all bias."""
    with quantum_noise.quantum_noise(QuantumNoiseConfig()):
        return model.expectations(x)


def measure(model, x, cond: NoiseCondition, shots=None, n_traj=1, *,
            repeats=1, noise_seed=None, shot_generator=None, traj_batch=None,
            strict=True, grad=False):
    """Trajectory-averaged expectation values, optionally shot-sampled.

    Shot noise is applied AFTER trajectory averaging: a device's shots sample the
    channel's expectation value, not one trajectory of it.
    """
    if not cond.active:
        ev = model.expectations(x) if grad else exact_z(model, x)
        return add_shot_noise(ev, shots, shot_generator)

    cfg = cond.to_config(noise_seed)
    B = x.shape[0]
    chunk = int(traj_batch or n_traj)
    total = None
    n_chunks = 0

    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx, quantum_noise.quantum_noise(cfg), quantum_noise.noise_repeats(repeats):
        quantum_noise.reset_application_count()
        done = 0
        while done < n_traj:
            c = min(chunk, n_traj - done)
            # Tile as [x; x; ...; x] so reshape(c, B, -1) recovers trajectories.
            tiled = x.repeat(c, 1) if c > 1 else x
            ev = model.expectations(tiled).reshape(c, B, -1).sum(dim=0)
            total = ev if total is None else total + ev
            done += c
            n_chunks += 1
        applied = quantum_noise.get_application_count()

    if strict:
        expected = n_chunks * repeats * (1 if cond.is_readout else model.noise_sites)
        if applied != expected:
            raise NoiseAccountingError(
                f"channel '{cond.channel}' severity {cond.severity:g}: simulator "
                f"applied noise {applied} times, expected {expected} "
                f"({n_chunks} chunks x {repeats} repeats x "
                f"{1 if cond.is_readout else model.noise_sites} sites). "
                "A mismatch means the noise being applied is not the noise claimed.")

    return add_shot_noise(total / n_traj, shots, shot_generator)


def zne_measure(model, x, cond: NoiseCondition, scales, shots=None, n_traj=1, *,
                mode="folding", allow_clip=False, weights=None, seeds=None,
                shot_generators=None, traj_batch=None):
    """Measure at amplified noise levels and return the per-scale values.

    Returns the raw per-scale list; the extrapolation itself lives in
    ``mitigation.py`` so every extrapolator shares one set of measurements.
    """
    vals = []
    for i, k in enumerate(scales):
        scaled, repeats = cond.scaled(k, mode=mode, allow_clip=allow_clip)
        vals.append(measure(
            model, x, scaled, shots=shots, n_traj=n_traj, repeats=repeats,
            noise_seed=None if seeds is None else seeds[i],
            shot_generator=None if shot_generators is None else shot_generators[i],
            traj_batch=traj_batch))
    return vals
