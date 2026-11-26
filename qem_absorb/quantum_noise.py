"""Inference-time quantum noise controls for the PyTorch simulator.

The project uses statevector simulation, so the channels here are implemented
as quantum trajectories: each batch element samples Kraus/unitary events and
the resulting state is renormalized when needed. This keeps the simulator fast
enough for sweeps while giving one scalar ``severity`` knob for each noise.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import math
from typing import Iterable

import torch


NOISE_TYPES = (
    "none",
    "bit_flip",
    "phase_flip",
    "bit_phase_flip",
    "depolarizing",
    "phase_damping",
    "amplitude_damping",
    "generalized_amplitude_damping",
    "thermal_relaxation",
    "readout_error",
    "coherent_over_rotation",
)

DISPLAY_NAMES = {
    "none": "None",
    "bit_flip": "Bit-flip",
    "phase_flip": "Phase-flip",
    "bit_phase_flip": "Bit-phase flip",
    "depolarizing": "Depolarizing",
    "phase_damping": "Phase damping",
    "amplitude_damping": "Amplitude damping",
    "generalized_amplitude_damping": "Generalized amplitude damping",
    "thermal_relaxation": "Thermal relaxation",
    "readout_error": "Readout error",
    "coherent_over_rotation": "Coherent over-rotation",
}


@dataclass(frozen=True)
class QuantumNoiseConfig:
    noise_type: str = "none"
    severity: float = 0.0
    enabled: bool = False
    seed: int | None = None
    thermal_population: float = 0.05

    def normalized(self) -> "QuantumNoiseConfig":
        if self.noise_type not in NOISE_TYPES:
            raise ValueError(
                f"Unknown quantum noise '{self.noise_type}'. "
                f"Choose from: {', '.join(NOISE_TYPES)}"
            )
        severity = max(0.0, float(self.severity))
        if self.noise_type != "coherent_over_rotation":
            severity = min(1.0, severity)
        return replace(self, severity=severity)

    @property
    def active(self) -> bool:
        cfg = self.normalized()
        return cfg.enabled and cfg.noise_type != "none" and cfg.severity > 0.0


_CURRENT_CONFIG = QuantumNoiseConfig()
_GENERATORS: dict[str, torch.Generator] = {}
_APPLICATION_COUNT = 0
_REPEATS = 1


def get_noise_config() -> QuantumNoiseConfig:
    return _CURRENT_CONFIG


def get_noise_repeats() -> int:
    return _REPEATS


@contextmanager
def noise_repeats(repeats: int):
    """Apply the active channel ``repeats`` times per injection point.

    This is the physically correct noise-amplification primitive for ZNE. The
    ``severity`` knob is a *per-application* rate, and the simulator injects
    noise at ``n_layers + 1`` points per circuit, so scaling severity by k gives
    a composed map of ``(1 - 4kp/3)^m`` for depolarizing, whereas amplifying the
    noise parameter lambda by k requires ``(1 - 4p/3)^(km)``. Those agree only to
    O(p); at p=0.1, m=4 they differ by ~4%, which is a systematic extrapolation
    error exactly where the ZNE sign change is measured. Folding repeats the
    channel instead, which is the k-fold composition Richardson assumes.

    Each repeat increments the application counter, so the audit in
    ``get_application_count`` stays exact under folding.
    """
    global _REPEATS
    if int(repeats) < 1:
        raise ValueError(f"noise repeats must be >= 1, got {repeats}")
    previous = _REPEATS
    _REPEATS = int(repeats)
    try:
        yield _REPEATS
    finally:
        _REPEATS = previous


def reset_application_count() -> None:
    """Zero the counter of noise applications (call before a sampling run)."""
    global _APPLICATION_COUNT
    _APPLICATION_COUNT = 0


def get_application_count() -> int:
    """How many times noise was actually injected since the last reset.

    Recorded alongside results so a run that claims a severity but silently
    applied no noise is detectable after the fact, rather than being
    misread as evidence of robustness.
    """
    return _APPLICATION_COUNT


def set_noise_config(config: QuantumNoiseConfig | None = None, **kwargs) -> QuantumNoiseConfig:
    """Set global simulator noise and return the normalized config."""
    global _CURRENT_CONFIG, _GENERATORS
    if config is None:
        config = QuantumNoiseConfig(**kwargs)
    elif kwargs:
        config = replace(config, **kwargs)
    config = config.normalized()
    _CURRENT_CONFIG = config
    # Generators are rebuilt lazily per device by _rand, so a seeded run keeps
    # its sampling on the accelerator instead of paying a host->device copy.
    _GENERATORS = {}
    return config


@contextmanager
def quantum_noise(config: QuantumNoiseConfig | None = None, **kwargs):
    previous = get_noise_config()
    set_noise_config(config, **kwargs)
    try:
        yield get_noise_config()
    finally:
        set_noise_config(previous)


def parse_severities(text: str | Iterable[float]) -> list[float]:
    if isinstance(text, str):
        return [float(item.strip()) for item in text.split(",") if item.strip()]
    return [float(item) for item in text]


def _device_seed(seed: int, device_key: str) -> int:
    """Derive a stable per-device seed so CPU and CUDA streams differ but repeat."""
    digest = hashlib.blake2b(f"{seed}:{device_key}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % (2 ** 63 - 1)


def _rand(shape, device):
    """Uniform samples on ``device``.

    When a seed is set the generator lives on the sampling device, so seeded
    runs are reproducible *and* stay on the accelerator. The previous
    implementation sampled on CPU and copied, which cost a host->device transfer
    per qubit, per application, per trajectory -- enough that seeding a run
    roughly doubled its runtime, which is why runs were left unseeded.
    """
    seed = _CURRENT_CONFIG.seed
    if seed is None:
        return torch.rand(shape, device=device)
    key = str(device)
    generator = _GENERATORS.get(key)
    if generator is None:
        generator = torch.Generator(device=device)
        generator.manual_seed(_device_seed(int(seed), key))
        _GENERATORS[key] = generator
    return torch.rand(shape, generator=generator, device=device)


def _apply_single_qubit_matrix(state, gate, qubit: int, n_qubits: int):
    B = state.shape[0]
    left = 1 << qubit
    right = 1 << (n_qubits - qubit - 1)
    s = state.reshape(B, left, 2, right)
    if gate.dim() == 2:
        s = torch.einsum("ij,bljr->blir", gate, s)
    else:
        s = torch.einsum("bij,bljr->blir", gate, s)
    return s.reshape(B, -1)


def _normalize(state):
    norm = torch.linalg.vector_norm(state, dim=1, keepdim=True).clamp_min(1e-12)
    return state / norm


def _constant_gate(name: str, device):
    if name == "x":
        return torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64, device=device)
    if name == "z":
        return torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64, device=device)
    if name == "y":
        return torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex64, device=device)
    raise ValueError(name)


def _rx(angle, device):
    c = math.cos(angle / 2.0)
    s = math.sin(angle / 2.0)
    return torch.tensor([[c, -1j * s], [-1j * s, c]], dtype=torch.complex64, device=device)


def _apply_gate_to_masked_rows(state, gate, mask, qubit, n_qubits):
    if not bool(mask.any()):
        return state
    out = state.clone()
    out[mask] = _apply_single_qubit_matrix(out[mask], gate, qubit, n_qubits)
    return out


def _apply_pauli_event(state, gate_name, probability, n_qubits):
    gate = _constant_gate(gate_name, state.device)
    for q in range(n_qubits):
        mask = _rand((state.shape[0],), state.device) < probability
        state = _apply_gate_to_masked_rows(state, gate, mask, q, n_qubits)
    return state


def _apply_depolarizing(state, probability, n_qubits):
    gates = {1: _constant_gate("x", state.device),
             2: _constant_gate("y", state.device),
             3: _constant_gate("z", state.device)}
    for q in range(n_qubits):
        samples = _rand((state.shape[0],), state.device)
        event = torch.zeros_like(samples, dtype=torch.long)
        active = samples < probability
        event[active & (samples < probability / 3.0)] = 1
        event[active & (samples >= probability / 3.0) & (samples < 2.0 * probability / 3.0)] = 2
        event[active & (samples >= 2.0 * probability / 3.0)] = 3
        for idx, gate in gates.items():
            state = _apply_gate_to_masked_rows(state, gate, event == idx, q, n_qubits)
    return state


def _qubit_excited_population(state, qubit: int, n_qubits: int):
    """Return the |1> population of ``qubit`` for every row of the batch.

    This is the quantity the dissipative channels need: their Kraus operators
    are not unitary, so the branch probability is state dependent
    (``||K_i psi||^2``) rather than a fixed rate.
    """
    B = state.shape[0]
    left = 1 << qubit
    right = 1 << (n_qubits - qubit - 1)
    probs = (state.real ** 2 + state.imag ** 2).reshape(B, left, 2, right)
    p1 = probs[:, :, 1, :].sum(dim=(1, 2))
    total = probs.sum(dim=(1, 2, 3)).clamp_min(1e-12)
    return (p1 / total).clamp(0.0, 1.0)


def _apply_amplitude_like(state, gamma, n_qubits, excited_population=0.0):
    """(Generalized) amplitude damping via Born-weighted Kraus unraveling.

    Kraus set for damping rate ``gamma`` and bath excitation ``pe``::

        K0 = sqrt(1-pe) [[1, 0      ], [0, sqrt(1-g)]]   relax, no jump
        K1 = sqrt(1-pe) [[0, sqrt(g)], [0, 0        ]]   downward jump
        K2 = sqrt(pe)   [[sqrt(1-g), 0], [0, 1      ]]   excite, no jump
        K3 = sqrt(pe)   [[0, 0      ], [sqrt(g), 0  ]]   upward jump

    Each trajectory samples branch ``i`` with probability ``||K_i psi||^2``
    (expressible in closed form from the qubit's |1> population) and is then
    renormalized. Averaging the resulting pure states reproduces the exact
    channel; sampling with a fixed rate instead does not.
    """
    device = state.device
    gamma = min(1.0, max(0.0, float(gamma)))
    pe = min(1.0, max(0.0, float(excited_population)))
    sqrt_keep = math.sqrt(1.0 - gamma)
    sqrt_gamma = math.sqrt(gamma)

    k_relax = torch.tensor([[1, 0], [0, sqrt_keep]], dtype=torch.complex64, device=device)
    k_jump_down = torch.tensor([[0, sqrt_gamma], [0, 0]], dtype=torch.complex64, device=device)
    k_excite = torch.tensor([[sqrt_keep, 0], [0, 1]], dtype=torch.complex64, device=device)
    k_jump_up = torch.tensor([[0, 0], [sqrt_gamma, 0]], dtype=torch.complex64, device=device)

    for q in range(n_qubits):
        p1 = _qubit_excited_population(state, q, n_qubits)
        p0 = 1.0 - p1
        w_relax = (1.0 - pe) * (p0 + (1.0 - gamma) * p1)
        w_down = (1.0 - pe) * (gamma * p1)
        w_excite = pe * ((1.0 - gamma) * p0 + p1)
        # w_up is the remainder: pe * gamma * p0

        u = _rand((state.shape[0],), device)
        c1 = w_relax
        c2 = c1 + w_down
        c3 = c2 + w_excite
        relax = u < c1
        down = (u >= c1) & (u < c2)
        excite = (u >= c2) & (u < c3)
        up = u >= c3

        state = _apply_gate_to_masked_rows(state, k_relax, relax, q, n_qubits)
        state = _apply_gate_to_masked_rows(state, k_jump_down, down, q, n_qubits)
        state = _apply_gate_to_masked_rows(state, k_excite, excite, q, n_qubits)
        state = _apply_gate_to_masked_rows(state, k_jump_up, up, q, n_qubits)
        state = _normalize(state)
    return state


def _apply_phase_damping(state, gamma, n_qubits):
    """Phase damping via Born-weighted Kraus unraveling.

    Kraus set ``K0 = diag(1, sqrt(1-g))``, ``K1 = diag(0, sqrt(g))``; the jump
    branch is taken with probability ``g * p1``. Because the jump only fires on
    |1> amplitude, the ensemble leaves populations invariant and damps only the
    coherences -- the defining property of the channel.
    """
    device = state.device
    gamma = min(1.0, max(0.0, float(gamma)))
    k0 = torch.tensor([[1, 0], [0, math.sqrt(1.0 - gamma)]],
                      dtype=torch.complex64, device=device)
    k1 = torch.tensor([[0, 0], [0, math.sqrt(gamma)]],
                      dtype=torch.complex64, device=device)
    for q in range(n_qubits):
        p1 = _qubit_excited_population(state, q, n_qubits)
        jump = _rand((state.shape[0],), device) < (gamma * p1)
        state = _apply_gate_to_masked_rows(state, k1, jump, q, n_qubits)
        state = _apply_gate_to_masked_rows(state, k0, ~jump, q, n_qubits)
        state = _normalize(state)
    return state


def apply_quantum_noise(state, n_qubits: int, stage: str = "layer"):
    """Apply the active inference noise to a statevector batch.

    Applied ``get_noise_repeats()`` times (default 1); see ``noise_repeats``.
    """
    global _APPLICATION_COUNT
    cfg = get_noise_config().normalized()
    if not cfg.active or cfg.noise_type == "readout_error":
        return state

    for _ in range(_REPEATS):
        _APPLICATION_COUNT += 1
        state = _apply_channel_once(state, cfg, n_qubits)
    return state


def _apply_channel_once(state, cfg: QuantumNoiseConfig, n_qubits: int):
    """One application of the configured channel to a statevector batch."""
    p = cfg.severity
    if cfg.noise_type == "bit_flip":
        return _apply_pauli_event(state, "x", p, n_qubits)
    if cfg.noise_type == "phase_flip":
        return _apply_pauli_event(state, "z", p, n_qubits)
    if cfg.noise_type == "bit_phase_flip":
        return _apply_pauli_event(state, "y", p, n_qubits)
    if cfg.noise_type == "depolarizing":
        return _apply_depolarizing(state, p, n_qubits)
    if cfg.noise_type == "phase_damping":
        return _apply_phase_damping(state, p, n_qubits)
    if cfg.noise_type == "amplitude_damping":
        return _apply_amplitude_like(state, p, n_qubits, excited_population=0.0)
    if cfg.noise_type == "generalized_amplitude_damping":
        return _apply_amplitude_like(
            state, p, n_qubits, excited_population=cfg.thermal_population
        )
    if cfg.noise_type == "thermal_relaxation":
        gamma = 1.0 - math.exp(-p)
        state = _apply_amplitude_like(
            state, gamma, n_qubits, excited_population=cfg.thermal_population
        )
        return _apply_phase_damping(state, min(1.0, 0.5 * p), n_qubits)
    if cfg.noise_type == "coherent_over_rotation":
        gate = _rx(p, state.device)
        for q in range(n_qubits):
            state = _apply_single_qubit_matrix(state, gate, q, n_qubits)
        return state
    raise ValueError(cfg.noise_type)


def apply_readout_noise(expectations: torch.Tensor):
    global _APPLICATION_COUNT
    cfg = get_noise_config().normalized()
    if not cfg.active or cfg.noise_type != "readout_error":
        return expectations
    # Folding a readout channel k times composes as (1-2p)^k, matching the
    # k-fold composition every other channel gets under noise_repeats.
    _APPLICATION_COUNT += _REPEATS
    return expectations * (1.0 - 2.0 * cfg.severity) ** _REPEATS


def _latent_scale(z: torch.Tensor, calibration: dict | None) -> torch.Tensor:
    if calibration and "scale" in calibration:
        scale = float(calibration["scale"])
        return z.new_tensor(scale)
    per_sample = z.flatten(1).std(dim=1, keepdim=True).clamp_min(1e-6)
    return per_sample.view(z.shape[0], 1, 1, 1)


def perturb_latent(
    z: torch.Tensor,
    noise_type: str = "none",
    severity: float = 0.0,
    *,
    enabled: bool = True,
    seed: int | None = None,
    thermal_population: float = 0.05,
    calibration: dict | None = None,
) -> torch.Tensor:
    """Apply a latent-space analogue of quantum circuit noise before VQ quantization.

    When ``calibration`` is provided it should contain keys like ``scale``,
    ``readout_scale``, or ``angle_scale`` measured from latent robustness sweeps.

    DEPRECATED for physics claims. This is a phenomenological surrogate: Gaussian
    masks and scalar rescalings chosen to *resemble* each channel's effect on the
    latent. It has no density-matrix semantics and cannot be certified against
    PennyLane the way ``apply_quantum_noise`` is (see
    ``validate_noise_vs_pennylane.py`` / ``analysis/noise_certification.json``).
    Results produced through this path must be described as latent-space
    perturbation robustness, never as a quantum channel. For any claim about
    quantum noise, route through the circuit path instead.
    """
    cfg = QuantumNoiseConfig(
        noise_type=noise_type,
        severity=severity,
        enabled=enabled,
        seed=seed,
        thermal_population=thermal_population,
    ).normalized()
    if not cfg.active:
        return z

    generator = None
    if cfg.seed is not None:
        generator = torch.Generator(device=z.device)
        generator.manual_seed(int(cfg.seed))

    def randn_like(tensor: torch.Tensor) -> torch.Tensor:
        if generator is None:
            return torch.randn_like(tensor)
        return torch.randn(
            tensor.shape,
            device=tensor.device,
            dtype=tensor.dtype,
            generator=generator,
        )

    scale = _latent_scale(z, calibration)
    p = cfg.severity

    if cfg.noise_type == "readout_error":
        readout_scale = 1.0
        if calibration and "readout_scale" in calibration:
            readout_scale = float(calibration["readout_scale"])
        return z * (1.0 - 2.0 * p * readout_scale)

    if cfg.noise_type == "coherent_over_rotation":
        angle_scale = 1.0
        if calibration and "angle_scale" in calibration:
            angle_scale = float(calibration["angle_scale"])
        return z + math.sin(p * angle_scale) * randn_like(z) * scale

    if cfg.noise_type in {"bit_flip", "phase_flip", "bit_phase_flip", "depolarizing"}:
        mask = torch.rand(z.shape, device=z.device, generator=generator) < p
        flip = randn_like(z) * scale
        return z + flip * mask.float()

    if cfg.noise_type == "phase_damping":
        damping = 1.0 - p
        return z * damping + randn_like(z) * scale * math.sqrt(max(0.0, p))

    if cfg.noise_type in {"amplitude_damping", "generalized_amplitude_damping"}:
        excited = cfg.thermal_population if cfg.noise_type == "generalized_amplitude_damping" else 0.0
        relax = 1.0 - p
        bias = excited * p - (1.0 - excited) * p * 0.5
        return z * relax + bias + randn_like(z) * scale * math.sqrt(max(0.0, p))

    if cfg.noise_type == "thermal_relaxation":
        gamma = 1.0 - math.exp(-p)
        relax = 1.0 - gamma
        return z * relax + randn_like(z) * scale * math.sqrt(gamma)

    raise ValueError(cfg.noise_type)

