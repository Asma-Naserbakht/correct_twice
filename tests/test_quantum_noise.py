import sys
import unittest
from pathlib import Path

import torch

from qem_absorb import quantum_noise


class QuantumNoiseTest(unittest.TestCase):
    def tearDown(self):
        quantum_noise.set_noise_config()

    def test_parse_severities(self):
        self.assertEqual(
            quantum_noise.parse_severities("0, 0.01,0.1"),
            [0.0, 0.01, 0.1],
        )

    def test_readout_error_scales_z_expectations(self):
        cfg = quantum_noise.QuantumNoiseConfig(
            noise_type="readout_error",
            severity=0.25,
            enabled=True,
        )
        with quantum_noise.quantum_noise(cfg):
            ev = torch.tensor([[1.0, -0.5]])
            out = quantum_noise.apply_readout_noise(ev)
        self.assertTrue(torch.allclose(out, torch.tensor([[0.5, -0.25]])))

    def test_amplitude_damping_preserves_state_norm(self):
        state = torch.zeros(4, 4, dtype=torch.complex64)
        state[:, -1] = 1.0
        cfg = quantum_noise.QuantumNoiseConfig(
            noise_type="amplitude_damping",
            severity=0.2,
            enabled=True,
            seed=7,
        )
        with quantum_noise.quantum_noise(cfg):
            out = quantum_noise.apply_quantum_noise(state, n_qubits=2)
        norms = torch.linalg.vector_norm(out, dim=1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))


class DissipativeChannelPhysicsTest(unittest.TestCase):
    """Guards the properties the old fixed-rate sampler violated.

    These are the analytic invariants behind the PennyLane certification in
    ``validate_noise_vs_pennylane.py``, restated so they run without PennyLane
    installed. Full density-matrix agreement lives in that script.
    """

    SHOTS = 20000
    # Monte-Carlo floor is ~1/sqrt(SHOTS); assert at 5x that so the tests are
    # sensitive to real physics errors (which are O(0.5-1.0)) but not to noise.
    TOL = 5.0 / SHOTS ** 0.5

    def tearDown(self):
        quantum_noise.set_noise_config()

    def _mean_z(self, state_vec, noise_type, severity, n_qubits=1):
        sv = torch.tensor(state_vec, dtype=torch.complex64)
        batch = sv.unsqueeze(0).repeat(self.SHOTS, 1)
        cfg = quantum_noise.QuantumNoiseConfig(
            noise_type=noise_type, severity=severity, enabled=True
        )
        with quantum_noise.quantum_noise(cfg):
            out = quantum_noise.apply_quantum_noise(batch, n_qubits=n_qubits)
        out = out / torch.linalg.vector_norm(out, dim=1, keepdim=True).clamp_min(1e-12)
        probs = out.real ** 2 + out.imag ** 2
        half = probs.shape[1] // 2
        return float((probs[:, :half].sum(1) - probs[:, half:].sum(1)).mean())

    def test_amplitude_damping_leaves_ground_state_invariant(self):
        # |0> is the fixed point of amplitude damping: full damping is a no-op.
        self.assertAlmostEqual(self._mean_z([1, 0], "amplitude_damping", 1.0), 1.0, delta=self.TOL)

    def test_amplitude_damping_fully_relaxes_excited_state(self):
        self.assertAlmostEqual(self._mean_z([0, 1], "amplitude_damping", 1.0), 1.0, delta=self.TOL)

    def test_phase_damping_preserves_populations(self):
        # Phase damping kills coherences only; <Z> must not move at any rate.
        import math

        theta = 0.4
        sv = [math.cos(theta / 2), math.sin(theta / 2)]
        expected = math.cos(theta)
        for severity in (0.3, 1.0):
            got = self._mean_z(sv, "phase_damping", severity)
            self.assertAlmostEqual(got, expected, delta=self.TOL,
                                   msg=f"populations moved at severity={severity}")

    def test_phase_damping_preserves_populations_two_qubits(self):
        # Entangled input: catches wrong per-qubit branch probabilities.
        bell = [1 / 2 ** 0.5, 0, 0, 1 / 2 ** 0.5]
        self.assertAlmostEqual(
            self._mean_z(bell, "phase_damping", 1.0, n_qubits=2), 0.0, delta=self.TOL
        )


if __name__ == "__main__":
    unittest.main()
