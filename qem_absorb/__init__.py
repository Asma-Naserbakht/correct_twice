"""Noise-absorption / error-mitigation experiments on small variational classifiers.

The entry point is ``experiments/exp_absorption.py`` (one CLI invocation per
grid cell). The package holds the simulator, the noise channels, the mitigation
estimators and the two measurement instruments (affine absorbability and the
bias/variance decomposition) so that they can be unit-tested against analytic
ground truth.
"""

__all__ = ["circuits", "quantum_noise", "data", "model", "noise",
           "instruments", "mitigation", "runio"]
