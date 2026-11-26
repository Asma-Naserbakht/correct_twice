"""Variational circuit plus a trainable readout head.

The head is the object of study: an affine map is exactly the thing that can
absorb an affine noise map by rescaling its weights. ``--head mlp`` exists to
test threat-to-validity #3 -- if absorption were an artifact of linearity, a
nonlinear head would absorb *less*; the theory says it should absorb more.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .circuits import create_circuit, _ansatz_params_per_layer

HEADS = ("linear", "linear_nobias", "mlp")


class VQC(nn.Module):
    def __init__(self, n_qubits, n_layers, n_classes, ansatz="basic_ansatz",
                 head="linear", head_hidden=32):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.ansatz = ansatz
        self.head_kind = head
        self.circuit = create_circuit(n_qubits, n_layers, ansatz)
        ppl = _ansatz_params_per_layer(ansatz, n_qubits)
        self.theta = nn.Parameter(0.1 * torch.randn(n_layers * ppl))
        self.head = self._build_head(n_qubits, n_classes, head, head_hidden)

    @staticmethod
    def _build_head(n_qubits, n_classes, kind, hidden):
        if kind == "linear":
            return nn.Linear(n_qubits, n_classes)
        if kind == "linear_nobias":
            # Tests Proposition 2. For pure depolarizing the noise map is A = cI,
            # so an adapted readout holds W/c and mitigation rescales the logits
            # uniformly. argmax is invariant to uniform positive scaling, so with
            # NO intercept the double-correction harm should largely vanish --
            # while with an intercept it does not, since the intercept is not
            # rescaled alongside the weights.
            return nn.Linear(n_qubits, n_classes, bias=False)
        if kind == "mlp":
            return nn.Sequential(nn.Linear(n_qubits, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_classes))
        raise ValueError(f"unknown head '{kind}'; choose from {HEADS}")

    @property
    def noise_sites(self) -> int:
        """Noise injection points per forward pass: one embedding + one per layer.

        This is the ``m`` in the composed-channel expressions, and the expected
        value for the application-count audit.
        """
        return self.n_layers + 1

    def reset_head(self):
        for module in (self.head.modules() if isinstance(self.head, nn.Sequential)
                       else [self.head]):
            if isinstance(module, nn.Linear):
                module.reset_parameters()

    def head_parameters(self):
        return self.head.parameters()

    def circuit_parameters(self):
        return [self.theta]

    def expectations(self, x):
        return torch.stack(self.circuit(x, self.theta), dim=1)  # (B, n_qubits)

    def forward_from_ev(self, ev):
        return self.head(ev)

    def forward(self, x):
        return self.head(self.expectations(x))
