"""Pure-PyTorch batched statevector simulator and ansatz kernels.

Gates (RY, RX, RZ, CRZ, CRX, CNOT) are differentiable torch tensor operations.
Noise hooks from :mod:`qem_absorb.quantum_noise` are called after the data
embedding and after every ansatz layer, and on the measured expectation values.

Provenance: the ansatz definitions (``basic_ansatz``, ``HQConv_ansatz``,
``FQConv_ansatz``) follow the PennyLane circuits in NesyaLab's
Quantum-Hybrid-Diffusion-Models (MIT License, Copyright (c) 2024 Neural Network
Systems & Applications Laboratory; see NOTICE). They were re-implemented here
as torch kernels. Only ``basic_ansatz`` is used in the report.
"""

import math

import torch

from . import quantum_noise

USE_GPU_SIM = True  # this package has no other backend



# ---------------------------------------------------------------------------
# Pure-PyTorch GPU statevector simulator
# ---------------------------------------------------------------------------

def _ry_matrix(angle):
    """RY(angle) gate matrix.  angle can be (B,) for batched."""
    c = torch.cos(angle / 2)
    s = torch.sin(angle / 2)
    zero = torch.zeros_like(c)
    return torch.stack([
        torch.stack([c, -s], dim=-1),
        torch.stack([s,  c], dim=-1),
    ], dim=-2)


def _rx_matrix(angle):
    c = torch.cos(angle / 2)
    s = torch.sin(angle / 2)
    return torch.stack([
        torch.stack([c.to(torch.complex64), (-1j * s).to(torch.complex64)], dim=-1),
        torch.stack([(-1j * s).to(torch.complex64), c.to(torch.complex64)], dim=-1),
    ], dim=-2)


def _rz_matrix(angle):
    half = angle / 2
    diag0 = torch.exp(-1j * half.to(torch.complex64))
    diag1 = torch.exp(1j * half.to(torch.complex64))
    zero = torch.zeros_like(diag0)
    return torch.stack([
        torch.stack([diag0, zero], dim=-1),
        torch.stack([zero, diag1], dim=-1),
    ], dim=-2)


def _apply_single_gate(state, gate, qubit, n_qubits):
    """Apply a (2,2) gate to ``qubit`` across batched state vectors.

    state : (B, 2^n) complex
    gate  : (2, 2) complex   -- unbatched (parameter-shared)
            or (B, 2, 2) complex -- batched (data-dependent angles)
    """
    B = state.shape[0]
    left = 1 << qubit
    right = 1 << (n_qubits - qubit - 1)
    s = state.reshape(B, left, 2, right)
    if gate.dim() == 2:
        s = torch.einsum('ij,bljr->blir', gate, s)
    else:
        s = torch.einsum('bij,bljr->blir', gate, s)
    return s.reshape(B, -1)


def _apply_controlled_gate(state, gate, control, target, n_qubits):
    """Apply controlled single-qubit gate using a 4x4 two-qubit matrix.

    Builds  CU = |0><0| ⊗ I + |1><1| ⊗ U  and applies it as a two-qubit
    gate, avoiding the expensive ``.clone()`` of the full state vector.
    """
    I2 = torch.eye(2, dtype=gate.dtype, device=gate.device)
    if gate.dim() == 2:
        cu = torch.zeros(4, 4, dtype=gate.dtype, device=gate.device)
        cu[:2, :2] = I2
        cu[2:, 2:] = gate
    else:
        B_ = gate.shape[0]
        cu = torch.zeros(B_, 4, 4, dtype=gate.dtype, device=gate.device)
        cu[:, :2, :2] = I2
        cu[:, 2:, 2:] = gate

    return _apply_two_qubit_gate(state, cu, control, target, n_qubits)


def _apply_two_qubit_gate(state, gate_4x4, q0, q1, n_qubits):
    """Apply a (4,4) or (B,4,4) gate on qubits q0, q1."""
    B = state.shape[0]
    dim = 1 << n_qubits
    a, b = min(q0, q1), max(q0, q1)
    left = 1 << a
    mid = 1 << (b - a - 1)
    right = 1 << (n_qubits - b - 1)
    s = state.reshape(B, left, 2, mid, 2, right)
    s = s.permute(0, 1, 3, 5, 2, 4).reshape(B, -1, 4)

    if q0 <= q1:
        g = gate_4x4
    else:
        swap = torch.tensor([0, 2, 1, 3], device=gate_4x4.device)
        if gate_4x4.dim() == 2:
            g = gate_4x4[swap][:, swap]
        else:
            g = gate_4x4[:, swap][:, :, swap]

    if g.dim() == 2:
        s = (s @ g.T)
    else:
        s = torch.bmm(s, g.transpose(-1, -2))

    s = s.reshape(B, left, mid, right, 2, 2)
    s = s.permute(0, 1, 4, 2, 5, 3).reshape(B, dim)
    return s


def _measure_pauliz(state, n_qubits):
    """Return <Z_i> for each qubit.  Output shape: (B, n_qubits)."""
    B = state.shape[0]
    probs = (state.real ** 2 + state.imag ** 2)  # (B, 2^n)
    results = []
    for q in range(n_qubits):
        left = 1 << q
        right = 1 << (n_qubits - q - 1)
        p = probs.reshape(B, left, 2, right)
        p0 = p[:, :, 0, :].sum(dim=(1, 2))
        p1 = p[:, :, 1, :].sum(dim=(1, 2))
        results.append(p0 - p1)
    return torch.stack(results, dim=1)


class _GPUCircuit:
    """Callable that runs a parameterised quantum circuit on GPU."""

    def __init__(self, n_qubits, n_layers, ansatz_name):
        self.n = n_qubits
        self.n_layers = n_layers
        self.ansatz_name = ansatz_name
        _, self.ppl = _get_ansatz_spec(ansatz_name, n_qubits)

    def __call__(self, x, theta):
        """
        x     : (B, n_qubits)  -- data angles for embedding
        theta : (num_params,)  -- trainable circuit parameters
        Returns list of n_qubits tensors, each of shape (B,).
        """
        B = x.shape[0]
        n = self.n
        device = x.device
        dtype = torch.complex64

        state = torch.zeros(B, 1 << n, dtype=dtype, device=device)
        state[:, 0] = 1.0

        for q in range(n):
            gate = _ry_matrix(x[:, q]).to(dtype)
            state = _apply_single_gate(state, gate, q, n)
        state = quantum_noise.apply_quantum_noise(state, n, stage="embedding")

        for layer in range(self.n_layers):
            offset = layer * self.ppl
            params = theta[offset:offset + self.ppl]
            state = _apply_ansatz_gpu(state, params, self.ansatz_name,
                                      list(range(n)), n)
            state = quantum_noise.apply_quantum_noise(state, n, stage="layer")

        ev = _measure_pauliz(state, n)
        ev = quantum_noise.apply_readout_noise(ev)
        return [ev[:, q] for q in range(n)]

    def batched_call(self, x_list, theta_list):
        """Run K independent circuits (same topology, different params) fused.

        x_list     : list of K tensors, each (B, n_qubits)
        theta_list : list of K tensors, each (num_params,)
        Returns    : (K, B, n_qubits) tensor
        """
        K = len(x_list)
        B = x_list[0].shape[0]
        n = self.n
        x_cat = torch.cat(x_list, dim=0)
        device = x_cat.device
        dtype = torch.complex64

        theta_cat = torch.cat(
            [t.unsqueeze(0).expand(B, -1) for t in theta_list], dim=0
        )

        KB = K * B
        state = torch.zeros(KB, 1 << n, dtype=dtype, device=device)
        state[:, 0] = 1.0

        for q in range(n):
            gate = _ry_matrix(x_cat[:, q]).to(dtype)
            state = _apply_single_gate(state, gate, q, n)
        state = quantum_noise.apply_quantum_noise(state, n, stage="embedding")

        for layer in range(self.n_layers):
            offset = layer * self.ppl
            params = theta_cat[:, offset:offset + self.ppl]
            state = _apply_ansatz_bat(state, params, self.ansatz_name,
                                      list(range(n)), n)
            state = quantum_noise.apply_quantum_noise(state, n, stage="layer")

        ev = _measure_pauliz(state, n)
        ev = quantum_noise.apply_readout_noise(ev)
        return ev.reshape(K, B, n)


def _ansatz_params_per_layer(name, n_qubits):
    """Params-per-layer as a function of qubit count -- shared by the GPU
    spec (``_get_ansatz_spec``) and the PennyLane spec (``get_ansatz``) so
    both backends always agree on how many trainable parameters a layer of
    the named ansatz needs at a given qubit count.

    HQConv_ansatz: n_qubits must be >=4 and divisible by 4. Wires split into
    groups of 4; each group gets a block_A ring entangler (8 params/group),
    and if there is more than one group, adjacent groups are linked by a
    single CRZ+CRX "ring coupler" between their first wires (2 params/group).
    """
    if name == 'HQConv_ansatz':
        if n_qubits < 4 or n_qubits % 4 != 0:
            raise ValueError(
                f"HQConv_ansatz requires n_qubits >= 4 and divisible by 4, "
                f"got n_qubits={n_qubits}"
            )
        groups = n_qubits // 4
        return groups * 8 + (groups * 2 if groups >= 2 else 0)
    if name == 'FQConv_ansatz':
        if n_qubits < 8:
            raise ValueError(
                f"FQConv_ansatz requires n_qubits >= 8 (needs two non-overlapping "
                f"4-wire groups), got n_qubits={n_qubits}"
            )
        return 8 * math.ceil(n_qubits / 4)
    if name == 'basic_ansatz':
        if n_qubits < 2:
            raise ValueError(f"basic_ansatz requires n_qubits >= 2, got n_qubits={n_qubits}")
        return n_qubits
    raise ValueError(f'Unknown ansatz: {name}')


def _get_ansatz_spec(name, n_qubits):
    """Return (name, params_per_layer) for the named ansatz at n_qubits."""
    return name, _ansatz_params_per_layer(name, n_qubits)


def _apply_ansatz_gpu(state, params, name, wires, n_qubits):
    """Apply one layer of the named ansatz using GPU gate ops."""
    if name == 'HQConv_ansatz':
        return _hqconv_ansatz_gpu(state, params, wires, n_qubits)
    elif name == 'FQConv_ansatz':
        return _fqconv_ansatz_gpu(state, params, wires, n_qubits)
    elif name == 'basic_ansatz':
        return _basic_ansatz_gpu(state, params, wires, n_qubits)
    raise ValueError(name)


def _block_A_gpu(state, theta, wires, n_qubits):
    """block_A: 4 pairs of CRZ+CRX on 4 wires."""
    for i, j in zip(range(3, -1, -1), range(0, len(theta), 2)):
        angle_z = 2 * math.pi * theta[j]
        angle_x = 2 * math.pi * theta[j + 1]
        ctrl, tgt = wires[(i + 1) % 4], wires[i]
        gz = _rz_matrix(angle_z.unsqueeze(0)).squeeze(0)
        state = _apply_controlled_gate(state, gz, ctrl, tgt, n_qubits)
        gx = _rx_matrix(angle_x.unsqueeze(0)).squeeze(0)
        state = _apply_controlled_gate(state, gx, ctrl, tgt, n_qubits)
    return state


def _block_B_gpu(state, theta, ctrl, tgt, n_qubits):
    """Ring coupler: single CRZ+CRX between two explicit wires."""
    gz = _rz_matrix((2 * math.pi * theta[0]).unsqueeze(0)).squeeze(0)
    state = _apply_controlled_gate(state, gz, ctrl, tgt, n_qubits)
    gx = _rx_matrix((2 * math.pi * theta[1]).unsqueeze(0)).squeeze(0)
    state = _apply_controlled_gate(state, gx, ctrl, tgt, n_qubits)
    return state


def _block_C_gpu(state, theta, wires, n_qubits):
    for i, j in zip(range(3, -1, -1), range(4)):
        ctrl, tgt = wires[i + 4], wires[i]
        gz = _rz_matrix((2 * math.pi * theta[j]).unsqueeze(0)).squeeze(0)
        state = _apply_controlled_gate(state, gz, ctrl, tgt, n_qubits)
    return state


def _block_D_gpu(state, theta, wires, n_qubits):
    for i, j in zip(range(3, -1, -1), range(4)):
        ctrl, tgt = wires[i + 4], wires[i]
        gx = _rx_matrix((2 * math.pi * theta[j]).unsqueeze(0)).squeeze(0)
        state = _apply_controlled_gate(state, gx, ctrl, tgt, n_qubits)
    return state


def _hqconv_ansatz_gpu(state, theta, wires, n_qubits):
    wires = list(wires)
    groups = len(wires) // 4
    offset = 0
    for g in range(groups):
        group_wires = wires[4 * g:4 * g + 4]
        state = _block_A_gpu(state, theta[offset:offset + 8], group_wires, n_qubits)
        offset += 8
    if groups >= 2:
        for g in range(groups):
            ctrl = wires[4 * g]
            tgt = wires[4 * ((g + 1) % groups)]
            state = _block_B_gpu(state, theta[offset:offset + 2], ctrl, tgt, n_qubits)
            offset += 2
    return state


def _fqconv_ansatz_gpu(state, theta, wires, n_qubits):
    wires = list(wires)
    for i, j in zip(range(len(wires) - 1, -1, -4), range(len(wires))):
        wires_controlled = list(wires[i - 3:i + 1])
        indices = [(i + k) % len(wires) for k in range(1, 5)]
        wires_control = [wires[idx] for idx in indices]
        wires1 = wires_controlled + wires_control
        t = theta[8 * j:8 * (j + 1)]
        state = _block_C_gpu(state, t[:4], wires1, n_qubits)
        state = _block_D_gpu(state, t[4:8], wires1, n_qubits)
    return state


def _basic_ansatz_gpu(state, theta, wires, n_qubits):
    wires = list(wires)
    N = len(wires)
    for i in range(N):
        gx = _rx_matrix(theta[i].unsqueeze(0)).squeeze(0)
        state = _apply_single_gate(state, gx, wires[i], n_qubits)
    cnot = torch.tensor([[1, 0, 0, 0],
                         [0, 1, 0, 0],
                         [0, 0, 0, 1],
                         [0, 0, 1, 0]], dtype=torch.complex64, device=state.device)
    x_gate = cnot[2:, 2:]
    for i in range(N - 1):
        state = _apply_controlled_gate(state, x_gate, wires[i], wires[i + 1],
                                       n_qubits)
    state = _apply_controlled_gate(state, x_gate, wires[N - 1], wires[0],
                                   n_qubits)
    return state


# ---------------------------------------------------------------------------
# Batched-parameter ansatz variants (theta is 2-D: (KB, ppl))
# ---------------------------------------------------------------------------

def _block_A_bat(state, theta, wires, n_qubits):
    for i, j in zip(range(3, -1, -1), range(0, 8, 2)):
        ctrl, tgt = wires[(i + 1) % 4], wires[i]
        gz = _rz_matrix(2 * math.pi * theta[:, j])
        state = _apply_controlled_gate(state, gz, ctrl, tgt, n_qubits)
        gx = _rx_matrix(2 * math.pi * theta[:, j + 1])
        state = _apply_controlled_gate(state, gx, ctrl, tgt, n_qubits)
    return state


def _block_B_bat(state, theta, ctrl, tgt, n_qubits):
    """Ring coupler: single CRZ+CRX between two explicit wires."""
    gz = _rz_matrix(2 * math.pi * theta[:, 0])
    state = _apply_controlled_gate(state, gz, ctrl, tgt, n_qubits)
    gx = _rx_matrix(2 * math.pi * theta[:, 1])
    state = _apply_controlled_gate(state, gx, ctrl, tgt, n_qubits)
    return state


def _block_C_bat(state, theta, wires, n_qubits):
    for i, j in zip(range(3, -1, -1), range(4)):
        ctrl, tgt = wires[i + 4], wires[i]
        gz = _rz_matrix(2 * math.pi * theta[:, j])
        state = _apply_controlled_gate(state, gz, ctrl, tgt, n_qubits)
    return state


def _block_D_bat(state, theta, wires, n_qubits):
    for i, j in zip(range(3, -1, -1), range(4)):
        ctrl, tgt = wires[i + 4], wires[i]
        gx = _rx_matrix(2 * math.pi * theta[:, j])
        state = _apply_controlled_gate(state, gx, ctrl, tgt, n_qubits)
    return state


def _hqconv_ansatz_bat(state, theta, wires, n_qubits):
    wires = list(wires)
    groups = len(wires) // 4
    offset = 0
    for g in range(groups):
        group_wires = wires[4 * g:4 * g + 4]
        state = _block_A_bat(state, theta[:, offset:offset + 8], group_wires, n_qubits)
        offset += 8
    if groups >= 2:
        for g in range(groups):
            ctrl = wires[4 * g]
            tgt = wires[4 * ((g + 1) % groups)]
            state = _block_B_bat(state, theta[:, offset:offset + 2], ctrl, tgt, n_qubits)
            offset += 2
    return state


def _fqconv_ansatz_bat(state, theta, wires, n_qubits):
    wires = list(wires)
    for i, j in zip(range(len(wires) - 1, -1, -4), range(len(wires))):
        wires_controlled = list(wires[i - 3:i + 1])
        indices = [(i + k) % len(wires) for k in range(1, 5)]
        wires_control = [wires[idx] for idx in indices]
        wires1 = wires_controlled + wires_control
        t = theta[:, 8 * j:8 * (j + 1)]
        state = _block_C_bat(state, t[:, :4], wires1, n_qubits)
        state = _block_D_bat(state, t[:, 4:8], wires1, n_qubits)
    return state


def _basic_ansatz_bat(state, theta, wires, n_qubits):
    wires = list(wires)
    N = len(wires)
    for i in range(N):
        gx = _rx_matrix(theta[:, i])
        state = _apply_single_gate(state, gx, wires[i], n_qubits)
    cnot = torch.tensor([[1, 0, 0, 0],
                         [0, 1, 0, 0],
                         [0, 0, 0, 1],
                         [0, 0, 1, 0]], dtype=torch.complex64, device=state.device)
    x_gate = cnot[2:, 2:]
    for i in range(N - 1):
        state = _apply_controlled_gate(state, x_gate, wires[i], wires[i + 1],
                                       n_qubits)
    state = _apply_controlled_gate(state, x_gate, wires[N - 1], wires[0],
                                   n_qubits)
    return state


def _apply_ansatz_bat(state, params, name, wires, n_qubits):
    if name == 'HQConv_ansatz':
        return _hqconv_ansatz_bat(state, params, wires, n_qubits)
    elif name == 'FQConv_ansatz':
        return _fqconv_ansatz_bat(state, params, wires, n_qubits)
    elif name == 'basic_ansatz':
        return _basic_ansatz_bat(state, params, wires, n_qubits)
    raise ValueError(name)


def create_circuit(n_qubits, layers, ansatz_name):
    """Return a callable ``circuit(x, theta) -> [<Z_0>, ..., <Z_{n-1}>]``."""
    return _GPUCircuit(n_qubits, layers, ansatz_name)
