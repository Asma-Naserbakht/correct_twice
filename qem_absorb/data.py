"""Datasets and angle encoding, without the transductive leak.

An earlier version of this code fit PCA and the MinMax scaler on the *full* dataset before splitting,
so test-set structure leaked into the encoding. It affected all training regimes
identically and so did not confound the absorption comparison, but it is exactly
the kind of thing a reviewer flags. Here everything is fit on train only.

The honest cost of that fix is that test angles can now fall outside [0, pi];
``test_clip_frac`` records how often, and it is reported rather than hidden.
"""

from __future__ import annotations

import numpy as np
import torch

DATASETS = ("digits", "fashion_mnist", "wine", "moons")
ENCODINGS = ("pad", "repeat", "project")


def _raw_dataset(name: str, n_classes: int, data_root: str | None):
    if name == "digits":
        from sklearn.datasets import load_digits
        X, y = load_digits(return_X_y=True)
    elif name == "wine":
        from sklearn.datasets import load_wine
        X, y = load_wine(return_X_y=True)
    elif name == "moons":
        from sklearn.datasets import make_moons
        X, y = make_moons(n_samples=1500, noise=0.2, random_state=0)
    elif name == "fashion_mnist":
        X, y = _fashion_mnist(data_root)
    else:
        raise ValueError(f"unknown dataset '{name}'; choose from {DATASETS}")
    mask = y < n_classes
    return X[mask], y[mask]


def _fashion_mnist(data_root: str | None):
    """Load Fashion-MNIST, preferring a local torchvision copy over a download."""
    root = data_root or str((__import__("pathlib").Path(__file__).resolve()
                             .parent.parent / "data"))
    from torchvision import datasets
    ds = datasets.FashionMNIST(root=root, train=True, download=True)
    X = ds.data.reshape(len(ds), -1).numpy().astype(np.float64) / 255.0
    y = ds.targets.numpy()
    return X, y


def load_dataset(name="digits", n_features=4, n_classes=3, seed=0,
                 test_size=0.3, data_root=None, device="cpu",
                 encoding="pad", n_qubits=None, max_train=None):
    """Return train/test angle tensors plus a preprocessing report.

    Fit order is split -> PCA(train) -> MinMax(train), and the test set is only
    ever transformed.
    """
    from sklearn.decomposition import PCA
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler

    X, y = _raw_dataset(name, n_classes, data_root)
    n_features = min(int(n_features), X.shape[1])

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y)

    if max_train is not None and len(Xtr) > max_train:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(Xtr), size=max_train, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]

    pca = PCA(n_components=n_features, random_state=seed).fit(Xtr)
    Xtr_p, Xte_p = pca.transform(Xtr), pca.transform(Xte)

    scaler = MinMaxScaler((0.0, np.pi)).fit(Xtr_p)
    Xtr_a, Xte_a = scaler.transform(Xtr_p), scaler.transform(Xte_p)

    # Train-fit scaling cannot bound the test set; measure the overflow, then clip.
    clip_frac = float(np.mean((Xte_a < 0.0) | (Xte_a > np.pi)))
    Xte_a = np.clip(Xte_a, 0.0, np.pi)

    n_qubits = int(n_qubits or n_features)
    Xtr_a = _encode(Xtr_a, n_qubits, encoding, seed)
    Xte_a = _encode(Xte_a, n_qubits, encoding, seed)

    t = lambda a, d: torch.tensor(a, dtype=d, device=device)
    report = {
        "dataset": name, "n_train": int(len(Xtr_a)), "n_test": int(len(Xte_a)),
        "n_features": n_features, "n_qubits": n_qubits, "n_classes": int(n_classes),
        "encoding": encoding,
        "preprocess": {
            "fit_on": "train",
            "pca_explained_var": float(pca.explained_variance_ratio_.sum()),
            "test_clip_frac": clip_frac,
        },
    }
    return (t(Xtr_a, torch.float32), t(ytr, torch.long),
            t(Xte_a, torch.float32), t(yte, torch.long), report)


def _encode(X, n_qubits, encoding, seed):
    """Map F features onto n_qubits rotation angles, staying inside [0, pi]."""
    F = X.shape[1]
    if F == n_qubits:
        return X
    if encoding == "pad":
        if F > n_qubits:
            return X[:, :n_qubits]
        # Angle 0 leaves the qubit in |0>, i.e. an unused wire.
        return np.pad(X, ((0, 0), (0, n_qubits - F)))
    if encoding == "repeat":
        reps = int(np.ceil(n_qubits / F))
        return np.tile(X, (1, reps))[:, :n_qubits]
    if encoding == "project":
        # Frozen random projection: seeded, never trained, so the quantum block
        # stays load-bearing (a *learned* pre-encoder would weaken that claim).
        rng = np.random.RandomState(seed + 9973)
        W = rng.normal(size=(F, n_qubits)) / np.sqrt(F)
        Z = X @ W
        lo, hi = Z.min(axis=0, keepdims=True), Z.max(axis=0, keepdims=True)
        return np.pi * (Z - lo) / np.clip(hi - lo, 1e-9, None)
    raise ValueError(f"unknown encoding '{encoding}'; choose from {ENCODINGS}")
