"""Run identity, provenance metadata, and atomic result output.

One result file per run, written atomically and keyed by every grid
coordinate, so that concurrent runs cannot overwrite each other and a reader
never observes a truncated file.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = 2

# Config fields that name *where* results go rather than *what* was computed.
# Excluded from the identity hash so a rerun into a new directory is recognised
# as the same experiment.
PROVENANCE_PATHS = ("qem_absorb", "experiments", "requirements-lock.txt")

_NON_IDENTITY_KEYS = {"outdir", "prefix", "manifest", "verbose", "output"}


def canonical_config(args) -> dict:
    raw = vars(args) if hasattr(args, "__dict__") else dict(args)
    return {k: v for k, v in sorted(raw.items()) if k not in _NON_IDENTITY_KEYS}


def arg_hash(args, length: int = 8) -> str:
    payload = json.dumps(canonical_config(args), sort_keys=True, default=str)
    return hashlib.blake2b(payload.encode(), digest_size=16).hexdigest()[:length]


def run_key(args) -> str:
    """Human-readable identity string carrying every grid coordinate."""
    g = lambda k, d=None: getattr(args, k, d)
    parts = [
        f"ds={g('dataset')}", f"q={g('n_qubits')}", f"f={g('n_features')}",
        f"ansatz={g('ansatz')}", f"L={g('n_layers')}", f"head={g('head')}",
        f"trch={g('train_channel')}", f"trsev={g('train_severity')}",
        f"ep={g('epochs')}", f"traj={g('n_traj')}", f"ttraj={g('train_traj')}",
        f"shots={g('shots')}", f"scaling={g('zne_scaling')}", f"seed={g('seed')}",
    ]
    return "|".join(parts)


def _git(*cmd: str) -> str:
    try:
        out = subprocess.run(("git", *cmd), cwd=SCRIPT_DIR, capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except Exception:
        return ""


def build_meta(args, start_ts: float) -> dict:
    """Provenance. Ties every result to a specific code state and simulator."""
    import torch

    gpu = ""
    if torch.cuda.is_available():
        try:
            gpu = torch.cuda.get_device_name(0)
        except Exception:
            gpu = "unknown"
    use_gpu_sim = True

    return {
        "git_sha": _git("rev-parse", "HEAD"),
        # Tree hash identifies the exact source files independently of commit
        # metadata (author, message, history rewrites).
        "git_tree": _git("rev-parse", "HEAD^{tree}"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        # Provenance is scoped to the code that determines the numbers: the
        # package and the experiment scripts. Edits to the report or to the
        # analysis scripts do not mark a run as dirty.
        "code_tree": _git("rev-parse", "HEAD:qem_absorb"),
        "experiments_tree": _git("rev-parse", "HEAD:experiments"),
        "git_dirty": bool(_git("status", "--porcelain", "--", *PROVENANCE_PATHS)),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "gpu_name": gpu,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "cuda": getattr(torch.version, "cuda", None),
        "use_gpu_sim": use_gpu_sim,
        "argv": sys.argv[1:],
        # Pins the result to a certified simulator: if the channels change, this
        # hash changes, and stale results become identifiable rather than silent.
        "noise_certification_sha256": _sha256(
            SCRIPT_DIR / "data" / "noise_certification.json"),
        "start_ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start_ts)),
    }


def finalize_meta(meta: dict, start_ts: float, phase_wall: dict) -> dict:
    meta = dict(meta)
    meta["end_ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["wall_s"] = round(time.time() - start_ts, 2)
    meta["phase_wall_s"] = {k: round(v, 2) for k, v in phase_wall.items()}
    return meta


def result_path(args) -> Path:
    outdir = Path(getattr(args, "outdir", "results/absorption"))
    if not outdir.is_absolute():
        outdir = SCRIPT_DIR / outdir
    prefix = getattr(args, "prefix", "absorb")
    return outdir / f"{prefix}_{arg_hash(args)}.json"


def write_result(path: Path, payload: dict) -> Path:
    """Atomic write: a concurrent reader sees either the old file or the new one.

    tmp file lives in the destination directory so os.replace stays within one
    filesystem and is therefore atomic.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def append_manifest(manifest, summary: dict) -> None:
    """One JSON line per run, for cheap grid aggregation.

    A single short write() in append mode is atomic under PIPE_BUF on POSIX, so
    concurrent runs interleave lines without corrupting them.
    """
    if not manifest:
        return
    p = Path(manifest)
    if not p.is_absolute():
        p = SCRIPT_DIR / p
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(summary, default=str, sort_keys=True) + "\n"
    with open(p, "a") as fh:
        fh.write(line)


def is_complete(path: Path) -> bool:
    """True if this cell already finished successfully (scheduler skip check)."""
    try:
        return json.loads(path.read_text()).get("status") == "ok"
    except Exception:
        return False
