#!/usr/bin/env python3
"""Does retraining absorb the very noise that error mitigation tries to remove?

Hypothesis. For a large class of channels the effect on measured expectation
values is an invertible affine map (depolarizing is pure multiplicative
shrinkage; amplitude damping adds an offset). An affine readout can undo an
affine map, so a model TRAINED under noise recovers the noiseless decision
function essentially for free. Applying ZNE on top re-applies a correction the
weights already learned -- a double correction, paid for with ZNE's variance
amplification (19x raw, 57x the shot-matched estimator for Richardson [1,2,3]).

Standard practice in QEM-for-QML is: train clean -> evaluate noisy -> mitigate
-> report the gain. The missing baselines are train-noisy -> evaluate noisy, and
the shot-matched control. This measures all of them, and additionally measures
the *mechanism*: the affine absorbability alpha, and the bias/variance
decomposition of every mitigation strategy.

One CLI invocation per grid cell; see run_qem_campaign.sh.
"""
import os
import sys

if os.environ.get("USE_GPU_SIM", "1") != "1":
    raise SystemExit(
        "USE_GPU_SIM must be 1: the PennyLane backend has no noise hooks, so a "
        "run with USE_GPU_SIM=0 would silently produce noiseless numbers.")
os.environ["USE_GPU_SIM"] = "1"
os.environ.setdefault("TORCH_COMPILE", "0")

import argparse
import copy
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from qem_absorb import instruments, mitigation, runio
from qem_absorb.data import DATASETS, ENCODINGS, load_dataset
from qem_absorb.model import HEADS, VQC
from qem_absorb.noise import (NoiseCondition, SeedStream, ZNE_SCALING_MODES,
                          add_shot_noise, exact_z, measure, zne_measure)

SCRIPT_DIR = Path(__file__).resolve().parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"
REGIMES = ("clean_trained", "head_refit", "noise_aware_trained")


def richardson(scales, values):
    """Richardson extrapolation via the generic weight path (used by the tests)."""
    return mitigation.extrapolate(values, mitigation.richardson_weights(scales))


# ------------------------------------------------------------- training
def train(model, Xtr, ytr, cond, epochs, lr, log="", n_traj=1, traj_batch=None,
          stream=None):
    """Train under the given noise condition (inactive condition => clean)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    curve = []
    for ep in range(epochs):
        opt.zero_grad()
        # Shot noise is not applied during training: gradients through binomial
        # sampling are undefined, and real training uses many shots per step.
        ev = measure(model, Xtr, cond, shots=None, n_traj=n_traj,
                     traj_batch=traj_batch, grad=True,
                     noise_seed=stream and stream.derive(log, "train", ep))
        loss = lossf(model.forward_from_ev(ev), ytr)
        loss.backward()
        opt.step()
        curve.append(float(loss.item()))
        if ep % 50 == 0:
            print(f"    [{log}] epoch {ep:4d}  loss {loss.item():.4f}", flush=True)
    return curve


def refit_head(model, Xtr, ytr, cond, epochs, lr, log="", n_traj=64,
               traj_batch=None, stream=None):
    """Retrain ONLY the readout on noisy expectations, circuit frozen.

    Separates two things a full noise-aware run conflates: whether the noise is
    *representationally* absorbable by the readout, versus whether SGD can still
    find the solution through a noisy circuit (noise-induced barren plateaus).
    Here the circuit is fixed, so only absorbability is being tested.

    Features are trajectory-averaged before fitting -- fitting against a single
    noisy draw would overfit one random realization of the channel.
    """
    for p in model.circuit_parameters():
        p.requires_grad_(False)
    model.reset_head()
    opt = torch.optim.Adam(model.head_parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    with torch.no_grad():
        ev = measure(model, Xtr, cond, shots=None, n_traj=n_traj,
                     traj_batch=traj_batch,
                     noise_seed=stream and stream.derive(log, "features"))
    curve = []
    for ep in range(epochs):
        opt.zero_grad()
        loss = lossf(model.forward_from_ev(ev), ytr)
        loss.backward()
        opt.step()
        curve.append(float(loss.item()))
        if ep % 200 == 0:
            print(f"    [{log}] epoch {ep:4d}  loss {loss.item():.4f}", flush=True)
    return curve


# ------------------------------------------------------------ evaluation
def build_methods(args):
    methods = {}
    for name in args.methods.split(","):
        name = name.strip()
        if not name:
            continue
        if name in mitigation.EXTRAPOLATORS:
            methods[name] = mitigation.build_zne_method(name, args.scales)
        elif name in ("raw", "zne_exponential", "pec", "readout_calibration", "cdr"):
            k = len(args.scales) if name == "zne_exponential" else 1
            kind = ("baseline" if name == "raw" else
                    "variance_amplifying" if name in ("zne_exponential", "pec") else
                    "variance_neutral" if name == "readout_calibration" else "learned")
            methods[name] = mitigation.Method(
                name=name, kind=kind,
                cost=mitigation.Cost(budget_mult=k, circuit_evals=k))
        else:
            raise SystemExit(f"unknown method '{name}'")
    return methods


def make_draw_all(model, X, y, cond, args, methods, aux, stream, tag):
    """One replicate -> a dict of every strategy's expectation-vector estimate.

    All ZNE extrapolators share the SAME per-scale measurements within a
    replicate, so they differ only in their weights -- the controlled comparison
    P5's ordering claim requires. The scale-1 measurement *is* the raw estimate,
    so raw and ZNE are paired within a replicate, which also makes their
    accuracy difference a paired comparison.
    """
    k = len(args.scales)

    def draw_all(m):
        out = {}
        gens = [torch.Generator(device=DEV).manual_seed(
            stream.derive(tag, "shot", m, i)) for i in range(k + 2)]
        vals = zne_measure(
            model, X, cond, args.scales, shots=args.shots, n_traj=args.n_traj,
            mode=args.zne_scaling, allow_clip=args.allow_severity_clip,
            seeds=[stream.derive(tag, "zne", m, i) for i in range(k)],
            shot_generators=gens[:k], traj_batch=args.traj_batch)
        raw = vals[0]
        out["raw"] = raw

        for name, meth in methods.items():
            if meth.weights is not None:
                out[name] = mitigation.extrapolate(vals, meth.weights)
            elif name == "zne_exponential":
                out[name], _ = mitigation.exponential_extrapolate(vals, args.scales)
            elif name == "pec":
                out[name] = mitigation.apply_pec(raw, aux["pec_a"], aux["pec_b"])
            elif name == "readout_calibration":
                out[name] = mitigation.apply_readout_calibration(raw, aux["cal"])
            elif name == "cdr":
                out[name] = mitigation.apply_cdr(raw, aux["cdr"]["a"], aux["cdr"]["b"])

        # One shot-matched control per distinct budget, generated automatically.
        for budget in sorted({m_.cost.budget_mult for m_ in methods.values()
                              if m_.cost.budget_mult > 1}):
            b = int(budget)
            out[f"raw_matched@{b}"] = measure(
                model, X, cond, shots=args.shots * b, n_traj=args.n_traj * b,
                traj_batch=args.traj_batch,
                noise_seed=stream.derive(tag, "matched", m, b),
                shot_generator=gens[k])
        out["noiseless"] = measure(
            model, X, NoiseCondition(), shots=args.shots,
            shot_generator=gens[k + 1])
        return out

    return draw_all


def accuracy_of(model, y):
    def fn(z):
        return (model.forward_from_ev(z.float()).argmax(1) == y).float().mean().item() * 100
    return fn


# ------------------------------------------------------------------ main
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    # identity / io
    ap.add_argument("--outdir", default="results/absorption")
    ap.add_argument("--prefix", default="absorb")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--seed", type=int, default=0)
    # data / model
    ap.add_argument("--dataset", default="digits", choices=DATASETS)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--n_classes", type=int, default=3)
    ap.add_argument("--n_features", type=int, default=0, help="0 => n_qubits")
    ap.add_argument("--encoding", default="pad", choices=ENCODINGS)
    ap.add_argument("--n_qubits", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=3)
    ap.add_argument("--ansatz", default="basic_ansatz")
    ap.add_argument("--head", default="linear", choices=HEADS)
    ap.add_argument("--head_hidden", type=int, default=32)
    ap.add_argument("--max_train", type=int, default=0, help="0 => all")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--refit_epochs", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--converge_margin", type=float, default=0.02)
    ap.add_argument("--regimes", default=",".join(REGIMES))
    # noise
    ap.add_argument("--train_channel", default="depolarizing")
    ap.add_argument("--train_severity", type=float, default=0.05)
    ap.add_argument("--test_channel", default="", help="comma list; '' => train")
    ap.add_argument("--test_severity", default="", help="comma list; '' => train")
    ap.add_argument("--test_grid_mode", default="cross", choices=("cross", "zip"))
    ap.add_argument("--thermal_population", type=float, default=0.05)
    # budget
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--n_traj", type=int, default=64)
    ap.add_argument("--train_traj", type=int, default=8)
    ap.add_argument("--fit_traj", type=int, default=512)
    ap.add_argument("--traj_batch", type=int, default=64)
    # mitigation
    ap.add_argument("--methods", default="raw,zne_richardson,zne_linear,zne_poly2,"
                                         "zne_exponential,pec,readout_calibration,cdr")
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    ap.add_argument("--zne_scaling", default="folding", choices=ZNE_SCALING_MODES)
    ap.add_argument("--allow_severity_clip", action="store_true")
    ap.add_argument("--cdr_points", type=int, default=24)
    ap.add_argument("--cal_traj", type=int, default=512)
    # instruments
    ap.add_argument("--bv_M", type=int, default=64)
    ap.add_argument("--bv_subset", type=int, default=256)
    ap.add_argument("--skip_absorbability", action="store_true")
    args = ap.parse_args(argv)
    if not args.n_features:
        args.n_features = args.n_qubits
    return args


def test_conditions(args):
    chans = [c.strip() for c in args.test_channel.split(",") if c.strip()] \
        or [args.train_channel]
    sevs = [float(s) for s in args.test_severity.split(",") if s.strip()] \
        or [args.train_severity]
    if args.test_grid_mode == "zip":
        pairs = list(zip(chans, sevs))
    else:
        pairs = [(c, s) for c in chans for s in sevs]
    return [NoiseCondition(c, s, args.thermal_population) for c, s in pairs]


def main(argv=None):
    args = parse_args(argv)
    start = time.time()
    out_path = runio.result_path(args)
    payload = {"schema_version": runio.SCHEMA_VERSION, "status": "running",
               "key": runio.run_key(args), "arg_hash": runio.arg_hash(args),
               "config": vars(args), "meta": runio.build_meta(args, start)}
    phase_wall, flags = {}, {"nonconverged_regimes": []}

    try:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        stream = SeedStream(args.seed)

        Xtr, ytr, Xte, yte, report = load_dataset(
            args.dataset, args.n_features, args.n_classes, args.seed,
            data_root=args.data_root, device=DEV, encoding=args.encoding,
            n_qubits=args.n_qubits, max_train=args.max_train or None)
        payload["data"] = report
        print(f"data: train {tuple(Xtr.shape)} test {tuple(Xte.shape)} "
              f"clip_frac={report['preprocess']['test_clip_frac']:.4f}", flush=True)

        train_cond = NoiseCondition(args.train_channel, args.train_severity,
                                    args.thermal_population)
        conds = test_conditions(args)
        chance = math.log(args.n_classes)

        mk = lambda: VQC(args.n_qubits, args.n_layers, args.n_classes,
                         args.ansatz, args.head, args.head_hidden).to(DEV)

        # A single clean-trained circuit is reused by head_refit, so the only
        # difference between those regimes is the readout itself.
        t0 = time.time()
        torch.manual_seed(args.seed)
        clean_model = mk()
        clean_curve = train(clean_model, Xtr, ytr, NoiseCondition(), args.epochs,
                            args.lr, log="clean_trained", n_traj=1, stream=stream)
        phase_wall["train_clean"] = time.time() - t0

        wanted = [r.strip() for r in args.regimes.split(",") if r.strip()]
        models, payload["training"] = {}, {}
        for regime in wanted:
            t0 = time.time()
            if regime == "clean_trained":
                models[regime], curve = clean_model, clean_curve
            elif regime == "head_refit":
                m = copy.deepcopy(clean_model)
                curve = refit_head(m, Xtr, ytr, train_cond, args.refit_epochs,
                                   args.lr, log=regime, n_traj=args.n_traj,
                                   traj_batch=args.traj_batch, stream=stream)
                models[regime] = m
            else:
                torch.manual_seed(args.seed)
                m = mk()
                curve = train(m, Xtr, ytr, train_cond, args.epochs, args.lr,
                              log=regime, n_traj=args.train_traj,
                              traj_batch=args.traj_batch, stream=stream)
                models[regime] = m
            converged = bool(curve[-1] < chance - args.converge_margin)
            if not converged:
                # Loss pinned at ln(n_classes) means a noise-induced barren
                # plateau: the cell measures trainability, not absorbability.
                flags["nonconverged_regimes"].append(regime)
            payload["training"][regime] = {
                "final_loss": curve[-1], "chance_loss": chance,
                "converged": converged, "loss_curve": curve[::10],
                "wall_s": round(time.time() - t0, 2)}
            phase_wall[f"train_{regime}"] = time.time() - t0

        methods = build_methods(args)
        sub = min(args.bv_subset, Xte.shape[0])
        idx = torch.randperm(Xte.shape[0],
                             generator=torch.Generator().manual_seed(args.seed))[:sub]
        Xs, ys = Xte[idx.to(Xte.device)], yte[idx.to(yte.device)]

        payload["absorbability"], payload["biasvar"], payload["accuracy"] = {}, {}, {}
        for cond in conds:
            ck = cond.key()
            t0 = time.time()
            if not args.skip_absorbability:
                payload["absorbability"][ck] = instruments.absorbability(
                    clean_model, Xtr, cond, n_traj=args.fit_traj,
                    traj_batch=args.traj_batch, X_holdout=Xs,
                    cond_ref=train_cond if cond != train_cond else None,
                    seed_stream=stream)
            phase_wall[f"absorb_{ck}"] = time.time() - t0

            ab = payload["absorbability"].get(ck, {})
            a_diag = torch.tensor(ab.get("a_diag", [1.0] * args.n_qubits),
                                  device=DEV, dtype=torch.float32)
            b_diag = torch.tensor(ab.get("b_diag", [0.0] * args.n_qubits),
                                  device=DEV, dtype=torch.float32)

            for regime, model in models.items():
                t0 = time.time()
                aux = {"pec_a": a_diag, "pec_b": b_diag}
                if "readout_calibration" in methods:
                    aux["cal"] = mitigation.calibrate_readout(
                        model, cond, n_traj=args.cal_traj, device=DEV,
                        seed_stream=stream)
                if "cdr" in methods:
                    aux["cdr"] = mitigation.fit_cdr(
                        model, Xs, cond, n_traj=args.n_traj,
                        traj_batch=args.traj_batch, n_points=args.cdr_points,
                        seed=args.seed, seed_stream=stream)
                draw_all = make_draw_all(model, Xs, ys, cond, args, methods, aux,
                                         stream, f"{ck}|{regime}")
                # An adapted model expects E[z_noisy] at its TRAINING condition,
                # not z_ideal; see instruments.bias_variance_joint. For the
                # clean-trained model the two coincide by construction.
                z_adapted = None
                if regime != "clean_trained":
                    z_adapted = measure(
                        model, Xs, train_cond, shots=None, n_traj=args.fit_traj,
                        traj_batch=args.traj_batch,
                        noise_seed=stream.derive("adapted_target", regime, ck))
                res = instruments.bias_variance_joint(
                    draw_all, exact_z(model, Xs), args.bv_M,
                    accuracy_fn=accuracy_of(model, ys), z_adapted=z_adapted)
                for name, meth in methods.items():
                    if name in res:
                        res[name]["analytic_variance_factor"] = \
                            meth.analytic_variance_factor
                        res[name]["kind"] = meth.kind
                        res[name]["budget_mult"] = meth.cost.budget_mult
                if "pec" in res:
                    res["pec"]["analytic_variance_factor"] = \
                        mitigation.pec_variance_factor(ab.get("a_diag", [1.0]))
                if "cdr" in res:
                    res["cdr"]["analytic_variance_factor"] = \
                        aux["cdr"]["variance_factor"]
                    res["cdr"]["cdr_vs_A_consistency"] = float(np.mean(np.abs(
                        np.asarray(aux["cdr"]["a"]) -
                        1.0 / np.clip(np.asarray(ab.get("a_diag", [1.0])), 1e-6, None))))
                if "readout_calibration" in res and "cal" in aux:
                    res["readout_calibration"]["analytic_variance_factor"] = \
                        aux["cal"]["readout_variance_factor"]

                payload["biasvar"].setdefault(ck, {})[regime] = res
                payload["accuracy"].setdefault(ck, {})[regime] = {
                    n: {"mean": e.get("accuracy_mean"), "sd": e.get("accuracy_sd"),
                        "M": args.bv_M}
                    for n, e in res.items()}
                phase_wall[f"eval_{ck}_{regime}"] = time.time() - t0
                print(f"  [{ck}|{regime}] " + "  ".join(
                    f"{n}={e.get('accuracy_mean', float('nan')):.2f}"
                    for n, e in sorted(res.items())), flush=True)

        payload["summary"] = summarize(payload, args, train_cond)
        payload["flags"] = flags
        payload["status"] = "ok"

    except Exception as exc:                       # noqa: BLE001
        payload["status"] = f"failed:{type(exc).__name__}"
        payload["error"] = {"message": str(exc), "traceback": traceback.format_exc()}
        print(f"FAILED: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()

    payload["meta"] = runio.finalize_meta(payload["meta"], start, phase_wall)
    runio.write_result(out_path, payload)
    runio.append_manifest(args.manifest, {
        "key": payload["key"], "arg_hash": payload["arg_hash"],
        "status": payload["status"], "path": str(out_path),
        "summary": payload.get("summary", {})})
    print(f"\nwrote {out_path}  status={payload['status']}")
    return 0 if payload["status"] == "ok" else 1


def summarize(payload, args, train_cond):
    """The numbers the predictions P1-P6 are about."""
    acc = payload.get("accuracy", {})
    ck = train_cond.key()
    at = acc.get(ck, {})
    out = {"train_condition": ck}

    def g(regime, method):
        return at.get(regime, {}).get(method, {}).get("mean")

    ref = g("clean_trained", "noiseless")
    ct_raw, hr_raw = g("clean_trained", "raw"), g("head_refit", "raw")
    na_raw = g("noise_aware_trained", "raw")
    if ref is not None:
        out["clean_noiseless_reference"] = ref
        for label, v in (("clean_trained", ct_raw), ("after_head_refit", hr_raw),
                         ("after_full_retrain", na_raw)):
            if v is not None:
                out[f"noise_cost_{label}"] = ref - v
    if ct_raw is not None and hr_raw is not None:
        out["P1_absorbed_by_head_refit"] = hr_raw - ct_raw
        denom = (ref - ct_raw) if ref is not None else None
        # Undefined when there is no noise cost to absorb (the phase_flip case).
        out["P1_absorbed_fraction"] = (
            (hr_raw - ct_raw) / denom if denom and abs(denom) > 1.0 else None)

    for regime in REGIMES:
        for method in at.get(regime, {}):
            if method in ("raw", "noiseless") or method.startswith("raw_matched"):
                continue
            v, raw = g(regime, method), g(regime, "raw")
            if v is None or raw is None:
                continue
            out[f"gain_{regime}_{method}"] = v - raw
            budget = payload.get("biasvar", {}).get(ck, {}).get(regime, {}) \
                .get(method, {}).get("budget_mult", 1)
            matched = g(regime, f"raw_matched@{int(budget)}") if budget and budget > 1 else raw
            if matched is not None:
                out[f"gain_vs_matched_{regime}_{method}"] = v - matched

    bv = payload.get("biasvar", {}).get(ck, {}).get("clean_trained", {})
    out["variance_amplification"] = {
        n: {"measured_vs_raw": e.get("vaf_measured_vs_raw"),
            "analytic": e.get("analytic_variance_factor"),
            "kind": e.get("kind")}
        for n, e in bv.items() if n not in ("raw", "noiseless")}
    ab = payload.get("absorbability", {}).get(ck, {})
    out["alpha"] = ab.get("alpha_r2_corrected")
    out["c_scalar"] = ab.get("c_scalar")
    out["norm_b"] = ab.get("norm_b")
    return out


if __name__ == "__main__":
    sys.exit(main())
