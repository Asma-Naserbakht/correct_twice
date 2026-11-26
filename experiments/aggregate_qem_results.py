#!/usr/bin/env python3
"""Aggregate the QEM absorption campaign into CSVs, a summary JSON, and tables.

Follows the pattern that worked for aggregate_month1_results.py: tolerate a
partial grid (cells that failed or have not run yet are skipped, not fatal),
derive headline quantities by interpolation rather than eyeballing, and emit
both a human-readable table and a machine-readable JSON.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent


def load_runs(results_dir: Path):
    runs = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            d = json.loads(path.read_text())
        except Exception:
            continue                       # truncated / mid-write: skip, don't die
        if d.get("status") != "ok":
            continue
        runs.append(d)
    return runs


def flatten(runs):
    """One row per (run, test condition, regime, method)."""
    rows = []
    for d in runs:
        cfg, summ = d["config"], d.get("summary", {})
        base = {
            "prefix": cfg.get("prefix"), "dataset": cfg["dataset"],
            "n_qubits": cfg["n_qubits"], "n_layers": cfg["n_layers"],
            "head": cfg["head"], "ansatz": cfg["ansatz"],
            "train_channel": cfg["train_channel"],
            "train_severity": cfg["train_severity"],
            "seed": cfg["seed"], "shots": cfg["shots"], "n_traj": cfg["n_traj"],
            "train_traj": cfg["train_traj"], "zne_scaling": cfg["zne_scaling"],
            "nonconverged": ",".join(d.get("flags", {}).get("nonconverged_regimes", [])),
        }
        for ck, regimes in d.get("accuracy", {}).items():
            ab = d.get("absorbability", {}).get(ck, {})
            chan, sev = ck.rsplit("@", 1)
            for regime, methods in regimes.items():
                raw = methods.get("raw", {}).get("mean")
                for method, m in methods.items():
                    bv = d.get("biasvar", {}).get(ck, {}).get(regime, {}).get(method, {})
                    budget = int(bv.get("budget_mult", 1) or 1)
                    matched = methods.get(f"raw_matched@{budget}", {}).get("mean", raw)
                    # Near the chance floor every strategy converges to guessing,
                    # so gains shrink toward zero for a reason that has nothing to
                    # do with mitigation. Averaging those cells in would show a
                    # spurious "recovery" of ZNE at high severity.
                    chance = 100.0 / cfg["n_classes"]
                    near_chance = (raw is not None and raw < chance + 10.0)
                    rows.append({
                        **base,
                        "near_chance": near_chance,
                        "test_channel": chan, "test_severity": float(sev),
                        "matched_condition": (chan == base["train_channel"] and
                                              float(sev) == base["train_severity"]),
                        "regime": regime, "method": method,
                        "accuracy": m.get("mean"), "accuracy_sd": m.get("sd"),
                        "gain_vs_raw": (None if m.get("mean") is None or raw is None
                                        else m["mean"] - raw),
                        "gain_vs_matched": (None if m.get("mean") is None or matched is None
                                            else m["mean"] - matched),
                        "sq_bias": bv.get("sq_bias"), "variance": bv.get("variance"),
                        "sq_bias_adapted": (bv.get("vs_adapted_target") or {}).get("sq_bias"),
                        "mse_adapted": (bv.get("vs_adapted_target") or {}).get("mse"),
                        "mse": bv.get("mse"), "bias_resolved": bv.get("bias_resolved"),
                        "vaf_measured": bv.get("vaf_measured_vs_raw"),
                        "vaf_analytic": bv.get("analytic_variance_factor"),
                        "kind": bv.get("kind"),
                        "alpha": ab.get("alpha_r2_corrected"),
                        "c_scalar": ab.get("c_scalar"), "norm_b": ab.get("norm_b"),
                        "drift_D": (ab.get("drift") or {}).get("D_log_fro"),
                        "drift_D_fro": (ab.get("drift") or {}).get("D_fro_minus_I"),
                    })
    return rows


def find_crossover(xs, ys):
    """Severity at which a gain curve crosses zero, by linear interpolation.

    Returns None when no sign change exists in the tested range -- a first-class
    result ("ZNE never helps here"), not an error.
    """
    pts = sorted(zip(xs, ys))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 is None or y1 is None:
            continue
        if (y0 < 0 <= y1) or (y0 > 0 >= y1):
            if y1 == y0:
                continue
            return round(x0 + (0 - y0) / (y1 - y0) * (x1 - x0), 5)
    return None


def agg(rows, keys, value):
    out = defaultdict(list)
    for r in rows:
        if r.get(value) is None:
            continue
        out[tuple(r[k] for k in keys)].append(r[value])
    return {k: (float(np.mean(v)), float(np.std(v)), len(v)) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="analysis/qem_campaign/results")
    ap.add_argument("--outdir", default="analysis/qem_campaign")
    ap.add_argument("--method", default="zne_richardson")
    args = ap.parse_args()

    rdir = Path(args.results)
    if not rdir.is_absolute():
        rdir = SCRIPT_DIR / rdir
    odir = Path(args.outdir)
    if not odir.is_absolute():
        odir = SCRIPT_DIR / odir
    odir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(rdir)
    rows = flatten(runs)
    print(f"loaded {len(runs)} ok runs -> {len(rows)} rows")
    if not rows:
        return 1

    csv_path = odir / "qem_rows.csv"
    fields = sorted({k for r in rows for k in r})
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}")

    matched = [r for r in rows if r["matched_condition"] and not r["nonconverged"]
               and not r["near_chance"]]
    n_excl = sum(1 for r in rows if r["matched_condition"]
                 and (r["nonconverged"] or r["near_chance"]))
    print(f"excluded {n_excl} rows at the chance floor or failing the "
          f"trainability screen (severity window)")
    summary = {"excluded_rows": n_excl}

    # ---- F1: ZNE gain vs severity per regime, and its zero crossing ----
    print("\n=== P2/P3: gain of", args.method, "vs raw, by regime and severity "
          "(depolarizing, matched noise) ===")
    curves = {}
    for regime in ("clean_trained", "head_refit", "noise_aware_trained"):
        sub = [r for r in matched if r["regime"] == regime
               and r["method"] == args.method
               and r["train_channel"] == "depolarizing"]
        a = agg(sub, ["train_severity"], "gain_vs_raw")
        am = agg(sub, ["train_severity"], "gain_vs_matched")
        if not a:
            continue
        sevs = sorted(k[0] for k in a)
        curves[regime] = {
            "severity": sevs,
            "gain_vs_raw": [a[(s,)][0] for s in sevs],
            "gain_vs_raw_sd": [a[(s,)][1] for s in sevs],
            "gain_vs_matched": [am[(s,)][0] for s in sevs if (s,) in am],
            "n_seeds": [a[(s,)][2] for s in sevs],
            "crossover_vs_raw": find_crossover(sevs, [a[(s,)][0] for s in sevs]),
            "crossover_vs_matched": find_crossover(
                sevs, [am[(s,)][0] for s in sevs if (s,) in am]),
        }
        print(f"\n  {regime}:")
        print("    sev    gain_vs_raw     gain_vs_matched   n")
        for s in sevs:
            gm = am.get((s,), (float('nan'),))[0]
            print(f"    {s:<6} {a[(s,)][0]:+7.2f} ± {a[(s,)][1]:4.2f}   "
                  f"{gm:+7.2f}          {a[(s,)][2]}")
        print(f"    crossover (vs raw): {curves[regime]['crossover_vs_raw']}  "
              f"(vs shot-matched): {curves[regime]['crossover_vs_matched']}")
    summary["zne_gain_curves"] = curves

    # ---- P5: the taxonomy ordering ----
    # Split by regime: averaging over regimes would blur the one distinction the
    # paper is about -- mitigation helps un-adapted models and harms adapted ones,
    # so a pooled mean can look like "no effect" when both effects are large.
    print("\n=== P5: variance amplification and gain vs SHOT-MATCHED, by regime ===")
    print(f"  {'method':<22}{'kind':<20}{'VAF meas':>9}{'VAF anlt':>9}"
          f"{'clean':>9}{'refit':>9}{'nse-aware':>11}")
    tax = {}
    for method in sorted({r["method"] for r in matched}):
        if method in ("raw", "noiseless") or method.startswith("raw_matched"):
            continue
        sub = [r for r in matched if r["method"] == method]
        vm = agg(sub, ["method"], "vaf_measured").get((method,), (None,))[0]
        va = agg(sub, ["method"], "vaf_analytic").get((method,), (None,))[0]
        kind = next((r["kind"] for r in sub if r["kind"]), "")
        per_regime = {}
        for regime in ("clean_trained", "head_refit", "noise_aware_trained"):
            rs = [r for r in sub if r["regime"] == regime]
            per_regime[regime] = {
                "gain_vs_raw": agg(rs, ["method"], "gain_vs_raw").get((method,), (None,))[0],
                "gain_vs_matched": agg(rs, ["method"], "gain_vs_matched").get((method,), (None,))[0],
            }
        tax[method] = {"vaf_measured": vm, "vaf_analytic": va, "kind": kind,
                       "by_regime": per_regime}
        f = lambda v, w=9: " " * w if v is None else f"{v:{w}.2f}"
        print(f"  {method:<22}{kind:<20}{f(vm)}{f(va)}"
              f"{f(per_regime['clean_trained']['gain_vs_matched'])}"
              f"{f(per_regime['head_refit']['gain_vs_matched'])}"
              f"{f(per_regime['noise_aware_trained']['gain_vs_matched'], 11)}")
    summary["taxonomy"] = tax

    # The decision rule: does sign(gain) follow from (alpha, VAF) alone?
    rules = {
        # The rule the data actually supports: adaptation alone flips the sign,
        # for every method class. Bias the model already absorbed cannot be
        # removed again profitably, whatever the method's variance cost.
        "adapted_only": lambda r: -1 if r["regime"] != "clean_trained" else 1,
        # Initial hypothesis: only variance-AMPLIFYING methods should hurt, so
        # variance-neutral ones (readout calibration, CDR) should survive.
        "P5_variance_only": lambda r: (
            -1 if (r["regime"] != "clean_trained" and (r["vaf_measured"] or 0) > 3.0) else 1),
        # Both signals combined.
        "adapted_and_severity": lambda r: (
            -1 if r["regime"] != "clean_trained"
            else (1 if r["train_severity"] > 0.062 else -1)),
    }
    print("\n=== Decision rules: predicting sign(gain vs shot-matched) ===")
    rule_scores = {}
    for rname, fn in rules.items():
        preds, actuals = [], []
        for r in matched:
            if (r["method"] in ("raw", "noiseless")
                    or r["method"].startswith("raw_matched")
                    or r["gain_vs_matched"] is None):
                continue
            preds.append(fn(r))
            actuals.append(-1 if r["gain_vs_matched"] < 0 else 1)
        if preds:
            acc = float(np.mean([p == a for p, a in zip(preds, actuals)])) * 100
            rule_scores[rname] = {"accuracy": acc, "n": len(preds)}
            print(f"  {rname:<24} {acc:5.1f}%  (n={len(preds)})")
    summary["decision_rules"] = rule_scores

    # ---- P1 + absorbability per channel ----
    print("\n=== P1: absorbability and absorbed accuracy by channel (sev 0.05) ===")
    print(f"  {'channel':<32}{'alpha':>8}{'c':>8}{'||b||':>8}{'absorbed':>10}")
    absorb = {}
    for ch in sorted({r["train_channel"] for r in matched}):
        sub = [r for r in matched if r["train_channel"] == ch
               and abs(r["train_severity"] - 0.05) < 1e-9]
        if not sub:
            continue
        al = agg(sub, ["train_channel"], "alpha").get((ch,), (None,))[0]
        c = agg(sub, ["train_channel"], "c_scalar").get((ch,), (None,))[0]
        nb = agg(sub, ["train_channel"], "norm_b").get((ch,), (None,))[0]
        hr = agg([r for r in sub if r["regime"] == "head_refit" and r["method"] == "raw"],
                 ["train_channel"], "accuracy").get((ch,), (None,))[0]
        ct = agg([r for r in sub if r["regime"] == "clean_trained" and r["method"] == "raw"],
                 ["train_channel"], "accuracy").get((ch,), (None,))[0]
        absorbed = None if hr is None or ct is None else hr - ct
        absorb[ch] = {"alpha": al, "c": c, "norm_b": nb, "absorbed": absorbed}
        f = lambda v, w=8, p=4: " " * w if v is None else f"{v:{w}.{p}f}"
        print(f"  {ch:<32}{f(al)}{f(c)}{f(nb)}{f(absorbed,10,2)}")
    summary["absorbability_by_channel"] = absorb

    # ---- P6: drift ----
    # ---- P6: drift, per method and regime ----
    # Reporting only one method here would mislead: whether mitigation recovers
    # its value under drift depends on the method. Bias reappears as train/test
    # noise diverges (the absorbed map no longer matches), so a method turns
    # positive once the bias it can remove exceeds the variance it adds.
    drift_all = [r for r in rows if r["drift_D"] is not None
                 and r["gain_vs_matched"] is not None and not r["near_chance"]]
    if drift_all:
        print("\n=== P6: gain vs shot-matched, by noise drift ||log D|| ===")
        dsum = {}
        for regime in ("clean_trained", "head_refit", "noise_aware_trained"):
            print(f"\n  {regime}:")
            print(f"    {'method':<22}" + "".join(f"D~{d}".rjust(8) for d in range(5))
                  + "   crossover")
            for method in sorted({r["method"] for r in drift_all}):
                if (method in ("raw", "noiseless")
                        or method.startswith("raw_matched")):
                    continue
                buckets = defaultdict(list)
                for r in drift_all:
                    if r["regime"] == regime and r["method"] == method:
                        buckets[round(min(r["drift_D"], 4.0))].append(r["gain_vs_matched"])
                if not buckets:
                    continue
                xs = sorted(buckets)
                ys = [float(np.mean(buckets[x])) for x in xs]
                cx = find_crossover(xs, ys)
                cells = "".join(
                    (f"{np.mean(buckets[d]):+8.1f}" if d in buckets else " " * 8)
                    for d in range(5))
                dsum[f"{regime}|{method}"] = {
                    "drift": xs, "gain": ys, "crossover": cx}
                print(f"    {method:<22}{cells}   "
                      f"{'never' if cx is None else f'{cx:.2f}'}")
        summary["drift_by_method"] = dsum
        recovers = [k for k, v in dsum.items() if v["crossover"] is not None
                    and not k.startswith("clean_trained")]
        summary["methods_recovering_under_drift"] = recovers
        print(f"\n  methods that recover on ADAPTED models: "
              f"{', '.join(sorted({k.split('|')[1] for k in recovers})) or 'none'}")

    out = odir / "qem_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
