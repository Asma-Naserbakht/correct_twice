#!/usr/bin/env python3
"""Publication figures for the QEM absorption paper.

Reads only qem_rows.csv (plus the certification JSON), routes every selection
through pooling.py, and writes vector PDFs into paper/figures/. Supersedes
make_qem_figures.py, which stays in the tree as the provenance record for the
campaign's original PNGs.

Usage:
    python paper_figures.py [--csv ...] [--out ...] [--only F1,F5]
"""
from __future__ import annotations

import argparse
import json
import os
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402
from paperstyle import REGIME_COLOR  # noqa: E402
from pooling import (ADAPTED, CHANNEL_LABEL, METHOD_LABEL, METHODS,  # noqa: E402
                     NON_UNITAL, REGIMES, REGIME_LABEL, REGIME_SHORT, headline,
                     load, stage)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent

# Where inputs and outputs live. The repository holds code only: aggregated
# data, per-run results and the manuscript are kept outside it and located
# through these variables (defaults: ignored folders next to the code).
DATA = Path(os.environ.get("QEM_DATA_DIR", REPO / "data"))
RESULTS = Path(os.environ.get("QEM_RESULTS_DIR", REPO / "results"))
PAPER = Path(os.environ.get("QEM_PAPER_DIR", REPO / "paper"))
SCALE_SEVERITY = 0.05


# --- small helpers ---------------------------------------------------------

def agg(rows, key, col="gain_vs_matched"):
    """mean, s.e. over seeds, n of `col`, grouped by key(row).

    The standard error is taken over per-seed means (sample s.d., ddof = 1):
    seeds are the independent replicates, and rows sharing a seed are not.
    """
    buckets = defaultdict(lambda: defaultdict(list))
    for r in rows:
        v = r.get(col)
        if v is None or not isinstance(v, float) or not math.isfinite(v):
            continue
        buckets[key(r)][r["seed"]].append(v)
    out = {}
    for k, by_seed in buckets.items():
        allv = [x for v in by_seed.values() for x in v]
        sm = [float(np.mean(v)) for v in by_seed.values()]
        se = float(np.std(sm, ddof=1) / math.sqrt(len(sm))) if len(sm) > 1 else 0.0
        out[k] = (float(np.mean(allv)), se, len(allv))
    return out


def matched(rows):
    return [r for r in rows if r["train_channel"] == r["test_channel"]
            and r["train_severity"] == r["test_severity"]]


def series(ax, xs, ys, es, color, label, marker="o"):
    ax.errorbar(xs, ys, yerr=es, color=color, label=label, marker=marker,
                markerfacecolor=color, elinewidth=0.8, capthick=0.8, zorder=3)


# --- F1: the central figure ------------------------------------------------

def f1_gain_vs_severity(rows, out):
    pool = matched([r for r in stage(rows, "s2")
                    if r["test_channel"] == "depolarizing"
                    and r["method"] == "zne_richardson"])
    fig, axes = ps.figure(1.0, 2.7, ncols=2, sharey=True)
    for ax, col, title in zip(
            axes, ["gain_vs_raw", "gain_vs_matched"],
            ["vs raw (equal shots per point)", "vs shot-matched control"]):
        for reg in REGIMES:
            d = agg([r for r in pool if r["regime"] == reg],
                    lambda r: r["test_severity"], col)
            xs = sorted(d)
            series(ax, xs, [d[x][0] for x in xs], [d[x][1] for x in xs],
                   REGIME_COLOR[reg], REGIME_LABEL[reg])
        ps.zero_line(ax)
        ax.set_xlabel("noise severity $p$")
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_xticks([0.01, 0.02, 0.05, 0.10, 0.20])
        ax.set_xticklabels(["0.01", "0.02", "0.05", "0.10", "0.20"])
        ax.minorticks_off()
    axes[0].set_ylabel("ZNE gain (accuracy points)")
    axes[0].legend(loc="lower left", fontsize=8)
    ps.panel_letters(axes)
    fig.tight_layout()
    ps.save(fig, out, "F1_gain_vs_severity")


# --- F4: absorbability -----------------------------------------------------

def f4_absorbability(rows, out):
    base = matched([r for r in stage(rows, "s2")
                    if r["test_severity"] == SCALE_SEVERITY and r["method"] == "raw"])
    recs = []
    for ch in CHANNEL_LABEL:
        sub = [r for r in base if r["test_channel"] == ch]
        if not sub:
            continue
        a = [r["alpha"] for r in sub if r["alpha"] is not None]
        cl = {r["seed"]: r["accuracy"] for r in sub if r["regime"] == "clean_trained"}
        rf = {r["seed"]: r["accuracy"] for r in sub if r["regime"] == "head_refit"}
        p = [rf[s] - cl[s] for s in cl if s in rf
             and cl[s] is not None and rf[s] is not None]
        recs.append({"ch": ch, "alpha": float(np.mean(a)),
                     "alpha_sem": float(np.std(a, ddof=1) / math.sqrt(len(a))),
                     "abs": float(np.mean(p)),
                     "abs_sem": float(np.std(p, ddof=1) / math.sqrt(len(p))),
                     "nu": ch in NON_UNITAL})
    recs.sort(key=lambda r: r["alpha"])
    y = np.arange(len(recs))
    colors = [ps.METHOD_RAMP[-1] if r["nu"] else ps.METHOD_RAMP[2] for r in recs]

    fig, axes = ps.figure(1.0, 2.9, ncols=2)
    axes[0].barh(y, [r["alpha"] for r in recs], xerr=[r["alpha_sem"] for r in recs],
                 color=colors, height=0.66,
                 error_kw=dict(elinewidth=0.7, capsize=2))
    axes[0].set_xlim(0.985, 1.0005)
    axes[0].set_xlabel(r"affine $R^2$ ($\alpha$)")
    axes[1].barh(y, [r["abs"] for r in recs], xerr=[r["abs_sem"] for r in recs],
                 color=colors, height=0.66, error_kw=dict(elinewidth=0.7, capsize=2))
    axes[1].set_xlabel("accuracy recovered by refitting (pts)")
    ps.zero_line(axes[1], horizontal=False)
    for i, ax in enumerate(axes):
        ax.set_yticks(y)
        ax.set_yticklabels([CHANNEL_LABEL[r["ch"]].replace("\\ ", " ") for r in recs]
                           if i == 0 else [])
        ax.grid(axis="x", color=ps.GRID, lw=0.5, alpha=0.7)
        ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=ps.METHOD_RAMP[2]),
               plt.Rectangle((0, 0), 1, 1, color=ps.METHOD_RAMP[-1])]
    fig.legend(handles, ["unital", r"non-unital ($\|b\|\approx 0.12$)"],
               loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    ps.panel_letters(axes, dx=-0.42)
    fig.tight_layout()
    ps.save(fig, out, "F4_absorbability")


# --- F5: drift -------------------------------------------------------------

def f5_drift(rows, out):
    """All five distinct methods, both adapted regimes.

    The campaign's original F5 plotted Richardson alone -- the one method that
    never crosses zero -- which is the opposite of what this section claims.
    """
    pool = [r for r in stage(rows, "s3") if r["drift_D"] is not None]
    bins = [(0.0, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 10.0)]
    centres = [0.0, 1.0, 2.0, 3.0, 4.0]
    show = ["cdr", "pec", "zne_linear", "readout_calibration", "zne_richardson"]
    ramp = dict(zip(show, [ps.METHOD_RAMP[2], ps.METHOD_RAMP[3], ps.METHOD_RAMP[4],
                           ps.METHOD_RAMP[5], "#b2182b"]))
    fig, axes = ps.figure(1.0, 2.9, ncols=2, sharey=True)
    for ax, reg in zip(axes, ADAPTED):
        for m in show:
            sub = [r for r in pool if r["method"] == m and r["regime"] == reg]
            xs, ys, es = [], [], []
            for (lo, hi), c in zip(bins, centres):
                d = agg([r for r in sub if lo <= r["drift_D"] < hi], lambda r: 0)
                if d:
                    xs.append(c)
                    ys.append(d[0][0])
                    es.append(d[0][1])
            lw = 1.8 if m == "zne_richardson" else 1.3
            ax.errorbar(xs, ys, yerr=es, color=ramp[m], marker="o", lw=lw,
                        elinewidth=0.7, capthick=0.7, label=METHOD_LABEL[m], zorder=3)
        ps.zero_line(ax)
        ax.set_xlabel(r"noise drift $\|\log(A_{\mathrm{train}}^{-1}A_{\mathrm{test}})\|_F$ (binned)")
        ax.set_title(REGIME_LABEL[reg])
    axes[0].set_ylabel("gain vs shot-matched (accuracy points)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, -0.07))
    ps.panel_letters(axes)
    fig.tight_layout()
    ps.save(fig, out, "F5_drift")


# --- F6: trajectory count --------------------------------------------------

def f6_ntraj(rows, out):
    pool = matched([r for r in stage(rows, "s5")
                    if r["test_channel"] == "depolarizing"
                    and r["method"] == "zne_richardson"])
    fig, ax = ps.figure(0.52, 2.7)
    for reg in REGIMES:
        d = agg([r for r in pool if r["regime"] == reg], lambda r: r["n_traj"])
        xs = sorted(d)
        series(ax, xs, [d[x][0] for x in xs], [d[x][1] for x in xs],
               REGIME_COLOR[reg], REGIME_LABEL[reg])
    ps.zero_line(ax)
    d = agg([r for r in pool if r["regime"] == "clean_trained"], lambda r: r["n_traj"])
    xs = sorted(d)
    ys = [d[x][0] for x in xs]
    for (x0, y0), (x1, y1) in zip(list(zip(xs, ys)), list(zip(xs, ys))[1:]):
        if y0 <= 0 < y1:
            xc = 10 ** (math.log10(x0) + (math.log10(x1) - math.log10(x0))
                        * (-y0) / (y1 - y0))
            ax.annotate("sign flips here", (xc, 0), textcoords="offset points",
                        xytext=(-52, 10), fontsize=7.5, color=ps.NEUTRAL,
                        arrowprops=dict(arrowstyle="-", lw=0.6, color=ps.NEUTRAL))
    ax.axvline(64, color=ps.NEUTRAL, lw=0.6, ls=":", zorder=1)
    ax.text(64, 0.02, "main-grid setting", transform=ax.get_xaxis_transform(),
            fontsize=7, color=ps.NEUTRAL, rotation=90, ha="right", va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("trajectories averaged per expectation value")
    ax.set_ylabel("ZNE gain vs shot-matched")
    ax.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    ps.save(fig, out, "F6_ntraj_convergence")


# --- F7: scaling and robustness --------------------------------------------

def f7_scaling(rows, out):
    """Three axes of robustness.

    Width comes from stage 8 at one fixed severity: absorbed accuracy and ZNE
    gain both move strongly with p, and the trainability screen keeps a
    different severity set at each width, so a severity-averaged comparison
    would compare different noise regimes. Dataset and head come from the
    stage-4 ablation grid, which varies one factor at a time at 4 qubits.
    """
    panels = [
        ("qubits", [r for r in stage(rows, "s8")
                    if r["n_layers"] == 3.0 and r["test_severity"] == SCALE_SEVERITY],
         lambda r: int(r["n_qubits"]), None),
        ("dataset", [r for r in stage(rows, "s4") if r["n_qubits"] == 4.0],
         lambda r: r["dataset"], {"digits": "digits", "fashion_mnist": "F-MNIST",
                                  "wine": "wine"}),
        ("readout head", [r for r in stage(rows, "s4") if r["n_qubits"] == 4.0],
         lambda r: r["head"], {"linear": "linear", "linear_nobias": "no intercept",
                               "mlp": "MLP"}),
    ]
    fig, axes = ps.figure(1.0, 2.8, ncols=3, sharey=True)
    for ax, (name, pool, key, relabel) in zip(axes, panels):
        pool = [r for r in pool if r["method"] == "zne_richardson"]
        d = agg(pool, lambda r: (key(r), r["regime"]))
        cats = sorted({k[0] for k in d}, key=lambda c: (isinstance(c, str), c))
        w = 0.26
        for i, reg in enumerate(REGIMES):
            xs = np.arange(len(cats)) + (i - 1) * w
            ys = [d.get((c, reg), (np.nan, 0, 0))[0] for c in cats]
            es = [d.get((c, reg), (np.nan, 0, 0))[1] for c in cats]
            ax.bar(xs, ys, width=w, yerr=es, color=REGIME_COLOR[reg],
                   label=REGIME_LABEL[reg],
                   error_kw=dict(elinewidth=0.7, capsize=1.8, ecolor="#333333"))
        ax.set_xticks(np.arange(len(cats)))
        ax.set_xticklabels([(relabel or {}).get(c, str(c)) for c in cats])
        ax.set_xlabel(name)
        ps.zero_line(ax)
    axes[0].set_ylabel("ZNE gain vs shot-matched")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.07))
    ps.panel_letters(axes)
    fig.tight_layout()
    ps.save(fig, out, "F7_scaling")


# --- F8: the intercept intervention (new) ----------------------------------

def f8_intervention(rows, out):
    """Proposition 2's causal test.

    For depolarizing A = cI, so a rescaling-type mitigation multiplies the
    logits uniformly and argmax is invariant to it -- unless the readout has an
    intercept. Removing the intercept should therefore annihilate the
    bias-mediated harm and leave the variance-mediated harm untouched.
    """
    pool = matched(stage(rows, "s10"))
    methods = ["zne_richardson", "readout_calibration", "pec"]
    fig, axes = ps.figure(1.0, 3.0, ncols=3, sharey=True)
    for ax, m in zip(axes, methods):
        d = agg([r for r in pool if r["method"] == m],
                lambda r: (r["head"], r["regime"]))
        heads = ["linear", "linear_nobias"]
        w = 0.26
        for i, reg in enumerate(REGIMES):
            xs = np.arange(len(heads)) + (i - 1) * w
            ys = [d.get((h, reg), (np.nan, 0, 0))[0] for h in heads]
            es = [d.get((h, reg), (np.nan, 0, 0))[1] for h in heads]
            ax.bar(xs, ys, width=w, yerr=es, color=REGIME_COLOR[reg],
                   label=REGIME_LABEL[reg],
                   error_kw=dict(elinewidth=0.7, capsize=1.8, ecolor="#333333"))
        ax.set_xticks(np.arange(len(heads)))
        ax.set_xticklabels(["with intercept", "no intercept"])
        ax.set_title(METHOD_LABEL[m])
        ps.zero_line(ax)
        # annotate the clean-vs-adapted gap, which is the quantity that collapses
        for j, h in enumerate(heads):
            a = d.get((h, "clean_trained"), (np.nan,))[0]
            b = d.get((h, "head_refit"), (np.nan,))[0]
            if math.isfinite(a) and math.isfinite(b):
                ax.text(j, 0.965, f"gap {a - b:.1f}", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=8, color=ps.NEUTRAL)
    axes[0].set_ylabel("gain vs shot-matched")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.07))
    ps.panel_letters(axes)
    fig.tight_layout()
    ps.save(fig, out, "F8_intervention")


# --- F2: the single main-text figure of the letter --------------------------

LETTER_FULLWIDTH_IN = 7.0     # REVTeX two-column text width


def _paired_diff(rows_a, rows_b, col):
    """mean and s.e. over seeds of (per-seed mean of a) - (per-seed mean of b)."""
    def by_seed(rows):
        d = defaultdict(list)
        for r in rows:
            v = r.get(col)
            if isinstance(v, float) and math.isfinite(v):
                d[r["seed"]].append(v)
        return {s: float(np.mean(v)) for s, v in d.items()}
    a, b = by_seed(rows_a), by_seed(rows_b)
    diff = [a[s] - b[s] for s in a if s in b]
    if not diff:
        return float("nan"), 0.0
    se = float(np.std(diff, ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 0.0
    return float(np.mean(diff)), se


def f2_letter_main(rows, out):
    """Three panels, one claim each: absorption exists, mitigation then hurts,
    and the intercept explains the difference. Same pools as F4, F1(b) and F8.
    """
    small = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
             "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7}
    with plt.rc_context(small):
        fig, axes = plt.subplots(
            1, 3, figsize=(LETTER_FULLWIDTH_IN, 2.35),
            gridspec_kw=dict(width_ratios=[1.0, 1.25, 1.0]))

        # (a) accuracy recovered by refitting the readout, per channel
        ax = axes[0]
        base = matched([r for r in stage(rows, "s2")
                        if r["test_severity"] == SCALE_SEVERITY and r["method"] == "raw"])
        recs = []
        for ch in CHANNEL_LABEL:
            sub = [r for r in base if r["test_channel"] == ch]
            m, se = _paired_diff([r for r in sub if r["regime"] == "head_refit"],
                                 [r for r in sub if r["regime"] == "clean_trained"],
                                 "accuracy")
            if math.isfinite(m):
                recs.append((m, se, ch))
        recs.sort()
        y = np.arange(len(recs))
        ax.barh(y, [r[0] for r in recs], xerr=[r[1] for r in recs], height=0.66,
                color=[ps.METHOD_RAMP[-1] if r[2] in NON_UNITAL else ps.METHOD_RAMP[2]
                       for r in recs],
                error_kw=dict(elinewidth=0.7, capsize=1.6, ecolor="#333333"))
        ax.set_yticks(y)
        ax.set_yticklabels([CHANNEL_LABEL[r[2]].replace("\\ ", " ") for r in recs])
        ax.set_xlabel("accuracy recovered by refit (pts)")
        ax.grid(axis="x", color=ps.GRID, lw=0.5, alpha=0.7)
        ax.grid(axis="y", visible=False)
        ps.zero_line(ax, horizontal=False)
        ax.legend([plt.Rectangle((0, 0), 1, 1, color=ps.METHOD_RAMP[2]),
                   plt.Rectangle((0, 0), 1, 1, color=ps.METHOD_RAMP[-1])],
                  ["unital", "non-unital"], loc="lower right", handlelength=1.0)

        # (b) Richardson ZNE gain against the shot-matched control
        ax = axes[1]
        pool = matched([r for r in stage(rows, "s2")
                        if r["test_channel"] == "depolarizing"
                        and r["method"] == "zne_richardson"])
        for reg in REGIMES:
            d = agg([r for r in pool if r["regime"] == reg],
                    lambda r: r["test_severity"])
            xs = sorted(d)
            series(ax, xs, [d[x][0] for x in xs], [d[x][1] for x in xs],
                   REGIME_COLOR[reg], REGIME_SHORT[reg])
        ps.zero_line(ax)
        ax.set_xscale("log")
        ax.set_xticks([0.01, 0.02, 0.05, 0.10, 0.20])
        ax.set_xticklabels(["0.01", "0.02", "0.05", "0.10", "0.20"])
        ax.minorticks_off()
        ax.set_xlabel("noise strength $p$")
        ax.set_ylabel("ZNE gain vs control (pts)")
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0))

        # (c) intercept intervention: clean-minus-refit gap, with and without
        ax = axes[2]
        pool = matched(stage(rows, "s10"))
        methods = ["zne_richardson", "readout_calibration", "pec"]
        heads = [("linear", "with intercept", ps.NEUTRAL),
                 ("linear_nobias", "no intercept", "#bdbdbd")]
        w = 0.36
        for i, (head, label, color) in enumerate(heads):
            vals_, errs = [], []
            for m in methods:
                sub = [r for r in pool if r["method"] == m and r["head"] == head]
                g, e = _paired_diff(
                    [r for r in sub if r["regime"] == "clean_trained"],
                    [r for r in sub if r["regime"] == "head_refit"],
                    "gain_vs_matched")
                vals_.append(g)
                errs.append(e)
            ax.bar(np.arange(len(methods)) + (i - 0.5) * w, vals_, width=w,
                   yerr=errs, color=color, label=label,
                   error_kw=dict(elinewidth=0.7, capsize=1.6, ecolor="#333333"))
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels(["ZNE\nRichardson", "readout\ncal.", "exact\ninverse"])
        ax.set_ylabel("gain: clean $-$ head-refit (pts)")
        ps.zero_line(ax)
        ax.set_ylim(top=ax.get_ylim()[1] * 1.28)     # headroom for the legend
        ax.legend(loc="upper right", ncol=2, handlelength=1.0, columnspacing=0.9)

        for ax, lab, dx in zip(axes, ["(a)", "(b)", "(c)"], [-0.62, -0.2, -0.27]):
            ax.text(dx, 1.03, lab, transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=8.5, fontweight="bold")
        fig.tight_layout(w_pad=1.0)
        ps.save(fig, out, "F2_letter_main")


# --- A1: certification -----------------------------------------------------

def a1_certification(cert_path, out):
    cert = json.loads(Path(cert_path).read_text())
    items = sorted(cert["channels"].items(), key=lambda kv: kv[1]["worst_frobenius"])
    y = np.arange(len(items))
    fig, ax = ps.figure(0.62, 2.8)
    ax.barh(y, [d["worst_frobenius"] for _, d in items],
            color=ps.METHOD_RAMP[3], height=0.66)
    ax.axvline(0.04, color="#b2182b", lw=1.0, ls=(0, (4, 2)),
               label="tolerance 0.04")
    ax.set_yticks(y)
    ax.set_yticklabels([CHANNEL_LABEL.get(c, c.replace("_", " ")).replace("\\ ", " ")
                        for c, _ in items])
    ax.set_xlabel(r"worst $\|\Delta\rho\|_F$ vs PennyLane \texttt{default.mixed}"
                  .replace("\\texttt{default.mixed}", "default.mixed"))
    ax.grid(axis="x", color=ps.GRID, lw=0.5, alpha=0.7)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    ps.save(fig, out, "A1_certification")


FIGURES = {
    "F1": f1_gain_vs_severity, "F4": f4_absorbability, "F5": f5_drift,
    "F6": f6_ntraj,
    "F7": f7_scaling, "F8": f8_intervention,
    "F2": f2_letter_main,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DATA / "qem_rows.csv"))
    ap.add_argument("--cert", default=str(DATA / "noise_certification.json"))
    ap.add_argument("--out", default=str(PAPER / "figures"))
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    ps.use()
    rows = load(args.csv)
    print(f"loaded {len(rows)} rows")
    want = set(args.only.split(",")) if args.only else None
    for name, fn in FIGURES.items():
        if want and name not in want:
            continue
        fn(rows, args.out)
    if not want or "A1" in want:
        a1_certification(args.cert, args.out)
    print(f"figures -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
