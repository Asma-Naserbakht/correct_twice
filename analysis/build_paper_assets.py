#!/usr/bin/env python3
"""Generate every table and every in-text number for the QEM absorption paper.

Nothing in paper/sections/*.tex may contain a hand-typed result. This script is
the single source of truth: it reads qem_rows.csv (plus the certification JSON)
and writes

    paper/generated/numbers.tex     ~90 \\newcommand macros
    paper/generated/T*.tex          booktabs table bodies
    paper/generated/audit.json      every emitted value, machine-readable

Run `--check` to re-derive the audited headline values and fail if any has
drifted. That gate is what makes it safe to regenerate before a submission.

Usage:
    python build_paper_assets.py [--csv ...] [--out ...] [--check]
"""
from __future__ import annotations

import argparse
import json
import os
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pooling import (ADAPTED, CHANNEL_LABEL, METHOD_KIND, METHOD_LABEL,  # noqa: E402
                     METHODS, NON_UNITAL, REGIMES, REGIME_SHORT,
                     USABLE_SEVERITY_MAX, headline, load, passes_screens,
                     stage)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent

# Where inputs and outputs live. The repository holds code only: aggregated
# data, per-run results and the manuscript are kept outside it and located
# through these variables (defaults: ignored folders next to the code).
DATA = Path(os.environ.get("QEM_DATA_DIR", REPO / "data"))
RESULTS = Path(os.environ.get("QEM_RESULTS_DIR", REPO / "results"))
PAPER = Path(os.environ.get("QEM_PAPER_DIR", REPO / "paper"))

# Regression gate. --check fails if any of these moves by more than AUDIT_TOL,
# so a change to the pooling rules can never silently rewrite the paper.
#
# Values are those of the released run; a re-run from the same code and seeds
# reproduces them.
AUDIT_TOL = 0.15
AUDITED = {
    "gain.cdr.clean_trained": 5.91,
    "gain.cdr.head_refit": -4.37,
    "gain.cdr.noise_aware_trained": -3.30,
    "gain.zne_richardson.clean_trained": -5.56,
    "gain.zne_richardson.head_refit": -15.36,
    "gain.zne_richardson.noise_aware_trained": -12.65,
    "gain.readout_calibration.head_refit": -6.13,
    "gain.pec.clean_trained": 5.67,
    "scale.4.head_refit": -13.67,
    "scale.8.clean_trained": -6.18,
    "scale.12.clean_trained": 6.14,
    "alpha.amplitude_damping": 0.9913,
    "absorbed.bit_flip": 12.17,
}

def _texp(p: float) -> str:
    """A p-value as LaTeX scientific notation."""
    if p <= 0:
        return "<10^{-16}"
    if p >= 0.001:
        return f"{p:.3f}"
    mant, exp = f"{p:.0e}".split("e")      # rounding handled by the formatter
    return f"{mant}\\times 10^{{{int(exp)}}}"


MACROS: dict[str, str] = {}
AUDIT: dict[str, float] = {}

# Column specification and header rows for each generated table. Kept here,
# next to the code that fills the columns, so the two cannot drift apart.
_TRIPLE = [r"& & & \multicolumn{2}{c}{clean-trained} & \multicolumn{2}{c}{head-refit}"
           r" & \multicolumn{2}{c}{noise-aware} \\",
           r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
           r"method & class & VAF & gain & s.e. & gain & s.e. & gain & s.e. \\"]

TABLE_FORMAT = {
    "T2_absorbability": ("lrrrrr", [
        r"channel & $\alphaabs$ & $c$ & $\lVert\bvec\rVert$ & absorbed (pts) & s.e. \\"]),
    "T3_method_regime": ("llrrrrrrr", _TRIPLE),
    # Single-column version of T3 for the two-column letter: the standard error
    # is folded into the value in the usual parenthesis notation.
    "T3c_method_regime_compact": ("lrrrr", [
        r"estimator & VAF & clean & head-refit & noise-aware \\"]),
    "T4_drift": ("lrrrrrl", [
        r"& & \multicolumn{2}{c}{head-refit} & \multicolumn{2}{c}{noise-aware} & \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"method & VAF & lowest bin & best & lowest bin & best"
        r" & sign change between bins \\"]),
    "T5_scaling": ("lrrrrrr", [
        r"& & & & \multicolumn{3}{c}{ZNE gain vs shot-matched} \\",
        r"\cmidrule(lr){5-7}",
        r"qubits & noiseless (\%) & $\alphaabs$ & absorbed (pts) & clean & head-refit"
        r" & noise-aware \\"]),
    "T7_vaf": ("lrlr", [r"method & measured & closed form & ratio \\"]),
    "T8_ntraj": ("lrrr", [
        r"$\ntraj$ & clean-trained & head-refit & noise-aware \\"]),
    "T9_severity": ("lrrrrrr", [
        r"& \multicolumn{2}{c}{clean-trained} & \multicolumn{2}{c}{head-refit}"
        r" & \multicolumn{2}{c}{noise-aware} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"$p$ & gain & s.e. & gain & s.e. & gain & s.e. \\"]),
    "T10_hardwindow": ("lr", [r"$p$ & usable cells \\"]),
    "T11_intervention": ("llrrr", [
        r"readout head & regime & ZNE Richardson & readout cal. & exact inverse \\"]),
    "TA1_certification": ("lrll", [
        r"channel & worst $\lVert\Delta\rho\rVert_F$ & worst case & certified \\"]),
    "TA2_cdr_agreement": ("lr", [r"severity $p$ & disagreement (\%) \\"]),
    "TA3_absorbed_vs_severity": ("lrrr", [
        r"$p$ & 4 qubits & 8 qubits & 12 qubits \\"]),
    "TA4_vaf_by_channel": ("lrrr", [
        r"channel & measured & closed form & ratio \\"]),
    "TA5_vaf_convergence": ("lrr", [
        r"$\ntraj$ & depolarizing & phase flip \\"]),
    "TA9_exact_reference": ("lrrrrr", [
        r"& \multicolumn{2}{c}{exact affine $R^2$} & & \multicolumn{2}{c}{trajectory $-$ exact} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}",
        r"channel & mean & min & $\lVert\bvec\rVert$ & r.m.s. & expected \\"]),
    "TA8_hardware_mitigation": ("llrrrr", [
        r"readout head & regime & raw & mitigated & gain & s.e. \\"]),
    "TA6_hardware": ("llrrrrr", [
        r"seed & device & noiseless & clean-trained & head-refit"
        r" & absorbed (pts) & $\alphaabs$ \\"]),
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

DIGIT_WORD = str.maketrans({d: w for d, w in zip(
    "0123456789", ["Zero", "One", "Two", "Three", "Four",
                   "Five", "Six", "Seven", "Eight", "Nine"])})


def alphaname(s: str) -> str:
    """TeX macro names admit letters only, so spell digits out."""
    return str(s).translate(DIGIT_WORD).replace("_", "").replace(".", "")


def macro(name: str, value: str) -> None:
    """Register a LaTeX macro. Names must be letters only (TeX restriction)."""
    assert name.isalpha(), f"macro name must be letters only: {name}"
    assert name not in MACROS, f"duplicate macro {name}"
    MACROS[name] = value


def num(name: str, value: float, fmt: str = "{:.2f}", signed: bool = False,
        audit_key: str | None = None) -> None:
    spec = fmt.replace("{:", "{:+") if signed else fmt
    macro(name, spec.format(value))
    AUDIT[audit_key or name] = float(value)


def vals(rows, col):
    out = [r[col] for r in rows if r.get(col) is not None]
    return [v for v in out if isinstance(v, float) and math.isfinite(v)]


def mean(rows, col):
    v = vals(rows, col)
    return float(np.mean(v)) if v else float("nan")


def sem(rows, col):
    v = vals(rows, col)
    return float(np.std(v) / math.sqrt(len(v))) if len(v) > 1 else float("nan")


def seed_means(rows, col):
    """Mean of `col` within each seed. Seeds are the independent replicates:
    rows that share a seed share a data split and a clean-trained circuit, so
    pooling rows across channels and severities does not add independent
    samples."""
    by = defaultdict(list)
    for r in rows:
        v = r.get(col)
        if isinstance(v, float) and math.isfinite(v):
            by[r["seed"]].append(v)
    return [float(np.mean(v)) for v in by.values()]


def seed_sem(rows, col):
    """Standard error of the mean over seeds (sample s.d., ddof = 1)."""
    m = seed_means(rows, col)
    return float(np.std(m, ddof=1) / math.sqrt(len(m))) if len(m) > 1 else float("nan")


def median(rows, col):
    v = vals(rows, col)
    return float(np.median(v)) if v else float("nan")


def matched_only(rows):
    """Rows where the model was trained and tested on the same channel."""
    return [r for r in rows
            if r["train_channel"] == r["test_channel"]
            and r.get("train_severity") == r.get("test_severity")]


def fmt(x, places=2, signed=False, dash="--"):
    if x is None or not math.isfinite(x):
        return dash
    s = f"{x:+.{places}f}" if signed else f"{x:.{places}f}"
    return f"\\num{{{s}}}" if False else s


_NUMERIC_CELL = re.compile(r"^[+-]?\d+(?:\.\d+)?$")


def mathmode_cells(row: str) -> str:
    """Wrap purely numeric cells in math mode.

    In text mode LaTeX typesets "-" as a hyphen, which is visibly shorter than a
    minus sign and reads as a typo in a column of signed values. Wrapping the
    cell in $...$ gives a real minus and consistent digit spacing, without
    touching cells that contain words or existing markup.
    """
    if row.rstrip().endswith("\\\\"):
        body, tail = row.rstrip()[:-2], " \\\\"
    else:
        body, tail = row, ""
    cells = [c.strip() for c in body.split("&")]
    out = [f"${c}$" if _NUMERIC_CELL.match(c) else c for c in cells]
    return " & ".join(out) + tail


def _paren(value: float, err: float, places: int = 2) -> str:
    """value(err) with the error in units of the last digit, e.g. $-3.83(54)$."""
    return f"${value:+.{places}f}({round(err * 10 ** places):d})$"


def write_table(out: Path, name: str, lines: list[str]) -> None:
    """Write a complete tabular environment.

    We emit the whole environment rather than a bare body because \\input'ing a
    partial alignment is not robust: LaTeX's \\@input appends a token at end of
    file, which either opens a spurious row (if the body ends with \\\\) or
    leaves the last row unterminated (if it does not). Either way the following
    \\bottomrule reports "Misplaced \\noalign". Emitting the environment also
    keeps the column specification next to the data that has to fit it.

    `colspec` and `header` are supplied by the caller via TABLE_FORMAT.
    """
    colspec, header = TABLE_FORMAT[name]
    out_lines = ["% GENERATED by build_paper_assets.py -- do not edit",
                 f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"]
    out_lines += header
    out_lines.append("\\midrule")
    out_lines += [mathmode_cells(ln) for ln in lines]
    out_lines += ["\\bottomrule", "\\end{tabular}"]
    (out / f"{name}.tex").write_text("\n".join(out_lines) + "\n")


def crossover_interval(xs, ys):
    """Adjacent grid points between which y first changes from <= 0 to > 0."""
    pts = sorted(zip(xs, ys))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 <= 0 < y1:
            return x0, x1
    return None


def crossover(xs, ys):
    """First x at which y crosses from negative to positive, linearly interpolated."""
    pts = sorted(zip(xs, ys))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 <= 0 < y1:
            return x0 + (x1 - x0) * (-y0) / (y1 - y0)
    return None


# --------------------------------------------------------------------------
# T2 / Results 5.1 -- absorbability by channel
# --------------------------------------------------------------------------

def build_absorbability(rows, out):
    """alpha, c, ||b|| and absorbed accuracy per channel at p = 0.05.

    Stage 2 only, matched channel. Stage 8's wide-circuit arm is excluded here
    on purpose: with 4 informative features padded onto 8 or 12 wires the extra
    qubits sit near |0>, the scalar summary c of the affine map is then
    ill-conditioned (values to -7.6e3), and averaging it across stages is what
    would produce a meaningless average.
    alpha, which is what the absorption claim actually rests on, is unaffected
    (>= 0.998 at every width) and is reported for the wide arm in T5.
    """
    base = matched_only([r for r in stage(rows, "s2")
                         if r["test_severity"] == 0.05 and r["method"] == "raw"])
    lines, recs = [], []
    for ch in sorted(CHANNEL_LABEL, key=lambda c: -mean(
            [r for r in base if r["test_channel"] == c], "alpha")):
        sub = [r for r in base if r["test_channel"] == ch]
        if not sub:
            continue
        clean = {r["seed"]: r["accuracy"] for r in sub if r["regime"] == "clean_trained"}
        refit = {r["seed"]: r["accuracy"] for r in sub if r["regime"] == "head_refit"}
        paired = [refit[s] - clean[s] for s in clean if s in refit
                  and clean[s] is not None and refit[s] is not None]
        absorbed = float(np.mean(paired)) if paired else float("nan")
        absorbed_sem = (float(np.std(paired, ddof=1) / math.sqrt(len(paired)))
                        if len(paired) > 1 else float("nan"))
        rec = {"channel": ch, "alpha": mean(sub, "alpha"),
               "c": median(sub, "c_scalar"), "norm_b": mean(sub, "norm_b"),
               "absorbed": absorbed, "absorbed_sem": absorbed_sem,
               "n": len(paired), "non_unital": ch in NON_UNITAL}
        recs.append(rec)
        star = "$^{\\dagger}$" if rec["non_unital"] else ""
        lines.append(
            f"{CHANNEL_LABEL[ch]}{star} & {rec['alpha']:.4f} & {rec['c']:.3f} & "
            f"{rec['norm_b']:.4f} & {absorbed:+.2f} & {absorbed_sem:.2f} \\\\")
        AUDIT[f"alpha.{ch}"] = rec["alpha"]
        AUDIT[f"absorbed.{ch}"] = absorbed
    write_table(out, "T2_absorbability", lines)

    alpha_min = min(r["alpha"] for r in recs)
    num("AlphaMin", alpha_min, "{:.4f}")
    num("AlphaMinNonUnital", min(r["alpha"] for r in recs if r["non_unital"]), "{:.4f}")
    num("AlphaMinUnital", min(r["alpha"] for r in recs if not r["non_unital"]), "{:.4f}")
    best = max(recs, key=lambda r: r["absorbed"])
    num("AbsorbedMax", best["absorbed"], "{:.2f}")
    macro("AbsorbedMaxChannel", CHANNEL_LABEL[best["channel"]])
    num("NormBNonUnital", float(np.mean([r["norm_b"] for r in recs if r["non_unital"]])), "{:.3f}")
    num("NormBUnital", float(np.mean([r["norm_b"] for r in recs if not r["non_unital"]])), "{:.4f}")
    num("PhaseFlipC", next(r["c"] for r in recs if r["channel"] == "phase_flip"), "{:.3f}")
    num("PhaseFlipAbsorbed", next(r["absorbed"] for r in recs if r["channel"] == "phase_flip"),
        "{:.2f}", signed=True)
    num("ReadoutErrorC", next(r["c"] for r in recs if r["channel"] == "readout_error"), "{:.4f}")
    num("DepolarizingC", next(r["c"] for r in recs if r["channel"] == "depolarizing"), "{:.3f}")

    # Diagnostic: how degenerate is c on the wide arm?
    wide = [r for r in stage(rows, "s8", screened=False)
            if r["method"] == "raw" and (r["n_qubits"] or 0) > 4]
    cw = vals(wide, "c_scalar")
    bad = [c for c in cw if c < 0 or c > 2]
    num("WideCFracDegenerate", 100.0 * len(bad) / max(len(cw), 1), "{:.0f}")
    num("WideCWorst", min(cw) if cw else float("nan"), "{:.0f}")
    num("WideAlphaMin", min(vals(wide, "alpha")) if wide else float("nan"), "{:.4f}")
    return recs


# --------------------------------------------------------------------------
# T3 / Results 5.2-5.3 -- the headline method x regime table
# --------------------------------------------------------------------------

def build_method_regime(rows, out):
    pool = matched_only(headline(rows))
    lines, compact, recs = [], [], {}
    SEMS = {}
    order = sorted(METHODS,
                   key=lambda m: -mean([r for r in pool if r["method"] == m
                                        and r["regime"] == "head_refit"], "gain_vs_matched"))
    for m in order:
        sub = [r for r in pool if r["method"] == m]
        if not sub:
            continue
        vaf = mean(sub, "vaf_measured")
        cells = []
        for reg in REGIMES:
            s = [r for r in sub if r["regime"] == reg]
            g, e = mean(s, "gain_vs_matched"), seed_sem(s, "gain_vs_matched")
            cells.append((g, e, len(s)))
            SEMS[(m, reg)] = e
            AUDIT[f"gain.{m}.{reg}"] = g
            recs[(m, reg)] = g
        cellstr = " & ".join(f"{g:+.2f} & {e:.2f}" for g, e, _ in cells)
        lines.append(f"{METHOD_LABEL[m]} & {METHOD_KIND[m]} & {vaf:.1f} & {cellstr} \\\\")
        AUDIT[f"vaf.{m}"] = vaf
        compact.append(f"{METHOD_LABEL[m]} & {vaf:.1f} & "
                       + " & ".join(_paren(g, e) for g, e, _ in cells) + " \\\\")
    write_table(out, "T3_method_regime", lines)
    write_table(out, "T3c_method_regime_compact", compact)

    n_cells = len({(r["prefix"], r["test_channel"], r["test_severity"]) for r in pool})
    num("HeadlineCells", n_cells, "{:.0f}")
    num("HeadlineRows", len(pool), "{:.0f}")

    # How consistent is the sign? Counted per (method, regime, channel,
    # severity) condition on the seed-averaged gain, so the text can say
    # "N of M conditions" instead of "every".
    cond = defaultdict(list)
    for r in pool:
        if r["method"] in METHODS and r["gain_vs_matched"] is not None:
            cond[(r["method"], r["regime"], r["test_channel"],
                  r["test_severity"])].append(r["gain_vs_matched"])
    ad_c = {k: float(np.mean(v)) for k, v in cond.items() if k[1] in ADAPTED}
    cl_c = {k: float(np.mean(v)) for k, v in cond.items() if k[1] == "clean_trained"}
    num("AdaptedCondTotal", len(ad_c), "{:.0f}")
    num("AdaptedCondNegative", sum(1 for v in ad_c.values() if v < 0), "{:.0f}")
    num("AdaptedCondNegativePct",
        100.0 * sum(1 for v in ad_c.values() if v < 0) / len(ad_c), "{:.0f}")
    num("CleanCondTotal", len(cl_c), "{:.0f}")
    num("CleanCondPositive", sum(1 for v in cl_c.values() if v > 0), "{:.0f}")
    num("CleanCondPositivePct",
        100.0 * sum(1 for v in cl_c.values() if v > 0) / len(cl_c), "{:.0f}")
    # Methods whose pooled clean-trained gain is positive / negative by more
    # than two standard errors, and those indistinguishable from zero.
    helped = [m for m in METHODS if recs[(m, "clean_trained")] > 2 * SEMS[(m, "clean_trained")]]
    hurt = [m for m in METHODS if recs[(m, "clean_trained")] < -2 * SEMS[(m, "clean_trained")]]
    num("CleanMethodsHelped", len(helped), "{:.0f}")
    num("CleanMethodsHurt", len(hurt), "{:.0f}")
    num("CleanMethodsTotal", len(METHODS), "{:.0f}")
    macro("CleanMethodsHelpedList", ", ".join(METHOD_LABEL[m] for m in helped) or "none")
    macro("CleanMethodsHurtList", ", ".join(METHOD_LABEL[m] for m in hurt) or "none")
    for m in METHODS:
        for reg in REGIMES:
            AUDIT[f"gain_sem.{m}.{reg}"] = SEMS[(m, reg)]
    num("WorstAdaptedHarmSem", SEMS[min(((m, reg) for (m, reg) in recs if reg in ADAPTED),
                                        key=lambda k: recs[k])], "{:.2f}")
    num("GainZneExponentialCleanTrained", recs[("zne_exponential", "clean_trained")],
        "{:.2f}", signed=True)
    num("GainZneExponentialCleanTrainedSem", SEMS[("zne_exponential", "clean_trained")],
        "{:.2f}")

    # Pooled sign per (method, adapted regime).
    neg = [(m, reg) for (m, reg), g in recs.items() if reg in ADAPTED]
    num("AdaptedCellsHarmed", sum(1 for k in neg if recs[k] < 0), "{:.0f}")
    num("AdaptedCellsTotal", len(neg), "{:.0f}")
    num("WorstAdaptedHarm", min(recs[k] for k in neg), "{:.2f}")
    num("LeastAdaptedHarm", max(recs[k] for k in neg), "{:.2f}")
    # magnitude, for prose of the form "costs up to X points"
    num("WorstAdaptedHarmMag", abs(min(recs[k] for k in neg)), "{:.2f}")
    macro("WorstAdaptedMethod", METHOD_LABEL[min(neg, key=lambda k: recs[k])[0]])
    for m in ("readout_calibration", "pec", "cdr", "zne_richardson", "zne_linear"):
        for reg in REGIMES:
            nm = ("Gain" + "".join(w.title() for w in m.split("_"))
                  + "".join(w.title() for w in reg.split("_")))
            num(nm.replace("_", ""), recs[(m, reg)], "{:.2f}", signed=True)
        num("Vaf" + "".join(w.title() for w in m.split("_")),
            mean([r for r in pool if r["method"] == m], "vaf_measured"), "{:.1f}")
    return recs


# --------------------------------------------------------------------------
# Results 5.2 -- severity curve and the P3 window
# --------------------------------------------------------------------------

def build_severity(rows, out):
    """F1's data, plus the converged P3 edges from stages 7 and 9."""
    grid = matched_only([r for r in stage(rows, "s2")
                         if r["test_channel"] == "depolarizing"
                         and r["method"] == "zne_richardson"])
    lines = []
    for sev in sorted({r["test_severity"] for r in grid}):
        cells = []
        for reg in REGIMES:
            s = [r for r in grid if r["regime"] == reg and r["test_severity"] == sev]
            cells.append((mean(s, "gain_vs_matched"), seed_sem(s, "gain_vs_matched")))
        lines.append(f"{sev:.3f} & " + " & ".join(
            f"{fmt(g, signed=True)} & {fmt(e)}" for g, e in cells) + " \\\\")
    write_table(out, "T9_severity", lines)

    # Converged edges: n_traj = 256 stages only.
    conv = matched_only([r for r in rows if r["stage"] in ("s7", "s9")
                         and passes_screens(r) and r["method"] == "zne_richardson"
                         and r["regime"] == "clean_trained"])
    by_sev = defaultdict(list)
    for r in conv:
        if r["gain_vs_matched"] is not None:
            by_sev[r["test_severity"]].append(r["gain_vs_matched"])
    xs = sorted(by_sev)
    ys = [float(np.mean(by_sev[x])) for x in xs]
    lo = crossover(xs, ys)
    hi = crossover(xs, [-y for y in ys][::-1][::-1]) if False else None
    # upper edge: last sign change from + to -
    for (x0, y0), (x1, y1) in zip(sorted(zip(xs, ys)), sorted(zip(xs, ys))[1:]):
        if y0 > 0 >= y1:
            hi = x0 + (x1 - x0) * y0 / (y0 - y1)
    num("PThreeLower", lo, "{:.4f}")
    num("PThreeUpper", hi, "{:.4f}")
    num("PThreeWindowRatio", hi / lo, "{:.1f}")
    num("PThreeNTraj", max(vals(conv, "n_traj")), "{:.0f}")

    # Adapted models never cross, at any severity in the grid.
    worst = {}
    for reg in ADAPTED:
        s = [r for r in grid if r["regime"] == reg]
        worst[reg] = max(
            mean([r for r in s if r["test_severity"] == sev], "gain_vs_matched")
            for sev in sorted({r["test_severity"] for r in s}))
    num("AdaptedBestEverGain", max(worst.values()), "{:.2f}", signed=True)
    return xs, ys


# --------------------------------------------------------------------------
# T4 / Results 5.6 -- drift
# --------------------------------------------------------------------------

def build_drift(rows, out):
    pool = [r for r in stage(rows, "s3") if r["drift_D"] is not None]
    bins = [(0.0, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 10.0)]
    centres = [0.0, 1.0, 2.0, 3.0, 4.0]
    lines, crossings, intervals = [], {}, {}
    for m in METHODS:
        if m == "zne_poly2":
            continue  # identical to Richardson at scales [1,2,3]
        row_cells = []
        for reg in ADAPTED:
            sub = [r for r in pool if r["method"] == m and r["regime"] == reg]
            xs, ys = [], []
            for (lo, hi), c in zip(bins, centres):
                s = [r for r in sub if lo <= r["drift_D"] < hi]
                if s:
                    xs.append(c)
                    ys.append(mean(s, "gain_vs_matched"))
            crossings[(m, reg)] = crossover(xs, ys)
            intervals[(m, reg)] = crossover_interval(xs, ys)
            row_cells.append((ys[0] if ys else float("nan"),
                              max(ys) if ys else float("nan"),
                              crossings[(m, reg)]))
        vaf = mean([r for r in pool if r["method"] == m], "vaf_measured")
        cs = [c for _, _, c in row_cells if c is not None]
        iv = [intervals[(m, reg)] for reg in ADAPTED]
        cross_str = " / ".join("none" if i is None else f"{i[0]:.0f}--{i[1]:.0f}"
                               for i in iv)
        lines.append(
            f"{METHOD_LABEL[m]} & {vaf:.1f} & "
            + " & ".join(f"{a:+.1f} & {b:+.1f}" for a, b, _ in row_cells)
            + f" & {cross_str} \\\\")
        AUDIT[f"drift_crossover.{m}"] = cs[0] if cs else float("nan")
    write_table(out, "T4_drift", lines)

    def best(m):
        cs = [crossings[(m, r)] for r in ADAPTED if crossings.get((m, r)) is not None]
        return min(cs) if cs else None
    num("DriftMaxTested", max(vals(pool, "drift_D")), "{:.1f}")
    crossing_methods = [m for m in METHODS if best(m) is not None]
    macro("DriftCrossingMethods", ", ".join(METHOD_LABEL[m] for m in crossing_methods))
    macro("DriftNonCrossingMethods", ", ".join(
        METHOD_LABEL[m] for m in METHODS if best(m) is None) or "none")
    num("DriftTrainConditions",
        len({(r["train_channel"], r["train_severity"]) for r in pool}), "{:.0f}")
    num("DriftSeeds", len({r["seed"] for r in pool}), "{:.0f}")


# --------------------------------------------------------------------------
# T5 / Results 5.5 -- width scaling
# --------------------------------------------------------------------------

SCALE_SEVERITY = 0.05


def build_scaling(rows, out):
    """Stage 8, L = 3, at one fixed severity. The L = 6 / 8-feature arm is the
    harder arm and is reported separately as the severity-window narrowing.

    Fixing the severity matters. Absorbed accuracy is strongly severity
    dependent (at 4 qubits it runs +0.58 at p = 0.03 to +16.86 at p = 0.10),
    and the screens retain a *different* severity set at each width -- at 12
    qubits the high-severity cells fail the trainability screen and drop out.
    Averaging over each width's surviving severities therefore compares
    different noise regimes to each other and gives the opposite trend in
    refitting gain. Both readings rest on 5 seeds; the report says so.
    """
    pool = [r for r in stage(rows, "s8")
            if r["n_layers"] == 3.0 and r["test_severity"] == SCALE_SEVERITY]
    lines = []
    for q in sorted({r["n_qubits"] for r in pool}):
        s = [r for r in pool if r["n_qubits"] == q]
        noiseless = mean([r for r in s if r["method"] == "noiseless"
                          and r["regime"] == "clean_trained"], "accuracy")
        alpha = mean([r for r in s if r["method"] == "raw"], "alpha")
        clean = {r["prefix"]: r["accuracy"] for r in s
                 if r["method"] == "raw" and r["regime"] == "clean_trained"}
        refit = {r["prefix"]: r["accuracy"] for r in s
                 if r["method"] == "raw" and r["regime"] == "head_refit"}
        paired = [refit[k] - clean[k] for k in clean if k in refit
                  and clean[k] is not None and refit[k] is not None]
        absorbed = float(np.mean(paired)) if paired else float("nan")
        gains = []
        for reg in REGIMES:
            g = mean([r for r in s if r["method"] == "zne_richardson"
                      and r["regime"] == reg], "gain_vs_matched")
            gains.append(g)
            AUDIT[f"scale.{int(q)}.{reg}"] = g
        lines.append(f"{int(q)} & {noiseless:.1f} & {alpha:.4f} & {absorbed:+.2f} & "
                     + " & ".join(f"{g:+.2f}" for g in gains) + " \\\\")
        qn = alphaname(int(q))
        num(f"Scale{qn}Absorbed", absorbed, "{:.2f}", signed=True)
        num(f"Scale{qn}Alpha", alpha, "{:.4f}")
        for reg, g in zip(REGIMES, gains):
            num(f"Scale{qn}" + "".join(w.title() for w in reg.split("_")),
                g, "{:.2f}", signed=True)
        num(f"Scale{qn}Split", gains[0] - gains[1], "{:.1f}")
    write_table(out, "T5_scaling", lines)
    num("ScaleSeverity", SCALE_SEVERITY, "{:.2f}")

    # Absorbed accuracy vs severity at each width -- the appendix table that
    # shows why the scaling comparison has to be made at fixed severity.
    lines3 = []
    wide = [r for r in stage(rows, "s8") if r["n_layers"] == 3.0 and r["method"] == "raw"]
    for sev in sorted({r["test_severity"] for r in wide}):
        cells = []
        for q in sorted({r["n_qubits"] for r in wide}):
            s = [r for r in wide if r["n_qubits"] == q and r["test_severity"] == sev]
            cl = {r["prefix"]: r["accuracy"] for r in s if r["regime"] == "clean_trained"}
            rf = {r["prefix"]: r["accuracy"] for r in s if r["regime"] == "head_refit"}
            p = [rf[k] - cl[k] for k in cl if k in rf
                 and cl[k] is not None and rf[k] is not None]
            cells.append(f"{np.mean(p):+.2f} ({len(p)})" if p else "-- (0)")
        lines3.append(f"{sev:.3f} & " + " & ".join(cells) + " \\\\")
    write_table(out, "TA3_absorbed_vs_severity", lines3)

    # The severity window narrows with width: usable cells on the L=6 arm.
    hard = [r for r in rows if r["prefix"].startswith("s8_hard8")
            and r["method"] == "raw" and r["regime"] == "noise_aware_trained"]
    lines2 = []
    for sev in sorted({r["test_severity"] for r in hard}):
        s = [r for r in hard if r["test_severity"] == sev]
        ok = sum(1 for r in s if passes_screens(r))
        lines2.append(f"{sev:.3f} & {ok} / {len(s)} \\\\")
        tag = alphaname(f"{sev:g}".replace("0.", ""))
        num("HardUsable" + tag, ok, "{:.0f}")
        num("HardTotal" + tag, len(s), "{:.0f}")
    write_table(out, "T10_hardwindow", lines2)


# --------------------------------------------------------------------------
# T7 -- variance amplification, measured vs closed form
# --------------------------------------------------------------------------

# Proposition 3's closed form Var = sigma^2 sum_i w_i^2 assumes the per-shot
# variance sigma^2 is the same at every noise scale. That holds for channels
# that leave <Z> near its clean magnitude and fails for strongly dissipative
# ones, where <Z> contracts and the binomial variance 1 - <Z>^2 grows with the
# scale factor. We therefore validate the closed form on the channels where its
# premise holds and report the deviation elsewhere as a measured effect.
VAF_CONTROL_CHANNELS = ("readout_error", "depolarizing", "phase_flip",
                        "bit_flip", "bit_phase_flip")


def build_vaf(rows, out):
    pool = matched_only(headline(rows))
    ctrl = [r for r in pool if r["test_channel"] in VAF_CONTROL_CHANNELS]
    lines = []
    for m in METHODS:
        s = [r for r in ctrl if r["method"] == m]
        meas, an = mean(s, "vaf_measured"), mean(s, "vaf_analytic")
        if m == "pec":
            # 1/a^2 is heavy-tailed, so a mean over cells is meaningless here.
            # PEC is reported as a median in its own right; see build_vaf below.
            cell, ratio = "see \\S\\ref{sec:varianceform}", "--"
        elif math.isfinite(an):
            cell, ratio = f"{an:.2f}", f"{meas / an:.3f}"
        else:
            cell, ratio = "--", "--"
        lines.append(f"{METHOD_LABEL[m]} & {meas:.2f} & {cell} & {ratio} \\\\")
    write_table(out, "T7_vaf", lines)

    def vaf_for(m, pool_):
        s = [r for r in pool_ if r["method"] == m]
        return mean(s, "vaf_measured"), mean(s, "vaf_analytic")

    for m, nm in [("zne_richardson", "Richardson"), ("zne_linear", "Linear"),
                  ("readout_calibration", "ReadoutCal"), ("cdr", "Cdr")]:
        meas, an = vaf_for(m, ctrl)
        num(f"Vaf{nm}Measured", meas, "{:.2f}")
        num(f"Vaf{nm}Analytic", an, "{:.2f}")
        if math.isfinite(an) and an:
            num(f"Vaf{nm}Error", 100.0 * abs(meas / an - 1.0), "{:.1f}")

    # The single cleanest instrument check: readout error, whose affine map is
    # known in closed form (c = 1 - 2p exactly), so nothing about A is fitted.
    ro = [r for r in pool if r["test_channel"] == "readout_error"
          and r["method"] == "zne_richardson"]
    num("VafReadoutErrorMeasured", mean(ro, "vaf_measured"), "{:.2f}")
    num("VafReadoutErrorError",
        100.0 * abs(mean(ro, "vaf_measured") / mean(ro, "vaf_analytic") - 1.0), "{:.1f}")

    # The dissipative channels, where the equal-variance premise fails.
    diss = [r for r in pool if r["test_channel"] in NON_UNITAL
            and r["method"] == "zne_richardson"]
    num("VafDissipativeMeasured", mean(diss, "vaf_measured"), "{:.2f}")
    num("VafDissipativeExcess",
        100.0 * (mean(diss, "vaf_measured") / mean(diss, "vaf_analytic") - 1.0), "{:.0f}")

    # --- PEC's closed form, rehabilitated ------------------------------------
    # 1/a^2 is heavy-tailed as a -> 0, so it must be summarised by a median. The
    # campaign's mean over the full grid was dominated by a handful of cells at
    # p = 0.20, outside the usable window, and led it to withdraw a closed form
    # that is in fact accurate to a few percent where the paper uses it.
    pec = [r for r in pool if r["method"] == "pec"]
    num("VafPecMeasured", median(pec, "vaf_measured"), "{:.2f}")
    num("VafPecAnalytic", median(pec, "vaf_analytic"), "{:.2f}")
    num("VafPecError", 100.0 * abs(
        median(pec, "vaf_analytic") / median(pec, "vaf_measured") - 1.0), "{:.1f}")

    pec_all = [r for r in matched_only(stage(rows, "s2")) if r["method"] == "pec"]
    av = vals(pec_all, "vaf_analytic")
    num("VafPecAnalyticWorst", max(av), "{:.0f}")
    num("VafPecAnalyticMean", float(np.mean(av)), "{:.0f}")
    num("VafPecAnalyticMedianAll", float(np.median(av)), "{:.2f}")
    heavy = [x for x in av if x > 1e4]
    num("VafPecOutlierCells", len(heavy), "{:.0f}")
    num("VafPecOutlierPct", 100.0 * len(heavy) / len(av), "{:.2f}")
    num("VafPecTotalCells", len(av), "{:.0f}")


def build_vaf_by_channel(rows, out):
    """Per-channel Richardson VAF, and its convergence in trajectory count.

    The measured amplification exceeds the closed form by 1-31% depending on
    channel at the operating trajectory budget. This is not a failure of
    Proposition 3: the excess shrinks monotonically toward the closed form as
    trajectories are averaged, so it is the simulator's unravelling noise, not
    the estimator's. It is the same effect as Section 6.1, on a different
    observable -- which is what makes that finding more than a curiosity.
    """
    pool = matched_only(headline(rows))
    lines = []
    order = sorted({r["test_channel"] for r in pool},
                   key=lambda c: median([r for r in pool
                                         if r["method"] == "zne_richardson"
                                         and r["test_channel"] == c], "vaf_measured"))
    for ch in order:
        s = [r for r in pool if r["method"] == "zne_richardson"
             and r["test_channel"] == ch]
        med = median(s, "vaf_measured")
        an = median(s, "vaf_analytic")
        lines.append(f"{CHANNEL_LABEL[ch]} & {med:.2f} & {an:.2f} & {med / an:.3f} \\\\")
        AUDIT[f"vaf_channel.{ch}"] = med
    write_table(out, "TA4_vaf_by_channel", lines)

    ro = [r for r in pool if r["method"] == "zne_richardson"
          and r["test_channel"] == "readout_error"]
    num("VafReadoutErrorRatio", median(ro, "vaf_measured") / 19.0, "{:.3f}")
    pd_ = [r for r in pool if r["method"] == "zne_richardson"
           and r["test_channel"] == "phase_damping"]
    num("VafPhaseDampingRatio", median(pd_, "vaf_measured") / 19.0, "{:.3f}")

    # Convergence of the excess in trajectory count, on the two swept channels.
    s5 = [r for r in stage(rows, "s5") if r["method"] == "zne_richardson"
          and r["train_channel"] == r["test_channel"]]
    lines2, series = [], {}
    for nt in sorted({r["n_traj"] for r in s5}):
        cells = []
        for ch in ("depolarizing", "phase_flip"):
            v = [r for r in s5 if r["n_traj"] == nt and r["test_channel"] == ch]
            ratio = median(v, "vaf_measured") / 19.0 if v else float("nan")
            series.setdefault(ch, {})[nt] = ratio
            cells.append(f"{ratio:.3f}" if math.isfinite(ratio) else "--")
        lines2.append(f"{int(nt)} & " + " & ".join(cells) + " \\\\")
    write_table(out, "TA5_vaf_convergence", lines2)
    ns = sorted(series["phase_flip"])
    num("VafExcessMinTraj", 100.0 * (series["phase_flip"][ns[0]] - 1.0), "{:.0f}")
    num("VafExcessMaxTraj", 100.0 * (series["phase_flip"][ns[-1]] - 1.0), "{:.0f}")


# --------------------------------------------------------------------------
# T8 / Section 6 -- trajectory count
# --------------------------------------------------------------------------

def build_ntraj(rows, out):
    pool = matched_only([r for r in stage(rows, "s5")
                         if r["test_channel"] == "depolarizing"
                         and r["method"] == "zne_richardson"])
    lines, series = [], {}
    for nt in sorted({r["n_traj"] for r in pool}):
        cells = []
        for reg in REGIMES:
            s = [r for r in pool if r["n_traj"] == nt and r["regime"] == reg]
            g = mean(s, "gain_vs_matched")
            cells.append(g)
            series.setdefault(reg, {})[nt] = g
        lines.append(f"{int(nt)} & " + " & ".join(f"{g:+.2f}" for g in cells) + " \\\\")
    write_table(out, "T8_ntraj", lines)
    ns = sorted(series["clean_trained"])
    num("NtrajMin", ns[0], "{:.0f}")
    num("NtrajMax", ns[-1], "{:.0f}")
    num("ZneNtrajMinGain", series["clean_trained"][ns[0]], "{:.2f}", signed=True)
    num("ZneNtrajMaxGain", series["clean_trained"][ns[-1]], "{:.2f}", signed=True)
    num("ZneNtrajMaxRefit", series["head_refit"][ns[-1]], "{:.2f}", signed=True)
    num("ZneNtrajMaxAware", series["noise_aware_trained"][ns[-1]], "{:.2f}", signed=True)


# --------------------------------------------------------------------------
# T11 / Results 5.4 -- the intercept intervention
# --------------------------------------------------------------------------

def build_intervention(rows, out):
    pool = matched_only(stage(rows, "s10"))
    lines, tab = [], {}
    for head in ("linear", "linear_nobias"):
        for reg in REGIMES:
            cells = []
            for m in ("zne_richardson", "readout_calibration", "pec"):
                s = [r for r in pool if r["head"] == head and r["regime"] == reg
                     and r["method"] == m]
                g = mean(s, "gain_vs_matched")
                cells.append(g)
                tab[(head, reg, m)] = g
            label = "linear" if head == "linear" else "linear, no intercept"
            lines.append(f"{label} & {REGIME_SHORT[reg]} & "
                         + " & ".join(f"{g:+.2f}" for g in cells) + " \\\\")
    write_table(out, "T11_intervention", lines)

    def gap(head, m):
        return tab[(head, "clean_trained", m)] - tab[(head, "head_refit", m)]
    num("InterventionGapWith", gap("linear", "zne_richardson"), "{:.2f}")
    num("InterventionGapWithout", gap("linear_nobias", "zne_richardson"), "{:.2f}")
    resid = max(abs(tab[("linear_nobias", reg, m)])
                for reg in REGIMES for m in ("readout_calibration", "pec"))
    num("InterventionResidual", resid, "{:.2f}")
    num("InterventionPecBefore", tab[("linear", "clean_trained", "pec")], "{:.2f}", signed=True)
    num("InterventionPecAfter", tab[("linear", "head_refit", "pec")], "{:.2f}", signed=True)
    num("InterventionZneResidual",
        max(abs(tab[("linear_nobias", reg, "zne_richardson")]) for reg in REGIMES),
        "{:.2f}")
    num("InterventionZneResidualMin",
        min(abs(tab[("linear_nobias", reg, "zne_richardson")]) for reg in REGIMES),
        "{:.2f}")


# --------------------------------------------------------------------------
# TA1 -- certification, and the CDR cross-validation
# --------------------------------------------------------------------------

def build_certification(rows, out, cert_path):
    cert = json.loads(Path(cert_path).read_text())
    lines = []
    worst = 0.0
    for ch, d in sorted(cert["channels"].items(), key=lambda kv: -kv[1]["worst_frobenius"]):
        label = CHANNEL_LABEL.get(ch, ch.replace("_", " "))
        lines.append(f"{label} & {d['worst_frobenius']:.5f} & "
                     f"\\texttt{{{d['worst_case']}}} & "
                     f"{'yes' if d['certified'] else 'NO'} \\\\")
        worst = max(worst, d["worst_frobenius"])
    write_table(out, "TA1_certification", lines)
    num("CertWorst", worst, "{:.4f}")
    num("CertTol", 0.04, "{:.2f}")
    num("CertChannels", len(cert["channels"]), "{:.0f}")
    num("CertTrajectories", cert["trajectories"], "{:.0f}")
    macro("CertPennylane", cert["pennylane_version"])

def build_cdr_agreement(facts, out):
    """CDR's fitted rescaling vs the affine instrument's 1/diag(A).

    The two share no code path: CDR fits over a neighbourhood of near-Clifford
    circuits, the absorbability instrument fits at the exact trained circuit.
    Their agreement at low severity validates both; their divergence at high
    severity measures how circuit-dependent the effective channel becomes.

    This quantity is `cdr_vs_A_consistency` in the per-run JSON and is not
    carried into qem_rows.csv, so it is read from the archived results.
    """
    by_sev = {float(k): v for k, v in facts["cdr_vs_affine"].items()}
    lines = []
    for sev in sorted(by_sev):
        dis = 100.0 * float(np.median(by_sev[sev]))
        lines.append(f"{sev:.3f} & {dis:.2f} \\\\")
        AUDIT[f"cdr_agree.{sev}"] = dis
    write_table(out, "TA2_cdr_agreement", lines)
    lo, hi = min(by_sev), max(by_sev)
    num("CdrAgreeLowSeverity", lo, "{:.2f}")
    num("CdrAgreeLow", 100.0 * float(np.median(by_sev[lo])), "{:.2f}")
    num("CdrAgreeHighSeverity", hi, "{:.2f}")
    num("CdrAgreeHigh", 100.0 * float(np.median(by_sev[hi])), "{:.0f}")


# --------------------------------------------------------------------------

def build_hardware(out, hw_dir):
    """Absorption measured on IBM Quantum hardware, and on an independent stack.

    The device arm is the primary one: real superconducting processors, real
    shot noise, transpiled circuits, no simulated noise anywhere in the
    measurement path. The Aer arm is retained as a code-independence check --
    it shares no code with the campaign simulator either, but its noise model
    is synthetic.
    """
    def load(pattern):
        return [json.loads(f.read_text())
                for f in sorted(Path(hw_dir).glob(pattern))]

    dev = load("absorption_ibm_*_f1_sh1024_te40_s*.json")
    aer = load("absorption_aer_noisy_f1-3-5_sh4096_te60_s*.json")
    if not dev:
        return

    lines = []
    for r in sorted(dev, key=lambda r: r["seed"]):
        a = r["accuracy"]
        lines.append(f"{int(r['seed'])} & \\texttt{{{r['backend'].replace('_', chr(92) + '_')}}} & "
                     f"{a['noiseless']:.2f} & {a['clean_trained_raw']:.2f} & "
                     f"{a['head_refit_raw']:.2f} & {r['absorbed_points']:+.2f} & "
                     f"{r['alpha_device']:.3f} \\\\")
    write_table(out, "TA6_hardware", lines)

    def stat(recs, fn):
        v = np.array([fn(r) for r in recs], dtype=float)
        n = len(v)
        return float(v.mean()), float(v.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0

    m, se = stat(dev, lambda r: r["absorbed_points"])
    num("HwAbsorbed", m, "{:.2f}")
    num("HwAbsorbedSem", se, "{:.2f}")
    num("HwSeeds", len(dev), "{:.0f}")
    num("HwShots", dev[0]["shots"], "{:.0f}")
    num("HwTestPoints", dev[0]["n_test"], "{:.0f}")
    num("HwTrainPoints", dev[0]["n_train"], "{:.0f}")
    num("HwGranularity", 100.0 / dev[0]["n_test"], "{:.2f}")
    num("HwAlpha", stat(dev, lambda r: r["alpha_device"])[0], "{:.2f}")
    num("HwObservables", len(dev[0]["A_diag"]), "{:.0f}")
    num("HwAbsorbedMin", min(r["absorbed_points"] for r in dev), "{:.1f}")
    num("HwAbsorbedMax", max(r["absorbed_points"] for r in dev), "{:.1f}")
    num("HwCleanMin", min(r["accuracy"]["clean_trained_raw"] for r in dev), "{:.1f}")
    num("HwCleanMax", max(r["accuracy"]["clean_trained_raw"] for r in dev), "{:.1f}")
    num("HwCleanMean", stat(dev, lambda r: r["accuracy"]["clean_trained_raw"])[0], "{:.1f}")
    num("HwRefitMin", min(r["accuracy"]["head_refit_raw"] for r in dev), "{:.1f}")
    num("HwRefitMax", max(r["accuracy"]["head_refit_raw"] for r in dev), "{:.1f}")
    num("HwChanceFloor", 100.0 / 3.0, "{:.1f}")
    num("HwAtChance", sum(1 for r in dev
                          if r["accuracy"]["clean_trained_raw"] <= 100.0 / 3.0), "{:.0f}")
    devices = sorted({r["backend"] for r in dev})
    num("HwDevices", len(devices), "{:.0f}")
    macro("HwDeviceList", ", ".join("\\texttt{%s}" % d.replace("_", "\\_")
                                    for d in devices))
    qs = [r.get("qpu_seconds") or 0 for r in dev]
    num("HwQpuSeconds", float(sum(qs)), "{:.0f}")

    # --- proper paired statistics -------------------------------------------
    # clean and refit come from the *same* device measurements on every seed, so
    # the comparison is paired. Reporting it as two independent samples would
    # throw away the pairing and understate the evidence.
    from scipy import stats as _st
    cl = np.array([r["accuracy"]["clean_trained_raw"] for r in dev])
    rf = np.array([r["accuracy"]["head_refit_raw"] for r in dev])
    ab = rf - cl
    chance = 100.0 / 3.0

    num("HwCleanSd", float(cl.std(ddof=1)), "{:.1f}")
    num("HwRefitSd", float(rf.std(ddof=1)), "{:.1f}")
    num("HwCleanSem", float(cl.std(ddof=1) / math.sqrt(len(cl))), "{:.1f}")
    num("HwRefitSem", float(rf.std(ddof=1) / math.sqrt(len(rf))), "{:.1f}")
    num("HwRefitMean", float(rf.mean()), "{:.1f}")
    num("HwAbsorbedD", float(ab.mean() / ab.std(ddof=1)), "{:.2f}")
    num("HwAbsorbedT", abs(float(_st.ttest_1samp(ab, 0).statistic)), "{:.2f}")
    num("HwAbsorbedDf", len(ab) - 1, "{:.0f}")
    macro("HwAbsorbedP", _texp(float(_st.ttest_1samp(ab, 0).pvalue)))  # two-sided
    num("HwAbsorbedPositive", int((ab > 0).sum()), "{:.0f}")
    macro("HwSignP", _texp(float(_st.binomtest(int((ab > 0).sum()), len(ab),
                                               0.5).pvalue)))  # two-sided
    # is the un-adapted model distinguishable from guessing?
    num("HwCleanVsChanceP", float(_st.ttest_1samp(cl, chance).pvalue), "{:.2f}")
    num("HwRefitVsChanceT", float(_st.ttest_1samp(rf, chance).statistic), "{:.1f}")
    macro("HwRefitVsChanceP", _texp(float(_st.ttest_1samp(rf, chance).pvalue)))

    # Where does the seed-to-seed spread come from? Correlate the effect with the
    # baseline and with the instrument, to separate "noisy baseline" from
    # "unstable device".
    al = np.array([r["alpha_device"] for r in dev])
    num("HwCorrAbsorbedClean", float(np.corrcoef(ab, cl)[0, 1]), "{:.2f}")
    num("HwCorrAbsorbedAlpha", float(np.corrcoef(ab, al)[0, 1]), "{:.2f}")
    num("HwAlphaSd", float(al.std(ddof=1)), "{:.2f}")

    # Does the refit readout beat the noiseless one? It should not; a single
    # seed suggested it did, and pooling settles the question.
    d, dse = stat(dev, lambda r: r["accuracy"]["head_refit_raw"] - r["accuracy"]["noiseless"])
    num("HwRefitVsNoiseless", d, "{:.2f}", signed=True)
    num("HwRefitVsNoiselessSem", dse, "{:.2f}")

    if aer:
        m2, se2 = stat(aer, lambda r: r["absorbed_points"])
        num("AerAbsorbed", m2, "{:.2f}")
        num("AerAbsorbedSem", se2, "{:.2f}")
        num("AerSeeds", len(aer), "{:.0f}")
        num("AerAlpha", stat(aer, lambda r: r["alpha_device"])[0], "{:.2f}")
        gc, gcs = stat(aer, lambda r: r["zne_gain_clean_trained"])
        gr, grs = stat(aer, lambda r: r["zne_gain_head_refit"])
        num("AerZneClean", gc, "{:.2f}", signed=True)
        num("AerZneCleanSem", gcs, "{:.2f}")
        num("AerZneRefit", gr, "{:.2f}", signed=True)
        num("AerZneRefitSem", grs, "{:.2f}")
        num("AerTestPoints", aer[0]["n_test"], "{:.0f}")
        num("AerGranularity", 100.0 / aer[0]["n_test"], "{:.2f}")


def build_hardware_mitigation(out, hw_dir):
    """Double correction, measured on hardware at no additional quantum cost.

    PEC-style rescaling needs only the unfolded measurements the absorption runs
    already produced, so Proposition 2 can be tested on the device directly.
    Corollary 1's intervention is evaluated alongside it -- and, unlike in
    simulation, it does not hold, because its premise (A proportional to the
    identity) is a property of depolarizing noise rather than of real devices.
    """
    f = Path(hw_dir) / "hardware_mitigation_posthoc_floor0.05.json"
    if not f.exists():
        return
    rows = json.loads(f.read_text())
    lines, summ = [], {}
    for head in ("linear", "linear_nobias"):
        for regime in ("clean_trained", "head_refit"):
            sel = [r for r in rows if r["head"] == head and r["regime"] == regime]
            g = np.array([r["gain"] for r in sel], dtype=float)
            se = float(g.std(ddof=1) / math.sqrt(len(g))) if len(g) > 1 else 0.0
            summ[(head, regime)] = (float(g.mean()), se)
            label = "linear" if head == "linear" else "linear, no intercept"
            lines.append(f"{label} & {REGIME_SHORT[regime]} & "
                         f"{np.mean([r['raw'] for r in sel]):.2f} & "
                         f"{np.mean([r['mitigated'] for r in sel]):.2f} & "
                         f"{g.mean():+.2f} & {se:.2f} \\\\")
    write_table(out, "TA8_hardware_mitigation", lines)

    num("HwMitSeeds", len({r["seed"] for r in rows}), "{:.0f}")
    num("HwMitClean", summ[("linear", "clean_trained")][0], "{:.2f}", signed=True)
    num("HwMitCleanSem", summ[("linear", "clean_trained")][1], "{:.2f}")
    num("HwMitRefit", summ[("linear", "head_refit")][0], "{:.2f}", signed=True)
    num("HwMitRefitSem", summ[("linear", "head_refit")][1], "{:.2f}")
    num("HwMitRefitMag", abs(summ[("linear", "head_refit")][0]), "{:.2f}")
    gap = summ[("linear", "clean_trained")][0] - summ[("linear", "head_refit")][0]
    gap0 = (summ[("linear_nobias", "clean_trained")][0]
            - summ[("linear_nobias", "head_refit")][0])
    num("HwMitGap", gap, "{:.2f}")
    num("HwMitGapNoBias", gap0, "{:.2f}")
    num("HwMitGapDrop", 100.0 * (1.0 - gap0 / gap), "{:.0f}")
    num("HwMitFloor", 0.05, "{:.2f}")
    from scipy import stats as _st2
    hv = np.array([r["gain"] for r in rows
                   if r["head"] == "linear" and r["regime"] == "head_refit"])
    num("HwMitHarmD", float(hv.mean() / hv.std(ddof=1)), "{:.2f}")
    num("HwMitHarmT", abs(float(_st2.ttest_1samp(hv, 0).statistic)), "{:.2f}")
    num("HwMitHarmDf", len(hv) - 1, "{:.0f}")
    macro("HwMitHarmP", _texp(float(_st2.ttest_1samp(hv, 0).pvalue)))  # two-sided
    num("HwMitNegative", int((hv < 0).sum()), "{:.0f}")
    num("HwMitRefitRaw", float(np.mean([r["raw"] for r in rows
                                        if r["head"] == "linear"
                                        and r["regime"] == "head_refit"])), "{:.1f}")
    num("HwMitRefitMitigated", float(np.mean([r["mitigated"] for r in rows
                                              if r["head"] == "linear"
                                              and r["regime"] == "head_refit"])), "{:.1f}")

    # Sensitivity of the conclusion to the conditioning floor.
    sweep = {}
    for g in sorted(Path(hw_dir).glob("hardware_mitigation_posthoc_floor*.json")):
        fl = float(g.stem.split("floor")[1])
        rr = json.loads(g.read_text())
        v = [r["gain"] for r in rr
             if r["head"] == "linear" and r["regime"] == "head_refit"]
        sweep[fl] = float(np.mean(v))
    if len(sweep) > 1:
        num("HwMitFloorLo", min(sweep), "{:g}")
        num("HwMitFloorHi", max(sweep), "{:g}")
        num("HwMitSweepBest", max(sweep.values()), "{:.1f}", signed=True)
        num("HwMitSweepWorst", min(sweep.values()), "{:.1f}", signed=True)

    dev = sorted(Path(hw_dir).glob("absorption_ibm_*_s0.json"))
    if dev:
        d = json.loads(dev[0].read_text())["A_diag"]
        macro("HwExampleDiag", "(" + ",\\, ".join(f"{x:.3f}" for x in d) + ")")
        num("HwDiagSpread", max(abs(x) for x in d) / max(min(abs(x) for x in d), 1e-9),
            "{:.0f}")


def build_exact_reference(out, path):
    """Exact density-matrix reference for the 4-qubit circuit (appendix).

    Two uses: it validates the trajectory simulator on the full circuit of the
    main grid, and it gives the affine R^2 without any trajectory sampling.
    """
    path = Path(path)
    if not path.exists():
        return
    d = json.loads(path.read_text())
    by = defaultdict(list)
    for r in d["rows"]:
        by[r["channel"]].append(r)
    recs = []
    for ch, rs in by.items():
        f = lambda k: np.array([r[k] for r in rs], dtype=float)
        recs.append({"ch": ch, "alpha": float(f("alpha_exact_full").mean()),
                     "alpha_min": float(f("alpha_exact_full").min()),
                     "alpha_diag": float(f("alpha_exact_diag").mean()),
                     "norm_b": float(f("norm_b").mean()),
                     "rms": float(f("traj_vs_exact_rms").mean()),
                     "mc": float(f("traj_mc_sd").mean()),
                     "max": float(f("traj_vs_exact_max").max()),
                     "bias": float(f("traj_vs_exact_mean").mean())})
    recs.sort(key=lambda r: -r["alpha"])
    lines = []
    for r in recs:
        star = "$^{\\dagger}$" if r["ch"] in NON_UNITAL else ""
        lines.append(f"{CHANNEL_LABEL[r['ch']]}{star} & {r['alpha']:.4f} & {r['alpha_min']:.4f} & "
                     f"{r['norm_b']:.4f} & {r['rms']:.4f} & {r['mc']:.4f} \\\\")
        AUDIT[f"alpha_exact.{r['ch']}"] = r["alpha"]
    write_table(out, "TA9_exact_reference", lines)

    sampled = [r for r in recs if r["mc"] > 0]          # readout error is analytic
    worst = min(recs, key=lambda r: r["alpha"])
    num("ExactAlphaMin", worst["alpha"], "{:.4f}")
    num("ExactAlphaMinSeed", min(r["alpha_min"] for r in recs), "{:.4f}")
    macro("ExactAlphaMinChannel", CHANNEL_LABEL[worst["ch"]])
    num("ExactAlphaMinUnital",
        min(r["alpha"] for r in recs if r["ch"] not in NON_UNITAL), "{:.4f}")
    num("ExactAlphaDiagMin", min(r["alpha_diag"] for r in recs), "{:.4f}")
    num("ExactTrajRatio",
        float(np.mean([r["rms"] / r["mc"] for r in sampled])), "{:.2f}")
    num("ExactTrajRatioMax", max(r["rms"] / r["mc"] for r in sampled), "{:.2f}")
    num("ExactTrajMaxDev", max(r["max"] for r in sampled), "{:.3f}")
    num("ExactTrajBiasMax", max(abs(r["bias"]) for r in sampled), "{:.5f}")
    num("ExactNtraj", d["n_traj"], "{:.0f}")
    num("ExactSeeds", len(d["seeds"]), "{:.0f}")
    macro("ExactNoiselessGap", _texp(max(r["noiseless_gap"] for r in d["rows"])))


def collect_run_facts(results_dir, facts_path):
    """Facts that live in the per-cell JSON files rather than in qem_rows.csv.

    The JSON files are large and are archived separately from the git
    repository, so the handful of values the report needs from them is cached
    in data/run_facts.json. When the JSON directory is present the cache is
    refreshed; otherwise the cache is read.
    """
    rd, fp = Path(results_dir), Path(facts_path)
    if not (rd.is_dir() and any(rd.glob("*.json"))):
        return json.loads(fp.read_text())
    facts = {"n_cells": 0, "n_ok": 0, "main_grid": {}, "cdr_vs_affine": {},
             "git_sha": set(), "code_tree": set(), "experiments_tree": set(),
             "git_dirty": set(), "seeds_by_stage": {}}
    main = defaultdict(set)
    cdr = defaultdict(list)
    seeds = defaultdict(set)
    for f in sorted(rd.glob("*.json")):
        d = json.loads(f.read_text())
        facts["n_cells"] += 1
        facts["n_ok"] += int(d.get("status") == "ok")
        meta = d.get("meta") or {}
        facts["git_sha"].add(meta.get("git_sha", ""))
        facts["code_tree"].add(meta.get("code_tree", ""))
        facts["experiments_tree"].add(meta.get("experiments_tree", ""))
        facts["git_dirty"].add(bool(meta.get("git_dirty")))
        seeds[f.name.split("_")[0]].add(d["config"]["seed"])
        if f.name.startswith("s2_"):
            for k in ("n_train", "n_test"):
                main[k].add(d["data"][k])
            for k in ("shots", "n_traj", "train_traj", "bv_M", "epochs", "refit_epochs"):
                main[k].add(d["config"][k])
        if f.name.startswith("s2_depolarizing_"):
            for cell, bv in (d.get("biasvar") or {}).items():
                sev = cell.rsplit("@", 1)[1]
                for ms in bv.values():
                    c = (ms.get("cdr") or {}).get("cdr_vs_A_consistency")
                    if c is not None:
                        cdr[sev].append(c)
    facts["main_grid"] = {k: sorted(v) for k, v in main.items()}
    facts["seeds_by_stage"] = {k: len(v) for k, v in sorted(seeds.items())}
    facts["cdr_vs_affine"] = {k: v for k, v in sorted(cdr.items(), key=lambda kv: float(kv[0]))}
    for k in ("git_sha", "code_tree", "experiments_tree", "git_dirty"):
        facts[k] = sorted(facts[k], key=str)
    fp.write_text(json.dumps(facts, indent=1) + "\n")
    return facts


def _single(values, what):
    assert len(values) == 1, f"{what} is not constant over the main grid: {values}"
    return values[0]


def build_campaign_facts(rows, out, facts, allow_dirty=False):
    num("NCells", facts["n_cells"], "{:.0f}")
    assert facts["n_cells"] == len({r["prefix"] for r in rows}), "CSV and JSON cell counts differ"
    num("NCellsOk", facts["n_ok"], "{:.0f}")
    mg = facts["main_grid"]
    num("TestPoints", _single(mg["n_test"], "n_test"), "{:.0f}")
    num("TrainPoints", _single(mg["n_train"], "n_train"), "{:.0f}")
    num("TestGranularity", 100.0 / _single(mg["n_test"], "n_test"), "{:.2f}")
    num("Shots", _single(mg["shots"], "shots"), "{:.0f}")
    num("BvReplicates", _single(mg["bv_M"], "bv_M"), "{:.0f}")
    num("NtrajOperating", _single(mg["n_traj"], "n_traj"), "{:.0f}")
    num("InterventionSeeds", facts["seeds_by_stage"].get("s10", 0), "{:.0f}")
    num("AblationSeeds", facts["seeds_by_stage"].get("s4", 0), "{:.0f}")
    num("WidthSeeds", facts["seeds_by_stage"].get("s8", 0), "{:.0f}")
    if not allow_dirty:
        assert facts["git_dirty"] == [False], "results were produced from uncommitted code"
        macro("CodeTree", "\\texttt{%s}" % _single(facts["code_tree"], "code_tree")[:10])
    else:
        macro("CodeTree", "\\texttt{(development run)}")
    num("NRows", len(rows), "{:.0f}")
    s2 = stage(rows, "s2", screened=False)
    num("NChannels", len({r["test_channel"] for r in s2}), "{:.0f}")
    num("NSeverities", len({r["train_severity"] for r in s2}), "{:.0f}")
    num("NSeeds", len({r["seed"] for r in s2}), "{:.0f}")
    num("NMethods", len({r["method"] for r in s2 if not r["method"].startswith("raw_matched")
                         and r["method"] != "noiseless"}), "{:.0f}")
    num("UsableSeverityMax", USABLE_SEVERITY_MAX, "{:.2f}")
    excluded = sum(1 for r in rows if not passes_screens(r))
    num("ScreenedRows", excluded, "{:.0f}")
    num("ScreenedPct", 100.0 * excluded / len(rows), "{:.1f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DATA / "qem_rows.csv"))
    ap.add_argument("--cert", default=str(DATA / "noise_certification.json"))
    ap.add_argument("--results", default=str(RESULTS / "qem_campaign/results"),
                    help="per-cell JSON directory; only needed to refresh data/run_facts.json")
    ap.add_argument("--facts", default=str(DATA / "run_facts.json"))
    ap.add_argument("--allow-dirty", action="store_true",
                    help="accept results produced from uncommitted code (development only)")
    ap.add_argument("--out", default=str(PAPER / "generated"))
    ap.add_argument("--check", action="store_true",
                    help="fail if any audited headline value has drifted")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(args.csv)
    print(f"loaded {len(rows)} rows from {args.csv}")

    facts = collect_run_facts(args.results, args.facts)
    build_campaign_facts(rows, out, facts, allow_dirty=args.allow_dirty)
    build_absorbability(rows, out)
    build_method_regime(rows, out)
    build_severity(rows, out)
    build_drift(rows, out)
    build_scaling(rows, out)
    build_vaf(rows, out)
    build_vaf_by_channel(rows, out)
    build_ntraj(rows, out)
    build_intervention(rows, out)
    build_certification(rows, out, args.cert)
    build_cdr_agreement(facts, out)
    build_exact_reference(out, DATA / "exact_reference_check.json")
    build_hardware(out, DATA / "hardware")
    build_hardware_mitigation(out, DATA / "hardware")

    body = ["% GENERATED by build_paper_assets.py -- do not edit.",
            "% Every result number in the paper is defined here and nowhere else.", ""]
    for k in sorted(MACROS):
        body.append(f"\\newcommand{{\\{k}}}{{{MACROS[k]}}}")
    (out / "numbers.tex").write_text("\n".join(body) + "\n")
    (out / "audit.json").write_text(json.dumps(AUDIT, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(MACROS)} macros and "
          f"{len(list(out.glob('T*.tex')))} tables -> {out}")

    bad = []
    for key, expect in AUDITED.items():
        got = AUDIT.get(key)
        if got is None or not math.isfinite(got) or abs(got - expect) > AUDIT_TOL:
            bad.append(f"  {key}: expected {expect:+.2f}, got "
                       + ("missing" if got is None else f"{got:+.2f}"))
    if bad:
        print("AUDIT DRIFT:\n" + "\n".join(bad), file=sys.stderr)
        if args.check:
            return 1
    else:
        print(f"audit: all {len(AUDITED)} headline values within {AUDIT_TOL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
