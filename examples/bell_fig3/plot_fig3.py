#!/usr/bin/env python3
"""Fig. 3 of the Bell-Confounding revision: CS of the states psi(theta).

Two panels, written as two files without panel letters. The letters come from
the subfigure labels of the manuscript.

Panel a (file *_a): the mean of CS = |S|/2 over the trials against the state
parameter theta, with the ideal value (1 + sin(2 theta))/sqrt(2).
Panel b (file *_b): the same means against the concurrence C = sin(2 theta),
with the ideal value (1 + C)/sqrt(2).

Three lines are drawn in both panels: the bound of local hidden-variable
models (CS = 1), the quantum bound (CS = sqrt(2)) and the largest value that
a separable state reaches with the fixed settings (CS = 1/sqrt(2)).

The states with theta <= 45 degrees and those with theta > 45 degrees have
different markers. A state at theta and the state at 90 degrees - theta have
the same concurrence, so in panel b their points fall on the same place up to
the sampling error.

The script runs no simulation and computes no result. It reads the output of
the rerun of Experiment 3 (../bell_exp3/runs/exp3, identified by the sha256 of
its analysis and manifest files) and plots the means stored there. The
numbers that the manuscript quotes are those of the summary block of that
analysis file. The script recomputes a few of them from the plotted points
and stops when they differ from the stored ones. Next to the figure it
writes a JSON file with the plotted points and a copy of the summary.

Both files have the same size (3.50 in by 2.60 in) and the same margins
around the axes, so the two axes have the same size and line up when the
files are set side by side (7.00 in together at their natural size).

Usage (from this folder):
    python plot_fig3.py                 # out/fig3_cs_a.pdf, out/fig3_cs_b.pdf
    python plot_fig3.py --out out/fig3_cs.png
    python plot_fig3.py --combined      # one file with both panels, for a quick look
"""

import argparse
import hashlib
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RUN = os.path.join(HERE, "..", "bell_exp3", "runs", "exp3")
DEFAULT_OUT = os.path.join(HERE, "out", "fig3_cs.pdf")

# Identity of the run that the figure shows: the rerun of Experiment 3 made
# once on 2026-12-13 with the script of commit 5e7e285.
ANALYSIS_SHA256 = "d9a2b7ff4a323287fbc010fbe996571b039596df2e9cd9eef81ff5f309bc00a6"
MANIFEST_SHA256 = "7454df39b3356f457a661ba693043b9ab0f91570828aecba2aa4acce024bb32f"
RUN_SOURCE = {
    "folder": "examples/bell_exp3/runs/exp3",
    "run_script": "examples/bell_exp3/exp3_cs_sweep_rerun.py",
}

# What the manifest must say about the run.
PLAN = {"theta_points": 25, "trials": 5, "shots": 10000, "seed": 20261213}
N_POINTS = PLAN["theta_points"]

SQRT2 = math.sqrt(2.0)
CS_LOCAL = 1.0
CS_QUANTUM = SQRT2
CS_SEPARABLE = 1.0 / SQRT2
C_THRESHOLD = SQRT2 - 1.0

# The same words for the three lines in both panels. The label of the local
# bound has two lines: in one line it would run into the curve.
LABEL_LOCAL = "local hidden-variable\n" + r"bound, $CS = 1$"
LABEL_QUANTUM = r"quantum bound, $CS = \sqrt{2}$"
LABEL_SEPARABLE = r"maximum for separable states, $CS = 1/\sqrt{2}$"
LABEL_THRESHOLD = r"$C = \sqrt{2} - 1$"

# Vertical range and ticks, the same in both panels.
Y_RANGE = (0.62, 1.52)
Y_TICKS = [0.8, 1.0, 1.2, 1.4]

# Colours (Okabe-Ito set): ideal value blue, second half of the sweep vermillion.
COLOUR_IDEAL = "#0072B2"
COLOUR_FIRST = "#222222"
COLOUR_SECOND = "#D55E00"
BOUND_GREY = "#444444"

# Marker sizes in points: a dot for theta <= 45 degrees, a ring for theta > 45
# degrees, so that a dot inside a ring shows two points on each other.
MS_FIRST, MS_SECOND, MEW_SECOND = 3.4, 6.2, 0.9

# Text sizes in points: axis labels, notes on the lines, tick labels. The key
# has the size of the tick labels.
SIZE_BASE, SIZE_NOTE, SIZE_TICK = 9, 8, 7
SIZE_KEY = 7

# Sizes in inches. Both panels share the size and the margins.
WIDTH_A, WIDTH_B, HEIGHT = 3.50, 3.50, 2.60
MARGIN_LEFT, MARGIN_RIGHT, MARGIN_BOTTOM, MARGIN_TOP = 0.52, 0.08, 0.44, 0.08

RC = {
    "font.family": "sans-serif",
    "font.size": SIZE_BASE,
    "axes.labelsize": SIZE_BASE,
    "axes.titlesize": SIZE_BASE,
    "legend.fontsize": SIZE_NOTE,
    "xtick.labelsize": SIZE_TICK,
    "ytick.labelsize": SIZE_TICK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 400,
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def close(x, y, tol=1e-9):
    return abs(x - y) <= tol


def read_checked(path, expected_sha256):
    if not os.path.isfile(path):
        raise SystemExit("missing input: %s" % path)
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise SystemExit("%s differs from the recorded file: sha256 %s" % (path, digest))
    with open(path, "r", encoding="ascii") as f:
        return json.load(f)


def load_run(run_dir):
    """Read the run, check what it says about itself, return the points."""
    manifest = read_checked(os.path.join(run_dir, "manifest.json"), MANIFEST_SHA256)
    analysis = read_checked(os.path.join(run_dir, "analysis.json"), ANALYSIS_SHA256)

    if manifest["status"] != "COMPLETED":
        raise SystemExit("the run is not completed: %r" % manifest["status"])
    if manifest["plan"] != PLAN or manifest["used"] != PLAN or manifest["deviation_from_plan"]:
        raise SystemExit("the run was not made with the plan recorded here")
    if analysis["manifest_sha256"] != MANIFEST_SHA256:
        raise SystemExit("the analysis file belongs to another manifest")
    if not analysis["exact_check"]["within_tolerance"] or not analysis["pipeline_check"]["ok"]:
        raise SystemExit("the run reports a problem in its own checks")

    stored = analysis["points"]
    if len(stored) != N_POINTS:
        raise SystemExit("expected %d points, found %d" % (N_POINTS, len(stored)))

    points = []
    for k, row in enumerate(stored):
        theta = float(row["theta_rad"])
        if row["theta_index"] != k or not close(theta, k * (math.pi / 2.0) / (N_POINTS - 1), 1e-12):
            raise SystemExit("point %d: theta is not on the equally spaced grid" % k)
        conc = math.sin(2.0 * theta)
        if abs(conc) < 1e-12:
            conc = 0.0
        cs_ideal = (1.0 + conc) / SQRT2
        if not close(float(row["cs_ideal"]), cs_ideal, 1e-12):
            raise SystemExit("point %d: stored ideal CS differs from (1 + sin(2 theta))/sqrt(2)" % k)
        cs_mean = float(row["cs_mean"])
        if not close(cs_mean, sum(row["cs_trials"]) / len(row["cs_trials"]), 1e-12):
            raise SystemExit("point %d: stored CS differs from the mean of its trial values" % k)
        points.append({
            "index": k,
            "theta_rad": theta,
            "theta_deg": math.degrees(theta),
            "concurrence": conc,
            "cs_mean": cs_mean,
            "cs_ideal": cs_ideal,
            "se": float(row["se_cs"]),
            "half": "first" if math.degrees(theta) <= 45.0 + 1e-9 else "second",
        })
    return manifest, analysis, points


def check_summary(points, summary):
    """Recompute a few summary numbers from the plotted points; stop on a difference."""
    n = len(points)
    cs = [p["cs_mean"] for p in points]
    ideal = [p["cs_ideal"] for p in points]
    conc = [p["concurrence"] for p in points]
    dev = [abs(a - b) for a, b in zip(cs, ideal)]

    mean_cs = sum(cs) / n
    ss_res = sum((a - b) ** 2 for a, b in zip(cs, ideal))
    ss_tot = sum((a - mean_cs) ** 2 for a in cs)
    r_squared = 1.0 - ss_res / ss_tot

    mean_c = sum(conc) / n
    slope = (sum((x - mean_c) * (y - mean_cs) for x, y in zip(conc, cs))
             / sum((x - mean_c) ** 2 for x in conc))
    intercept = mean_cs - slope * mean_c

    above = [p["index"] for p in points if p["cs_mean"] > CS_LOCAL]
    ideal_above = [p["index"] for p in points if p["concurrence"] > C_THRESHOLD]
    if above != ideal_above:
        raise SystemExit("points above CS = 1 are not the points with C > sqrt(2) - 1")

    pairs = [
        ("r_squared_vs_ideal", summary["r_squared_vs_ideal"], r_squared),
        ("slope", summary["fit_cs_on_concurrence"]["slope"], slope),
        ("intercept", summary["fit_cs_on_concurrence"]["intercept"], intercept),
        ("mean_abs_deviation", summary["deviation_from_ideal"]["mean_abs"], sum(dev) / n),
        ("max_abs_deviation", summary["deviation_from_ideal"]["max_abs"], max(dev)),
        ("largest_estimate", summary["largest_estimate"]["cs"], max(cs)),
        ("points_above_local_bound", summary["entangled_above_threshold"]["count"], len(above)),
    ]
    checks = {}
    for name, stored_value, here_value in pairs:
        if not close(stored_value, here_value):
            raise SystemExit("%s: %r here differs from the stored %r" % (name, here_value, stored_value))
        checks[name] = {"stored": stored_value, "recomputed_here": here_value}
    if summary["entangled_above_threshold"]["theta_indices"] != above:
        raise SystemExit("the stored group above CS = 1 is not the one found here")
    return checks


def draw_bounds(ax):
    ax.axhline(CS_LOCAL, color=BOUND_GREY, lw=0.9, ls=(0, (5, 3)), zorder=1)
    ax.axhline(CS_QUANTUM, color=BOUND_GREY, lw=0.9, ls=(0, (1, 2)), zorder=1)
    ax.axhline(CS_SEPARABLE, color=BOUND_GREY, lw=0.9, ls=(0, (6, 2, 1, 2)), zorder=1)


def draw_points(ax, points, key):
    """A ring for the second half of the sweep, then a dot for the first half."""
    second = [p for p in points if p["half"] == "second"]
    first = [p for p in points if p["half"] == "first"]
    ax.plot([p[key] for p in second], [p["cs_mean"] for p in second], ls="none", marker="o",
            ms=MS_SECOND, mfc="none", mec=COLOUR_SECOND, mew=MEW_SECOND, zorder=3)
    ax.plot([p[key] for p in first], [p["cs_mean"] for p in first], ls="none", marker="o",
            ms=MS_FIRST, mfc=COLOUR_FIRST, mec="none", zorder=4)


def legend_handles():
    h_first = Line2D([0], [0], ls="none", marker="o", ms=MS_FIRST, mfc=COLOUR_FIRST, mec="none")
    h_second = Line2D([0], [0], ls="none", marker="o", ms=MS_SECOND, mfc="none",
                      mec=COLOUR_SECOND, mew=MEW_SECOND)
    h_ideal = Line2D([0], [0], color=COLOUR_IDEAL, lw=1.2)
    labels = [r"simulation, $\theta \leq 45^{\circ}$", r"simulation, $\theta > 45^{\circ}$", "ideal value"]
    return [h_first, h_second, h_ideal], labels


def add_key(ax, loc, anchor):
    """The key, in a box so that its markers are not read as data points."""
    handles, labels = legend_handles()
    legend = ax.legend(
        handles, labels, loc=loc, bbox_to_anchor=anchor, bbox_transform=ax.transData,
        fontsize=SIZE_KEY, borderaxespad=0.0, borderpad=0.5, labelspacing=0.3,
        handlelength=1.6, handletextpad=0.6,
        frameon=True, fancybox=False, framealpha=1.0,
        facecolor="white", edgecolor=BOUND_GREY)
    legend.get_frame().set_linewidth(0.6)


def finish_axes(ax):
    ax.set_ylim(*Y_RANGE)
    ax.set_yticks(Y_TICKS)
    ax.set_ylabel(r"Confounding Strength $CS$")


def draw_theta(ax, points):
    """Panel a: CS against the state parameter."""
    draw_bounds(ax)
    grid = [90.0 * i / 360.0 for i in range(361)]
    ax.plot(grid, [(1.0 + math.sin(2.0 * math.radians(t))) / SQRT2 for t in grid],
            color=COLOUR_IDEAL, lw=1.2, zorder=2)
    draw_points(ax, points, "theta_deg")
    ax.set_xlim(-3.5, 93.5)
    ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_xlabel(r"state parameter $\theta$ (degrees)")
    finish_axes(ax)

    ax.text(45.0, CS_QUANTUM + 0.030, LABEL_QUANTUM,
            ha="center", va="bottom", fontsize=SIZE_NOTE, color=BOUND_GREY)
    ax.text(45.0, CS_LOCAL + 0.012, LABEL_LOCAL, ha="center", va="bottom",
            multialignment="center", linespacing=1.05, fontsize=SIZE_NOTE, color=BOUND_GREY)
    ax.text(45.0, CS_SEPARABLE - 0.014, LABEL_SEPARABLE,
            ha="center", va="top", fontsize=SIZE_NOTE, color=BOUND_GREY)
    add_key(ax, "center", (45.0, 0.855))


def draw_concurrence(ax, points):
    """Panel b: CS against the concurrence."""
    draw_bounds(ax)
    ax.plot([0.0, 1.0], [CS_SEPARABLE, CS_QUANTUM], color=COLOUR_IDEAL, lw=1.2, zorder=2)
    draw_points(ax, points, "concurrence")
    ax.set_xlim(-0.04, 1.04)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"concurrence $C$")
    finish_axes(ax)

    ax.text(0.5, CS_QUANTUM + 0.030, LABEL_QUANTUM,
            ha="center", va="bottom", fontsize=SIZE_NOTE, color=BOUND_GREY)
    ax.text(1.03, CS_LOCAL - 0.014, LABEL_LOCAL, ha="right", va="top",
            multialignment="right", linespacing=1.05, fontsize=SIZE_NOTE, color=BOUND_GREY)
    # where the ideal value crosses the local bound: a short drop line with
    # the concurrence at the crossing (it ends above the label of the lowest line)
    ax.plot([C_THRESHOLD, C_THRESHOLD], [0.80, CS_LOCAL],
            color=BOUND_GREY, lw=0.7, ls=(0, (1, 2)), zorder=1)
    ax.text(C_THRESHOLD + 0.02, 0.80, LABEL_THRESHOLD,
            ha="left", va="bottom", fontsize=SIZE_NOTE, color=BOUND_GREY)
    ax.text(1.03, CS_SEPARABLE - 0.014, LABEL_SEPARABLE,
            ha="right", va="top", fontsize=SIZE_NOTE, color=BOUND_GREY)
    add_key(ax, "upper left", (-0.01, 1.375))


def add_panel(fig, x0, width):
    """Axes with fixed margins inside the strip [x0, x0 + width] of the figure (inches)."""
    fig_w, fig_h = fig.get_size_inches()
    return fig.add_axes([
        (x0 + MARGIN_LEFT) / fig_w,
        MARGIN_BOTTOM / fig_h,
        (width - MARGIN_LEFT - MARGIN_RIGHT) / fig_w,
        (fig_h - MARGIN_BOTTOM - MARGIN_TOP) / fig_h,
    ])


def build(points, combined=False):
    """Return [(suffix, figure), ...]: two figures, or one when combined."""
    if combined:
        fig = plt.figure(figsize=(WIDTH_A + WIDTH_B, HEIGHT))
        draw_theta(add_panel(fig, 0.0, WIDTH_A), points)
        draw_concurrence(add_panel(fig, WIDTH_A, WIDTH_B), points)
        return [("", fig)]
    fig_a = plt.figure(figsize=(WIDTH_A, HEIGHT))
    draw_theta(add_panel(fig_a, 0.0, WIDTH_A), points)
    fig_b = plt.figure(figsize=(WIDTH_B, HEIGHT))
    draw_concurrence(add_panel(fig_b, 0.0, WIDTH_B), points)
    return [("_a", fig_a), ("_b", fig_b)]


def marker_sizes(points):
    """Marker radii in units of CS, to compare with the standard error."""
    units_per_inch = (Y_RANGE[1] - Y_RANGE[0]) / (HEIGHT - MARGIN_BOTTOM - MARGIN_TOP)
    radius_first = MS_FIRST / 2.0 / 72.0 * units_per_inch
    radius_second = MS_SECOND / 2.0 / 72.0 * units_per_inch
    se_max = max(p["se"] for p in points)
    return {
        "radius_dot_in_cs": radius_first,
        "radius_ring_in_cs": radius_second,
        "largest_se": se_max,
        "se_smaller_than_marker_radius": se_max < radius_first,
    }


def plotted_data(manifest, analysis, points, checks, script_path, files):
    """The plotted points, a copy of the stored summary and the identity of the input."""
    source = dict(RUN_SOURCE)
    source["analysis_sha256"] = ANALYSIS_SHA256
    source["manifest_sha256"] = MANIFEST_SHA256
    source["plan"] = manifest["plan"]
    source["run_script_sha256"] = manifest["script"]["sha256"]
    source["run_script_git_commit"] = manifest["script"]["git_commit"]
    source["run_versions"] = manifest["versions"]
    source["run_finished"] = manifest["finished"]
    return {
        "figure": "fig3_cs",
        "files": files,
        "script_sha256": sha256_file(script_path),
        "input": source,
        "lines": {
            "local_hidden_variable_bound": CS_LOCAL,
            "quantum_bound": CS_QUANTUM,
            "separable_maximum_at_these_settings": CS_SEPARABLE,
        },
        "error_bars": "none; see markers",
        "markers": marker_sizes(points),
        "points": points,
        "summary_of_run": analysis["summary"],
        "summary_checked_here": checks,
        "versions": {"python": sys.version.split()[0], "matplotlib": matplotlib.__version__},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", default=DEFAULT_RUN,
                        help="folder with manifest.json and analysis.json of the rerun of "
                             "Experiment 3 (default: ../bell_exp3/runs/exp3)")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help="output name; the extension sets the format and the panel files "
                             "get _a and _b before it (default: out/fig3_cs.pdf)")
    parser.add_argument("--combined", action="store_true",
                        help="write one file with both panels instead of two files")
    args = parser.parse_args()

    manifest, analysis, points = load_run(args.run)
    summary = analysis["summary"]
    checks = check_summary(points, summary)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    stem, ext = os.path.splitext(args.out)
    written = []
    with plt.rc_context(RC):
        for suffix, fig in build(points, combined=args.combined):
            path = stem + suffix + ext
            if ext.lower() == ".pdf":
                # no creation date, so that a rerun gives the same file
                fig.savefig(path, metadata={"CreationDate": None})
            else:
                fig.savefig(path)
            plt.close(fig)
            written.append(path)

    data = plotted_data(manifest, analysis, points, checks, os.path.abspath(__file__),
                        [os.path.basename(p) for p in written])
    data_path = stem + "_data.json"
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")

    for path in written:
        print("figure: %s" % path)
    print("data:   %s" % data_path)
    dev = summary["deviation_from_ideal"]
    fit = summary["fit_cs_on_concurrence"]
    top = summary["largest_estimate"]
    print("R^2 against the ideal value: %.7f" % summary["r_squared_vs_ideal"])
    print("fit of CS on C: slope %.6f, intercept %.6f (ideal %.6f for both)" % (
        fit["slope"], fit["intercept"], fit["ideal_both"]))
    print("deviation from the ideal value: mean %.5f, max %.5f; standard error %.5f to %.5f" % (
        dev["mean_abs"], dev["max_abs"], summary["se_cs_range"][0], summary["se_cs_range"][1]))
    print("largest estimate: %.5f at %.2f degrees (%.5f above sqrt(2))" % (
        top["cs"], top["theta_deg"], top["minus_quantum_bound"]))
    print("points above CS = 1: %d of %d; entangled states not above it: %d" % (
        summary["entangled_above_threshold"]["count"], summary["points"],
        summary["entangled_below_threshold"]["count"]))


if __name__ == "__main__":
    main()
