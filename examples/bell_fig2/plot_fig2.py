#!/usr/bin/env python3
"""Fig. 2 of the Bell-Confounding revision: CHSH value S by prepared state.

Two panels, written as two files without panel letters. The letters come from
the subfigure labels of the manuscript.

Panel a (file *_a): ideal values, the ideal simulation and the five IBM
sessions for the Bell state and the four separable reference states, with the
bound of local hidden-variable models (S = 2) and the quantum bound
(S = 2 sqrt(2)) drawn as lines.
Panel b (file *_b): the Bell state on hardware, session by session: S of
every round (in order of execution) and the session value with its 95%
interval. Its vertical axis runs from the local bound to just above the
quantum bound, so both bounds are seen in both panels (see --b-range).

Both files have the same size (3.50 in by 2.78 in) and the same margins
around the axes, so the two axes have the same size and line up when the
files are set side by side (7.00 in together at their natural size).

The script reads the stored analysis.json files and computes nothing new:
S, the round-bootstrap 95% interval and the per-round values are taken as the
frozen analysis wrote them. Next to the figure it writes a JSON file with the
plotted numbers and the sha256 of every input, so that the figure can be
compared with the records.

The positive control of the gate is not a state of this figure and is left
out. Differences between sessions are not interpreted.

Usage (from this folder):
    python plot_fig2.py                 # out/fig2_chsh_a.pdf, out/fig2_chsh_b.pdf
    python plot_fig2.py --out out/fig2_chsh.png
    python plot_fig2.py --combined      # one file with both panels, for a quick look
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
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RUNS = os.path.normpath(os.path.join(HERE, "..", "ibm_chsh", "runs"))
DEFAULT_OUT = os.path.join(HERE, "out", "fig2_chsh.pdf")

# Run folders. The order of SESSIONS is the order of execution.
IDEAL_RUN = "check_ideal"
SESSIONS = [
    # run folder, word under the tick in panel b, marker, filled face
    ("A1", "primary", "o", True),
    ("A2", "pair 2", "s", False),
    ("A3", "pair 3", "^", False),
    ("B1", "device 2", "D", False),
    ("A1_repeat", "day 2", "v", False),
]

# States of panel a: key in analysis.json and the two lines of the tick label.
STATES = [
    ("phi_plus", "Bell\n" + r"$|\Phi^{+}\rangle$"),
    ("prod_00", "product\n" + r"$|00\rangle$"),
    ("prod_11", "product\n" + r"$|11\rangle$"),
    ("prod_0plus", "product\n" + r"$|0{+}\rangle$"),
    ("mix_00_11", "mixture of\n" + r"$|00\rangle$, $|11\rangle$"),
]

S_LOCAL = 2.0
S_QUANTUM = 2.0 * math.sqrt(2.0)

# The same words for the two bounds in both panels.
LABEL_LOCAL = r"local hidden-variable bound, $S = 2$"
LABEL_QUANTUM = r"quantum bound, $S = 2\sqrt{2}$"

# Vertical range and ticks of panel a.
Y_RANGE_A = (-0.2, 3.05)
Y_TICKS_A = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

# Colours: one hue per device (blue and vermillion of the Okabe-Ito set).
DEVICE_COLOURS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
GREY = "#666666"
BOUND_GREY = "#444444"

# Text sizes in points: axis labels, legend and notes, tick labels.
SIZE_BASE, SIZE_NOTE, SIZE_TICK = 9, 8, 7

# Sizes in inches. Both panels share the size and the margins, so the axes of
# the two files are equal and line up side by side.
WIDTH_A, WIDTH_B, HEIGHT = 3.50, 3.50, 2.78
MARGIN_LEFT, MARGIN_RIGHT, MARGIN_BOTTOM, MARGIN_TOP = 0.52, 0.06, 0.68, 0.08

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


def load_analysis(runs_dir, run, expect_mode):
    """Read one analysis.json and refuse anything that is not a clean result."""
    path = os.path.join(runs_dir, run, "analysis.json")
    if not os.path.isfile(path):
        raise SystemExit("missing input: %s" % path)
    with open(path, "r", encoding="utf-8") as f:
        a = json.load(f)
    if a.get("mode") != expect_mode:
        raise SystemExit("%s: mode is %r, expected %r" % (run, a.get("mode"), expect_mode))
    if a.get("analysis_scripts_match_run_manifest") is not True:
        raise SystemExit("%s: analysis scripts do not match the run manifest" % run)
    if expect_mode == "ibm":
        session = a.get("session", {})
        if session.get("status") != "COMPLETED" or not session.get("judgments_usable"):
            raise SystemExit("%s: session is not a completed, usable session" % run)
    for key, _ in STATES:
        if key not in a["states"]:
            raise SystemExit("%s: state %s is missing" % (run, key))
    a["_sha256"] = sha256_file(path)
    return a


def collect(runs_dir):
    """Gather the plotted numbers from the stored analyses."""
    ideal = load_analysis(runs_dir, IDEAL_RUN, "ideal")
    sessions = []
    device_colour = {}
    for run, word, marker, filled in SESSIONS:
        a = load_analysis(runs_dir, run, "ibm")
        backend = a["backend"]
        if backend not in device_colour:
            device_colour[backend] = DEVICE_COLOURS[len(device_colour) % len(DEVICE_COLOURS)]
        sessions.append({
            "run": run,
            "word": word,
            "marker": marker,
            "filled": filled,
            "colour": device_colour[backend],
            "backend": backend,
            "pair": [int(q) for q in a["pair"]],
            "role": a["role"],
            "kind": a["kind"],
            "rounds": int(a["rounds_used"]),
            "analysis": a,
        })
    return ideal, sessions


def state_numbers(analysis, key):
    s = analysis["states"][key]
    return {
        "S": float(s["S"]),
        "ci95_bootstrap": [float(v) for v in s["S_ci95_bootstrap"]],
        "S_theory": float(s["S_theory"]),
    }


def interval_bars(num):
    """Lower and upper lengths of the 95% interval around S, for errorbar()."""
    return [[num["S"] - num["ci95_bootstrap"][0]], [num["ci95_bootstrap"][1] - num["S"]]]


def draw_states(ax, ideal, sessions):
    """Panel a: every prepared state, with the two bounds as lines."""
    n_sess = len(sessions)
    step = 0.13
    offsets = [(i - (n_sess - 1) / 2.0) * step + 0.07 for i in range(n_sess)]
    x_ideal_sim = -(n_sess - 1) / 2.0 * step - 0.07

    ax.axhline(S_LOCAL, color=BOUND_GREY, lw=0.9, ls=(0, (5, 3)), zorder=1)
    ax.axhline(S_QUANTUM, color=BOUND_GREY, lw=0.9, ls=(0, (1, 2)), zorder=1)

    for i, (key, _) in enumerate(STATES):
        theory = float(ideal["states"][key]["S_theory"])
        ax.hlines(theory, i - 0.44, i + 0.44, color="black", lw=1.0, zorder=2)
        sim = state_numbers(ideal, key)
        ax.errorbar(
            i + x_ideal_sim, sim["S"], yerr=interval_bars(sim),
            fmt="o", ms=3.6, mfc="white", mec=GREY, mew=0.9,
            ecolor=GREY, elinewidth=0.8, capsize=0, zorder=3)
        for sess, dx in zip(sessions, offsets):
            num = state_numbers(sess["analysis"], key)
            ax.errorbar(
                i + dx, num["S"], yerr=interval_bars(num),
                fmt=sess["marker"], ms=4.2,
                mfc=sess["colour"] if sess["filled"] else "white",
                mec=sess["colour"], mew=0.9,
                ecolor=sess["colour"], elinewidth=0.8, capsize=0, zorder=4)

    ax.set_xticks(range(len(STATES)))
    ax.set_xticklabels([label for _, label in STATES])
    ax.set_xlim(-0.6, len(STATES) - 0.4)
    ax.set_ylim(*Y_RANGE_A)
    ax.set_yticks(Y_TICKS_A)
    ax.set_ylabel(r"CHSH value $S$")
    ax.set_xlabel("prepared state")
    ax.tick_params(axis="x", length=0)

    x_right = len(STATES) - 0.45
    ax.text(x_right, S_LOCAL + 0.05, LABEL_LOCAL,
            ha="right", va="bottom", fontsize=SIZE_NOTE, color=BOUND_GREY)
    ax.text(x_right, S_QUANTUM - 0.06, LABEL_QUANTUM,
            ha="right", va="top", fontsize=SIZE_NOTE, color=BOUND_GREY)

    h_theory = Line2D([0], [0], color="black", lw=1.0)
    h_sim = Line2D([0], [0], ls="none", marker="o", ms=3.6, mfc="white", mec=GREY, mew=0.9)
    h_sess = tuple(
        Line2D([0], [0], ls="none", marker=s["marker"], ms=4.2,
               mfc=s["colour"] if s["filled"] else "white", mec=s["colour"], mew=0.9)
        for s in sessions)
    # A box around the key, so that its markers are not read as data points.
    legend = ax.legend(
        [h_theory, h_sim, h_sess],
        ["ideal value", "ideal simulation", "IBM sessions"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
        loc="lower left", bbox_to_anchor=(0.025, 0.035), handlelength=3.4,
        borderaxespad=0.0, borderpad=0.5, labelspacing=0.35,
        frameon=True, fancybox=False, framealpha=1.0,
        facecolor="white", edgecolor=BOUND_GREY)
    legend.get_frame().set_linewidth(0.6)


def draw_sessions(ax, sessions, b_range="bounds"):
    """Panel b: the Bell state on hardware, session by session.

    b_range sets the vertical range: "bounds" runs from the local bound to
    just above the quantum bound, "data" encloses the plotted values only,
    and "same" repeats the range of panel a.
    """
    n_sess = len(sessions)
    # A wider gap after the primary session: it has more rounds and shots.
    xs = [0.0] + [1.25 + i for i in range(n_sess - 1)]
    ax.axhline(S_QUANTUM, color=BOUND_GREY, lw=0.9, ls=(0, (1, 2)), zorder=1)
    lows, highs = [], []
    for sess, x in zip(sessions, xs):
        st = sess["analysis"]["states"]["phi_plus"]
        per_round = [float(v) for v in st["S_per_round"]]
        n = len(per_round)
        # rounds from left to right in order of execution
        rx = [x - 0.30 + 0.42 * k / max(n - 1, 1) for k in range(n)]
        ax.plot(rx, per_round, ls="none", marker="o", ms=2.4,
                mfc=sess["colour"], mec="none", alpha=0.6, zorder=2)
        num = state_numbers(sess["analysis"], "phi_plus")
        ax.errorbar(
            x + 0.30, num["S"], yerr=interval_bars(num),
            fmt=sess["marker"], ms=5.0,
            mfc=sess["colour"] if sess["filled"] else "white",
            mec=sess["colour"], mew=1.0,
            ecolor=sess["colour"], elinewidth=1.0, capsize=2.0, capthick=1.0, zorder=4)
        lows.append(min(per_round + [num["ci95_bootstrap"][0]]))
        highs.append(max(per_round + [num["ci95_bootstrap"][1]]))

    labels = []
    for sess in sessions:
        device = sess["backend"].replace("ibm_", "")
        labels.append("%s\n%d-%d\n%s" % (device, sess["pair"][0], sess["pair"][1], sess["word"]))
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    if b_range == "same":
        y_lo, y_hi = Y_RANGE_A
        ax.set_yticks(Y_TICKS_A)
    elif b_range == "bounds":
        y_lo, y_hi = 1.94, 2.97
        ax.set_yticks([2.0, 2.2, 2.4, 2.6, 2.8])
    else:
        lo = min(lows)
        hi = max(max(highs), S_QUANTUM)
        y_lo, y_hi = lo - 0.06 * (hi - lo), hi + 0.13 * (hi - lo)
    ax.set_ylim(y_lo, y_hi)
    ax.set_ylabel(r"CHSH value $S$, Bell state")
    ax.set_xlabel("device, qubits, session")
    ax.tick_params(axis="x", length=0)
    gap = 0.015 * (y_hi - y_lo)
    x_right = xs[-1] + 0.55
    # above the line and above the highest round, so that it covers no point
    ax.text(x_right, max(S_QUANTUM, max(highs)) + gap, LABEL_QUANTUM,
            ha="right", va="bottom", fontsize=SIZE_NOTE, color=BOUND_GREY)
    if y_lo < S_LOCAL:
        ax.axhline(S_LOCAL, color=BOUND_GREY, lw=0.9, ls=(0, (5, 3)), zorder=1)
        ax.text(x_right, S_LOCAL + gap, LABEL_LOCAL,
                ha="right", va="bottom", fontsize=SIZE_NOTE, color=BOUND_GREY)


def add_panel(fig, x0, width):
    """Axes with fixed margins inside the strip [x0, x0 + width] of the figure (inches)."""
    fig_w, fig_h = fig.get_size_inches()
    return fig.add_axes([
        (x0 + MARGIN_LEFT) / fig_w,
        MARGIN_BOTTOM / fig_h,
        (width - MARGIN_LEFT - MARGIN_RIGHT) / fig_w,
        (fig_h - MARGIN_BOTTOM - MARGIN_TOP) / fig_h,
    ])


def build(ideal, sessions, combined=False, b_range="bounds"):
    """Return [(suffix, figure), ...]: two figures, or one when combined."""
    if combined:
        fig = plt.figure(figsize=(WIDTH_A + WIDTH_B, HEIGHT))
        draw_states(add_panel(fig, 0.0, WIDTH_A), ideal, sessions)
        draw_sessions(add_panel(fig, WIDTH_A, WIDTH_B), sessions, b_range)
        return [("", fig)]
    fig_a = plt.figure(figsize=(WIDTH_A, HEIGHT))
    draw_states(add_panel(fig_a, 0.0, WIDTH_A), ideal, sessions)
    fig_b = plt.figure(figsize=(WIDTH_B, HEIGHT))
    draw_sessions(add_panel(fig_b, 0.0, WIDTH_B), sessions, b_range)
    return [("_a", fig_a), ("_b", fig_b)]


def plotted_data(ideal, sessions, script_path, files, b_range):
    """The numbers of the figure and the identity of its inputs."""
    inputs = [{
        "run": IDEAL_RUN,
        "file": "%s/analysis.json" % IDEAL_RUN,
        "sha256": ideal["_sha256"],
        "manifest_sha256": ideal.get("manifest_sha256"),
    }]
    panel_a = {}
    for key, _ in STATES:
        panel_a[key] = {
            "S_theory": float(ideal["states"][key]["S_theory"]),
            "ideal_simulation": {k: v for k, v in state_numbers(ideal, key).items() if k != "S_theory"},
            "sessions": {},
        }
    panel_b = {}
    for sess in sessions:
        a = sess["analysis"]
        inputs.append({
            "run": sess["run"],
            "file": "%s/analysis.json" % sess["run"],
            "sha256": a["_sha256"],
            "manifest_sha256": a.get("manifest_sha256"),
        })
        for key, _ in STATES:
            num = state_numbers(a, key)
            panel_a[key]["sessions"][sess["run"]] = {"S": num["S"], "ci95_bootstrap": num["ci95_bootstrap"]}
        st = a["states"]["phi_plus"]
        panel_b[sess["run"]] = {
            "backend": sess["backend"],
            "pair": sess["pair"],
            "role": sess["role"],
            "kind": sess["kind"],
            "rounds": sess["rounds"],
            "shots_per_setting_per_round": int(st["shots_per_setting_per_round"]),
            "S": float(st["S"]),
            "ci95_bootstrap": [float(v) for v in st["S_ci95_bootstrap"]],
            "S_per_round": [float(v) for v in st["S_per_round"]],
        }
    return {
        "figure": "fig2_chsh",
        "files": files,
        "panel_b_range": b_range,
        "script_sha256": sha256_file(script_path),
        "interval": "95% round bootstrap interval of S, as stored by the analysis",
        "bounds": {"local_hidden_variable": S_LOCAL, "quantum": S_QUANTUM},
        "inputs": inputs,
        "panel_a": panel_a,
        "panel_b": panel_b,
        "versions": {"python": sys.version.split()[0], "matplotlib": matplotlib.__version__},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", default=DEFAULT_RUNS,
                        help="folder that holds the run folders (default: ../ibm_chsh/runs)")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help="output name; the extension sets the format and the panel files "
                             "get _a and _b before it (default: out/fig2_chsh.pdf)")
    parser.add_argument("--combined", action="store_true",
                        help="write one file with both panels instead of two files")
    parser.add_argument("--b-range", choices=["bounds", "data", "same"], default="bounds",
                        help="vertical range of panel b: from the local bound to just above the "
                             "quantum bound (default), the plotted values only, or the range of panel a")
    args = parser.parse_args()

    ideal, sessions = collect(args.runs)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    stem, ext = os.path.splitext(args.out)
    written = []
    with plt.rc_context(RC):
        for suffix, fig in build(ideal, sessions, combined=args.combined, b_range=args.b_range):
            path = stem + suffix + ext
            if ext.lower() == ".pdf":
                # no creation date, so that a rerun gives the same file
                fig.savefig(path, metadata={"CreationDate": None})
            else:
                fig.savefig(path)
            plt.close(fig)
            written.append(path)

    data = plotted_data(ideal, sessions, os.path.abspath(__file__),
                        [os.path.basename(p) for p in written], args.b_range)
    data_path = stem + "_data.json"
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")

    for path in written:
        print("figure: %s" % path)
    print("data:   %s" % data_path)
    print("%-10s %-13s %-10s %7s  %s" % ("run", "device", "qubits", "S", "95% interval (Bell state)"))
    for sess in sessions:
        b = data["panel_b"][sess["run"]]
        print("%-10s %-13s %-10s %7.4f  [%.4f, %.4f]" % (
            sess["run"], b["backend"], "%d-%d" % tuple(b["pair"]), b["S"],
            b["ci95_bootstrap"][0], b["ci95_bootstrap"][1]))


if __name__ == "__main__":
    main()
