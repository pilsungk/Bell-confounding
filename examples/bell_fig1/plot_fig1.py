#!/usr/bin/env python3
"""Fig. 1 of the Bell-Confounding revision: the Bell scenario and its
common-cause reading.

Panel (a): measurements on the two qubits of the Bell state give correlated
outcomes A and B.
Panel (b): the same scenario drawn as a common-cause structure. The state is
the common cause of A and B, each outcome depends in addition on a local
setting (a or b), and no causal path connects the two sides. No arrow leads
from a setting to the state or to the outcome of the other side, and no line
is drawn between A and B: as in a causal graph, a missing line is the claim.

The script draws a schematic. It reads no data and computes no result.

Size: 3.50 in wide (one column), like the panels of Fig. 2 and Fig. 3, so
the font sizes below are the sizes in print. The smallest text is 7 pt.

Usage (from this folder):
    python plot_fig1.py                       # out/fig_1_conceptual_diagram.pdf
    python plot_fig1.py --out out/fig1.png    # a PNG for a quick look
"""

import argparse
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patches  # noqa: E402

WIDTH_IN = 3.50          # width of the figure in inches (one column)
X_MAX = 10.0             # drawing units across the width
Y_MIN, Y_MAX = 2.05, 12.30

# Colors
C_STATE = "steelblue"
C_STATE_EDGE = "darkblue"
C_OUTCOME = "dimgray"
C_CAUSE = "darkslategray"
C_CORR = "darkred"
C_NOTE = "dimgray"

# Font sizes in points (sizes in print)
FS_NODE = 10.0
FS_STATE = 8.0
FS_SETTING = 9.0
FS_LABEL = 9.0
FS_SUB = 8.0
FS_NOTE = 7.5
FS_SMALL = 7.0
FS_PANEL = 9.0

R_STATE = 0.78
R_OUTCOME = 0.55
R_SETTING = 0.42


def edge_point(center, toward, radius, gap=0.06):
    """Point on the circle around `center` in the direction of `toward`."""
    dx = toward[0] - center[0]
    dy = toward[1] - center[1]
    d = math.hypot(dx, dy)
    k = (radius + gap) / d
    return (center[0] + k * dx, center[1] + k * dy)


def draw_node(ax, xy, radius, text, face, edge, text_color, fontsize,
              weight="bold", style="normal"):
    ax.add_patch(patches.Circle(xy, radius=radius, facecolor=face,
                                edgecolor=edge, linewidth=1.2, zorder=3))
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fontsize,
            color=text_color, fontweight=weight, fontstyle=style, zorder=4,
            linespacing=1.05)


def draw_arrow(ax, start, end, color, lw=1.2):
    ax.add_patch(patches.FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=9, color=color,
        linewidth=lw, shrinkA=0, shrinkB=0, zorder=2))


def draw_state(ax, xy):
    draw_node(ax, xy, R_STATE, r"$|\Phi^+\rangle$" + "\nstate", C_STATE,
              C_STATE_EDGE, "white", FS_STATE)


def panel_a(ax):
    """Observed correlations between the two outcomes."""
    y = 9.55
    a_xy, s_xy, b_xy = (1.6, y), (5.0, y), (8.4, y)
    draw_state(ax, s_xy)
    draw_node(ax, a_xy, R_OUTCOME, "A", C_OUTCOME, "black", "white", FS_NODE)
    draw_node(ax, b_xy, R_OUTCOME, "B", C_OUTCOME, "black", "white", FS_NODE)

    # Dashed double arrow above the state: a correlation, not a causal arrow
    start = edge_point(a_xy, (a_xy[0] + 1.0, y + 1.0), R_OUTCOME)
    end = edge_point(b_xy, (b_xy[0] - 1.0, y + 1.0), R_OUTCOME)
    ax.add_patch(patches.FancyArrowPatch(
        start, end, connectionstyle="arc3,rad=-0.33", arrowstyle="<|-|>",
        mutation_scale=9, color=C_CORR, linestyle=(0, (4, 3)), linewidth=1.2,
        shrinkA=0, shrinkB=0, zorder=2))
    ax.text(5.0, 11.86, "Bell correlations", ha="center", va="center",
            fontsize=FS_LABEL, color=C_CORR, fontweight="bold")
    ax.text(5.0, 11.40, "(CHSH violation for suitable settings)",
            ha="center", va="center", fontsize=FS_SUB, color=C_CORR,
            fontstyle="italic")
    ax.text(5.0, 8.45, "(a) Observed correlations", ha="center", va="center",
            fontsize=FS_PANEL)


def panel_b(ax):
    """The same scenario as a common-cause structure with local settings."""
    s_xy = (5.0, 6.45)
    y = 4.25
    a_xy, b_xy = (3.05, y), (6.95, y)
    sa_xy, sb_xy = (0.85, y), (9.15, y)

    ax.text(5.0, 7.57, "Quantum common cause", ha="center", va="center",
            fontsize=FS_LABEL, color=C_CAUSE, fontweight="bold")
    draw_state(ax, s_xy)
    draw_node(ax, a_xy, R_OUTCOME, "A", C_OUTCOME, "black", "white", FS_NODE)
    draw_node(ax, b_xy, R_OUTCOME, "B", C_OUTCOME, "black", "white", FS_NODE)
    draw_node(ax, sa_xy, R_SETTING, "a", "white", C_OUTCOME, "black",
              FS_SETTING, weight="normal", style="italic")
    draw_node(ax, sb_xy, R_SETTING, "b", "white", C_OUTCOME, "black",
              FS_SETTING, weight="normal", style="italic")
    ax.text(sa_xy[0], y - 0.78, "setting", ha="center", va="center",
            fontsize=FS_SMALL, color=C_NOTE, fontstyle="italic")
    ax.text(sb_xy[0], y - 0.78, "setting", ha="center", va="center",
            fontsize=FS_SMALL, color=C_NOTE, fontstyle="italic")

    # Causal arrows: common cause -> outcomes, local setting -> own outcome
    draw_arrow(ax, edge_point(s_xy, a_xy, R_STATE),
               edge_point(a_xy, s_xy, R_OUTCOME), C_CAUSE)
    draw_arrow(ax, edge_point(s_xy, b_xy, R_STATE),
               edge_point(b_xy, s_xy, R_OUTCOME), C_CAUSE)
    draw_arrow(ax, edge_point(sa_xy, a_xy, R_SETTING),
               edge_point(a_xy, sa_xy, R_OUTCOME), C_OUTCOME)
    draw_arrow(ax, edge_point(sb_xy, b_xy, R_SETTING),
               edge_point(b_xy, sb_xy, R_OUTCOME), C_OUTCOME)

    # No causal path between the two sides: a premise. As in a causal graph,
    # the absence of a path is shown by drawing no line between A and B; the
    # note only names the premise.
    ax.text(5.0, y - 0.45, "No causal path", ha="center", va="center",
            fontsize=FS_NOTE, color=C_NOTE, fontweight="bold")
    ax.text(5.0, y - 0.85, "(premise)", ha="center", va="center",
            fontsize=FS_NOTE, color=C_NOTE, fontweight="bold")

    ax.text(5.0, 2.55, "(b) Common-cause reading of the same scenario",
            ha="center", va="center", fontsize=FS_PANEL)


def make_figure():
    # DejaVu Sans ships with matplotlib, so the output does not depend on
    # the fonts installed on the machine
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    height_in = WIDTH_IN * (Y_MAX - Y_MIN) / X_MAX
    fig = plt.figure(figsize=(WIDTH_IN, height_in))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_aspect("equal")
    ax.axis("off")
    panel_a(ax)
    panel_b(ax)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="out/fig_1_conceptual_diagram.pdf",
                        help="output file (.pdf or .png)")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = make_figure()
    if out.suffix.lower() == ".pdf":
        # no creation date, so that a rerun gives the same file
        fig.savefig(out, metadata={"CreationDate": None})
    else:
        fig.savefig(out, dpi=300)
    w, h = fig.get_size_inches()
    print("written: %s (%.2f in by %.2f in)" % (out, w, h))


if __name__ == "__main__":
    main()
