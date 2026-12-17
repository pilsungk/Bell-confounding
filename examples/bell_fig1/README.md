# Fig. 1: the Bell scenario and its common-cause reading

Plotting script and output for Fig. 1 of the Bell-Confounding manuscript:
the Bell scenario and its common-cause reading.

The figure is a schematic. The script reads no data, runs no simulation and
computes no result.

**Status (2026-12-15): the figure in `out/` was drawn on 2026-12-15.**

History of the figure. The figure of the first arXiv version
(`figures/fig_1_conceptual_diagram.pdf`, drawn by
`figures_and_data/Figure_1/fig_1_conceptual_diagram.py`) has the same file
name. It was replaced because of what was written in it:

- Panel (a) was titled "The Conventional View", and its correlation was
  labelled "Non-Local Correlation (Mechanism Unknown)". The reading of a
  Bell test as a test of a classical common-cause model is established
  (Sec. 3.1 of the manuscript), so panel (a) is not a view that the paper
  replaces. It now shows what is observed: correlations that violate the
  CHSH bound for suitable settings.
- Panel (b) was titled "The Causal Framework", and its caption began "Our
  proposed quantum causal framework". The manuscript restates the Bell
  scenario in the vocabulary of confounding (Sec. 2.4), so the panel is now
  titled "Common-cause reading of the same scenario". The state was
  labelled "Pre-existing Quantum Confounder", with "Shared Resource" on
  both arrows; it is now labelled "Quantum common cause", and the arrows
  carry no text.
- A dashed line between A and B carried "No Direct Causation
  (No-Signaling)". That no causal path connects the two sides is a premise
  of the reading.
  The no-signaling condition is an observable consequence of the premises
  and not the premise itself. The note is now "No causal path (premise)",
  and no line is drawn between A and B: as in a causal graph, a missing
  line is the claim, and a dashed line between two variables can be read as
  an unobserved common cause.
- The settings were not in the figure. They are now two nodes, a and b,
  each with an arrow to the outcome of its own side.

## Files

| File | Purpose |
|---|---|
| `plot_fig1.py` | draws the figure with both panels |
| `out/fig_1_conceptual_diagram.pdf` | the figure, 3.50 in by 3.59 in |

## What the figure shows

- **Panel (a), observed correlations.** The Bell state and the two outcomes
  A and B. The dashed double arrow between A and B stands for the
  correlations of the outcomes; it is not a causal arrow. Its label says
  that the CHSH bound is violated for suitable settings.
- **Panel (b), common-cause reading of the same scenario.** The state is
  the common cause of A and B (two arrows). Each outcome depends in addition
  on a local setting, a or b (white nodes, one arrow each). No line is drawn
  between A and B, and the note below names the premise.
- **Missing arrows.** No arrow leads from a setting to the state or to the
  outcome of the other side, and none connects A and B. These absences are
  the two premises of the reading: no causal path between the two sides,
  and settings that do not influence the common cause.
- **Colors.** The state has the same color in both panels, because both
  show the same scenario. Outcomes are dark gray, settings are white.

## How to read it, and what not to read into it

- The structure of panel (b) is a premise of the reading. The correlations
  do not establish it.
- A violation of the CHSH bound is a property of the four correlations of
  two settings on each side, not of a single correlation, and it needs
  suitable settings. The plural "correlations" in panel (a) stands for this.
- The figure shows neither the decision rules nor the test of the
  no-signaling condition. Those are in Sec. 4 of the manuscript.

## Commands

    python plot_fig1.py                       # out/fig_1_conceptual_diagram.pdf
    python plot_fig1.py --out out/fig1.png    # a PNG for a quick look

The script needs matplotlib and nothing else outside the standard library.
The font is DejaVu
Sans, which ships with matplotlib, so the figure does not depend on the
fonts of the machine.

A rerun gives the same PDF byte for byte with the versions of matplotlib
and fontTools of the committed output (3.11.2 and 4.67.0; the PDF carries
no creation date). With other versions the bytes can differ, because the
embedded font subset differs, and the figure is the same.

## In the manuscript

One figure with both panels, one column wide:

    \begin{figure}[htbp!]
    \centering
    \includegraphics[width=\columnwidth]{./Images/fig_1_conceptual_diagram.pdf}
    \caption{...}
    \label{fig:conceptual}
    \end{figure}

The panel titles "(a) ..." and "(b) ..." are part of the figure. At its
natural width of 3.50 in the text is 7 to 10 pt.

The caption is in the paper.
