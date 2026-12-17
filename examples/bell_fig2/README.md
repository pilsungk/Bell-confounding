# Fig. 2: CHSH value of the Bell state and of four separable reference states

Plotting script and output for Fig. 2 of the Bell-Confounding manuscript:
the CHSH value S of the Bell state phi_plus and of four separable reference
states, from the ideal simulation and from the five sessions on IBM
hardware.

The script reads stored results only. Its inputs are the `analysis.json`
files under `../ibm_chsh/runs/` (`check_ideal`, `A1`, `A2`, `A3`,
`B1`, `A1_repeat`). It computes nothing new and writes nothing into that
folder.

**Status (2026-12-09): the figure has been drawn, and its output is in
`out/`. The numbers of the figure are the stored ones.**

## Files

| File | Purpose |
|---|---|
| `plot_fig2.py` | draws the two panels and writes the plotted numbers |
| `out/fig2_chsh_a.pdf` | panel a: S by prepared state |
| `out/fig2_chsh_b.pdf` | panel b: the Bell state, session by session |
| `out/fig2_chsh_data.json` | the plotted numbers, the sha256 of every input and of the script, library versions |

## What the figure shows

- **Panel a.** For the Bell state, the three product states and the mixture
  of |00> and |11>: the ideal value (black bar), the ideal simulation (grey
  open circle) and the five IBM sessions (coloured markers). The dashed line
  is the bound of local hidden-variable models, S = 2, and the dotted line
  is the quantum bound, S = 2 sqrt(2).
- **Panel b.** The Bell state on hardware: S of every round, from left to
  right in order of execution (small dots), and the session value with its
  interval. The vertical axis runs from the local bound to just above the
  quantum bound, so both bounds are seen in both panels.
- **Interval.** The 95% round bootstrap interval of S, as the frozen analysis
  stored it (10,000 resamples of rounds). It is the interval of judgment J1.
- **Colour and marker.** One hue per device (blue: ibm_boston, vermillion:
  ibm_kingston), one marker per session; only the primary session has a
  filled marker.
- **Sizes.** Primary session: 15 rounds of 2,000 shots per setting.
  Replication sessions: 10 rounds of 1,000 shots. Ideal simulation: 15 rounds
  of 2,000 shots.

Not in the figure: the positive control of the gate, which is not a state
for a CHSH comparison.

## How to read it, and what not to read into it

- The two lines are bounds of a model class. They are not values of
  "classical confounding" or "quantum confounding".
- The mixture of |00> and |11> is a separable state. It is not an
  experimental estimate of the local bound.
- Differences between sessions are not interpreted (fixed in the run plan).
  Panel b does not start at the lowest data value for this reason: a closer
  view would enlarge those differences and would hide S = 2.
- In panel a the intervals are smaller than the markers. In panel b the
  interval of the primary session is hidden by its marker; the numbers are
  in `out/fig2_chsh_data.json` and in the session table of the paper.

## Commands

    python plot_fig2.py                  # out/fig2_chsh_a.pdf, out/fig2_chsh_b.pdf, out/fig2_chsh_data.json
    python plot_fig2.py --combined       # one file with both panels, for a quick look
    python plot_fig2.py --b-range data   # panel b enlarged to the plotted values only
    python plot_fig2.py --out out/fig2_chsh.png

The script needs matplotlib and nothing else outside the standard library.

The script stops when an input is missing, when an analysis was not made
with the scripts of its run, or when a hardware session is not a completed,
usable session.

A rerun gives the same three files byte for byte with the versions of
matplotlib and fontTools of the committed output (3.11.2 and 4.67.0; the
PDF carries no creation date). With other versions the bytes of the PDF
files can differ, because the embedded font subset differs, and the
figure is the same.

`--b-range` has three values: `bounds` (default, the committed panel b),
`data` (the plotted values only; the intervals are then clearly visible, and
S = 2 is outside the panel) and `same` (the range of panel a; the intervals
then disappear behind the markers). The value used is written into the data
file.

## In the manuscript

The panels carry no letters; the subfigure labels of the manuscript supply
them. Both files are 3.50 in by 2.78 in with the same margins, so the two
axes have the same size and line up. With the `subfig` package:

    \begin{figure*}[!t]
    \centering
    \subfloat[]{\includegraphics{fig2_chsh_a.pdf}\label{fig:chsh-states}}
    \hfil
    \subfloat[]{\includegraphics{fig2_chsh_b.pdf}\label{fig:chsh-sessions}}
    \caption{...}
    \label{fig:chsh}
    \end{figure*}

At their natural size the two panels are 7.00 in wide together and the text
in them is 7 to 9 pt. If they must be scaled, give both the same width.

The caption is in the paper.
