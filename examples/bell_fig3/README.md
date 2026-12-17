# Fig. 3: Confounding Strength against the state parameter and the concurrence

Plotting script and output for Fig. 3 of the Bell-Confounding manuscript:
the Confounding Strength CS = |S|/2 of the states
psi(theta) = cos(theta)|00> + sin(theta)|11>, measured with the fixed CHSH
settings, against the state parameter theta and against the concurrence
C = sin(2 theta).

The script runs no simulation and computes no result. It reads the output of
the rerun of Experiment 3 in `../bell_exp3/runs/exp3` and plots the means
stored there.

**Status (2026-12-13): the figure in `out/` shows the rerun of Experiment 3
that was made once on 2026-12-13 (seed 20261213). The sha256 of the script
and of the two input files are in
`out/fig3_cs_data.json`.**

History of the figure. The figure of the first arXiv version
(`figures/fig_3_ex2new_confounding_quantification.pdf`) was replaced because
of what
was written in it, not because of its numbers: the points were labelled
"Experimental Data" although they come from a simulation, panel (b) carried
the title "Money Plot" and a p-value of a correlation, and the bound at
CS = 1 was called the "classical bound". A first new version was drawn
from the stored data of the first run of August 2025,
which hold the trial values of S only, without counts, fixed seeds or
versions. Experiment 3 was then run again with the same design, and this
version shows that run. The layout of the figure did not change. The data of
the first run are in
`figures_and_data/Experiment_3/ex2_standard_chsh_results.json`; a copy is in
`../bell_exp3/archive/first_run_2025-08/`, and no script of this folder
reads it.

## Input

`../bell_exp3/runs/exp3/manifest.json` and `analysis.json`, the output of
`../bell_exp3/exp3_cs_sweep_rerun.py`:

- noise-free simulation with `StatevectorSampler` (qiskit 2.6.1), 25 equally
  spaced values of theta in [0, pi/2], 5 trials of 10,000 shots per setting
  pair at each value, settings a = 0, a' = pi/4, b = pi/8, b' = -pi/8;
- seed 20261213, one independent seed for each of the 500 runs; the counts
  of every run are stored in `counts.json` of that folder;
- sha256 of `analysis.json`:
  `d9a2b7ff4a323287fbc010fbe996571b039596df2e9cd9eef81ff5f309bc00a6`;
- sha256 of `manifest.json`:
  `7454df39b3356f457a661ba693043b9ab0f91570828aecba2aa4acce024bb32f`.

The script stops when one of the two files has another sha256, when the
manifest does not show a completed run with the plan above and no deviation,
or when the run reports a problem in its own checks.

## Files

| File | Purpose |
|---|---|
| `plot_fig3.py` | draws the two panels and writes the plotted points with a copy of the summary of the run |
| `out/fig3_cs_a.pdf` | panel a: CS against theta |
| `out/fig3_cs_b.pdf` | panel b: CS against the concurrence |
| `out/fig3_cs_data.json` | the plotted points, the summary of the run, the sha256 of the inputs and of the script, library versions |

## Where the numbers come from

The numbers that the results text of the manuscript quotes are those of the
`summary` block of `analysis.json`; `out/fig3_cs_data.json` holds a copy
under `summary_of_run`. They are computed by the run script from the stored
counts:

- the mean of CS over the five trials at every theta (the plotted points)
  and its standard error from the pooled counts, 0.0032 to 0.0039;
- the deviation of these means from the ideal value
  (1 + sin(2 theta))/sqrt(2): mean 0.0029, largest 0.0094 (at 11.25 degrees,
  2.5 standard errors). Three of the 25 means lie more than 2 standard
  errors from the ideal value (11.25, 33.75 and 90 degrees);
- R^2 of the means against the ideal value (0.99975) and the straight-line
  fit of CS on C (slope 0.7107, intercept 0.7049; the ideal value of both is
  1/sqrt(2) = 0.7071);
- counts: 17 of the 25 points lie above CS = 1 (theta from 15 to 75
  degrees, smallest 1.062); the other 6 points with C > 0 lie below it
  (largest 0.981); all 23 points with C > 0 lie above 1/sqrt(2) (smallest
  0.798).

The plotting script recomputes R^2, the fit, the mean and the largest
deviation, the largest estimate and the number of points above CS = 1 from
the plotted points and stops when one of them differs from the stored
value.

The run was made once with a seed committed before the run. Its numbers are
used as they are; the run is not repeated with another seed.

## What the figure shows

- **Markers.** The mean of CS over 5 trials. A dot for theta <= 45 degrees,
  a ring for theta > 45 degrees, in both panels.
- **Solid line.** The ideal value: (1 + sin(2 theta))/sqrt(2) in panel a,
  (1 + C)/sqrt(2) in panel b.
- **Three horizontal lines, the same in both panels.** Dashed: the bound of
  local hidden-variable models, CS = 1. Dotted: the quantum bound,
  CS = sqrt(2). Dash-dotted: the largest value that a separable state
  reaches with these settings, CS = 1/sqrt(2).
- **Panel b.** The state at theta and the state at 90 degrees - theta are
  different states with the same concurrence, so a dot and a ring fall on
  the same place up to the sampling error (12 pairs and the single point at
  45 degrees: 13 values of C). The largest difference within a pair is
  0.013, at C = 0.383, where the dot sits on the edge of the ring. The short
  vertical line marks C = sqrt(2) - 1 = 0.414, where the ideal value crosses
  CS = 1.
- **Key.** In a box in both panels, so that its markers are not read as
  data points. Its text has the size of the tick labels (7 pt).
- **No error bars.** The standard error (0.0032 to 0.0039) is smaller than
  the radius of the dot (0.010 in units of CS); the comparison is written
  into the data file.
- **No fitted line.** The fitted line differs from the ideal one by at most
  0.0022 in CS over the range of C, less than the width of the drawn line
  (0.007). The fit is reported as numbers.

## How to read it, and what not to read into it

- The relation between CS and C is known in closed form for this family of
  states and these settings. The figure shows that the implementation agrees
  with it. It does not establish a new relation.
- CS at fixed settings is not a measure of entanglement. The states with
  0 < C <= sqrt(2) - 1 are entangled and lie below CS = 1. With settings
  chosen for each state, every entangled pure state of two qubits violates
  the CHSH inequality.
- The dash-dotted line belongs to these settings: here S = sqrt(2) (E_ZZ +
  E_XX), and the sum E_ZZ + E_XX is at most 1 for separable states. With
  other settings a product state reaches S = 2.
- The largest estimate (1.4161 at 45 degrees) lies 0.0019 above sqrt(2).
  This is 0.6 standard errors and is not a violation of the quantum bound.
- The relation is linear with a nonzero intercept: CS is not proportional
  to C.

## Commands

    python plot_fig3.py                  # out/fig3_cs_a.pdf, out/fig3_cs_b.pdf, out/fig3_cs_data.json
    python plot_fig3.py --combined       # one file with both panels, for a quick look
    python plot_fig3.py --out out/fig3_cs.png

The script needs matplotlib and nothing else outside the standard library.

A rerun gives the same three files byte for byte with the versions of
matplotlib and fontTools of the committed output (3.11.2 and 4.67.0; the
PDF carries no creation date). With other versions the bytes of the PDF
files can differ, because the embedded font subset differs, and the
figure is the same.

## In the manuscript

The panels carry no letters; the subfigure labels of the manuscript supply
them. Both files are 3.50 in by 2.60 in with the same margins, so the two
axes have the same size and line up. With the `subfig` package:

    \begin{figure*}[!t]
    \centering
    \subfloat[]{\includegraphics[width=0.495\textwidth]{fig3_cs_a.pdf}\label{fig:cs-vs-theta}}%
    \hfill
    \subfloat[]{\includegraphics[width=0.495\textwidth]{fig3_cs_b.pdf}\label{fig:cs-vs-c}}
    \caption{...}
    \label{fig:quantification}
    \end{figure*}

At their natural size the two panels are 7.00 in wide together and the text
in them is 7 to 9 pt. If they must be scaled, give both the same width.

The caption of the paper states the standard error of a mean from the
counts, 0.003 to 0.004.
