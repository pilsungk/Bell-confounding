# Experiment 3: Confounding Strength for states of varying entanglement (noise-free simulation)

Experiment 3 of the paper: the Confounding
Strength CS = |S|/2 of the states
psi(theta) = cos(theta)|00> + sin(theta)|11>, measured with the fixed CHSH
settings on a noise-free simulator, for 25 values of theta.

**Status (2026-12-13): the run has been made, once. Its output is in
`runs/exp3`; the sha256 of the script is in its manifest. The run is not
made again and not repeated with another seed: these are the numbers of
the paper.**

## Why a rerun, and why without a criterion record

The first run (August 2025, see `archive/` below) stored the trial values of
S only: no counts, no fixed seeds, no versions. The rerun repeats the same
design with qiskit 2 and stores counts, seeds, versions and the hash of the
script, like the runs of Experiments 1 and 4.

Unlike those two, this experiment has no criterion record fixed before the
run, and needs none: it applies no decision rule and attaches no pass or
fail. The expected value is known in closed form,
CS(theta) = (1 + sin(2 theta))/sqrt(2), and the run only shows that the
implementation agrees with it. What guards against choosing a convenient
sample is the order of the commits in the private repository in which the
script was written: the script, with its seed, was committed and pushed
before the run; the run was made once; its output is reported as it is.

## Files

| File | Purpose |
|---|---|
| `exp3_cs_sweep_rerun.py` | the run: exact check, finite-shot simulation, estimates, summary, pipeline check |
| `runs/exp3/` | output of the run (see Output) |
| `archive/first_run_2025-08/ex2_standard_chsh_results.json` | data of the first run; read by no script (see below) |

## Requirements

qiskit 2.6.1 and numpy. qiskit-aer is not used: the circuits contain no
mid-circuit measurement and no reset, so `StatevectorSampler` is sufficient.

## Commands

    python exp3_cs_sweep_rerun.py --out runs/exp3

This is the run (25 values of theta x 4 setting pairs x 5 trials x 10000
shots, seed 20261213). It was made on 2026-12-13 (see Status). The script
refuses an output folder that is not empty, so the line cannot overwrite
`runs/exp3`; keep that folder. Running the same line into another folder
reproduces the same counts.

`--theta-points`, `--trials`, `--shots` and `--seed` are for development
checks. A value that differs from the plan is recorded as a deviation from
the plan and printed at the top of the output.

## What the script does

1. **Exact check, no sampling.** The statevector of each of the 100
   circuits, without its measurements, gives the correlator of that circuit.
   Each correlator must equal its closed form (1/sqrt(2), 1/sqrt(2),
   sin(2 theta)/sqrt(2), -sin(2 theta)/sqrt(2) for the four setting pairs)
   and S must equal sqrt(2)(1 + sin(2 theta)), all within 1e-10.
2. **Finite-shot simulation.** One `StatevectorSampler` with its own
   generator for each of the 500 runs; the seeds are independent children of
   the base seed (numpy `SeedSequence`). A run whose counts do not hold the
   requested number of shots in the four expected keys stops the script.
3. **Estimates.** For every theta: S and CS per trial and pooled over the
   trials, the mean of CS over the trials, the standard error of CS from the
   pooled counts (the four correlators are independent, each with variance
   (1 - E^2)/N), the deviation from the ideal value and its ratio to the
   standard error.
4. **Summary.** The numbers that the manuscript quotes (see Result).
5. **Pipeline check.** It flags an exact check outside the tolerance, a
   mean further than 5 standard errors from its ideal value, and a circuit
   whose trials all returned the same counts. It flags implementation
   problems only and is not a criterion for the experiment.

## Output

| File | Content |
|---|---|
| `manifest.json` | plan, values used, deviation from plan, settings, simulator, versions, script sha256 and git state |
| `counts.json` | the counts of all 500 runs (key order `ba`), the seed of every run, the 100 circuits as OpenQASM 3 |
| `analysis.json` | exact check, the 25 points, the summary, the pipeline check, the sha256 of the manifest |

## Result of the run

Versions: Python 3.12.3, qiskit 2.6.1, numpy 2.5.3. No deviation from the
plan. Exact check: largest difference 9e-16 for S and 3e-16 for a
correlator. Pipeline check: no problems.

- Standard error of a mean of CS: 0.0032 to 0.0039.
- Deviation of the means from the ideal value: mean 0.0029, largest 0.0094
  (at 11.25 degrees, 2.5 standard errors). Three of the 25 means lie more
  than 2 standard errors from the ideal value: 11.25 degrees (-2.49),
  33.75 degrees (+2.03) and 90 degrees (-2.05).
- R^2 of the means against the ideal value: 0.99975. Straight-line fit of
  CS on the concurrence C: slope 0.7107, intercept 0.7049 (ideal value of
  both: 1/sqrt(2) = 0.7071).
- Product states at the two ends: 0.7084 (theta = 0) and 0.6992
  (theta = 90 degrees); ideal 0.7071.
- Largest estimate: 1.4161 at 45 degrees, 0.0019 above sqrt(2), which is
  0.6 standard errors. It is not a violation of the quantum bound.
- Of the 23 points with C > 0, all lie above 1/sqrt(2) (smallest 0.798).
  The 17 points with C > sqrt(2) - 1 (theta from 15 to 75 degrees) lie above
  CS = 1 (smallest 1.062); the other 6 lie below it (largest 0.981).
- A state at theta and the state at 90 degrees - theta have the same
  concurrence. The largest difference of CS within the 12 pairs is 0.013.

These numbers are what the sample gave. They are not adjusted, and the run
is not repeated to obtain a sample that lies closer to the ideal values.

Fig. 3 of the manuscript is drawn from `runs/exp3` by
`../bell_fig3/plot_fig3.py`.

## What the numbers do and do not say

- The relation between CS and C holds for this family of states and these
  fixed settings only. The run shows that the implementation agrees with a
  relation known in closed form; it does not establish a new relation.
- CS at fixed settings is not a measure of entanglement. The states with
  0 < C <= sqrt(2) - 1 are entangled and have CS <= 1 here; with settings
  chosen for each state, every entangled pure state of two qubits violates
  the CHSH inequality.
- No pass/fail value for the experiment is produced.

## archive/first_run_2025-08

`ex2_standard_chsh_results.json` is the output of the first run of this
experiment, made on 2025-08-10 with qiskit 1.4.3 and `AerSimulator()`
without a fixed seed. It holds the five trial values of S for every theta
and no counts. It is a byte-for-byte copy of
`figures_and_data/Experiment_3/ex2_standard_chsh_results.json` of this
repository (sha256
`8cb21f35b61db6e6b9766c28c53adb056cd4b66e1e7b4cc4983e9e0f46478ac0`).

The file name is the original one. The scripts of the first arXiv version
(`src/`) number the experiments from 0, so `ex2` is the experiment that the
paper calls
Experiment 3 (`ex0` is Experiment 1, `ex1` Experiment 2, `ex3`
Experiment 4).

No script of this folder reads this file. It is kept because the numbers
of the first arXiv version come from it. The numbers of that run were
close to those of the rerun (R^2 0.99984, largest deviation 0.0057,
largest estimate 1.4172); the paper now quotes the rerun only.
