# Experiment 4: a Pearl-style intervention on one qubit of a Bell pair (noise-free simulation)

Experiment 4 of the paper: an intervention do(A = a) on one qubit of a
Bell pair, and the check that two circuit implementations of it are the
same channel. It replaces Experiment 4 of the first arXiv version
(`src/ex3new_quantum_do_calculus.py`).

Everything here follows a criterion record fixed before any run
(`2026-12-06_2316_bell_confounding_exp4_equivalence_criterion.md`; written
in Korean and not part of this repository). The run script pins the sha256
of that record and writes into the manifest whether the file it finds
matches. In the stored run it matched. The script looks for the record in
a `docs/investigations/` folder above it, so a run made from this
repository records that the file was not found.

**Status (2026-12-08): the planned run has been made, once. Its output is
in `runs/s2`; the sha256 of the script is in its manifest. The run is not
made again and not repeated with another seed: these are the numbers of
the paper.**

## Files

| File | Purpose |
|---|---|
| `exp4_intervention_rerun.py` | the run: exact channel check, finite-shot simulation, report |
| `check_exp4_logic.py` | logic checks; makes no planned run |

## Requirements

The environment of `examples/ibm_chsh` is enough: qiskit 2.6.1,
qiskit-aer 0.18.2, numpy.

## Commands

    python check_exp4_logic.py
    python exp4_intervention_rerun.py --out runs/s2

1. `check_exp4_logic.py` must end with `23 checks passed, 0 failed`.
2. The second line is the planned run (10 trials x 10000 shots per
   condition, seed 20261206). It is made once, with the committed script,
   and was made on 2026-12-08 (see Status). The script refuses an output
   folder that is not empty, so the line cannot overwrite `runs/s2`; keep
   that folder.

`--trials`, `--shots` and `--seed` are for development checks. A value that
differs from the planned one is recorded as a deviation from the plan
and printed at the top of the output.

## Output

| File | Content |
|---|---|
| `manifest.json` | plan, values used, deviation from plan, versions, script sha256 and git state, criterion record hash |
| `manifest_private.json` | host name, command line, output path (not included in this repository) |
| `counts.json` | raw counts of every circuit, the seed of every circuit, the circuits as OpenQASM 3 |
| `analysis.json` | exact channel check, estimates and intervals, pipeline check |

The exit code is 0 when the exact channel check is within tolerance and the
pipeline check reports no problem, and 1 otherwise.

## How to read the output

- **Exact channel check.** The Choi matrices of the two gate sequences,
  project-prepare (measure A, discard the outcome, reset A, X if a = 1)
  and the direct sequence (reset A, X if a = 1), are compared with the
  replacement channel R_a(rho) = |a><a| (x) Tr_A(rho), built by a
  different route. The criterion is a Frobenius norm of at most 1e-10 for
  each of the four pairs. This, with the argument in the paper (section on
  the circuit implementation of the intervention), is the basis of the
  equivalence statement. It is an implementation check, not a result.
- **Names in the files.** The script and the stored files write `PP` (`pp`)
  for project-prepare and `RC` (`rc`) for the direct sequence. In the
  paper, "replacement channel" is the name of the channel R_a that both
  sequences implement, not of one of them.
- **Finite-shot simulation.** Auxiliary. P(B = 0 | do(A = a)) is estimated
  from all shots, with a 95% Wilson interval, the values of the single
  trials and their standard deviation. Differences are given as estimates
  with intervals. No pass/fail label is attached, and a non-significant
  test is not used as evidence of equivalence or of no-signalling.
- **Pipeline check.** Flags implementation problems only: an estimate more
  than 5 standard errors from 0.5 (0.0079 at N = 100000), any shot with
  A != B in the observation, or trials with identical counts. A flagged run
  is investigated and kept, not discarded.

## Simulator notes

Observed with qiskit 2.6.1 and qiskit-aer 0.18.2; `check_exp4_logic.py`
verifies that both still hold.

1. `qiskit.primitives.StatevectorSampler` cannot be used for this
   experiment. It rejects mid-circuit measurement. It accepts a reset but
   applies it once to the state vector before sampling, so all shots of a
   run share one collapse: on the Bell pair every run returns B = 0 for all
   shots or B = 1 for all shots instead of one half each.
2. The Aer sampler simulates these circuits shot by shot. Two runs whose
   integer seeds differ by k give almost identical counts (they differ in
   about k shots). Seeds such as s, s + 1, s + 2 for successive trials would
   therefore produce trials that are copies of each other. The run script
   gives every circuit its own seed from numpy `SeedSequence` and stops if
   two of them are closer than the shot count.
