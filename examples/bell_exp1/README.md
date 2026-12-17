# Experiment 1: confounder conditions for the Bell state (noise-free simulation)

Experiment 1 of the paper: the Bell state phi_plus and four separable
baseline states, measured in the Z and X bases on a noise-free simulator.
It replaces Experiment 1 of the first arXiv version
(`src/ex0_framework_validation.py`).

Everything here follows a criterion record fixed before any run
(`2026-12-08_1134_bell_confounding_exp1_rerun_criterion.md`; written in
Korean and not part of this repository). The run script pins the sha256 of
that record and writes into the manifest whether the file it finds
matches. In the stored run it matched. The script looks for the record in
a `docs/investigations/` folder above it, so a run made from this
repository records that the file was not found.

**Status (2026-12-08): the planned run has been made, once. Its output is
in `runs/s1_exp1`; the sha256 of the script is in its manifest. The run is
not made again and not repeated with another seed: these are the numbers
of the paper. Two auxiliary quantities of that run lie more than 3
standard errors from their exact values; they are kept as they are.**

## Files

| File | Purpose |
|---|---|
| `exp1_framework_rerun.py` | the run: exact values, finite-shot simulation, gate, report |
| `check_exp1_logic.py` | logic checks; makes no planned run |

## Requirements

The environment of `examples/ibm_chsh` is enough: qiskit 2.6.1, numpy,
scipy. qiskit-aer is not used. The run script imports the frozen gate
`examples/ibm_chsh/selectivity_gate.py` and refuses a file whose sha256
differs from the pinned one (`--gate PATH` names another location, not
another gate).

## Commands

    python check_exp1_logic.py
    python exp1_framework_rerun.py --out runs/s1_exp1

1. `check_exp1_logic.py` must end with `37 checks passed, 0 failed`.
2. The second line is the planned run (10 trials x 10000 shots per
   circuit, seed 20261208). It is made once, with the committed script, and
   was made on 2026-12-08 (see Status). The script refuses an output folder
   that is not empty, so the line cannot overwrite `runs/s1_exp1`; keep that
   folder. Running the same line into another folder reproduces the same
   counts.

`--trials`, `--shots` and `--seed` are for development checks. A value that
differs from the planned one is recorded as a deviation from the plan
and printed at the top of the output.

## Output

| File | Content |
|---|---|
| `manifest.json` | plan, values used, deviation from plan, versions, script sha256 and git state, gate hash, criterion record hash |
| `manifest_private.json` | host name, command line, output path (not included in this repository) |
| `counts.json` | raw counts of every run, the seed of every run, the circuits as OpenQASM 3 |
| `analysis.json` | exact values, estimates and intervals, gate results, pipeline check |

The exit code is 0 when the pipeline check reports no problem, and 1
otherwise. No overall pass/fail value for the experiment is produced.

## States and settings

| State | Preparation |
|---|---|
| `phi_plus` | H on A, CX from A to B |
| `prod_00`, `prod_11`, `prod_0plus` | product states (nothing, X on both, H on B) |
| `mix_00_11` | no circuit: the counts of `prod_00` and `prod_11` added |
| `pos_control` | `prod_00`, with ry(0.2) on A only when B is measured in X |

The four settings are (Z, Z), (Z, X), (X, Z) and (X, X) for (A, B). They are
mapped to the gate labels `ab`, `ab_prime`, `a_prime_b`, `a_prime_b_prime`.

## How to read the output

- **Exact values.** Computed with numpy from the density matrices, without
  the simulator. `mix_00_11` has the same reduced states as `phi_plus`
  (purity 0.5, entropy 1 bit) but global purity 0.5: a mixed reduced state
  indicates entanglement only when the global state is pure.
- **Correlators.** E_ZZ and E_XX are the expectation values of Z (x) Z and
  X (x) X. `phi_plus` has W = E_ZZ + E_XX = 2 and every separable state has
  W <= 1. Three of the baselines sit on the boundary W = 1, so their
  finite-shot estimates scatter around 1 and can exceed it slightly; this
  is not a violation. W <= 1 is an entanglement witness. It is not a
  criterion for quantum confounding or for a causal structure, and
  preparing a product state is not an intervention do(A).
- **Gate.** The marginal-selectivity gate of the IBM run, applied to the
  pooled counts of each state (alpha 0.01, Bonferroni over four tests). A
  pass means "not rejected at this sample size". On a noise-free simulator
  marginal selectivity holds by construction, so the run shows the
  procedure and the reaction to the positive control, which must fail.
  A state other than the positive control fails by chance with probability
  at most 0.01; such a result is reported as it is and the run is not
  repeated with another seed.
- **Pipeline check.** Flags implementation problems only: a pooled E, <A>
  or <B> more than 5 standard errors from its exact value (exactly +1 or
  -1 where the exact value is that), all trials of a circuit with the same
  counts, two circuits with the same counts in every trial, or a positive
  control that passes the gate. A flagged run is investigated and kept,
  not discarded.

## Simulator note

Observed with qiskit 2.6.1; `check_exp1_logic.py` verifies that it still
holds. With an integer seed, the circuits of one `StatevectorSampler` job
share one random stream. The ZZ and XX circuits of `phi_plus` have the same
outcome distribution, so they then return identical counts and E_ZZ and
E_XX are no longer independent estimates. The run script gives every run
its own sampler and its own generator, seeded from numpy `SeedSequence`.
