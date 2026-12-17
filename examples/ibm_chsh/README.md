# Experiment 2: CHSH on IBM Quantum hardware (run and analysis fixed before the runs)

Scripts and stored runs of Experiment 2 of the paper: the CHSH measurement
of the Bell state and of four separable reference states on IBM Quantum
processors, judged by the rules J1 to J3. The scripts implement three plan
documents written before any hardware result:

- plan: `2026-11-28_1548_bell_confounding_ibm_run_plan.md`
- addendum A1 (incomplete sessions, clarifications): `2026-11-29_2328_bell_confounding_ibm_run_plan_addendum_A1.md`
- addendum A2 (reduced size): `2026-12-06_2022_bell_confounding_ibm_run_plan_addendum_A2.md`

The run script pins the sha256 of all three and writes them to every
manifest (`plan_record`). The documents are written in Korean and are not
part of this repository; the hashes identify them.

Sizes (addendum A2), as rounds x shots per circuit: pilot 3 x 1000,
primary 15 x 2000, each replication session 10 x 1000.

**Status (2026-12-09): the hardware runs have been made and analysed. Do
not repeat them.** The pilot and the sessions A1, A2, A3 and B1 ran on
2026-12-08, A1_repeat on 2026-12-09 (KST); the five sessions were
analysed once with the frozen script. Outputs are under `runs/` (`P0`,
`P0_dryrun`, `A1`, `A2`, `A3`, `B1`, `A1_repeat`).
The three scripts stay unchanged: the analysis of a hardware run refuses
scripts that differ from those of the run. The commands below are kept
as the description of what was run.

Not in this repository: the `manifest_private.json` file of each run (host
name, command line, account instance, session details), and
`check_gate_against_library.py`, which compares the standalone gate with
the gate of a software library that is not public. The scripts and the
text below name both.

## Files

| File | Role |
|---|---|
| `chsh_ibm_run.py` | Builds the circuits, selects the qubit pair from calibration data, enforces the rules between sessions, runs (ideal / fake / ibm), stores per-shot bits and metadata |
| `chsh_ibm_analyze.py` | The analysis script, fixed before the runs (J1, J2, J3, mixture, positive control, readout diagnostic, N = 5000 subsample). The subsample analysis belongs to the plan for the primary session only; for the four replication sessions the script computes it and marks it `outside the plan; auxiliary only` |
| `selectivity_gate.py` | Standalone implementation of the marginal-selectivity gate (rule J2) |
| `check_run_logic_mock.py` | Mock checks of the submission, lookup, retrieval, usage, job-list comparison and session-rule logic, with stub IBM objects |

## Requirements

qiskit 2.x, numpy and scipy. The fake and ibm modes also need
`qiskit-ibm-runtime`, and the fake mode needs `qiskit-aer`. Every stored
run recorded Python 3.12.3, qiskit 2.6.1, qiskit-ibm-runtime 0.52.1,
qiskit-aer 0.18.2, numpy 2.5.3 and scipy 1.18.1 (`versions` in each
manifest; see `../requirements.txt`). Development checks were also made
with Python 3.13.

## Freeze

"Frozen" means committed and unchanged since the commit.

- A hardware run is refused when the scripts are not frozen. The only
  exception is a pilot no larger than the planned pilot
  (`--role pilot --allow-unfrozen`).
- The criterion compared between sessions is the sha256 of the three
  scripts and of the plan documents, not the git commit: committing
  run data changes the commit. A replication session is refused when
  these hashes differ from those of the primary session.
- The analysis of a hardware run is refused when the analysis or gate
  script differs from the hashes recorded at run time
  (`--allow-changed-scripts` overrides this and is reported).
- The freeze that counts is the one in force when the primary session
  (A1) is submitted. A fix after the pilot is a new commit before A1.
  After A1, a change needs an addendum to the plan.
- The code hash and the plan hash go into the IBM job tags, a
  server-side record made before any result exists.
- The git commits named in the manifests (`scripts.git_commit`) are
  commits of the private repository in which the scripts were written.
  What can be checked here is the sha256 of each script against the
  value stored in each run.

## Formal checks before the pilot (no QPU time)

Run from the committed scripts, on the machine that will run the
experiment, and keep the output folders:

    python check_run_logic_mock.py
    python chsh_ibm_run.py --mode ideal --role primary --out runs/check_ideal
    python chsh_ibm_analyze.py --run runs/check_ideal --check-theory
    python chsh_ibm_run.py --mode fake --backend FakeBoston --role primary --rounds 10 --out runs/check_fake
    python chsh_ibm_analyze.py --run runs/check_fake

The fake mode runs one simulated job per circuit so that every circuit
has its own random stream; expect a few seconds per circuit. The list as
it was run also had `python check_gate_against_library.py`, which is not
included here.

The run script refuses an output folder that is not empty. Checks made
before a change of the scripts are kept under another name (for example
`runs/check_ideal_before_A2`), not deleted. The manifest of that folder
therefore holds the hash of an earlier version of the run script, not of
the file here.

## Sessions

Output folders are `runs/P0`, `runs/A1`, `runs/A2`, `runs/A3`,
`runs/B1`, `runs/A1_repeat`; a rerun gets `_rerun` appended. Without
`--confirm` the script prepares everything, prints the estimated QPU
time and submits nothing.

    # pilot
    python chsh_ibm_run.py --mode ibm --backend <A> --role pilot --session-index 9 --out runs/P0 --confirm
    # primary
    python chsh_ibm_run.py --mode ibm --backend <A> --role primary --session-index 0 --out runs/A1 --confirm
    # other pairs of the same device
    python chsh_ibm_run.py --mode ibm --backend <A> --role replication --kind pair \
        --reference-run runs/A1 --session-index 1 --out runs/A2 --confirm
    python chsh_ibm_run.py --mode ibm --backend <A> --role replication --kind pair \
        --reference-run runs/A1 runs/A2 --session-index 2 --out runs/A3 --confirm
    # another device
    python chsh_ibm_run.py --mode ibm --backend <B> --role replication --kind device \
        --reference-run runs/A1 --session-index 3 --out runs/B1 --confirm
    # another day, same device and pair
    python chsh_ibm_run.py --mode ibm --backend <A> --role replication --kind day \
        --reference-run runs/A1 --session-index 4 --out runs/A1_repeat --confirm
    # analysis, one call per session
    python chsh_ibm_analyze.py --run runs/A1

The qubit pair of a replication session is not chosen by hand: it
follows from the references (first unused pair of the list stored by
A1, rank 0 of the other device, or the pair of A1).

If shots are reduced by the pilot rule, pass `--shots` to every later
session; the override is recorded as a deviation.

## When something goes wrong

- A job is never submitted twice. After a submission error the script
  asks the server for a job with the tags of that round: exactly one is
  adopted, otherwise no further round is submitted.
- `python chsh_ibm_run.py --fetch --out runs/A1` brings an interrupted
  run to a finished state: it closes the session, retrieves results,
  compares the server's job list with the manifest, settles rounds
  whose submission was uncertain and completes the usage figures.
  A process that was killed can leave the session open and billed
  until it times out, so run `--fetch` right away.
- Round status: `DONE`, `JOB_FAILED`, `NOT_SUBMITTED` are final;
  `COLLECT_FAILED`, `SUBMITTED`, `SUBMITTING`, `SUBMISSION_UNCERTAIN`,
  `SUBMISSION_DUPLICATE` are settled by `--fetch`. A round with several
  jobs is settled only by an explicit decision:
  `--fetch --resolve-duplicates earliest`.
- Run status: `COMPLETED`, `COMPLETED_WITH_FAILURES` (both can be
  analyzed) or `INCOMPLETE` (cannot).
- 80 percent rule (addendum A1): a session that stored fewer than 80
  percent of its planned rounds is void. Rerun it once, before the next
  session, with a new session index (original + 10):

      python chsh_ibm_run.py --mode ibm --backend <A> --role primary \
          --rerun-of runs/A1 --session-index 10 --out runs/A1_rerun --confirm

  The void session is kept, analyzed and reported, and not used for
  judgments.

## What the pilot must show

The following cannot be tested without the IBM service; check them in
`runs/P0/manifest.json` before A1:

1. Submission, session and retrieval work; status `COMPLETED`.
2. `lookup_selfcheck` of every round: `jobs_found` is 1, and how many
   seconds the lookup took. This is the evidence that a job can be
   found by its tags right after submission.
3. `session.reconciliation.ok` is true.
4. `usage.jobs_all_final` is true and `pilot_rule` is present (if not,
   run `--fetch` later until it is). `usage.session_seconds` is the
   billed quantity; compare it with the job total.
5. `calibration_at_job` is present in every round.

## Rules

- Run folders are the raw record of the experiment. Do not edit or
  delete anything in them. `manifest.json` is the public record; it
  holds the IBM job and session identifiers. `manifest_private.json`
  (host name, command line, instance, session details) is not included
  here and is not referenced by any hash.
- The qubit pair is chosen from calibration data only, never from CHSH
  results. Every executed session is reported.
- No error mitigation, twirling or dynamical decoupling.
- A simulator seed fixes the random stream of every circuit in a job.
  The ideal mode therefore passes a Generator and the fake mode runs
  one job per circuit with its own seed. Keep this when changing the
  simulation paths.

## Notes for readers of the paper

- **Sessions.** `A1` is the primary session. `A2` and `A3` are other qubit
  pairs of the same device, `B1` is another device, and `A1_repeat` is
  the pair of `A1` on another day. `P0` is the pilot.
- **Labels.** The stored analyses label the classification of the
  N = 5000 subsample `quantum`, `classical` or `inconclusive`. In the
  paper these are a violation of the CHSH bound, no violation, and
  inconclusive. The label says nothing about the cause of the
  correlations.
- **Reproducing a stored analysis.** `python chsh_ibm_analyze.py --run
  runs/A1`, run on a copy of the folder from which `analysis.json` has
  been removed, writes the stored file again; only the recorded Python
  version differs when another Python is used.
- **"Pre-registered".** The scripts, the stored files and the plan use
  this word for what the paper calls "fixed before the runs". No public
  registry was used; what can be checked is described under Freeze.
- **The docstring of `selectivity_gate.py`** calls marginal selectivity
  an assumption of the derivation of Bell-type inequalities. The paper
  states it as a necessary condition of a local hidden-variable model
  that is not sufficient for the bound (rule J2). The same docstring
  refers to a library and to `check_gate_against_library.py`, which are
  not public. The script is left as it is because its hash is stored in
  the runs.
