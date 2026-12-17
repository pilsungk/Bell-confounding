# Material of the revised version

Scripts, stored runs and figures of the revised version of the paper. Each
folder has its own README.

| Folder | Content |
|---|---|
| `bell_exp1/` | Experiment 1: confounder conditions for the Bell state and four separable states (noise-free simulation) |
| `ibm_chsh/` | Experiment 2: CHSH measurements on IBM Quantum processors, with the decision rules J1 to J3 and the marginal-selectivity gate |
| `bell_exp3/` | Experiment 3: Confounding Strength for states of varying entanglement (noise-free simulation) |
| `bell_exp4/` | Experiment 4: a Pearl-style intervention on one qubit of a Bell pair (noise-free simulation) |
| `bell_fig1/` | Fig. 1, a schematic; reads no data |
| `bell_fig2/` | Fig. 2, drawn from the stored analyses of `ibm_chsh/runs/` |
| `bell_fig3/` | Fig. 3, drawn from the stored run of `bell_exp3/runs/exp3/` |

The folders must stay side by side: `bell_exp1` loads the gate of `ibm_chsh`,
and the figure scripts read `../ibm_chsh/runs` and `../bell_exp3/runs/exp3`.

## What is stored, and what can be checked

- A run folder holds `manifest.json` (plan, settings, versions, the sha256 of
  the scripts that made the run), the counts or per-shot results, and
  `analysis.json` (the results, with the sha256 of the manifest). The two
  pilot folders of `ibm_chsh` have no analysis.
- In `ibm_chsh` the manifest also holds the sha256 of every result file
  (`round_*.npz`). In `bell_exp1`, `bell_exp3` and `bell_exp4` no hash
  covers `counts.json`; the manifest holds the seed of the run.
- The data files of Fig. 2 and Fig. 3 (`out/*_data.json`) hold the sha256 of
  their inputs and of the plotting script.
- The scripts are byte-identical to the ones that made the stored runs, so
  each of these hashes can be recomputed from the files here. One exception
  is named in `ibm_chsh/README.md` (`runs/check_ideal_before_A2`).
- The stored runs are the ones reported in the paper. They were made once and
  are not repeated; the run scripts refuse an output folder that is not empty.

## What is not here

- `manifest_private.json` of each run (host name, command line, output path;
  for the hardware runs also the account instance and session details).
- The plan and criterion records that were fixed before the runs of
  `ibm_chsh`, `bell_exp1` and `bell_exp4`. They are written in Korean. The
  manifests of these runs name them and store their sha256. `bell_exp3` has
  no such record; its README says why.
- `ibm_chsh/check_gate_against_library.py`, which needs a software library
  that is not public.
- Git history. The commits named in the manifests are those of the private
  repository in which the scripts were written.

The scripts and the stored files say "pre-registered" where the paper says
"fixed before the runs". No public registry was used.

## Requirements

`requirements.txt` in this folder lists the versions that the stored runs
recorded. The scripts of the first arXiv version (`../src/`) need the older
versions of `../requirements.txt`; the two sets do not mix.
