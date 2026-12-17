# Bell-Confounding: A Causal Reading of the Bell Scenario with a No-Signaling Check

Code and data for the paper [arXiv:2508.19327](https://arxiv.org/abs/2508.19327).

The paper restates the Bell scenario in the vocabulary of confounding and makes a test of the no-signaling condition a precondition of the judgment that the CHSH bound is violated. It reports CHSH measurements on IBM Quantum processors and three experiments in noise-free simulation.

This repository holds the material of two versions of the paper.

| Version | Title | Material |
| :--- | :--- | :--- |
| Revised version | Bell-Confounding: A Causal Reading of the Bell Scenario with a No-Signaling Check | `examples/` |
| First arXiv version (v1, August 2025) | Quantum Entanglement as Super-Confounding: From Bell's Theorem to Robust Machine Learning | `src/`, `figures/`, `figures_and_data/` |

The tag `arxiv-v1` marks the repository as it was for the first version. The files under `src/`, `figures/` and `figures_and_data/` have not been changed since.

> **Note on Experiment 5 (December 2026).** The robustness gain reported for Experiment 5 in arXiv:2508.19327v1 (11.3 percentage points) does not support the claim made for it. The gain is an artifact of the experimental design: in the training data the two features are identical, and the same result is obtained from a classical data generator without any quantum circuit. The feature used by the "causal" classifier is fixed in the code and is not selected by the intervention analysis. Experiment 5 will be removed in the next version of the paper. The code and data are kept here unchanged for the record.

## Revised version: `examples/`

| In the paper | Folder |
| :--- | :--- |
| Experiment 1: confounder conditions for the Bell state | `examples/bell_exp1/` |
| Experiment 2: CHSH measurements on simulator and hardware | `examples/ibm_chsh/` |
| Experiment 3: Confounding Strength for states of varying entanglement | `examples/bell_exp3/` |
| Experiment 4: a Pearl-style intervention on the Bell state | `examples/bell_exp4/` |
| Fig. 1, Fig. 2, Fig. 3 | `examples/bell_fig1/`, `examples/bell_fig2/`, `examples/bell_fig3/` |

Each folder has a README, its scripts and its stored output. [`examples/README.md`](examples/README.md) says what is stored, which hashes connect the files, and what is not in this repository: the private details of the runs, the plan and criterion records (written in Korean; the manifests of Experiments 1, 2 and 4 hold their sha256), and one script that needs a library that is not public.

For Experiments 1, 2 and 4 the decision rules and the analyses named in the protocols of the paper were fixed before the runs to which they apply. One reported analysis lies outside the plan: the subset rule of Experiment 2 (N = 5000) applied to the four replication sessions. Experiment 3 has no decision rule; its script, which contains the seed, was fixed before the run. Every run stores the sha256 of the scripts that made it. The hardware sessions ran on 8 and 9 December 2026 on `ibm_boston` and `ibm_kingston`. The stored runs are the ones reported in the paper; they were made once and are not repeated.

Requirements: [`examples/requirements.txt`](examples/requirements.txt) (qiskit 2.6.1).

## First arXiv version: `src/`, `figures/`, `figures_and_data/`

* **src/**: the scripts that generate the raw data.
* **figures_and_data/**: for each experiment, the stored data (JSON) and the script that draws its figure.
* **figures/**: the figures of that version (PDF).

The experiment numbers of that version differ from the numbers in the file names:

| Experiment (v1) | Script in `src/` | Description (v1) |
| :--- | :--- | :--- |
| **Experiment 1** | `ex0_framework_validation.py` | Validates the foundational assumptions of the framework. |
| **Experiment 2** | `ex1new_confounding_hierarchy.py` | Demonstrates the confounding hierarchy (Fig. 2). |
| **Experiment 3** | `ex2new_confounding_quantification.py`| Quantifies the link between entanglement and CS (Fig. 3). |
| **Experiment 4** | `ex3new_quantum_do_calculus.py` | Implements the quantum $\mathcal{DO}$-calculus (Fig. 4). |
| **Experiment 5** | `ex7_multi_seed.py` | Reported in v1 as causal feature selection in QML (Fig. 5); the result does not support that claim. See the note on Experiment 5 above. |
| **Hardware Exp.** | `ex1a_no_confounding_ionq.py` | "No Confounding" scenario run on IonQ hardware. |
| **Hardware Exp.** | `ex1b_quantum_confounding_ionq.py` | "Quantum Confounding" scenario run on IonQ hardware. |

### What the revised version does not use

- **Experiment 5** (`ex7_multi_seed.py`, `figures_and_data/Experiment_5/`, `figures/fig_5_qml_causality_revised.pdf`). See the note above. The revised version has no such experiment.
- **The hardware runs on IonQ** (`ex1a_no_confounding_ionq.py`, `ex1b_quantum_confounding_ionq.py` and their JSON files in `figures_and_data/Experiment_2/`). The hardware experiment of the revised version is the one in `examples/ibm_chsh/`.
- **The data of Experiment 4** (`figures_and_data/Experiment_4/ex3new_physical_quantum_do_calculus_results.json`). The file has `"overall_success": false`. The revised version reports the run in `examples/bell_exp4/` and gives its results in a table, so `figures/fig_4_do_calculus_validation.pdf` has no counterpart.
- **The data of Experiment 3** (`figures_and_data/Experiment_3/ex2_standard_chsh_results.json`). The file holds the trial values of S only, without counts, fixed seeds or versions. The revised version reports the run in `examples/bell_exp3/`.
- **Experiments 1 and 2** (`ex0_framework_validation.py`, `ex1new_confounding_hierarchy.py`). The corresponding experiments of the revised version are in `examples/bell_exp1/` and `examples/ibm_chsh/`.
- **The figures in `figures/`.** All of them belong to the first version. `figures/fig_1_conceptual_diagram.pdf` and `examples/bell_fig1/out/fig_1_conceptual_diagram.pdf` have the same name and are different figures.

### Running the scripts of the first version

```bash
pip install -r requirements.txt   # qiskit 1.4.3; do not mix with examples/requirements.txt
cd figures_and_data/Experiment_2
python fig_2_CS_confound_hierarchy.py
```

Run a figure script from inside its folder, as above: it writes its PDF into the folder it is run from. Only the script of Fig. 2 reads JSON files (those of its own folder, by bare file name). The scripts of Fig. 3, Fig. 4 and Fig. 5 hold their numbers in the code and do not read the JSON file stored beside them. A script in `src/` writes its JSON file to the folder it is run from; to redraw Fig. 2 from a new run, move that file into `figures_and_data/Experiment_2/` first.

## License

This project is licensed under the MIT License.
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


### Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@misc{kang2025quantumentanglementsuperconfoundingbells,
      title={Quantum Entanglement as Super-Confounding: From Bell's Theorem to Robust Machine Learning},
      author={Pilsung Kang},
      year={2025},
      eprint={2508.19327},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      url={https://arxiv.org/abs/2508.19327},
}
```
