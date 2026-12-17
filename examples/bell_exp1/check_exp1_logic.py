#!/usr/bin/env python3
"""Logic checks for exp1_framework_rerun.py. No pre-registered run is made.

What is checked
---------------
1. The exact values: phi_plus has W = E_ZZ + E_XX = 2, every separable
   state tried has W <= 1, mix_00_11 has the same reduced states as
   phi_plus, and the numpy route agrees with the Qiskit state vector of
   every circuit.
2. The circuits contain the instructions the criterion record describes.
3. The simulator behaviour the run script works around is still present:
   circuits that share a random stream return identical counts when their
   outcome distributions are equal (ZZ and XX of phi_plus).
4. The seed check, the hash check of the gate file and the gate itself.
5. The pipeline check reacts to bad inputs and does not react to
   harmless ones.
6. A small end-to-end run with other values than the pre-registered ones.

The pre-registered seed is used only to derive the list of run seeds.
No circuit is sampled with it.

Usage: python check_exp1_logic.py
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector

import exp1_framework_rerun as m

PASSED = []
FAILED = []
SCRIPT = Path(m.__file__).resolve()


def check(name: str, condition: bool, detail: str = "") -> None:
    (PASSED if condition else FAILED).append(name)
    mark = "ok  " if condition else "FAIL"
    print(f"  [{mark}] {name}" + (f"  ({detail})" if detail and not condition else ""))


def stops(function, *args) -> bool:
    try:
        function(*args)
    except SystemExit:
        return True
    return False


# ---------------------------------------------------------------------------
# 1. exact values
# ---------------------------------------------------------------------------

def random_qubit(rng) -> np.ndarray:
    v = rng.normal(size=2) + 1j * rng.normal(size=2)
    return v / np.linalg.norm(v)


def witness(rho: np.ndarray) -> float:
    e_zz = m.expectations(rho, "Z", "Z")[0]
    e_xx = m.expectations(rho, "X", "X")[0]
    return abs(e_zz) + abs(e_xx)


def exact_checks() -> None:
    x = m.exact_values()
    p = x["phi_plus"]
    check("phi_plus: global purity 1, reduced purity 0.5, entropy 1 bit",
          (p["purity_global"], p["purity_a"], p["purity_b"],
           p["entropy_a_bits"], p["entropy_b_bits"]) == (1.0, 0.5, 0.5, 1.0, 1.0))
    check("phi_plus: E_ZZ = E_XX = 1, E_ZX = E_XZ = 0, W = 2",
          (p["E_ZZ"], p["E_XX"], p["E"]["ab_prime"], p["E"]["a_prime_b"],
           p["W"]) == (1.0, 1.0, 0.0, 0.0, 2.0))
    mix = x["mix_00_11"]
    check("mix_00_11: reduced states as for phi_plus, global purity 0.5",
          (mix["purity_a"], mix["purity_b"], mix["entropy_a_bits"],
           mix["entropy_b_bits"], mix["purity_global"]) == (0.5, 0.5, 1.0, 1.0, 0.5))
    check("separable baselines: W = 1, 1, 0, 1",
          [x[s]["W"] for s in ("prod_00", "prod_11", "prod_0plus", "mix_00_11")]
          == [1.0, 1.0, 0.0, 1.0])

    rng = np.random.default_rng(2468)
    worst = 0.0
    for _ in range(2000):
        rho = m.projector(m.product_ket(random_qubit(rng), random_qubit(rng)))
        worst = max(worst, witness(rho))
    check("2000 random product states: |E_ZZ| + |E_XX| <= 1",
          worst <= 1.0 + 1e-12, f"largest {worst}")
    worst = 0.0
    for _ in range(500):
        weights = rng.dirichlet(np.ones(4))
        rho = sum(w * m.projector(m.product_ket(random_qubit(rng), random_qubit(rng)))
                  for w in weights)
        worst = max(worst, witness(rho))
    check("500 random separable mixtures: |E_ZZ| + |E_XX| <= 1",
          worst <= 1.0 + 1e-12, f"largest {worst}")

    plus_plus = m.projector(m.product_ket(m.KET_PLUS, m.KET_PLUS))
    e_zz = m.expectations(plus_plus, "Z", "Z")[0]
    e_xx = m.expectations(plus_plus, "X", "X")[0]
    check("|+>|+> (the old 'confounder removed' state): E_ZZ = 0 but E_XX = 1",
          (e_zz, e_xx) == (0.0, 1.0))

    worst = 0.0
    for state in m.PREPARED:
        for setting in m.SETTINGS:
            bare = m.build_circuit(state, setting).remove_final_measurements(
                inplace=False)
            qiskit_probs = Statevector.from_instruction(bare).probabilities_dict()
            ours = x[state]["probabilities"][setting[0]]
            for index, key in enumerate(m.KEY_OF_INDEX):
                worst = max(worst, abs(ours[index] - qiskit_probs.get(key, 0.0)))
    check("exact probabilities agree with the state vector of all 20 circuits",
          worst < 1e-12, f"largest difference {worst}")


# ---------------------------------------------------------------------------
# 2. circuits
# ---------------------------------------------------------------------------

def circuit_checks() -> None:
    expected_prep = {"phi_plus": {"h": 1, "cx": 1}, "prod_00": {},
                     "prod_11": {"x": 2}, "prod_0plus": {"h": 1},
                     "pos_control": {}}
    good = True
    for state in m.PREPARED:
        for label, basis_a, basis_b in m.SETTINGS:
            ops = dict(m.build_circuit(state, (label, basis_a, basis_b)).count_ops())
            want = dict(expected_prep[state])
            n_ry = (basis_a == "X") + (basis_b == "X")
            if state == "pos_control" and basis_b == "X":
                n_ry += 1
            if n_ry:
                want["ry"] = n_ry
            want["measure"] = 2
            want["barrier"] = 1
            good = good and ops == want
    check("all 20 circuits contain exactly the expected instructions", good)


# ---------------------------------------------------------------------------
# 3. simulator behaviour
# ---------------------------------------------------------------------------

def sample(circuit, seed, shots=2000) -> dict:
    return StatevectorSampler(seed=seed).run(
        [circuit], shots=shots).result()[0].data.out.get_counts()


def simulator_checks() -> None:
    zz = m.build_circuit("phi_plus", m.SETTINGS[0])
    xx = m.build_circuit("phi_plus", m.SETTINGS[3])
    result = StatevectorSampler(seed=5).run([zz, xx], shots=2000).result()
    check("integer seed, ZZ and XX in one job: identical counts",
          result[0].data.out.get_counts() == result[1].data.out.get_counts())
    check("same seed in two jobs: ZZ and XX again identical",
          sample(zz, np.random.default_rng(5)) == sample(xx, np.random.default_rng(5)))
    seeds = m.derive_seeds(99, 24)
    k_zz = [sample(zz, np.random.default_rng(s)).get("00", 0) for s in seeds[:12]]
    k_xx = [sample(xx, np.random.default_rng(s)).get("00", 0) for s in seeds[12:]]
    check("derived seeds: ZZ and XX differ", k_zz != k_xx)
    spread = float(np.std(k_zz + k_xx, ddof=1))
    check("derived seeds: binomial-size spread between runs",
          8.0 < spread < 60.0, f"SD {spread}")


# ---------------------------------------------------------------------------
# 4. seeds and gate
# ---------------------------------------------------------------------------

def expected_counts(exact: dict, state: str, n: int) -> np.ndarray:
    """Counts (4 settings, 4 outcomes) equal to the exact probabilities."""
    rows = []
    for label in m.LABELS:
        row = np.rint(np.array(exact[state]["probabilities"][label]) * n).astype(int)
        row[int(np.argmax(row))] += n - int(row.sum())
        rows.append(row)
    return np.array(rows)


def seed_and_gate_checks() -> None:
    check("seed check stops on a repeated seed", stops(m.check_distinct, [3, 7, 3]))
    plan = m.PLAN
    n_runs = len(m.PREPARED) * len(m.SETTINGS) * plan["trials"]
    seeds = m.derive_seeds(plan["seed"], n_runs)      # derivation only
    check("registered plan: 200 distinct run seeds",
          n_runs == 200 and len(set(seeds)) == 200)

    gate, state = m.load_gate(SCRIPT)
    check("gate file found with the pinned hash", state["verified"] is True)
    with tempfile.TemporaryDirectory() as tmp:
        altered = Path(tmp) / m.GATE_FILE[0]
        original = SCRIPT.parent.parent / "ibm_chsh" / m.GATE_FILE[0]
        altered.write_bytes(original.read_bytes() + b"\n# altered\n")
        check("a gate file with another hash is refused",
              stops(m.load_gate, SCRIPT, altered))

    exact = m.exact_values()
    verdicts = {}
    for name in m.REPORTED:
        n = 200000 if name == "mix_00_11" else 100000
        verdicts[name] = m.run_gate(gate, expected_counts(exact, name, n))["passed"]
    check("gate on exact counts: passes for the five states",
          all(verdicts[s] for s in m.REPORTED if s != m.POS_CONTROL))
    check("gate on exact counts: fails for the positive control",
          verdicts[m.POS_CONTROL] is False)


# ---------------------------------------------------------------------------
# 5. analysis and pipeline check on synthetic counts
# ---------------------------------------------------------------------------

def synthetic_counts(exact: dict, trials=10, shots=10000, seed=12345) -> dict:
    """Multinomial counts from the exact probabilities (no simulator)."""
    rng = np.random.default_rng(seed)
    counts = {}
    for state in m.PREPARED:
        counts[state] = {}
        for label in m.LABELS:
            probs = np.array(exact[state]["probabilities"][label])
            probs = probs / probs.sum()
            runs = []
            for _ in range(trials):
                draw = rng.multinomial(shots, probs)
                runs.append({key: int(draw[i])
                             for i, key in enumerate(m.KEY_OF_INDEX)})
            counts[state][label] = runs
    return counts


def judge(counts: dict, exact: dict, gate):
    finite = m.analyse(counts, exact, gate)
    return finite, m.pipeline_check(finite, exact, counts)


def pipeline_checks() -> None:
    gate, _ = m.load_gate(SCRIPT)
    exact = m.exact_values()
    base = synthetic_counts(exact)

    finite, verdict = judge(base, exact, gate)
    check("consistent counts: no problem", verdict["ok"], str(verdict["problems"]))
    check("mix_00_11 uses twice the shots of a prepared state",
          finite["mix_00_11"]["shots_per_setting_total"] == 200000
          and finite["phi_plus"]["shots_per_setting_total"] == 100000)
    check("phi_plus estimates: E_ZZ = E_XX = 1 exactly, W = 2",
          (finite["phi_plus"]["E_ZZ"], finite["phi_plus"]["E_XX"],
           finite["phi_plus"]["W"]["estimate"]) == (1.0, 1.0, 2.0))
    check("positive control fails the gate on synthetic counts",
          finite[m.POS_CONTROL]["gate"]["passed"] is False)

    # biased correlator: 5 percent of the XX shots of phi_plus disagree
    bad = copy.deepcopy(base)
    for run in bad["phi_plus"]["a_prime_b_prime"]:
        moved = run["00"] // 10
        run["00"] -= moved
        run["01"] += moved
    check("a biased correlator is flagged", not judge(bad, exact, gate)[1]["ok"])

    # one stray shot in a deterministic circuit
    bad = copy.deepcopy(base)
    bad["prod_00"]["ab"][0]["00"] -= 1
    bad["prod_00"]["ab"][0]["11"] += 1
    check("a stray shot in a deterministic circuit is flagged",
          not judge(bad, exact, gate)[1]["ok"])

    # all trials of one circuit identical
    bad = copy.deepcopy(base)
    bad["phi_plus"]["ab"] = [dict(bad["phi_plus"]["ab"][0]) for _ in range(10)]
    problems = judge(bad, exact, gate)[1]["problems"]
    check("identical trials of one circuit are flagged",
          any("all trials" in p for p in problems))

    # two circuits identical in every trial (shared random stream)
    bad = copy.deepcopy(base)
    bad["phi_plus"]["a_prime_b_prime"] = copy.deepcopy(bad["phi_plus"]["ab"])
    problems = judge(bad, exact, gate)[1]["problems"]
    check("two circuits identical in every trial are flagged",
          any("every trial" in p for p in problems))

    # two single runs that happen to be equal are harmless
    fine = copy.deepcopy(base)
    fine["phi_plus"]["ab"][1] = dict(fine["phi_plus"]["ab"][0])
    fine["phi_plus"]["a_prime_b_prime"][4] = dict(fine["phi_plus"]["ab"][0])
    check("two equal single runs are not flagged", judge(fine, exact, gate)[1]["ok"])

    # positive control replaced by prod_00
    bad = copy.deepcopy(base)
    bad[m.POS_CONTROL] = copy.deepcopy(bad["prod_00"])
    problems = judge(bad, exact, gate)[1]["problems"]
    check("a positive control that passes the gate is flagged",
          any("pos_control passed" in p for p in problems))

    # chance-size marginal difference: gate fails, pipeline check does not
    shifted = copy.deepcopy(base)
    for t in range(10):
        wobble = 2 * t - 9                       # sums to zero over the trials
        shifted["phi_plus"]["ab"][t] = {
            "00": 5038 + wobble, "01": 0, "10": 0, "11": 4962 - wobble}
        shifted["phi_plus"]["ab_prime"][t] = {
            "00": 2481 + wobble, "10": 2481 - wobble, "01": 2519, "11": 2519}
    finite, verdict = judge(shifted, exact, gate)
    check("a 3.4 standard error marginal difference fails the gate",
          m.non_control_gate_failures(finite) == ["phi_plus"])
    check("and is reported as a note, not as a pipeline problem", verdict["ok"],
          str(verdict["problems"]))


# ---------------------------------------------------------------------------
# 6. end-to-end run with other values than the pre-registered ones
# ---------------------------------------------------------------------------

def end_to_end_checks() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run"
        argv = ["--out", str(out), "--trials", "3", "--shots", "2000",
                "--seed", "101"]
        with contextlib.redirect_stdout(io.StringIO()) as text:
            code = m.main(argv)
        check("small run finishes with exit code 0", code == 0)
        manifest = json.loads((out / "manifest.json").read_text("ascii"))
        analysis = json.loads((out / "analysis.json").read_text("ascii"))
        counts = json.loads((out / "counts.json").read_text("ascii"))
        check("small run: deviation from the plan is recorded and printed",
              manifest["deviation_from_plan"] is not None
              and text.getvalue().startswith("deviation from plan"))
        check("small run: status, gate hash and manifest hash are recorded",
              manifest["status"] == "COMPLETED"
              and manifest["gate"]["verified"] is True
              and analysis["manifest_sha256"] == m.sha256_file(out / "manifest.json"))
        n_runs = sum(len(v) for s in counts["counts"].values() for v in s.values())
        seeds = [x for s in counts["run_seeds"].values() for v in s.values() for x in v]
        check("small run: 60 runs, 60 distinct seeds, 20 circuits stored",
              n_runs == 60 and len(set(seeds)) == 60
              and len(counts["circuits_qasm3"]) == 20)
        check("small run: no overall verdict in the output files",
              not any("validated" in key or "success" in key
                      for key in list(analysis) + list(manifest)))
        with contextlib.redirect_stdout(io.StringIO()):
            refused = stops(m.main, argv)
        check("a second run into the same folder is refused", refused)


def main() -> int:
    for title, function in (
            ("exact values", exact_checks),
            ("circuits", circuit_checks),
            ("simulator behaviour", simulator_checks),
            ("seeds and gate", seed_and_gate_checks),
            ("pipeline check", pipeline_checks),
            ("end-to-end run (not the pre-registered one)", end_to_end_checks)):
        print(title)
        function()
    print(f"{len(PASSED)} checks passed, {len(FAILED)} failed")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
