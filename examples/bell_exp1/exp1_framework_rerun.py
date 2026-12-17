#!/usr/bin/env python3
"""Rerun of Experiment 1 (framework validation) of the Bell-Confounding manuscript.

Revision items P3 and S1 (Experiment 1 part). Everything here follows the
record fixed before any run:

    docs/investigations/2026-12-08_1134_bell_confounding_exp1_rerun_criterion.md

What the script does
--------------------
1. Exact values (no sampling, plain numpy): for every state the purity of
   the global state, the purity and von Neumann entropy of the reduced
   states, and the correlators E_ZZ, E_XX and W = E_ZZ + E_XX.
2. Finite-shot simulation: 5 prepared states x 4 settings (Z or X on each
   side) x 10 trials x 10000 shots on a noise-free simulator. The state
   mix_00_11 is the sum of the prod_00 and prod_11 counts.
3. Marginal-selectivity gate on the pooled counts of every state, with the
   frozen gate of the IBM run (examples/ibm_chsh/selectivity_gate.py).
4. Pipeline check. It flags implementation problems only.

States and settings (criterion record, sections 3.1 and 3.2)
------------------------------------------------------------
- phi_plus (H on A, CX A -> B), prod_00, prod_11, prod_0plus (H on B),
  mix_00_11 (pooled counts), pos_control (prod_00 with ry(0.2) on A only
  when B is measured in X; it must fail the gate).
- Basis change: ry(-2 * angle) before a Z measurement, angle 0 for Z and
  pi/4 for X, as in the IBM run. Gate labels: ab = (Z, Z),
  ab_prime = (Z, X), a_prime_b = (X, Z), a_prime_b_prime = (X, X).

What the numbers do and do not say
----------------------------------
- W <= 1 holds for every separable state and W = 2 for phi_plus. This is
  an entanglement witness. It is not a criterion for quantum confounding
  or for a causal structure.
- A mixed reduced state indicates entanglement only when the global state
  is pure: mix_00_11 has the same reduced states as phi_plus.
- A gate pass means "not rejected at this sample size". On a noise-free
  simulator marginal selectivity holds by construction.
- Preparing a product state is not an intervention do(A).
- No overall pass/fail value for the experiment is produced.

Simulator notes (observed with qiskit 2.6.1)
--------------------------------------------
- StatevectorSampler is sufficient here: the circuits contain no
  mid-circuit measurement and no reset.
- With an integer seed, two circuits in one job share one random stream.
  The ZZ and XX circuits of phi_plus have the same outcome distribution,
  so they would return identical counts. Every run therefore gets its own
  sampler with its own generator, seeded from numpy SeedSequence.

Usage
-----
    python exp1_framework_rerun.py --out runs/s1_exp1

--trials, --shots and --seed exist for development checks. Any value that
differs from the pre-registered one is written to the manifest as a
deviation from the plan.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qasm3
from qiskit.primitives import StatevectorSampler

# ---------------------------------------------------------------------------
# Pre-registered values (criterion record, section 3)
# ---------------------------------------------------------------------------

PLAN = {"trials": 10, "shots": 10000, "seed": 20261208}
PIPELINE_Z = 5.0
ALPHA_GATE = 0.01
GATE_POWER = 0.8          # power quoted for the detectable difference
POS_CONTROL_THETA = 0.2

PREPARED = ("phi_plus", "prod_00", "prod_11", "prod_0plus", "pos_control")
REPORTED = ("phi_plus", "prod_00", "prod_11", "prod_0plus", "mix_00_11",
            "pos_control")
POS_CONTROL = "pos_control"

BASIS_ANGLE = {"Z": 0.0, "X": math.pi / 4}
# (gate label, basis of A, basis of B)
SETTINGS = (
    ("ab", "Z", "Z"),
    ("ab_prime", "Z", "X"),
    ("a_prime_b", "X", "Z"),
    ("a_prime_b_prime", "X", "X"),
)
LABELS = tuple(s[0] for s in SETTINGS)
D_LABELS = ("var_a__alice_a", "var_a__alice_a_prime",
            "var_b__bob_b", "var_b__bob_b_prime")

COUNT_KEYS = ("00", "01", "10", "11")       # "ba": out[1] out[0]
# outcome index = 2 * A + B  ->  A B = 00, 01, 10, 11
KEY_OF_INDEX = ("00", "10", "01", "11")     # the "ba" key of each index
SIGN_E = np.array([1, -1, -1, 1])
SIGN_A = np.array([1, 1, -1, -1])
SIGN_B = np.array([1, -1, 1, -1])

CRITERION_RECORD = (
    "2026-12-08_1134_bell_confounding_exp1_rerun_criterion.md",
    "f41823b4380147810c3e06c69352610b2937453a528f6ac7852b00124498c041",
)
GATE_FILE = (
    "selectivity_gate.py",
    "eabab37e64412d2f4c000cc9a11e877187d537fa96b6b7c38f65bb6badb02516",
)

NORMAL = statistics.NormalDist()
Z95 = NORMAL.inv_cdf(0.975)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def timestamps() -> dict:
    utc = dt.datetime.now(dt.timezone.utc)
    kst = utc.astimezone(dt.timezone(dt.timedelta(hours=9)))
    return {"utc": utc.isoformat(timespec="seconds"),
            "kst": kst.isoformat(timespec="seconds")}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n",
                    encoding="ascii")


def versions() -> dict:
    import qiskit
    import scipy
    return {"python": platform.python_version(),
            "qiskit": qiskit.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__}


def git_state(script: Path) -> dict:
    """Commit and cleanliness of this script, or None values outside git."""
    def run(args):
        return subprocess.run(args, cwd=script.parent, capture_output=True,
                              text=True, check=True).stdout.strip()
    try:
        commit = run(["git", "rev-parse", "HEAD"])
        dirty = bool(run(["git", "status", "--porcelain", "--", script.name]))
        return {"git_commit": commit, "git_dirty_script": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty_script": None}


def criterion_record_state(script: Path) -> dict:
    """Compare the criterion record with the hash pinned in this script."""
    name, expected = CRITERION_RECORD
    state = {"file": name, "sha256_expected": expected,
             "sha256_found": None, "verified": None}
    for parent in script.resolve().parents:
        candidate = parent / "docs" / "investigations" / name
        if candidate.is_file():
            found = sha256_file(candidate)
            state["sha256_found"] = found
            state["verified"] = (found == expected)
            break
    return state


def load_gate(script: Path, gate_path: Path | None = None):
    """Import the frozen gate. A file with another hash is refused."""
    name, expected = GATE_FILE
    path = gate_path or script.resolve().parent.parent / "ibm_chsh" / name
    if not path.is_file():
        raise SystemExit(f"gate file not found: {path}")
    found = sha256_file(path)
    if found != expected:
        raise SystemExit(f"gate file {path} has sha256 {found}, "
                         f"expected {expected}; not running")
    spec = importlib.util.spec_from_file_location("selectivity_gate", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["selectivity_gate"] = module
    spec.loader.exec_module(module)
    if tuple(module.SETTING_LABELS) != LABELS:
        raise SystemExit("gate setting labels differ from this script")
    state = {"file": name,
             "relative_path": os.path.relpath(path, script.resolve().parent),
             "sha256_expected": expected, "sha256_found": found,
             "verified": True}
    return module, state


# ---------------------------------------------------------------------------
# Part 1: exact values (plain numpy, no simulator)
# ---------------------------------------------------------------------------
# Convention: A is qubit 0 and B is qubit 1. A two-qubit basis state
# |b a> has index a + 2 * b, so an operator on A is kron(I, op) and an
# operator on B is kron(op, I).

I2 = np.eye(2)
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]])
PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]])
KET0 = np.array([1.0, 0.0])
KET1 = np.array([0.0, 1.0])
KET_PLUS = np.array([1.0, 1.0]) / math.sqrt(2.0)


def product_ket(ket_a: np.ndarray, ket_b: np.ndarray) -> np.ndarray:
    return np.kron(ket_b, ket_a)


def projector(ket: np.ndarray) -> np.ndarray:
    return np.outer(ket, ket.conj())


def observable(basis: str) -> np.ndarray:
    """cos(2 angle) Z + sin(2 angle) X: Z for angle 0, X for angle pi/4."""
    angle = BASIS_ANGLE[basis]
    return math.cos(2.0 * angle) * PAULI_Z + math.sin(2.0 * angle) * PAULI_X


def density_matrix(state: str, basis_b: str = "Z") -> np.ndarray:
    """Density matrix of a state. Only pos_control depends on B's basis."""
    if state == "phi_plus":
        ket = (product_ket(KET0, KET0) + product_ket(KET1, KET1)) / math.sqrt(2.0)
        return projector(ket)
    if state == "prod_00":
        return projector(product_ket(KET0, KET0))
    if state == "prod_11":
        return projector(product_ket(KET1, KET1))
    if state == "prod_0plus":
        return projector(product_ket(KET0, KET_PLUS))
    if state == "mix_00_11":
        return 0.5 * (density_matrix("prod_00") + density_matrix("prod_11"))
    if state == POS_CONTROL:
        if basis_b == "X":
            half = POS_CONTROL_THETA / 2.0
            ket_a = np.array([math.cos(half), math.sin(half)])
            return projector(product_ket(ket_a, KET0))
        return density_matrix("prod_00")
    raise ValueError(f"unknown state {state}")


def reduced_states(rho: np.ndarray):
    t = rho.reshape(2, 2, 2, 2)                 # indices [b, a, b', a']
    rho_a = np.einsum("bibj->ij", t)
    rho_b = np.einsum("iaja->ij", t)
    return rho_a, rho_b


def purity(rho: np.ndarray) -> float:
    return tidy(np.real(np.trace(rho @ rho)))


def entropy_bits(rho: np.ndarray) -> float:
    values = np.linalg.eigvalsh(rho)
    values = values[values > 1e-12]
    return tidy(max(0.0, -np.sum(values * np.log2(values))))


def tidy(value: float) -> float:
    """Remove rounding noise of order 1e-16 from an exact value."""
    value = float(value)
    for target in (-1.0, 0.0, 1.0, 2.0, 0.5):
        if abs(value - target) < 1e-12:
            return target
    return value


def expectations(rho: np.ndarray, basis_a: str, basis_b: str):
    """E, <A>, <B> for one setting."""
    op_a, op_b = observable(basis_a), observable(basis_b)
    e = tidy(np.real(np.trace(rho @ np.kron(op_b, op_a))))
    m_a = tidy(np.real(np.trace(rho @ np.kron(I2, op_a))))
    m_b = tidy(np.real(np.trace(rho @ np.kron(op_b, I2))))
    return e, m_a, m_b


def outcome_probabilities(e: float, m_a: float, m_b: float) -> list:
    """P(A, B) in the order of the outcome index 2 * A + B."""
    return [tidy((1.0 + SIGN_A[i] * m_a + SIGN_B[i] * m_b + SIGN_E[i] * e) / 4.0)
            for i in range(4)]


def exact_values() -> dict:
    out = {}
    for state in REPORTED:
        rho_ref = density_matrix(state)
        rho_a, rho_b = reduced_states(rho_ref)
        entry = {
            "purity_global": purity(rho_ref),
            "purity_a": purity(rho_a),
            "purity_b": purity(rho_b),
            "entropy_a_bits": entropy_bits(rho_a),
            "entropy_b_bits": entropy_bits(rho_b),
            "E": {}, "mA": {}, "mB": {}, "probabilities": {},
        }
        for label, basis_a, basis_b in SETTINGS:
            e, m_a, m_b = expectations(density_matrix(state, basis_b),
                                       basis_a, basis_b)
            entry["E"][label] = e
            entry["mA"][label] = m_a
            entry["mB"][label] = m_b
            entry["probabilities"][label] = outcome_probabilities(e, m_a, m_b)
        entry["E_ZZ"] = entry["E"]["ab"]
        entry["E_XX"] = entry["E"]["a_prime_b_prime"]
        entry["W"] = tidy(entry["E_ZZ"] + entry["E_XX"])
        out[state] = entry
    return out


# ---------------------------------------------------------------------------
# Part 2: circuits and sampling
# ---------------------------------------------------------------------------

def build_circuit(state: str, setting) -> QuantumCircuit:
    label, basis_a, basis_b = setting
    q = QuantumRegister(2, "q")                 # q[0] = A, q[1] = B
    out = ClassicalRegister(2, "out")
    qc = QuantumCircuit(q, out, name=f"{state}__{label}")
    if state == "phi_plus":
        qc.h(q[0])
        qc.cx(q[0], q[1])
    elif state == "prod_00":
        pass
    elif state == "prod_11":
        qc.x(q[0])
        qc.x(q[1])
    elif state == "prod_0plus":
        qc.h(q[1])
    elif state == POS_CONTROL:
        # deliberate signaling: A's preparation depends on B's setting
        if basis_b == "X":
            qc.ry(POS_CONTROL_THETA, q[0])
    else:
        raise ValueError(f"unknown state {state}")
    qc.barrier(q[0], q[1])
    if basis_a == "X":
        qc.ry(-2.0 * BASIS_ANGLE["X"], q[0])
    if basis_b == "X":
        qc.ry(-2.0 * BASIS_ANGLE["X"], q[1])
    qc.measure(q[0], out[0])
    qc.measure(q[1], out[1])
    return qc


def check_distinct(seeds: list) -> None:
    if len(set(seeds)) != len(seeds):
        raise SystemExit("two runs would get the same seed; "
                         "choose another base seed")


def derive_seeds(seed: int, n: int) -> list:
    """One seed per run, from independent children of the base seed."""
    children = np.random.SeedSequence(seed).spawn(n)
    seeds = [int(child.generate_state(1)[0]) for child in children]
    check_distinct(seeds)
    return seeds


def run_sampling(trials: int, shots: int, seed: int):
    circuits = {(state, s[0]): build_circuit(state, s)
                for state in PREPARED for s in SETTINGS}
    runs = [(state, label, t) for state in PREPARED for label in LABELS
            for t in range(trials)]
    seeds = derive_seeds(seed, len(runs))
    counts = {state: {label: [] for label in LABELS} for state in PREPARED}
    seed_table = {state: {label: [] for label in LABELS} for state in PREPARED}
    for (state, label, _trial), run_seed in zip(runs, seeds):
        # one sampler and one generator per run
        sampler = StatevectorSampler(seed=np.random.default_rng(run_seed))
        pub = sampler.run([circuits[(state, label)]], shots=shots).result()[0]
        raw = pub.data.out.get_counts()
        counts[state][label].append({k: int(raw.get(k, 0)) for k in COUNT_KEYS})
        seed_table[state][label].append(run_seed)
    return circuits, counts, seed_table


# ---------------------------------------------------------------------------
# Part 3: estimates, gate, pipeline check
# ---------------------------------------------------------------------------

def counts_array(counts_state: dict) -> np.ndarray:
    """Counts with shape (trials, 4 settings, 4 outcomes)."""
    trials = len(counts_state[LABELS[0]])
    arr = np.zeros((trials, 4, 4), dtype=np.int64)
    for k, label in enumerate(LABELS):
        for t, c in enumerate(counts_state[label]):
            arr[t, k] = [c[key] for key in KEY_OF_INDEX]
    return arr


def all_arrays(counts: dict) -> dict:
    arrays = {state: counts_array(counts[state]) for state in PREPARED}
    arrays["mix_00_11"] = arrays["prod_00"] + arrays["prod_11"]
    return arrays


def point_stats(counts: np.ndarray) -> dict:
    """counts: (..., 4 settings, 4 outcomes)."""
    n = counts.sum(axis=-1)
    e = (counts * SIGN_E).sum(axis=-1) / n
    m_a = (counts * SIGN_A).sum(axis=-1) / n
    m_b = (counts * SIGN_B).sum(axis=-1) / n
    d = np.stack([
        m_a[..., 0] - m_a[..., 1],   # A in Z: B in Z vs B in X
        m_a[..., 2] - m_a[..., 3],   # A in X: B in Z vs B in X
        m_b[..., 0] - m_b[..., 2],   # B in Z: A in Z vs A in X
        m_b[..., 1] - m_b[..., 3],   # B in X: A in Z vs A in X
    ], axis=-1)
    return {"n": n, "E": e, "mA": m_a, "mB": m_b, "d": d}


def wilson(k: int, n: int) -> list:
    p = k / n
    denom = 1.0 + Z95 ** 2 / n
    centre = (p + Z95 ** 2 / (2 * n)) / denom
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def sample_sd(values) -> float | None:
    values = [float(v) for v in values]
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def run_gate(gate_module, pooled: np.ndarray) -> dict:
    """pooled: (4 settings, 4 outcomes)."""
    marg, n_per = {}, {}
    for k, label in enumerate(LABELS):
        c = pooled[k]
        marg[label] = {"var_a_count_1": int(c[2] + c[3]),
                       "var_b_count_1": int(c[1] + c[3])}
        n_per[label] = int(c.sum())
    return asdict(gate_module.check_marginal_selectivity(marg, n_per, ALPHA_GATE))


def analyse_state(arr: np.ndarray, theory: dict, gate_module) -> dict:
    """arr: (trials, 4 settings, 4 outcomes)."""
    pooled = arr.sum(axis=0)
    ps = point_stats(pooled)
    ts = point_stats(arr)
    n = int(ps["n"][0])
    if not (ps["n"] == n).all():
        raise RuntimeError("unequal shots across settings")

    correlators = {}
    for k, label in enumerate(LABELS):
        same = int(pooled[k][0] + pooled[k][3])
        lo, hi = wilson(same, n)
        correlators[label] = {"estimate": float(ps["E"][k]),
                              "ci95": [2.0 * lo - 1.0, 2.0 * hi - 1.0],
                              "same_outcome_shots": same, "n": n,
                              "theory": theory["E"][label]}

    e_zz, e_xx = float(ps["E"][0]), float(ps["E"][3])
    w = e_zz + e_xx
    se_w = math.sqrt(max(1.0 - e_zz ** 2, 0.0) / n
                     + max(1.0 - e_xx ** 2, 0.0) / n)
    w_trials = ts["E"][:, 0] + ts["E"][:, 3]
    z_sum = NORMAL.inv_cdf(1.0 - ALPHA_GATE / 4.0 / 2.0) + NORMAL.inv_cdf(GATE_POWER)

    return {
        "trials": int(arr.shape[0]),
        "shots_per_setting_total": n,
        "E": correlators,
        "mA": {label: float(ps["mA"][k]) for k, label in enumerate(LABELS)},
        "mB": {label: float(ps["mB"][k]) for k, label in enumerate(LABELS)},
        "E_ZZ": e_zz,
        "E_XX": e_xx,
        "W": {"estimate": w, "se": se_w,
              "ci95_normal": [w - Z95 * se_w, w + Z95 * se_w],
              "theory": theory["W"]},
        "by_trial": {"E_ZZ": [float(v) for v in ts["E"][:, 0]],
                     "E_XX": [float(v) for v in ts["E"][:, 3]],
                     "W": [float(v) for v in w_trials]},
        "trial_sd": {"E_ZZ": sample_sd(ts["E"][:, 0]),
                     "E_XX": sample_sd(ts["E"][:, 3]),
                     "W": sample_sd(w_trials)},
        "d": {lab: float(ps["d"][i]) for i, lab in enumerate(D_LABELS)},
        "delta_hat": float(np.abs(ps["d"]).sum()),
        "gate": run_gate(gate_module, pooled),
        # marginal-expectation difference the gate detects with the quoted
        # power at this sample size (normal approximation, marginals near 0)
        "gate_detectable_difference": z_sum * math.sqrt(2.0 / n),
    }


def analyse(counts: dict, exact: dict, gate_module) -> dict:
    arrays = all_arrays(counts)
    return {state: analyse_state(arrays[state], exact[state], gate_module)
            for state in REPORTED}


def is_deterministic(probabilities: list) -> bool:
    return max(probabilities) > 1.0 - 1e-9


def pipeline_check(finite: dict, exact: dict, counts: dict) -> dict:
    """Implementation check only. It does not interpret the result."""
    problems = []

    # 1. pooled estimates against the exact values
    for state in REPORTED:
        n = finite[state]["shots_per_setting_total"]
        for label in LABELS:
            pairs = (("E", finite[state]["E"][label]["estimate"]),
                     ("mA", finite[state]["mA"][label]),
                     ("mB", finite[state]["mB"][label]))
            for key, got in pairs:
                want = exact[state][key][label]
                tol = PIPELINE_Z * math.sqrt(max(1.0 - want * want, 0.0) / n) + 1e-9
                if abs(got - want) > tol:
                    problems.append(f"{state} {key}[{label}] = {got:.5f}, "
                                    f"exact value {want:.5f}")

    # 2. independence of the random streams
    def series(state, label):
        return [tuple(c[k] for k in COUNT_KEYS) for c in counts[state][label]]

    random_circuits = [(state, label) for state in PREPARED for label in LABELS
                       if not is_deterministic(exact[state]["probabilities"][label])]
    for state, label in random_circuits:
        s = series(state, label)
        if len(s) > 1 and len(set(s)) == 1:
            problems.append(f"{state} {label}: all trials gave the same counts; "
                            "check that the random streams are independent")
    for i, first in enumerate(random_circuits):
        for second in random_circuits[i + 1:]:
            if series(*first) == series(*second):
                problems.append(f"{first[0]} {first[1]} and {second[0]} "
                                f"{second[1]}: identical counts in every trial; "
                                "check that the random streams are independent")

    # 3. the positive control must fail the gate
    if finite[POS_CONTROL]["gate"]["passed"]:
        problems.append("pos_control passed the gate; the gate or the "
                        "control circuit is not working")

    return {"z": PIPELINE_Z, "problems": problems, "ok": not problems}


def non_control_gate_failures(finite: dict) -> list:
    return [state for state in REPORTED
            if state != POS_CONTROL and not finite[state]["gate"]["passed"]]


def print_report(exact: dict, finite: dict, check: dict, used: dict) -> None:
    print("exact values (no sampling)")
    print("  state        Tr rho^2  Tr rhoA^2  Tr rhoB^2   S(A)   S(B)"
          "    E_ZZ    E_XX       W")
    for state in REPORTED:
        if state == POS_CONTROL:
            continue
        x = exact[state]
        print(f"  {state:<11}  {x['purity_global']:8.3f}  {x['purity_a']:9.3f}"
              f"  {x['purity_b']:9.3f}  {x['entropy_a_bits']:5.3f}"
              f"  {x['entropy_b_bits']:5.3f}  {x['E_ZZ']:6.3f}  {x['E_XX']:6.3f}"
              f"  {x['W']:6.3f}")
    print(f"finite-shot simulation: {used['trials']} trials x {used['shots']} "
          f"shots per circuit, seed {used['seed']}")
    print("  state         E_ZZ [95% interval]            "
          "E_XX [95% interval]            W [95% interval]")
    for state in REPORTED:
        f = finite[state]
        zz, xx, w = f["E"]["ab"], f["E"]["a_prime_b_prime"], f["W"]
        print(f"  {state:<11}  {zz['estimate']:+.5f} [{zz['ci95'][0]:+.5f}, "
              f"{zz['ci95'][1]:+.5f}]  {xx['estimate']:+.5f} "
              f"[{xx['ci95'][0]:+.5f}, {xx['ci95'][1]:+.5f}]  "
              f"{w['estimate']:+.5f} [{w['ci95_normal'][0]:+.5f}, "
              f"{w['ci95_normal'][1]:+.5f}]")
    print(f"marginal-selectivity gate (alpha {ALPHA_GATE}, Bonferroni over "
          "four tests)")
    print("  state         gate    delta_hat   detectable   smallest p")
    for state in REPORTED:
        f = finite[state]
        g = f["gate"]
        verdict = "pass" if g["passed"] else "FAIL"
        print(f"  {state:<11}   {verdict:<4}    {f['delta_hat']:.5f}     "
              f"{f['gate_detectable_difference']:.5f}     "
              f"{min(g['per_test_pvalues'].values()):.3g}")
    for state in non_control_gate_failures(finite):
        print(f"  note: gate FAIL for {state}. Under a correct implementation "
              "this happens by chance with probability at most 0.01; "
              "see section 3.5 of the criterion record.")
    if check["ok"]:
        print("pipeline check: no problems")
    else:
        print("pipeline check: PROBLEMS (investigate before reporting)")
        for p in check["problems"]:
            print(f"  - {p}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path,
                        help="output folder (must be empty or absent)")
    parser.add_argument("--trials", type=int, default=PLAN["trials"])
    parser.add_argument("--shots", type=int, default=PLAN["shots"])
    parser.add_argument("--seed", type=int, default=PLAN["seed"])
    parser.add_argument("--gate", type=Path, default=None,
                        help="path of selectivity_gate.py "
                             "(default: ../ibm_chsh/selectivity_gate.py)")
    args = parser.parse_args(argv)

    script = Path(__file__).resolve()
    gate_module, gate_state = load_gate(script, args.gate)

    out_dir: Path = args.out
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} exists and is not empty")
    out_dir.mkdir(parents=True, exist_ok=True)

    used = {"trials": args.trials, "shots": args.shots, "seed": args.seed}
    deviation = {k: {"plan": PLAN[k], "used": used[k]}
                 for k in PLAN if used[k] != PLAN[k]} or None

    manifest = {
        "schema": "bell_exp1_rerun_v1",
        "created": timestamps(),
        "status": "STARTED",
        "plan": PLAN,
        "used": used,
        "deviation_from_plan": deviation,
        "criteria": {"pipeline_z": PIPELINE_Z, "alpha_gate": ALPHA_GATE,
                     "gate_power": GATE_POWER,
                     "pos_control_theta": POS_CONTROL_THETA},
        "states_prepared": list(PREPARED),
        "states_reported": list(REPORTED),
        "settings": {label: {"A": a, "B": b} for label, a, b in SETTINGS},
        "simulator": {"class": "qiskit.primitives.StatevectorSampler",
                      "noise": None, "jobs": "one per circuit",
                      "seeding": "one numpy Generator per run"},
        "versions": versions(),
        "script": {"file": script.name, "sha256": sha256_file(script),
                   **git_state(script)},
        "gate": gate_state,
        "criterion_record": criterion_record_state(script),
    }
    write_json(out_dir / "manifest.json", manifest)
    write_json(out_dir / "manifest_private.json",
               {"hostname": socket.gethostname(), "argv": sys.argv,
                "out_dir": str(out_dir.resolve())})

    exact = exact_values()
    circuits, counts, seed_table = run_sampling(args.trials, args.shots,
                                                args.seed)
    finite = analyse(counts, exact, gate_module)
    check = pipeline_check(finite, exact, counts)

    write_json(out_dir / "counts.json",
               {"key_order": "ba (out[1] out[0])", "counts": counts,
                "run_seeds": seed_table,
                "circuits_qasm3": {f"{state}__{label}": qasm3.dumps(qc)
                                   for (state, label), qc in circuits.items()}})

    manifest["status"] = "COMPLETED"
    manifest["finished"] = timestamps()
    write_json(out_dir / "manifest.json", manifest)
    write_json(out_dir / "analysis.json",
               {"manifest_sha256": sha256_file(out_dir / "manifest.json"),
                "exact": exact, "finite_shot": finite,
                "gate_failures_non_control": non_control_gate_failures(finite),
                "pipeline_check": check})

    if deviation:
        print(f"deviation from plan: {deviation}")
    print_report(exact, finite, check, used)
    print(f"wrote {out_dir}/manifest.json, counts.json, analysis.json")
    return 0 if check["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
