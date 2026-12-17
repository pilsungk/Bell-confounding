#!/usr/bin/env python3
"""Rerun of Experiment 3 (Confounding Strength for states of varying
entanglement) of the Bell-Confounding manuscript.

Why a rerun
-----------
The data of the first run (August 2025, qiskit 1.4.3) hold the trial
values of S only: no counts, no fixed seeds, no versions. This script
repeats the same design with qiskit 2 and stores counts, seeds, versions
and its own hash, like the reruns of Experiments 1 and 4.

No pre-registration record
--------------------------
This experiment applies no decision rule and attaches no pass or fail.
The expected value is known in closed form,

    CS(theta) = (1 + sin(2 theta)) / sqrt(2),

and the run only shows that the implementation agrees with it. There is
therefore no criterion record. What guards against choosing a convenient
sample is the order of the commits: this script, with the seed in PLAN,
is committed before the run; the run is made once; its output is reported
as it is.

What the script does
--------------------
1. Exact check (no sampling): the statevector of every circuit, without
   its measurements, gives the four correlators and S for every theta.
   Each correlator must equal its closed form, in the order of the
   settings below 1/sqrt(2), 1/sqrt(2), sin(2 theta)/sqrt(2) and
   -sin(2 theta)/sqrt(2), and S must equal sqrt(2) * (1 + sin(2 theta)),
   all within 1e-10. This checks the state preparation and the basis
   rotations of every circuit.
2. Finite-shot simulation: 25 values of theta x 4 setting pairs x
   5 trials x 10000 shots on a noise-free simulator.
3. Estimates from the counts: S and CS = |S| / 2 for every theta (per
   trial and pooled), the standard error from the pooled counts, and the
   summary numbers that the manuscript quotes.
4. Pipeline check. It flags implementation problems only.

States, settings and S (manuscript, Sections 4.1 and 4.4)
---------------------------------------------------------
- psi(theta) = cos(theta) |00> + sin(theta) |11>: ry(2 theta) on A, then
  CX from A to B. theta takes 25 equally spaced values in [0, pi/2].
  Concurrence C = sin(2 theta).
- A measurement at angle x is a measurement of cos(2x) Z + sin(2x) X,
  made by ry(-2x) before a Z measurement. Bit 0 is the outcome +1.
- a = 0, a' = pi/4, b = pi/8, b' = -pi/8.
- S = E(a,b) + E(a,b') + E(a',b) - E(a',b'). One sign combination, no
  maximisation over equivalent combinations.

What the numbers do and do not say
----------------------------------
- The relation above holds for this family of states and these fixed
  settings only. It is not a general relation between entanglement and
  the CHSH value, and CS at fixed settings is not a measure of
  entanglement.
- CS > 1 (the bound of local hidden-variable models) needs C > sqrt(2)-1
  at these settings. Entangled states below that value have CS <= 1.
- An estimate above sqrt(2) can occur in a finite sample. It is not a
  violation of the quantum bound.
- No pass/fail value for the experiment is produced.

Simulator notes (observed with qiskit 2.6.1)
--------------------------------------------
- StatevectorSampler is sufficient: the circuits contain no mid-circuit
  measurement and no reset.
- With an integer seed, two circuits in one job share one random stream.
  Every run therefore gets its own sampler with its own generator,
  seeded from numpy SeedSequence.

Usage
-----
    python exp3_cs_sweep_rerun.py --out runs/exp3

--theta-points, --trials, --shots and --seed exist for development
checks. Any value that differs from PLAN is written to the manifest as a
deviation from the plan.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qasm3
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector

# ---------------------------------------------------------------------------
# Fixed values
# ---------------------------------------------------------------------------

PLAN = {"theta_points": 25, "trials": 5, "shots": 10000, "seed": 20261213}
EXACT_TOL = 1e-10          # exact check of S against the closed form
PIPELINE_Z = 5.0           # an estimate further than this many standard
                           # errors from its ideal value is investigated

ANGLE_A = 0.0
ANGLE_A_PRIME = math.pi / 4
ANGLE_B = math.pi / 8
ANGLE_B_PRIME = -math.pi / 8

# (label, angle of A, angle of B, sign in S)
SETTINGS = (
    ("ab", ANGLE_A, ANGLE_B, 1),
    ("ab_prime", ANGLE_A, ANGLE_B_PRIME, 1),
    ("a_prime_b", ANGLE_A_PRIME, ANGLE_B, 1),
    ("a_prime_b_prime", ANGLE_A_PRIME, ANGLE_B_PRIME, -1),
)
LABELS = tuple(s[0] for s in SETTINGS)
S_SIGNS = np.array([s[3] for s in SETTINGS], dtype=float)

COUNT_KEYS = ("00", "01", "10", "11")       # "ba": out[1] out[0]
SIGN_E = np.array([1.0, -1.0, -1.0, 1.0])   # +1 when the two bits agree

CS_SEPARABLE = 1.0 / math.sqrt(2.0)   # largest CS of a separable state here
CS_LHV = 1.0                          # bound of local hidden-variable models
CS_QUANTUM = math.sqrt(2.0)           # quantum bound
C_THRESHOLD = math.sqrt(2.0) - 1.0    # CS > 1 needs C above this value

Z95 = statistics.NormalDist().inv_cdf(0.975)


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
    return {"python": platform.python_version(),
            "qiskit": qiskit.__version__,
            "numpy": np.__version__}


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


def theta_values(n: int) -> list:
    """n equally spaced values in [0, pi/2], both ends included."""
    if n < 2:
        raise SystemExit("--theta-points must be at least 2")
    return [k * (math.pi / 2.0) / (n - 1) for k in range(n)]


def concurrence(theta: float) -> float:
    return math.sin(2.0 * theta)


def cs_ideal(theta: float) -> float:
    return (1.0 + math.sin(2.0 * theta)) / math.sqrt(2.0)


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------

def build_circuit(k: int, theta: float, setting) -> QuantumCircuit:
    label, angle_a, angle_b, _sign = setting
    q = QuantumRegister(2, "q")                 # q[0] = A, q[1] = B
    out = ClassicalRegister(2, "out")
    qc = QuantumCircuit(q, out, name=f"theta{k:02d}__{label}")
    qc.ry(2.0 * theta, q[0])
    qc.cx(q[0], q[1])
    qc.barrier(q[0], q[1])
    if angle_a != 0.0:
        qc.ry(-2.0 * angle_a, q[0])
    if angle_b != 0.0:
        qc.ry(-2.0 * angle_b, q[1])
    qc.measure(q[0], out[0])
    qc.measure(q[1], out[1])
    return qc


def build_all(thetas: list) -> dict:
    return {(k, s[0]): build_circuit(k, theta, s)
            for k, theta in enumerate(thetas) for s in SETTINGS}


# ---------------------------------------------------------------------------
# Part 1: exact check (statevector of each circuit, no sampling)
# ---------------------------------------------------------------------------

def exact_correlator(qc: QuantumCircuit) -> float:
    """E of the two outcome bits from the statevector before measurement."""
    bare = qc.remove_final_measurements(inplace=False)
    probs = Statevector.from_instruction(bare).probabilities()
    # index i = A + 2 * B; the outcomes agree for i = 0 and i = 3
    return float(probs[0] + probs[3] - probs[1] - probs[2])


def ideal_correlators(theta: float) -> list:
    """Closed-form E of the four setting pairs, in the order of SETTINGS.

    psi(theta) has <ZZ> = 1, <XX> = sin(2 theta) and <ZX> = <XZ> = 0, and
    the settings are Z or X for A and (Z + X)/sqrt(2) or (Z - X)/sqrt(2)
    for B. The values are written out here and not derived from the
    angle constants, so that a wrong constant cannot hide.
    """
    r = 1.0 / math.sqrt(2.0)
    s = math.sin(2.0 * theta)
    return [r, r, s * r, -s * r]


def exact_check(thetas: list, circuits: dict) -> dict:
    points = []
    worst_s = 0.0
    worst_e = 0.0
    for k, theta in enumerate(thetas):
        e = [exact_correlator(circuits[(k, label)]) for label in LABELS]
        e_formula = ideal_correlators(theta)
        diff_e = [abs(x - y) for x, y in zip(e, e_formula)]
        s_circuit = float(np.dot(S_SIGNS, e))
        s_formula = math.sqrt(2.0) * (1.0 + math.sin(2.0 * theta))
        diff_s = abs(s_circuit - s_formula)
        worst_s = max(worst_s, diff_s)
        worst_e = max(worst_e, max(diff_e))
        points.append({"theta_index": k,
                       "E_circuit": dict(zip(LABELS, e)),
                       "E_formula": dict(zip(LABELS, e_formula)),
                       "abs_difference_E": dict(zip(LABELS, diff_e)),
                       "S_circuit": s_circuit, "S_formula": s_formula,
                       "abs_difference_S": diff_s})
    return {"tolerance": EXACT_TOL,
            "max_abs_difference_S": worst_s,
            "max_abs_difference_E": worst_e,
            "within_tolerance": max(worst_s, worst_e) <= EXACT_TOL,
            "points": points}


# ---------------------------------------------------------------------------
# Part 2: sampling
# ---------------------------------------------------------------------------

def derive_seeds(seed: int, n: int) -> list:
    """One seed per run, from independent children of the base seed."""
    children = np.random.SeedSequence(seed).spawn(n)
    seeds = [int(child.generate_state(1)[0]) for child in children]
    if len(set(seeds)) != len(seeds):
        raise SystemExit("two runs would get the same seed; "
                         "choose another base seed")
    return seeds


def run_sampling(circuits: dict, n_theta: int, trials: int, shots: int,
                 seed: int):
    runs = [(k, label, t) for k in range(n_theta) for label in LABELS
            for t in range(trials)]
    seeds = derive_seeds(seed, len(runs))
    counts = [{label: [] for label in LABELS} for _ in range(n_theta)]
    seed_table = [{label: [] for label in LABELS} for _ in range(n_theta)]
    for (k, label, trial), run_seed in zip(runs, seeds):
        # one sampler and one generator per run
        sampler = StatevectorSampler(seed=np.random.default_rng(run_seed))
        pub = sampler.run([circuits[(k, label)]], shots=shots).result()[0]
        raw = pub.data.out.get_counts()
        entry = {key: int(raw.get(key, 0)) for key in COUNT_KEYS}
        # integrity of the raw data: every shot must be in one of the four
        # expected keys. Otherwise the estimates below would be wrong or
        # undefined without any sign of it, so the run stops here.
        if set(raw) - set(COUNT_KEYS) or sum(entry.values()) != shots:
            raise SystemExit(f"theta index {k}, {label}, trial {trial}: "
                             f"counts {dict(raw)} do not hold {shots} shots "
                             f"in the keys {COUNT_KEYS}; not continuing")
        counts[k][label].append(entry)
        seed_table[k][label].append(run_seed)
    return counts, seed_table


# ---------------------------------------------------------------------------
# Part 3: estimates and summary
# ---------------------------------------------------------------------------

def counts_array(counts_theta: dict) -> np.ndarray:
    """Counts with shape (trials, 4 settings, 4 outcomes)."""
    trials = len(counts_theta[LABELS[0]])
    arr = np.zeros((trials, 4, 4), dtype=np.int64)
    for j, label in enumerate(LABELS):
        for t, c in enumerate(counts_theta[label]):
            arr[t, j] = [c[key] for key in COUNT_KEYS]
    return arr


def analyse_point(k: int, theta: float, counts_theta: dict) -> dict:
    arr = counts_array(counts_theta)
    trials = arr.shape[0]
    # per trial
    n_trial = arr.sum(axis=-1)                            # (trials, 4)
    e_trial = (arr * SIGN_E).sum(axis=-1) / n_trial
    s_trial = e_trial @ S_SIGNS                           # (trials,)
    cs_trial = np.abs(s_trial) / 2.0
    # pooled over the trials
    pooled = arr.sum(axis=0)                              # (4, 4)
    n_pool = pooled.sum(axis=-1)
    e_pool = (pooled * SIGN_E).sum(axis=-1) / n_pool
    s_pool = float(e_pool @ S_SIGNS)
    cs_pool = abs(s_pool) / 2.0
    # standard error of S from the pooled counts: independent settings,
    # each correlator is a mean of +1/-1 values with variance 1 - E^2
    se_s = math.sqrt(float(np.sum((1.0 - e_pool ** 2) / n_pool)))
    se_cs = se_s / 2.0
    cs_mean = float(np.mean(cs_trial))
    ideal = cs_ideal(theta)
    deviation = cs_mean - ideal
    return {
        "theta_index": k,
        "theta_rad": theta,
        "theta_deg": math.degrees(theta),
        "concurrence": concurrence(theta),
        "cs_ideal": ideal,
        "n_per_setting": [int(v) for v in n_pool],
        "E_pooled": dict(zip(LABELS, [float(v) for v in e_pool])),
        "S_trials": [float(v) for v in s_trial],
        "cs_trials": [float(v) for v in cs_trial],
        "cs_mean": cs_mean,
        "cs_sd_trials": (float(np.std(cs_trial, ddof=1))
                         if trials > 1 else None),
        "S_pooled": s_pool,
        "cs_pooled": cs_pool,
        "se_cs": se_cs,
        "ci95_normal": [cs_mean - Z95 * se_cs, cs_mean + Z95 * se_cs],
        "deviation": deviation,
        "z": deviation / se_cs,
    }


def summarise(points: list) -> dict:
    cs = np.array([p["cs_mean"] for p in points])
    ideal = np.array([p["cs_ideal"] for p in points])
    conc = np.array([p["concurrence"] for p in points])
    se = np.array([p["se_cs"] for p in points])
    dev = cs - ideal
    n = len(points)

    # R^2 against the closed form (no fitted parameter)
    ss_res = float(np.sum(dev ** 2))
    ss_tot = float(np.sum((cs - cs.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot

    # least-squares line of CS on C
    slope = float(np.sum((conc - conc.mean()) * (cs - cs.mean()))
                  / np.sum((conc - conc.mean()) ** 2))
    intercept = float(cs.mean() - slope * conc.mean())

    i_dev = int(np.argmax(np.abs(dev)))
    i_max = int(np.argmax(cs))

    entangled = [i for i in range(n) if conc[i] > 1e-12]
    above = [i for i in entangled if conc[i] > C_THRESHOLD]
    below = [i for i in entangled if conc[i] <= C_THRESHOLD]

    def group(indices: list) -> dict:
        if not indices:
            return {"count": 0}
        values = cs[indices]
        # a group need not be one interval of theta: list its points
        return {"count": len(indices),
                "theta_indices": list(indices),
                "theta_deg": [points[i]["theta_deg"] for i in indices],
                "cs_min": float(values.min()),
                "cs_max": float(values.max()),
                "estimates_above_separable_max":
                    int(np.sum(values > CS_SEPARABLE)),
                "estimates_above_lhv_bound": int(np.sum(values > CS_LHV))}

    # theta and pi/2 - theta: different states, same concurrence
    pair_diff = [abs(float(cs[i] - cs[n - 1 - i])) for i in range(n // 2)]

    return {
        "points": n,
        "r_squared_vs_ideal": r_squared,
        "fit_cs_on_concurrence": {"slope": slope, "intercept": intercept,
                                  "ideal_both": CS_SEPARABLE},
        "deviation_from_ideal": {
            "mean_abs": float(np.mean(np.abs(dev))),
            "max_abs": float(np.abs(dev[i_dev])),
            "max_abs_theta_index": i_dev,
            "max_abs_theta_deg": points[i_dev]["theta_deg"],
            "max_abs_z": float(np.max(np.abs(dev / se))),
        },
        "se_cs_range": [float(se.min()), float(se.max())],
        "ends": {"cs_first": float(cs[0]), "cs_last": float(cs[-1]),
                 "ideal": CS_SEPARABLE},
        "largest_estimate": {
            "cs": float(cs[i_max]),
            "theta_index": i_max,
            "theta_deg": points[i_max]["theta_deg"],
            "minus_quantum_bound": float(cs[i_max] - CS_QUANTUM),
            "minus_quantum_bound_in_se": float((cs[i_max] - CS_QUANTUM)
                                               / se[i_max]),
        },
        "bounds": {"separable_max": CS_SEPARABLE, "lhv": CS_LHV,
                   "quantum": CS_QUANTUM, "concurrence_threshold": C_THRESHOLD},
        "entangled_points": group(entangled),
        "entangled_above_threshold": group(above),
        "entangled_below_threshold": group(below),
        "distinct_concurrence_values":
            len({round(float(c), 12) for c in conc}),
        "symmetric_pairs": {"count": len(pair_diff),
                            "max_abs_difference":
                                max(pair_diff) if pair_diff else None},
    }


def pipeline_check(exact: dict, points: list, counts: list) -> dict:
    """Implementation problems only. Not a criterion for the experiment."""
    problems = []
    if not exact["within_tolerance"]:
        problems.append("exact values differ from the closed forms: S by "
                        f"{exact['max_abs_difference_S']:.3e}, a correlator "
                        f"by {exact['max_abs_difference_E']:.3e}")
    for p in points:
        if abs(p["z"]) > PIPELINE_Z:
            problems.append(f"theta index {p['theta_index']}: CS is "
                            f"{p['z']:+.2f} standard errors from the ideal")
        if abs(p["cs_mean"] - p["cs_pooled"]) > 1e-9:
            problems.append(f"theta index {p['theta_index']}: mean of the "
                            "trial values differs from the pooled value")
    for k, counts_theta in enumerate(counts):
        for label in LABELS:
            trials = counts_theta[label]
            if len(trials) > 1 and all(t == trials[0] for t in trials):
                problems.append(f"theta index {k}, {label}: all trials "
                                "returned the same counts")
    return {"z": PIPELINE_Z, "problems": problems, "ok": not problems}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(exact: dict, points: list, summary: dict, check: dict,
                 used: dict) -> None:
    print(f"theta points {used['theta_points']}, trials {used['trials']}, "
          f"shots {used['shots']}, seed {used['seed']}")
    print(f"exact check: max difference from the closed forms "
          f"{exact['max_abs_difference_S']:.2e} for S and "
          f"{exact['max_abs_difference_E']:.2e} for a correlator "
          f"(tolerance {EXACT_TOL:.0e})")
    print("  k  theta_deg   C        CS_ideal  CS_mean   se       z")
    for p in points:
        print(f"  {p['theta_index']:>2}  {p['theta_deg']:>7.3f}  "
              f"{p['concurrence']:.4f}   {p['cs_ideal']:.5f}   "
              f"{p['cs_mean']:.5f}   {p['se_cs']:.5f}  {p['z']:+.2f}")
    dev = summary["deviation_from_ideal"]
    fit = summary["fit_cs_on_concurrence"]
    top = summary["largest_estimate"]
    print(f"R^2 against the ideal value: {summary['r_squared_vs_ideal']:.7f}")
    print(f"fit of CS on C: slope {fit['slope']:.6f}, intercept "
          f"{fit['intercept']:.6f} (ideal {fit['ideal_both']:.6f} for both)")
    print(f"|deviation|: mean {dev['mean_abs']:.5f}, max {dev['max_abs']:.5f} "
          f"at {dev['max_abs_theta_deg']:.2f} deg; largest |z| "
          f"{dev['max_abs_z']:.2f}")
    print(f"largest estimate: {top['cs']:.5f} at {top['theta_deg']:.2f} deg "
          f"({top['minus_quantum_bound']:+.5f} from sqrt(2), "
          f"{top['minus_quantum_bound_in_se']:+.2f} se)")
    if check["ok"]:
        print("pipeline check: no problems")
    else:
        print("pipeline check: PROBLEMS (investigate before reporting)")
        for problem in check["problems"]:
            print(f"  - {problem}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path,
                        help="output folder (must be empty or absent)")
    parser.add_argument("--theta-points", type=int,
                        default=PLAN["theta_points"])
    parser.add_argument("--trials", type=int, default=PLAN["trials"])
    parser.add_argument("--shots", type=int, default=PLAN["shots"])
    parser.add_argument("--seed", type=int, default=PLAN["seed"])
    args = parser.parse_args(argv)

    script = Path(__file__).resolve()
    out_dir: Path = args.out
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} exists and is not empty")
    out_dir.mkdir(parents=True, exist_ok=True)

    used = {"theta_points": args.theta_points, "trials": args.trials,
            "shots": args.shots, "seed": args.seed}
    deviation = {key: {"plan": PLAN[key], "used": used[key]}
                 for key in PLAN if used[key] != PLAN[key]} or None

    manifest = {
        "schema": "bell_exp3_rerun_v1",
        "created": timestamps(),
        "status": "STARTED",
        "plan": PLAN,
        "used": used,
        "deviation_from_plan": deviation,
        "criterion_record": None,
        "checks": {"exact_tolerance": EXACT_TOL, "pipeline_z": PIPELINE_Z},
        "state": "cos(theta) |00> + sin(theta) |11>: ry(2 theta) on A, "
                 "CX from A to B",
        "theta": "equally spaced in [0, pi/2], both ends included",
        "settings": {label: {"A": a, "B": b, "sign_in_S": sign}
                     for label, a, b, sign in SETTINGS},
        "measurement": "ry(-2 angle) before a Z measurement; bit 0 is +1",
        "simulator": {"class": "qiskit.primitives.StatevectorSampler",
                      "noise": None, "jobs": "one per circuit",
                      "seeding": "one numpy Generator per run"},
        "versions": versions(),
        "script": {"file": script.name, "sha256": sha256_file(script),
                   **git_state(script)},
    }
    write_json(out_dir / "manifest.json", manifest)

    thetas = theta_values(args.theta_points)
    circuits = build_all(thetas)
    exact = exact_check(thetas, circuits)
    counts, seed_table = run_sampling(circuits, len(thetas), args.trials,
                                      args.shots, args.seed)
    points = [analyse_point(k, theta, counts[k])
              for k, theta in enumerate(thetas)]
    summary = summarise(points)
    check = pipeline_check(exact, points, counts)

    write_json(out_dir / "counts.json",
               {"key_order": "ba (out[1] out[0])",
                "theta_rad": thetas,
                "counts": counts,
                "run_seeds": seed_table,
                "circuits_qasm3": {f"theta{k:02d}__{label}": qasm3.dumps(qc)
                                   for (k, label), qc in circuits.items()}})

    manifest["status"] = "COMPLETED"
    manifest["finished"] = timestamps()
    write_json(out_dir / "manifest.json", manifest)
    write_json(out_dir / "analysis.json",
               {"manifest_sha256": sha256_file(out_dir / "manifest.json"),
                "exact_check": exact, "points": points, "summary": summary,
                "pipeline_check": check})

    if deviation:
        print(f"deviation from plan: {deviation}")
    print_report(exact, points, summary, check, used)
    print(f"wrote {out_dir}/manifest.json, counts.json, analysis.json")
    return 0 if check["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
