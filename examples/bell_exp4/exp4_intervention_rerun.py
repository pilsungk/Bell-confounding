#!/usr/bin/env python3
"""Experiment 4 rerun (revision item S2): intervention on an entangled pair.

This script implements what was fixed in advance in
docs/investigations/2026-12-06_2316_bell_confounding_exp4_equivalence_criterion.md

Three parts
-----------
1. Exact channel check (no sampling). The Choi matrices of the two
   implementations are compared with the reference replacement channel
       R_a(rho_AB) = |a><a| (x) Tr_A(rho_AB),   a in {0, 1}.
   Criterion: the Frobenius norm of each difference is at most 1e-10
   (four pairs: project-prepare and replacement channel, a = 0 and 1).
2. Finite-shot simulation. Five conditions (observation, project-prepare
   with a = 0 and 1, replacement channel with a = 0 and 1), each 10 trials
   of 10000 shots, on a noise-free simulator that executes mid-circuit
   measurement and reset shot by shot.
3. Report. Estimates and intervals only. No pass/fail label is attached to
   the finite-shot results. A separate pipeline check flags implementation
   problems; it is not an interpretation of the result.

Conventions
-----------
- Qubit 0 is A (the intervened qubit), qubit 1 is B.
- Matrices use the Qiskit little-endian index, index = a + 2 * b, so an
  operator K acting on A alone is kron(I, K).
- Classical register "out": out[0] = A, out[1] = B. Count keys read "ba".
- In project-prepare the outcome of the intervention measurement goes to
  the register "m" and is never read.
- P(B = b | do(A = a)) is computed from all shots. There is no filter on
  the final readout of A; the fraction of shots with A = a is reported as a
  diagnostic only.

Simulator notes (observed with qiskit 2.6.1 and qiskit-aer 0.18.2)
------------------------------------------------------------------
- qiskit.primitives.StatevectorSampler cannot be used for this experiment.
  It rejects mid-circuit measurement, and it applies a reset once to the
  state vector before sampling, so all shots of a run share one collapse.
- The Aer sampler simulates such circuits shot by shot. Two runs whose
  integer seeds differ by k give almost identical counts (they differ in
  about k shots), so the seeds of different circuits must be far apart.
  Every circuit therefore gets its own seed from numpy SeedSequence, and
  the script stops if two of those seeds are closer than the shot count.

Usage
-----
    python exp4_intervention_rerun.py --out runs/s2

--trials, --shots and --seed exist for development checks. Any value that
differs from the pre-registered one is written to the manifest as a
deviation from the plan.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import platform
import socket
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qasm3
from qiskit_aer.primitives import SamplerV2 as AerSampler

# ---------------------------------------------------------------------------
# Pre-registered values (criterion record, sections 3.2 and 3.3)
# ---------------------------------------------------------------------------

PLAN = {"trials": 10, "shots": 10000, "seed": 20261206}
CHOI_TOL = 1e-10
PIPELINE_Z = 5.0
CONDITIONS = ("obs", "pp_a0", "pp_a1", "rc_a0", "rc_a1")
INTERVENTIONS = ("pp_a0", "pp_a1", "rc_a0", "rc_a1")
COUNT_KEYS = ("00", "01", "10", "11")  # "ba"

CRITERION_RECORD = (
    "2026-12-06_2316_bell_confounding_exp4_equivalence_criterion.md",
    "9e21dcb88b2284b668e1660484d912885db44f0988db1cf4dabd00dc5e5a58a9",
)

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
    import qiskit_aer
    return {"python": platform.python_version(),
            "qiskit": qiskit.__version__,
            "qiskit_aer": qiskit_aer.__version__,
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


# ---------------------------------------------------------------------------
# Part 1: exact channel check
# ---------------------------------------------------------------------------

I2 = np.eye(2, dtype=complex)
KET0 = np.array([1.0, 0.0], dtype=complex)
KET1 = np.array([0.0, 1.0], dtype=complex)
P0 = np.outer(KET0, KET0.conj())    # |0><0|
P1 = np.outer(KET1, KET1.conj())    # |1><1|
R01 = np.outer(KET0, KET1.conj())   # |0><1|
PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)


def on_a(op: np.ndarray) -> np.ndarray:
    """Lift a one-qubit operator on A to the two-qubit space (A is qubit 0)."""
    return np.kron(I2, op)


def apply_kraus(rho: np.ndarray, ops) -> np.ndarray:
    out = np.zeros_like(rho)
    for op in ops:
        k = on_a(op)
        out = out + k @ rho @ k.conj().T
    return out


def measure_a_nonselective(rho: np.ndarray) -> np.ndarray:
    return apply_kraus(rho, (P0, P1))


def reset_a(rho: np.ndarray) -> np.ndarray:
    return apply_kraus(rho, (P0, R01))


def flip_a_if(rho: np.ndarray, a: int) -> np.ndarray:
    return apply_kraus(rho, (PAULI_X,)) if a == 1 else rho


def channel_pp(rho: np.ndarray, a: int) -> np.ndarray:
    """Project-prepare: measure A (outcome discarded), reset A, X if a = 1."""
    return flip_a_if(reset_a(measure_a_nonselective(rho)), a)


def channel_rc(rho: np.ndarray, a: int) -> np.ndarray:
    """Replacement channel as a circuit: reset A, X if a = 1."""
    return flip_a_if(reset_a(rho), a)


def channel_ref(rho: np.ndarray, a: int) -> np.ndarray:
    """R_a from its definition: |a><a| (x) Tr_A(rho). No Kraus operators."""
    t = rho.reshape(2, 2, 2, 2)              # indices [b, a, b', a']
    rho_b = np.einsum("iaja->ij", t)         # partial trace over A
    return np.kron(rho_b, P1 if a == 1 else P0)


def channel_identity(rho: np.ndarray, a: int) -> np.ndarray:
    return rho


def choi(channel, a: int) -> np.ndarray:
    """Choi matrix of a two-qubit channel, 16 x 16, normalised to trace 1."""
    d = 4
    j = np.zeros((d * d, d * d), dtype=complex)
    for r in range(d):
        for c in range(d):
            e = np.zeros((d, d), dtype=complex)
            e[r, c] = 1.0
            j = j + np.kron(channel(e, a), e)
    return j / d


def frobenius(m: np.ndarray) -> float:
    return float(np.linalg.norm(m, "fro"))


def trace_distance(r1: np.ndarray, r2: np.ndarray) -> float:
    return float(0.5 * np.linalg.svd(r1 - r2, compute_uv=False).sum())


def bell_state() -> np.ndarray:
    v = np.zeros(4, dtype=complex)
    v[0] = v[3] = 1.0 / np.sqrt(2.0)         # (|00> + |11>) / sqrt(2)
    return np.outer(v, v.conj())


def exact_channel_check() -> dict:
    result = {"tolerance": CHOI_TOL, "norm": "frobenius", "choi_normalisation":
              "trace 1", "by_a": {}}
    problems = []
    rho_bell = bell_state()
    for a in (0, 1):
        j_pp, j_rc = choi(channel_pp, a), choi(channel_rc, a)
        j_ref, j_id = choi(channel_ref, a), choi(channel_identity, a)
        target = np.kron(I2 / 2.0, P1 if a == 1 else P0)   # |a><a| (x) I/2
        entry = {
            "pp_vs_ref": frobenius(j_pp - j_ref),
            "rc_vs_ref": frobenius(j_rc - j_ref),
            "pp_vs_rc": frobenius(j_pp - j_rc),
            "identity_vs_ref_control": frobenius(j_id - j_ref),
            "choi_trace": {"pp": float(np.trace(j_pp).real),
                           "rc": float(np.trace(j_rc).real),
                           "ref": float(np.trace(j_ref).real)},
            "bell_output_trace_distance": {
                "pp": trace_distance(channel_pp(rho_bell, a), target),
                "rc": trace_distance(channel_rc(rho_bell, a), target)},
        }
        result["by_a"][str(a)] = entry
        for key in ("pp_vs_ref", "rc_vs_ref"):
            if entry[key] > CHOI_TOL:
                problems.append(f"a={a}: {key} = {entry[key]:.3e} > tolerance")
        for key, value in entry["bell_output_trace_distance"].items():
            if value > CHOI_TOL:
                problems.append(f"a={a}: Bell output ({key}) trace distance "
                                f"{value:.3e} > tolerance")
        if entry["identity_vs_ref_control"] <= CHOI_TOL:
            problems.append(f"a={a}: the control (identity channel) is not "
                            "distinguished from R_a; the check is vacuous")
    result["within_tolerance"] = not problems
    result["problems"] = problems
    return result


# ---------------------------------------------------------------------------
# Part 2: finite-shot simulation
# ---------------------------------------------------------------------------

def build_circuit(condition: str) -> QuantumCircuit:
    q = QuantumRegister(2, "q")
    out = ClassicalRegister(2, "out")
    if condition.startswith("pp"):
        m = ClassicalRegister(1, "m")
        qc = QuantumCircuit(q, m, out, name=condition)
    else:
        qc = QuantumCircuit(q, out, name=condition)
    qc.h(0)
    qc.cx(0, 1)
    if condition != "obs":
        if condition.startswith("pp"):
            qc.measure(0, m[0])      # non-selective: the outcome is never read
        qc.reset(0)
        if condition.endswith("a1"):
            qc.x(0)
    qc.measure(0, out[0])
    qc.measure(1, out[1])
    return qc


def derive_seeds(seed: int, n: int, shots: int):
    """One seed per circuit; stop if two seeds are closer than the shots."""
    children = np.random.SeedSequence(seed).spawn(n)
    seeds = [int(child.generate_state(1)[0]) for child in children]
    min_gap = min(abs(x - y) for x, y in itertools.combinations(seeds, 2))
    if min_gap <= shots:
        raise SystemExit(f"two circuit seeds are {min_gap} apart, not more "
                         f"than the shot count {shots}; choose another seed")
    return seeds, min_gap


def run_sampling(trials: int, shots: int, seed: int):
    circuits = {c: build_circuit(c) for c in CONDITIONS}
    labels = [(c, t) for c in CONDITIONS for t in range(trials)]
    seeds, min_gap = derive_seeds(seed, len(labels), shots)
    counts = {c: [] for c in CONDITIONS}
    seed_table = {c: [] for c in CONDITIONS}
    for (condition, _trial), circuit_seed in zip(labels, seeds):
        sampler = AerSampler(seed=circuit_seed)      # one job per circuit
        pub = sampler.run([circuits[condition]], shots=shots).result()[0]
        raw = pub.data.out.get_counts()
        counts[condition].append({k: int(raw.get(k, 0)) for k in COUNT_KEYS})
        seed_table[condition].append(circuit_seed)
    return circuits, counts, seed_table, min_gap


# ---------------------------------------------------------------------------
# Part 3: estimates, intervals, pipeline check
# ---------------------------------------------------------------------------

def wilson(k: int, n: int):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    denom = 1.0 + Z95 ** 2 / n
    centre = (p + Z95 ** 2 / (2 * n)) / denom
    half = Z95 * np.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / denom
    return [float(max(0.0, centre - half)), float(min(1.0, centre + half))]


def summarise(counts: dict, shots: int) -> dict:
    summary = {"interventions": {}, "observation": {}, "differences": {}}
    for condition in INTERVENTIONS:
        a = condition[-1]
        k_trials = [c["00"] + c["01"] for c in counts[condition]]   # B = 0
        k_a = sum(v for c in counts[condition]
                  for key, v in c.items() if key[1] == a)           # A = a
        n = shots * len(k_trials)
        k = sum(k_trials)
        p_trials = [x / shots for x in k_trials]
        summary["interventions"][condition] = {
            "p_b0": k / n, "k": k, "n": n, "ci95_wilson": wilson(k, n),
            "p_b0_by_trial": p_trials, "k_by_trial": k_trials,
            "trial_sd": (statistics.stdev(p_trials)
                         if len(p_trials) > 1 else None),
            "binomial_sd_one_trial": float(np.sqrt(0.25 / shots)),
            "fraction_a_equals_target": k_a / n,
        }
    obs = counts["obs"]
    n_a0 = [c["00"] + c["10"] for c in obs]
    n_a1 = [c["01"] + c["11"] for c in obs]
    k00, k01 = sum(c["00"] for c in obs), sum(c["01"] for c in obs)
    summary["observation"] = {
        "p_b0_given_a0": k00 / sum(n_a0) if sum(n_a0) else None,
        "p_b0_given_a1": k01 / sum(n_a1) if sum(n_a1) else None,
        "ci95_wilson_a0": wilson(k00, sum(n_a0)),
        "ci95_wilson_a1": wilson(k01, sum(n_a1)),
        "n_a0": sum(n_a0), "n_a1": sum(n_a1), "n_a0_by_trial": n_a0,
        "anticorrelated_shots": sum(c["01"] + c["10"] for c in obs),
    }
    s = summary["interventions"]
    pairs = (("pp_a0", "rc_a0"), ("pp_a1", "rc_a1"),
             ("pp_a0", "pp_a1"), ("rc_a0", "rc_a1"))
    for first, second in pairs:
        p1, n1 = s[first]["p_b0"], s[first]["n"]
        p2, n2 = s[second]["p_b0"], s[second]["n"]
        se = float(np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2))
        diff = p1 - p2
        summary["differences"][f"{first} - {second}"] = {
            "estimate": diff, "se": se,
            "ci95_normal": [diff - Z95 * se, diff + Z95 * se]}
    return summary


def pipeline_check(summary: dict, trials: int) -> dict:
    """Implementation check only. It does not interpret the result."""
    problems = []
    for condition, s in summary["interventions"].items():
        limit = PIPELINE_Z * float(np.sqrt(0.25 / s["n"]))
        if abs(s["p_b0"] - 0.5) > limit:
            problems.append(f"{condition}: |p - 0.5| = "
                            f"{abs(s['p_b0'] - 0.5):.5f} > {limit:.5f}")
        if trials > 1 and len(set(s["k_by_trial"])) == 1:
            problems.append(f"{condition}: all trials gave the same count; "
                            "check that the random streams are independent")
    obs = summary["observation"]
    if obs["anticorrelated_shots"] != 0:
        problems.append("observation: outcomes with A != B on a noise-free "
                        f"simulator ({obs['anticorrelated_shots']} shots)")
    if trials > 1 and len(set(obs["n_a0_by_trial"])) == 1:
        problems.append("observation: all trials gave the same count; "
                        "check that the random streams are independent")
    return {"z": PIPELINE_Z, "problems": problems, "ok": not problems}


def print_report(exact: dict, summary: dict, check: dict, used: dict) -> None:
    print(f"exact channel check (Frobenius norm, tolerance {CHOI_TOL:.0e})")
    for a, e in exact["by_a"].items():
        print(f"  a={a}  PP vs R_a {e['pp_vs_ref']:.2e}   "
              f"RC vs R_a {e['rc_vs_ref']:.2e}   PP vs RC {e['pp_vs_rc']:.2e}"
              f"   control (identity vs R_a) {e['identity_vs_ref_control']:.3f}")
        d = e["bell_output_trace_distance"]
        print(f"       Bell input, trace distance to |a><a| (x) I/2: "
              f"PP {d['pp']:.2e}, RC {d['rc']:.2e}")
    print(f"  within tolerance: {exact['within_tolerance']}")
    print(f"finite-shot simulation: {used['trials']} trials x {used['shots']} "
          f"shots, seed {used['seed']}")
    print("  condition   P(B=0|do)   95% Wilson interval   trial SD   "
          "A=a fraction")
    for condition, s in summary["interventions"].items():
        sd = "    n/a" if s["trial_sd"] is None else f"{s['trial_sd']:.5f}"
        print(f"  {condition:<9}   {s['p_b0']:.5f}    "
              f"[{s['ci95_wilson'][0]:.5f}, {s['ci95_wilson'][1]:.5f}]    "
              f"{sd}    {s['fraction_a_equals_target']:.5f}")
    first = next(iter(summary["interventions"].values()))
    print(f"  (binomial SD of one trial at p = 0.5: "
          f"{first['binomial_sd_one_trial']:.5f})")
    o = summary["observation"]
    print(f"  observation: P(B=0|A=0) = {o['p_b0_given_a0']:.5f} "
          f"(n = {o['n_a0']}), P(B=0|A=1) = {o['p_b0_given_a1']:.5f} "
          f"(n = {o['n_a1']})")
    print("  differences (estimate, 95% interval)")
    for name, d in summary["differences"].items():
        print(f"    {name:<15}  {d['estimate']:+.5f}  "
              f"[{d['ci95_normal'][0]:+.5f}, {d['ci95_normal'][1]:+.5f}]")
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
    args = parser.parse_args(argv)

    out_dir: Path = args.out
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} exists and is not empty")
    out_dir.mkdir(parents=True, exist_ok=True)

    script = Path(__file__).resolve()
    used = {"trials": args.trials, "shots": args.shots, "seed": args.seed}
    deviation = {k: {"plan": PLAN[k], "used": used[k]}
                 for k in PLAN if used[k] != PLAN[k]} or None

    manifest = {
        "schema": "bell_exp4_rerun_v1",
        "created": timestamps(),
        "status": "STARTED",
        "plan": PLAN,
        "used": used,
        "deviation_from_plan": deviation,
        "criteria": {"choi_tolerance": CHOI_TOL, "pipeline_z": PIPELINE_Z},
        "conditions": list(CONDITIONS),
        "simulator": {"class": "qiskit_aer.primitives.SamplerV2",
                      "noise": None, "jobs": "one per circuit"},
        "versions": versions(),
        "script": {"file": script.name, "sha256": sha256_file(script),
                   **git_state(script)},
        "criterion_record": criterion_record_state(script),
    }
    write_json(out_dir / "manifest.json", manifest)
    write_json(out_dir / "manifest_private.json",
               {"hostname": socket.gethostname(), "argv": sys.argv,
                "out_dir": str(out_dir.resolve())})

    exact = exact_channel_check()
    circuits, counts, seed_table, min_gap = run_sampling(
        args.trials, args.shots, args.seed)
    summary = summarise(counts, args.shots)
    check = pipeline_check(summary, args.trials)

    write_json(out_dir / "counts.json",
               {"key_order": "ba (out[1] out[0])", "counts": counts,
                "circuit_seeds": seed_table, "min_seed_gap": min_gap,
                "circuits_qasm3": {c: qasm3.dumps(qc)
                                   for c, qc in circuits.items()}})
    write_json(out_dir / "analysis.json",
               {"manifest_sha256": None, "exact_channel_check": exact,
                "finite_shot": summary, "pipeline_check": check})

    manifest["status"] = "COMPLETED"
    manifest["finished"] = timestamps()
    write_json(out_dir / "manifest.json", manifest)
    analysis = json.loads((out_dir / "analysis.json").read_text("ascii"))
    analysis["manifest_sha256"] = sha256_file(out_dir / "manifest.json")
    write_json(out_dir / "analysis.json", analysis)

    if deviation:
        print(f"deviation from plan: {deviation}")
    print_report(exact, summary, check, used)
    print(f"wrote {out_dir}/manifest.json, counts.json, analysis.json")
    return 0 if (exact["within_tolerance"] and check["ok"]) else 1


if __name__ == "__main__":
    sys.exit(main())
