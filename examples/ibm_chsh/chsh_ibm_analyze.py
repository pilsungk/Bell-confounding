#!/usr/bin/env python
"""Pre-registered analysis of one CHSH (Exp 2) run directory.

Reads the manifest and the per-shot files written by chsh_ibm_run.py
and reports, for every prepared state:

  S     pooled CHSH value, analytic binomial SE, round-level mean, SD,
        t interval and round bootstrap interval.
  J1    lower end of the 95% round bootstrap interval of S > 2.
  J2    marginal-selectivity gate on pooled counts (alpha = 0.01,
        Bonferroni over 4 tests), exactly as in selectivity_gate.py.
  d     the four marginal-expectation differences with intervals, and
        Delta_hat = sum of their absolute values (biased upward).
  J3    S - 2 - Delta > 0 with a one-sided 97.5% lower bound.
        Primary: union bound over five quantities (lower bound of S,
        simultaneous upper bounds of the four |d|), round-level SE
        and t quantiles. Supplementary: joint round bootstrap.
        J3 is a contextuality-by-default type diagnostic. It does not
        restore the assumptions of a Bell test.

Additional blocks:

  mix_00_11     equal-weight mixture of prod_00 and prod_11 counts
                (shared classical bit; twice the shots per setting).
  pos_control   the gate must fail on this state.
  readout       assignment matrix from the calibration circuits and
                readout-corrected S. Diagnostic only.
  subsample     first 500 shots of the first 10 stored rounds
                (N = 5000 per setting, the library default operating
                point). Not independent of the full sample.

The round is the unit of resampling. Rounds are excluded only if the
run script could not store them; excluded rounds are listed.

A run is analyzed only when it is finished (status COMPLETED or
COMPLETED_WITH_FAILURES). The report states the planned, stored,
failed and unsubmitted rounds and whether the session is valid under
the 80 percent rule of addendum A1; a void session is analyzed and
reported but not used for judgments.

Usage
-----
  python chsh_ibm_analyze.py --run runs/A1
  python chsh_ibm_analyze.py --run runs/ideal --check-theory
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy import stats

from selectivity_gate import SETTING_LABELS, check_marginal_selectivity

SCHEMA = "chsh_ibm_analysis_v2"
RUN_SCHEMA = "chsh_ibm_run_manifest_v2"
FINISHED = ("COMPLETED", "COMPLETED_WITH_FAILURES")

ALPHA_GATE = 0.01
GATE_POWER = 0.8          # power quoted for the detectable marginal difference
BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 20261128
J3_LEVEL = 0.025          # one-sided, split equally over five quantities
SUB_ROUNDS = 10
SUB_SHOTS = 500
SUB_BOOTSTRAP_N = 1000
THEORY_Z_MAX = 5.0

ANGLES = {"a": 0.0, "a_prime": math.pi / 4, "b": math.pi / 8, "b_prime": -math.pi / 8}
SETTING_ANGLES = {
    "ab": ("a", "b"),
    "ab_prime": ("a", "b_prime"),
    "a_prime_b": ("a_prime", "b"),
    "a_prime_b_prime": ("a_prime", "b_prime"),
}
POS_CONTROL_THETA = 0.2
D_LABELS = ("var_a__alice_a", "var_a__alice_a_prime", "var_b__bob_b", "var_b__bob_b_prime")

# outcome index = 2 * A + B  ->  00, 01, 10, 11
SIGN_E = np.array([1, -1, -1, 1])
SIGN_A = np.array([1, 1, -1, -1])
SIGN_B = np.array([1, -1, 1, -1])
S_SIGNS = np.array([1, 1, 1, -1])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------
def load_run(run_dir: Path) -> tuple:
    """Return (manifest, rounds, excluded). rounds is a list of dicts
    label -> (a_bits, b_bits) in execution order of the rounds."""
    with open(run_dir / "manifest.json", encoding="ascii") as fh:
        manifest = json.load(fh)
    if manifest.get("schema") != RUN_SCHEMA:
        raise SystemExit(f"manifest schema {manifest.get('schema')}, expected {RUN_SCHEMA}")
    if manifest.get("status") not in FINISHED:
        raise SystemExit(
            f"run status is {manifest.get('status')}: only finished runs are analyzed "
            "(hardware runs: chsh_ibm_run.py --fetch settles the open rounds)")
    rounds, excluded = [], []
    for entry in manifest["rounds"]:
        if entry.get("status") != "DONE":
            excluded.append({"round": entry.get("round"),
                             "status": entry.get("status"),
                             "error": entry.get("error")})
            continue
        path = run_dir / entry["file"]
        if sha256_file(path) != entry["sha256"]:
            raise RuntimeError(f"{path.name}: sha256 differs from the manifest")
        data = np.load(path, allow_pickle=False)
        labels = [str(x) for x in data["labels"]]
        rounds.append({lab: (data["a"][i], data["b"][i]) for i, lab in enumerate(labels)})
    return manifest, rounds, excluded


def outcome_counts(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.bincount(2 * a.astype(np.int64) + b.astype(np.int64), minlength=4)


def state_counts(rounds: list, state: str, n_shots=None) -> np.ndarray:
    """Counts with shape (rounds, 4 settings, 4 outcomes)."""
    out = np.zeros((len(rounds), 4, 4), dtype=np.int64)
    for r, rnd in enumerate(rounds):
        for k, setting in enumerate(SETTING_LABELS):
            a, b = rnd[f"{state}__{setting}"]
            if n_shots is not None:
                a, b = a[:n_shots], b[:n_shots]
            out[r, k] = outcome_counts(a, b)
    return out


# ----------------------------------------------------------------------
# estimators
# ----------------------------------------------------------------------
def point_stats(counts: np.ndarray) -> dict:
    """counts: (..., 4 settings, 4 outcomes). Returns arrays over the
    leading axes: E (4), mA (4), mB (4), S, d (4)."""
    n = counts.sum(axis=-1)
    e = (counts * SIGN_E).sum(axis=-1) / n
    m_a = (counts * SIGN_A).sum(axis=-1) / n
    m_b = (counts * SIGN_B).sum(axis=-1) / n
    s = (e * S_SIGNS).sum(axis=-1)
    d = np.stack([
        m_a[..., 0] - m_a[..., 1],   # A at a : b vs b'
        m_a[..., 2] - m_a[..., 3],   # A at a': b vs b'
        m_b[..., 0] - m_b[..., 2],   # B at b : a vs a'
        m_b[..., 1] - m_b[..., 3],   # B at b': a vs a'
    ], axis=-1)
    return {"n": n, "E": e, "mA": m_a, "mB": m_b, "S": s, "d": d}


def gate(pooled: np.ndarray, alpha: float) -> dict:
    """pooled: (4 settings, 4 outcomes)."""
    marg, n_per = {}, {}
    for k, setting in enumerate(SETTING_LABELS):
        c = pooled[k]
        marg[setting] = {"var_a_count_1": int(c[2] + c[3]),
                         "var_b_count_1": int(c[1] + c[3])}
        n_per[setting] = int(c.sum())
    return asdict(check_marginal_selectivity(marg, n_per, alpha))


def mean_se(x: np.ndarray) -> tuple:
    r = x.shape[0]
    mean = x.mean(axis=0)
    if r < 2:
        return mean, np.full_like(mean, np.nan, dtype=float), np.full_like(mean, np.nan, dtype=float)
    sd = x.std(axis=0, ddof=1)
    return mean, sd, sd / math.sqrt(r)


def analyze_state(counts: np.ndarray, rng: np.random.Generator) -> dict:
    """Full pre-registered analysis for one state.

    counts: (rounds, 4 settings, 4 outcomes). Every round has the same
    number of shots per setting, so pooled estimates equal round means.
    """
    r = counts.shape[0]
    n_round = counts.sum(axis=-1)
    if not (n_round == n_round[0, 0]).all():
        raise RuntimeError("unequal shots across rounds or settings")
    pooled = counts.sum(axis=0)
    ps = point_stats(pooled)
    rs = point_stats(counts)

    s_mean, s_sd, s_se = mean_se(rs["S"])
    d_mean, d_sd, d_se = mean_se(rs["d"])
    se_analytic = float(np.sqrt(((1.0 - ps["E"] ** 2) / ps["n"]).sum()))
    delta_hat = float(np.abs(ps["d"]).sum())
    # Marginal-expectation difference the gate detects with the quoted
    # power at this sample size (normal approximation, marginals near 0;
    # the tests are more sensitive for marginals near +1 or -1).
    z_sum = stats.norm.ppf(1.0 - ALPHA_GATE / 4.0 / 2.0) + stats.norm.ppf(GATE_POWER)
    detectable = float(z_sum * math.sqrt(2.0 / ps["n"][0]))

    out = {
        "rounds": int(r),
        "shots_per_setting_per_round": int(n_round[0, 0]),
        "shots_per_setting_total": int(ps["n"][0]),
        "E": dict(zip(SETTING_LABELS, map(float, ps["E"]))),
        "mA": dict(zip(SETTING_LABELS, map(float, ps["mA"]))),
        "mB": dict(zip(SETTING_LABELS, map(float, ps["mB"]))),
        "S": float(ps["S"]),
        "CS": float(abs(ps["S"]) / 2.0),
        "S_se_analytic": se_analytic,
        "S_round_sd": float(s_sd),
        "S_round_se": float(s_se),
        "S_per_round": [float(v) for v in rs["S"]],
        "d": dict(zip(D_LABELS, map(float, ps["d"]))),
        "d_round_se": dict(zip(D_LABELS, map(float, d_se))),
        "d_per_round": {lab: [float(v) for v in rs["d"][:, i]] for i, lab in enumerate(D_LABELS)},
        "delta_hat": delta_hat,
        "gate": gate(pooled, ALPHA_GATE),
        "gate_detectable_difference": detectable,
    }

    if r >= 2:
        t95 = stats.t.ppf(0.975, r - 1)
        out["S_ci95_t"] = [float(s_mean - t95 * s_se), float(s_mean + t95 * s_se)]
        out["d_ci95_t"] = {lab: [float(d_mean[i] - t95 * d_se[i]), float(d_mean[i] + t95 * d_se[i])]
                           for i, lab in enumerate(D_LABELS)}

        # round bootstrap (rounds resampled jointly for S and d)
        idx = rng.integers(0, r, size=(BOOTSTRAP_N, r))
        s_boot = rs["S"][idx].mean(axis=1)
        d_boot = rs["d"][idx].mean(axis=1)
        lo, hi = np.percentile(s_boot, [2.5, 97.5])
        out["S_ci95_bootstrap"] = [float(lo), float(hi)]
        out["J1_ci_low_gt_2"] = bool(lo > 2.0)

        # J3, primary: union bound, total one-sided level split over 5
        each = J3_LEVEL / 5.0
        t_s = stats.t.ppf(1.0 - each, r - 1)
        t_d = stats.t.ppf(1.0 - each / 2.0, r - 1)
        s_low = float(s_mean - t_s * s_se)
        d_up = np.abs(d_mean) + t_d * d_se
        j3_union = s_low - 2.0 - float(d_up.sum())
        # J3, supplementary: joint round bootstrap of S - 2 - Delta_hat
        j3_boot = float(np.percentile(s_boot - 2.0 - np.abs(d_boot).sum(axis=1), 2.5))
        out["J3"] = {
            "point": float(ps["S"] - 2.0 - delta_hat),
            "union": {
                "level_one_sided_total": J3_LEVEL,
                "S_lower": s_low,
                "abs_d_upper": dict(zip(D_LABELS, map(float, d_up))),
                "delta_upper": float(d_up.sum()),
                "lower_bound": float(j3_union),
                "passed": bool(j3_union > 0.0),
            },
            "bootstrap": {"lower_bound": j3_boot, "passed": bool(j3_boot > 0.0)},
        }
    return out


# ----------------------------------------------------------------------
# theory values (for the ideal-simulation check and for reporting)
# ----------------------------------------------------------------------
def theory(state: str) -> dict:
    e, m_a, m_b = [], [], []
    for setting in SETTING_LABELS:
        name_a, name_b = SETTING_ANGLES[setting]
        ta, tb = 2.0 * ANGLES[name_a], 2.0 * ANGLES[name_b]
        if state == "phi_plus":
            vals = (math.cos(ta - tb), 0.0, 0.0)
        elif state == "mix_00_11":
            vals = (math.cos(ta) * math.cos(tb), 0.0, 0.0)
        else:
            # product state; Bloch angle from +z towards +x for A and B
            if state == "prod_00":
                pa, pb = 0.0, 0.0
            elif state == "prod_11":
                pa, pb = math.pi, math.pi
            elif state == "prod_0plus":
                pa, pb = 0.0, math.pi / 2
            elif state == "pos_control":
                pa, pb = (POS_CONTROL_THETA if name_b == "b_prime" else 0.0), 0.0
            else:
                raise ValueError(state)
            va, vb = math.cos(ta - pa), math.cos(tb - pb)
            vals = (va * vb, va, vb)
        e.append(vals[0])
        m_a.append(vals[1])
        m_b.append(vals[2])
    e, m_a, m_b = np.array(e), np.array(m_a), np.array(m_b)
    return {"E": e, "mA": m_a, "mB": m_b, "S": float((e * S_SIGNS).sum())}


def check_theory(result: dict, state: str) -> list:
    """Compare pooled estimates with theory; used for ideal simulation."""
    th = theory(state)
    n = result["shots_per_setting_total"]
    problems = []
    for key in ("E", "mA", "mB"):
        for k, setting in enumerate(SETTING_LABELS):
            want = th[key][k]
            got = result[key][setting]
            tol = THEORY_Z_MAX * math.sqrt(max(1.0 - want * want, 0.0) / n) + 1e-9
            if abs(got - want) > tol:
                problems.append(f"{state} {key}[{setting}] = {got:.5f}, theory {want:.5f}")
    return problems


# ----------------------------------------------------------------------
# additional blocks
# ----------------------------------------------------------------------
def readout_block(rounds: list, states: list) -> dict:
    """Assignment matrix M[observed, prepared] and corrected S (diagnostic)."""
    cal = np.zeros((4, 4), dtype=np.int64)
    for rnd in rounds:
        for prep in range(4):
            a, b = rnd[f"cal_{prep >> 1}{prep & 1}"]
            cal[:, prep] += outcome_counts(a, b)
    m = cal / cal.sum(axis=0, keepdims=True)
    out = {
        "note": "diagnostic only; not used in J1, J2 or J3",
        "index_order": ["00", "01", "10", "11"],
        "assignment_matrix_observed_given_prepared": m.tolist(),
        "condition_number": float(np.linalg.cond(m)),
        "shots_per_prepared_state": int(cal[:, 0].sum()),
        "readout_error_A": {"p(1|0)": float(m[2, 0] + m[3, 0] + m[2, 1] + m[3, 1]) / 2,
                            "p(0|1)": float(m[0, 2] + m[1, 2] + m[0, 3] + m[1, 3]) / 2},
        "readout_error_B": {"p(1|0)": float(m[1, 0] + m[3, 0] + m[1, 2] + m[3, 2]) / 2,
                            "p(0|1)": float(m[0, 1] + m[2, 1] + m[0, 3] + m[2, 3]) / 2},
        "S_corrected": {},
    }
    for state, counts in states:
        pooled = counts.sum(axis=0)
        e = []
        for k in range(4):
            p_obs = pooled[k] / pooled[k].sum()
            p = np.linalg.solve(m, p_obs)
            e.append(float((p * SIGN_E).sum()))
        out["S_corrected"][state] = float((np.array(e) * S_SIGNS).sum())
    return out


def subsample_block(rounds: list, states: list, rng: np.random.Generator,
                    preregistered: bool) -> dict:
    """Library default operating point: 10 trials x 500 shots."""
    if len(rounds) < SUB_ROUNDS:
        return {"skipped": f"fewer than {SUB_ROUNDS} stored rounds"}
    first = next(iter(rounds[0].values()))[0]
    if first.size < SUB_SHOTS:
        return {"skipped": f"fewer than {SUB_SHOTS} shots per circuit"}
    out = {
        "rule": f"first {SUB_SHOTS} shots of each circuit in the first {SUB_ROUNDS} stored rounds",
        "note": "subset of the full sample, not an independent experiment",
        "preregistered": preregistered,
        "scope": ("pre-registered for the primary session" if preregistered
                  else "outside the plan; auxiliary only"),
        "states": {},
    }
    for state in states:
        counts = state_counts(rounds[:SUB_ROUNDS], state, SUB_SHOTS)
        g = gate(counts.sum(axis=0), ALPHA_GATE)
        abs_s = np.abs(point_stats(counts)["S"])
        idx = rng.integers(0, SUB_ROUNDS, size=(SUB_BOOTSTRAP_N, SUB_ROUNDS))
        lo, hi = np.percentile(abs_s[idx].mean(axis=1), [2.5, 97.5])
        if not g["passed"]:
            judgment = "inconclusive (marginal_selectivity_violation)"
        elif lo > 2.0:
            judgment = "quantum"
        elif hi <= 2.0:
            judgment = "classical"
        else:
            judgment = "inconclusive"
        out["states"][state] = {
            "mean_abs_S": float(abs_s.mean()),
            "ci95_bootstrap": [float(lo), float(hi)],
            "gate": g,
            "judgment_library_rule": judgment,
        }
    return out


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", required=True, help="run directory written by chsh_ibm_run.py")
    p.add_argument("--out", default=None, help="output JSON (default: <run>/analysis.json)")
    p.add_argument("--check-theory", action="store_true",
                   help="ideal simulation: fail if estimates deviate from theory")
    p.add_argument("--allow-changed-scripts", action="store_true",
                   help="hardware runs: analyze although the analysis scripts differ "
                        "from those recorded at run time (reported as a deviation)")
    args = p.parse_args()

    run_dir = Path(args.run)
    out_path = Path(args.out) if args.out else run_dir / "analysis.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; analysis output is never overwritten")

    manifest, rounds, excluded = load_run(run_dir)
    if not rounds:
        raise SystemExit("no stored rounds")
    labels = manifest["circuits"]["labels"]
    present = sorted({lab.split("__")[0] for lab in labels if "__" in lab})
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    # The analysis code must be the code that was frozen when the run was
    # made: its hashes were written to the manifest before any result.
    here = Path(__file__).resolve().parent
    current = {
        "chsh_ibm_analyze.py": sha256_file(Path(__file__).resolve()),
        "selectivity_gate.py": sha256_file(here / "selectivity_gate.py"),
    }
    recorded = manifest.get("scripts", {}).get("files", {})
    changed = sorted(n for n, h in current.items() if recorded.get(n) != h)
    if changed and manifest["mode"] == "ibm" and not args.allow_changed_scripts:
        raise SystemExit(
            "analysis scripts differ from those recorded at run time: "
            + ", ".join(changed) + " (see --allow-changed-scripts)")

    report = {
        "schema": SCHEMA,
        "run_dir": str(run_dir),
        "manifest_sha256": sha256_file(run_dir / "manifest.json"),
        "analysis_script_sha256": current["chsh_ibm_analyze.py"],
        "gate_script_sha256": current["selectivity_gate.py"],
        "analysis_scripts_match_run_manifest": not changed,
        "analysis_scripts_changed": changed,
        "scripts_at_run": manifest.get("scripts"),
        "plan_record": manifest.get("plan_record"),
        "versions": {
            "python": platform.python_version(),
            "numpy": importlib.metadata.version("numpy"),
            "scipy": importlib.metadata.version("scipy"),
        },
        "mode": manifest["mode"],
        "role": manifest["role"],
        "kind": manifest.get("kind"),
        "session_index": manifest.get("session_index"),
        "backend": manifest.get("backend", {}).get("name"),
        "pair": manifest.get("pair", {}).get("physical_qubits"),
        "session": {
            "status": manifest["status"],
            "planned_rounds": manifest["plan"]["rounds"],
            "round_counts": manifest.get("round_counts"),
            "validity": manifest.get("validity"),
            "judgments_usable": manifest.get("validity", {}).get("valid") is not False,
            "reconciliation": manifest.get("session", {}).get("reconciliation"),
            "usage": manifest.get("usage"),
        },
        "deviation_from_plan": manifest.get("deviation_from_plan"),
        "reference": manifest.get("reference"),
        "rerun_of": manifest.get("rerun_of"),
        "parameters": {
            "alpha_gate": ALPHA_GATE,
            "gate_power_for_detectable_difference": GATE_POWER,
            "bootstrap_n": BOOTSTRAP_N,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "j3_level_one_sided": J3_LEVEL,
            "subsample_rounds": SUB_ROUNDS,
            "subsample_shots": SUB_SHOTS,
            "subsample_bootstrap_n": SUB_BOOTSTRAP_N,
            "theory_z_max": THEORY_Z_MAX,
        },
        "rounds_used": len(rounds),
        "rounds_excluded": excluded,
        "states": {},
    }

    counts_by_state = {s: state_counts(rounds, s) for s in present}
    if "prod_00" in counts_by_state and "prod_11" in counts_by_state:
        counts_by_state["mix_00_11"] = counts_by_state["prod_00"] + counts_by_state["prod_11"]

    order = [s for s in ("phi_plus", "prod_00", "prod_0plus", "prod_11",
                         "mix_00_11", "pos_control") if s in counts_by_state]
    for state in order:
        res = analyze_state(counts_by_state[state], rng)
        res["S_theory"] = theory(state)["S"]
        report["states"][state] = res

    if "pos_control" in report["states"]:
        report["positive_control_detected"] = not report["states"]["pos_control"]["gate"]["passed"]
    try:
        report["readout"] = readout_block(rounds, [(s, counts_by_state[s]) for s in order])
    except Exception as exc:
        # diagnostic only: a failure here must not lose J1, J2 and J3
        report["readout"] = {"note": "diagnostic only; not used in J1, J2 or J3",
                             "failed": repr(exc)}
    report["subsample"] = subsample_block(
        rounds, [s for s in order if s != "mix_00_11"], rng,
        preregistered=manifest["role"] == "primary")

    problems = []
    if args.check_theory:
        for state in order:
            problems += check_theory(report["states"][state], state)
        if "pos_control" in report["states"] and not report["positive_control_detected"]:
            problems.append("gate did not fail on the positive control")
        report["theory_check"] = {"passed": not problems, "problems": problems}

    with open(out_path, "w", encoding="ascii") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=True)
        fh.write("\n")

    # console summary
    print(f"run {run_dir}  mode={report['mode']} role={report['role']} "
          f"backend={report['backend']} pair={report['pair']} "
          f"rounds={len(rounds)} excluded={len(excluded)}")
    sess = report["session"]
    print(f"session {sess['status']}: planned {sess['planned_rounds']}, "
          f"by status {sess['round_counts']}")
    if not sess["judgments_usable"]:
        print("VOID under the 80 percent rule (addendum A1): reported, not used for judgments")
    if report["deviation_from_plan"]:
        print(f"deviation from plan: {report['deviation_from_plan']}")
    rec = sess["reconciliation"]
    if rec and rec.get("ok") is False:
        print(f"job list differs from the manifest: unlisted {rec.get('unlisted_job_ids')}, "
              f"missing {rec.get('missing_job_ids')}")
    head = f"{'state':<12}{'S':>9}{'theory':>9}{'SE(an)':>9}{'SE(rnd)':>9}" \
           f"{'CI95 boot':>20}{'gate':>6}{'Delta':>9}{'J3 low':>9}"
    print(head)
    for state in order:
        s = report["states"][state]
        ci = s.get("S_ci95_bootstrap", [float("nan")] * 2)
        j3 = s.get("J3", {}).get("union", {}).get("lower_bound", float("nan"))
        print(f"{state:<12}{s['S']:>9.4f}{s['S_theory']:>9.4f}{s['S_se_analytic']:>9.4f}"
              f"{s['S_round_se']:>9.4f}{'[%.4f, %.4f]' % tuple(ci):>20}"
              f"{'pass' if s['gate']['passed'] else 'FAIL':>6}{s['delta_hat']:>9.4f}{j3:>9.4f}")
    if "phi_plus" in report["states"]:
        s = report["states"]["phi_plus"]
        print(f"phi_plus: J1 {s.get('J1_ci_low_gt_2')}  J2 gate passed {s['gate']['passed']}  "
              f"J3 union {s.get('J3', {}).get('union', {}).get('passed')}  "
              f"J3 bootstrap {s.get('J3', {}).get('bootstrap', {}).get('passed')}")
    if "positive_control_detected" in report:
        print(f"positive control detected by the gate: {report['positive_control_detected']}")
    if changed:
        print("NOTE: analysis scripts differ from the run manifest: " + ", ".join(changed))
    if "phi_plus" in report["states"]:
        s = report["states"]["phi_plus"]
        print(f"gate at N = {s['shots_per_setting_total']} per setting detects a marginal "
              f"difference of about {s['gate_detectable_difference']:.4f} with power {GATE_POWER}")
    if "S_corrected" in report["readout"]:
        print(f"readout-corrected S (diagnostic): "
              + ", ".join(f"{k} {v:.4f}" for k, v in report["readout"]["S_corrected"].items()))
    else:
        print(f"readout diagnostic failed: {report['readout'].get('failed')}")
    if "states" in report["subsample"]:
        sub = report["subsample"]["states"]
        print(f"subsample N=5000 ({report['subsample']['scope']}): " + ", ".join(
            f"{k} {v['judgment_library_rule']}" for k, v in sub.items()))
    print(f"wrote {out_path}")
    if args.check_theory:
        print("theory check:", "PASS" if not problems else "FAIL")
        for line in problems:
            print("  ", line)
        return 0 if not problems else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
