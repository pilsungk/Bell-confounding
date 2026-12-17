#!/usr/bin/env python3
"""Logic checks for exp4_intervention_rerun.py. No pre-registered run is made.

What is checked
---------------
1. The exact channel check passes for the two implementations and fails for
   three deliberately wrong ones (a missing reset, a selective projection,
   and the old "channel replacement" that prepares B afresh).
2. The circuits contain the instructions the criterion record describes.
3. The two simulator behaviours that the run script works around are still
   present: StatevectorSampler cannot run these circuits correctly, and Aer
   runs with neighbouring integer seeds are almost identical.
4. The seed-gap guard and the pipeline check react to bad inputs.

Usage: python check_exp4_logic.py
"""

from __future__ import annotations

import sys

import numpy as np
from qiskit.primitives import StatevectorSampler
from qiskit_aer.primitives import SamplerV2 as AerSampler

import exp4_intervention_rerun as m

PASSED = []
FAILED = []


def check(name: str, condition: bool, detail: str = "") -> None:
    (PASSED if condition else FAILED).append(name)
    if not condition:
        print(f"FAIL: {name} {detail}")


def b0_count(counts: dict) -> int:
    return sum(v for k, v in counts.items() if k[0] == "0")


def exact_checks() -> None:
    check("exact check passes", m.exact_channel_check()["within_tolerance"])
    original_rc, original_pp = m.channel_rc, m.channel_pp
    try:
        m.channel_rc = lambda rho, a: m.flip_a_if(rho, a)
        check("exact check fails without the reset",
              not m.exact_channel_check()["within_tolerance"])
        m.channel_rc = original_rc

        def selective(rho, a):
            p = m.on_a(m.P1 if a == 1 else m.P0)
            out = p @ rho @ p
            t = np.trace(out).real
            return out / t if t > 1e-15 else out

        m.channel_pp = selective
        check("exact check fails for a selective projection",
              not m.exact_channel_check()["within_tolerance"])
        # Conditioning, not intervention: B follows A on the Bell state.
        rho_b = np.einsum("iaja->ij",
                          selective(m.bell_state(), 0).reshape(2, 2, 2, 2))
        check("selective projection gives P(B=0) = 1, not 0.5",
              abs(rho_b[0, 0].real - 1.0) < 1e-12)
        m.channel_pp = original_pp

        def old_replacement(rho, a):
            plus = np.full((2, 2), 0.5, dtype=complex)
            return np.kron(plus, m.P1 if a == 1 else m.P0) * np.trace(rho)

        m.channel_rc = old_replacement
        check("exact check fails for the old channel replacement",
              not m.exact_channel_check()["within_tolerance"])
    finally:
        m.channel_rc, m.channel_pp = original_rc, original_pp


def circuit_checks() -> None:
    expected = {"obs": (2, 0, 0), "pp_a0": (3, 1, 0), "pp_a1": (3, 1, 1),
                "rc_a0": (2, 1, 0), "rc_a1": (2, 1, 1)}
    for condition, (n_measure, n_reset, n_x) in expected.items():
        ops = m.build_circuit(condition).count_ops()
        found = (ops.get("measure", 0), ops.get("reset", 0), ops.get("x", 0))
        check(f"circuit {condition}", found == (n_measure, n_reset, n_x),
              f"found {found}")


def simulator_checks() -> None:
    rc = m.build_circuit("rc_a0")
    pp = m.build_circuit("pp_a0")
    # StatevectorSampler: one collapse for all shots of a run.
    single = []
    for seed in (1, 2, 3, 4):
        counts = StatevectorSampler(seed=seed).run(
            [rc], shots=500).result()[0].data.out.get_counts()
        single.append(b0_count(counts) in (0, 500))
    check("StatevectorSampler collapses a reset once per run", all(single))
    try:
        StatevectorSampler(seed=1).run([pp], shots=10).result()
        rejected = False
    except Exception:
        rejected = True
    check("StatevectorSampler rejects mid-circuit measurement", rejected)

    def aer_b0(circuit, seed, shots=2000):
        return b0_count(AerSampler(seed=seed).run(
            [circuit], shots=shots).result()[0].data.out.get_counts())

    near = [aer_b0(rc, seed) for seed in (5000, 5001, 5002)]
    check("Aer: neighbouring seeds give almost identical counts",
          max(near) - min(near) <= 4, f"counts {near}")
    spawned, _ = m.derive_seeds(99, 12, 2000)
    far = [aer_b0(rc, seed) for seed in spawned]
    check("Aer: spawned seeds give binomial-size spread",
          8.0 < float(np.std(far, ddof=1)) < 60.0, f"counts {far}")
    check("Aer: project-prepare is sampled shot by shot",
          700 < aer_b0(pp, spawned[0]) < 1300)


def guard_checks() -> None:
    try:
        m.derive_seeds(1, 50, 2 ** 31)
        stopped = False
    except SystemExit:
        stopped = True
    check("seed-gap guard stops when seeds are too close", stopped)
    _, gap = m.derive_seeds(m.PLAN["seed"],
                            len(m.CONDITIONS) * m.PLAN["trials"],
                            m.PLAN["shots"])
    check("registered plan passes the seed-gap guard", gap > m.PLAN["shots"])

    def counts_for(k_b0_trials, a, shots):
        key = "0" + a, "1" + a           # B = 0 and B = 1 with A = a
        return [{**dict.fromkeys(m.COUNT_KEYS, 0), key[0]: k,
                 key[1]: shots - k} for k in k_b0_trials]

    def make(pp_a0, obs_bad=0, shots=10000):
        good = [5012, 4987, 5033, 4969, 5004, 4991, 5020, 4978, 5009, 4995]
        counts = {"pp_a0": counts_for(pp_a0, "0", shots),
                  "pp_a1": counts_for(good, "1", shots),
                  "rc_a0": counts_for(good[::-1], "0", shots),
                  "rc_a1": counts_for(good[3:] + good[:3], "1", shots)}
        counts["obs"] = [{"00": k, "01": obs_bad, "10": 0,
                          "11": shots - k - obs_bad} for k in good]
        return counts

    good = [5012, 4987, 5033, 4969, 5004, 4991, 5020, 4978, 5009, 4995]
    ok = m.pipeline_check(m.summarise(make(good), 10000), 10)
    check("pipeline check accepts consistent counts", ok["ok"],
          str(ok["problems"]))
    biased = m.pipeline_check(m.summarise(make([5200] * 9 + [5201]), 10000), 10)
    check("pipeline check flags a 5 SE deviation", not biased["ok"])
    same = m.pipeline_check(m.summarise(make([5001] * 10), 10000), 10)
    check("pipeline check flags identical trials", not same["ok"])
    noisy = m.pipeline_check(m.summarise(make(good, obs_bad=3), 10000), 10)
    check("pipeline check flags A != B in the observation", not noisy["ok"])
    s = m.summarise(make(good), 10000)["interventions"]["pp_a0"]
    check("estimate uses all shots", s["n"] == 100000 and s["k"] == sum(good))
    check("A = a fraction is reported", s["fraction_a_equals_target"] == 1.0)


def main() -> int:
    exact_checks()
    circuit_checks()
    simulator_checks()
    guard_checks()
    print(f"{len(PASSED)} checks passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
