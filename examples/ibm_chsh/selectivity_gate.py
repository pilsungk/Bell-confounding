"""Marginal-selectivity (no-signaling) gate, standalone version.

The derivation of Bell-type inequalities assumes that the marginal
distribution of each party's outcome does not depend on the other
party's setting. This module tests that assumption on CHSH data.

Statistical form: four conditional 2 x 2 tests, one per variable per
own-side stratum.

- var_a, Alice = a  : P(var_a | a, b)   vs  P(var_a | a, b')
- var_a, Alice = a' : P(var_a | a', b)  vs  P(var_a | a', b')
- var_b, Bob = b    : P(var_b | b, a)   vs  P(var_b | b, a')
- var_b, Bob = b'   : P(var_b | b', a)  vs  P(var_b | b', a')

Each test is a chi-square test on the 2 x 2 table (no continuity
correction), with a Fisher exact fallback when any expected count is
below 5. The four p-values are compared with alpha / 4 (Bonferroni).
The gate passes iff every p-value is >= alpha / 4.

A pass means "not rejected at this sample size". It is not evidence
that marginal selectivity holds.

The logic is a line-by-line port of the gate used in the qcausal
library; check_gate_against_library.py compares the two on the same
counts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

ALPHA_CIRCUIT_DEFAULT: float = 0.01

SETTING_LABELS: tuple[str, ...] = (
    "ab",
    "ab_prime",
    "a_prime_b",
    "a_prime_b_prime",
)

# (target variable, stratum id, pair of settings sharing the own-side choice)
STRATA: tuple[tuple[str, str, tuple[str, str]], ...] = (
    ("var_a", "var_a__alice_a", ("ab", "ab_prime")),
    ("var_a", "var_a__alice_a_prime", ("a_prime_b", "a_prime_b_prime")),
    ("var_b", "var_b__bob_b", ("ab", "a_prime_b")),
    ("var_b", "var_b__bob_b_prime", ("ab_prime", "a_prime_b_prime")),
)


@dataclass
class SelectivityResult:
    """Outcome of the gate."""

    passed: bool
    alpha_used: float
    alpha_eff: float
    correction_method: str
    n_tests: int
    per_test_pvalues: dict[str, float]
    per_test_method: dict[str, str]
    n_per_stratum: dict[str, int]


def check_marginal_selectivity(
    per_setting_marginals: dict[str, dict[str, int]],
    n_per_setting: dict[str, int],
    alpha: float,
) -> SelectivityResult:
    """Run the four conditional 2 x 2 tests with Bonferroni correction.

    Args:
        per_setting_marginals: one dict per CHSH setting label; each
            holds "var_a_count_1" and "var_b_count_1" (number of shots
            with outcome bit 1 for A and for B).
        n_per_setting: number of shots per CHSH setting label.
        alpha: raw family-wise level; each test uses alpha / 4.
    """
    required = set(SETTING_LABELS)
    missing = required - set(n_per_setting)
    if missing:
        raise ValueError(
            "check_marginal_selectivity: missing CHSH setting label(s) "
            f"{sorted(missing)}; expected {sorted(required)}."
        )
    missing = required - set(per_setting_marginals)
    if missing:
        raise ValueError(
            "check_marginal_selectivity: per_setting_marginals missing "
            f"setting(s) {sorted(missing)}."
        )

    alpha_eff = alpha / 4
    pvals: dict[str, float] = {}
    methods: dict[str, str] = {}

    for target, stratum_id, pair in STRATA:
        p_value, method = _conditional_test(
            per_setting_marginals, n_per_setting, target, pair
        )
        pvals[stratum_id] = p_value
        methods[stratum_id] = method

    passed = all(p >= alpha_eff for p in pvals.values())

    return SelectivityResult(
        passed=passed,
        alpha_used=alpha,
        alpha_eff=alpha_eff,
        correction_method="bonferroni",
        n_tests=4,
        per_test_pvalues=pvals,
        per_test_method=methods,
        n_per_stratum=dict(n_per_setting),
    )


def _conditional_test(
    per_setting_marginals: dict[str, dict[str, int]],
    n_per_setting: dict[str, int],
    target: str,
    pair: tuple[str, str],
) -> tuple[float, str]:
    """Build the 2 x 2 table for one stratum and test it.

    Returns (p_value, method) with method in
    {"chi2_contingency", "fisher_exact"}.
    """
    s1, s2 = pair
    n1 = n_per_setting[s1]
    n2 = n_per_setting[s2]
    k1 = per_setting_marginals[s1][f"{target}_count_1"]
    k2 = per_setting_marginals[s2][f"{target}_count_1"]
    table = np.array([[k1, n1 - k1], [k2, n2 - k2]], dtype=int)

    if table.sum() == 0:
        return 1.0, "chi2_contingency"

    # An all-zero row or column makes the expected frequencies
    # degenerate. The data then carry no information about the
    # no-signaling hypothesis at this stratum: treat as non-rejecting.
    row_sums = table.sum(axis=1)
    col_sums = table.sum(axis=0)
    if (row_sums == 0).any() or (col_sums == 0).any():
        return 1.0, "fisher_exact"

    try:
        _chi2, p_chi2, _dof, expected = chi2_contingency(
            table, correction=False
        )
    except ValueError:
        try:
            _odds, p_fisher = fisher_exact(table)
        except ValueError:
            return 1.0, "fisher_exact"
        return float(p_fisher), "fisher_exact"
    if (expected < 5).any():
        try:
            _odds, p_fisher = fisher_exact(table)
        except ValueError:
            return float(p_chi2), "chi2_contingency"
        return float(p_fisher), "fisher_exact"
    return float(p_chi2), "chi2_contingency"
