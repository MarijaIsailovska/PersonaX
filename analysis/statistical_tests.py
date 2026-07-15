"""
Statistical independence tests for modality effects on Big Five consistency.

Planned tests (from project design):
  - Chi-square
  - G-square
  - RCIT  (Randomized Conditional Independence Test)
  - HSIC  (Hilbert–Schmidt Independence Criterion)
  - KCI   (Kernel Conditional Independence)
"""

from __future__ import annotations

from typing import Any

import numpy as np


def chi_square_test(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """
    Chi-square test of independence between modality condition and trait scores.

    TODO: implement with scipy.stats.chi2_contingency on contingency tables.
    """
    raise NotImplementedError("chi_square_test not implemented yet")


def g_square_test(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """
    G-square (likelihood-ratio) independence test.

    TODO: implement (statsmodels or custom G² on contingency tables).
    """
    raise NotImplementedError("g_square_test not implemented yet")


def rcit_test(x: np.ndarray, y: np.ndarray, z: np.ndarray | None = None) -> dict[str, Any]:
    """
    Randomized Conditional Independence Test (RCIT).

    TODO: wire a Python RCIT implementation; document dependency choice.
    """
    raise NotImplementedError("rcit_test not implemented yet")


def hsic_test(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """
    Hilbert–Schmidt Independence Criterion (HSIC).

    TODO: implement HSIC statistic + permutation p-value.
    """
    raise NotImplementedError("hsic_test not implemented yet")


def kci_test(x: np.ndarray, y: np.ndarray, z: np.ndarray | None = None) -> dict[str, Any]:
    """
    Kernel Conditional Independence (KCI) test.

    TODO: implement or wrap an existing KCI library.
    """
    raise NotImplementedError("kci_test not implemented yet")


def run_all_independence_tests(
    modality_labels: np.ndarray,
    trait_scores: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """
    Run the full suite of five independence tests for a modality comparison.

    TODO: call each test above and return a results dict keyed by test name.
    """
    raise NotImplementedError("run_all_independence_tests not implemented yet")
