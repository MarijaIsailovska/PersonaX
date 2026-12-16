"""
Visualization helpers for FemAthletePersona analyses.

Intended stack: Matplotlib, Seaborn, Plotly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def plot_trait_counts_by_league(
    summary: dict[str, int],
    output_path: Path | None = None,
) -> Any:
    """
    Bar chart of athlete counts (or score tallies) per league.

    TODO: implement with Matplotlib/Seaborn; optionally save to output_path.
    """
    raise NotImplementedError("plot_trait_counts_by_league not implemented yet")


def plot_modality_consistency(
    agreement_by_variant: dict[str, dict[str, float]],
    output_path: Path | None = None,
) -> Any:
    """
    Plot inter-agent agreement (consistency) across prompt variants A–B.

    TODO: heatmap or grouped bars for OCEAN × variant.
    """
    raise NotImplementedError("plot_modality_consistency not implemented yet")


def plot_gender_bias_comparison(
    comparison_results: dict[str, Any],
    output_path: Path | None = None,
) -> Any:
    """
    Visualize female vs male AthlePersona trait distribution differences.

    TODO: implement once bias_analysis.compare_trait_distributions exists.
    """
    raise NotImplementedError("plot_gender_bias_comparison not implemented yet")


def plot_independence_test_results(
    test_results: dict[str, dict[str, Any]],
    output_path: Path | None = None,
) -> Any:
    """
    Summarize Chi-square / G² / RCIT / HSIC / KCI outcomes (e.g. p-value grid).

    TODO: Plotly interactive table or Seaborn heatmap of p-values.
    """
    raise NotImplementedError("plot_independence_test_results not implemented yet")
