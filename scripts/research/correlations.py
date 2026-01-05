"""Correlation analysis for research module.

Provides functions to analyze statistical relationships between series.
"""

from typing import Literal

import pandas as pd

CorrelationMethod = Literal["pearson", "kendall", "spearman"]


def correlation_matrix(
    data: pd.DataFrame,
    group_by: str = "counterpart_type",
    value: str = "net_flows",
    time_col: str = "year",
    method: CorrelationMethod = "pearson",
) -> pd.DataFrame:
    """
    Calculate correlation matrix between groups.

    Args:
        data: Input DataFrame with time series data.
        group_by: Column defining the groups to compare.
        value: Column with values to correlate.
        time_col: Column with time dimension.
        method: Correlation method ('pearson', 'spearman', 'kendall').

    Returns:
        Correlation matrix as DataFrame.

    Example:
        Correlation between Bilateral, Multilateral, Private net flows over time.
    """
    # Pivot to get each group as a column
    pivoted = (
        data.groupby([time_col, group_by], observed=True)[value]
        .sum()
        .unstack(fill_value=0)
    )

    return pivoted.corr(method=method).round(2)


def yoy_correlation(
    data: pd.DataFrame,
    group_by: str = "counterpart_type",
    value: str = "net_flows",
    method: CorrelationMethod = "pearson",
) -> pd.DataFrame:
    """
    Correlation of year-over-year changes between groups.

    More meaningful for trend analysis as it removes level effects.

    Args:
        data: Input DataFrame with time series data.
        group_by: Column defining the groups to compare.
        value: Column with values to correlate.
        method: Correlation method.

    Returns:
        Correlation matrix of changes.
    """
    # Pivot and calculate YoY changes
    pivoted = (
        data.groupby(["year", group_by], observed=True)[value]
        .sum()
        .unstack(fill_value=0)
    )

    changes = pivoted.diff().dropna()

    return changes.corr(method=method).round(2)


def trend_comparison(
    data: pd.DataFrame,
    group_by: str = "counterpart_type",
    value: str = "net_flows",
    billions: bool = True,
) -> pd.DataFrame:
    """
    Compare trends across groups with summary statistics.

    Returns:
        DataFrame with mean, std, min, max, and trend direction for each group.
    """
    # Pivot
    pivoted = (
        data.groupby(["year", group_by], observed=True)[value]
        .sum()
        .unstack(fill_value=0)
    )

    if billions:
        pivoted = pivoted / 1e9

    # Calculate stats
    stats = pd.DataFrame(
        {
            "mean": pivoted.mean(),
            "std": pivoted.std(),
            "min": pivoted.min(),
            "max": pivoted.max(),
            "first": pivoted.iloc[0],
            "last": pivoted.iloc[-1],
        }
    ).round(2)

    stats["change"] = (stats["last"] - stats["first"]).round(2)
    stats["pct_change"] = (
        (stats["last"] - stats["first"]) / stats["first"].abs() * 100
    ).round(1)

    return stats.reset_index().rename(columns={group_by: "group"})


def contribution_to_change(
    data: pd.DataFrame,
    from_year: int,
    to_year: int,
    group_by: str = "counterpart_type",
    value: str = "net_flows",
    billions: bool = True,
) -> pd.DataFrame:
    """
    Calculate each group's contribution to total change.

    Useful for "displacement" analysis - did multilateral growth offset
    bilateral/private decline?

    Args:
        data: Input DataFrame.
        from_year: Starting year.
        to_year: Ending year.
        group_by: Groups to analyze contribution of.
        value: Value column.
        billions: Express in billions.

    Returns:
        DataFrame showing each group's change and share of total change.
    """
    # Get totals by group for each year
    from_totals = (
        data[data["year"] == from_year].groupby(group_by, observed=True)[value].sum()
    )
    to_totals = (
        data[data["year"] == to_year].groupby(group_by, observed=True)[value].sum()
    )

    changes = to_totals - from_totals
    total_change = changes.sum()

    result = pd.DataFrame(
        {
            group_by: changes.index,
            f"{value}_{from_year}": from_totals.values,
            f"{value}_{to_year}": to_totals.values,
            "change": changes.values,
            "contribution_pct": (changes / abs(total_change) * 100).round(1).values,
        }
    )

    if billions:
        for col in [f"{value}_{from_year}", f"{value}_{to_year}", "change"]:
            result[col] = (result[col] / 1e9).round(2)

    # Add total row
    total_row = pd.DataFrame(
        [
            {
                group_by: "TOTAL",
                f"{value}_{from_year}": result[f"{value}_{from_year}"].sum(),
                f"{value}_{to_year}": result[f"{value}_{to_year}"].sum(),
                "change": result["change"].sum(),
                "contribution_pct": 100.0,
            }
        ]
    )

    return pd.concat([result, total_row], ignore_index=True)
