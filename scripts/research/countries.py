"""Country-level analysis for research module.

Provides functions for country rankings, filtering, and comparisons.
"""

import pandas as pd


def top(
    data: pd.DataFrame,
    n: int = 10,
    by: str = "net_flows",
    ascending: bool = False,
) -> pd.DataFrame:
    """
    Get top N countries by a metric.

    Args:
        data: Country-level DataFrame (from by_country or similar).
        n: Number of countries to return.
        by: Column to sort by.
        ascending: If False (default), returns largest values.

    Returns:
        Top N countries.
    """
    return data.nlargest(n, by) if not ascending else data.nsmallest(n, by)


def bottom(
    data: pd.DataFrame,
    n: int = 10,
    by: str = "net_flows",
) -> pd.DataFrame:
    """
    Get bottom N countries by a metric.

    Shorthand for top(ascending=True).
    """
    return top(data, n=n, by=by, ascending=True)


def negative_flows(
    data: pd.DataFrame,
    value: str = "net_flows",
) -> pd.DataFrame:
    """
    Filter to countries with negative net flows.

    Args:
        data: Country-level DataFrame.
        value: Which value column to check.

    Returns:
        Countries with negative values, sorted from most negative.
    """
    filtered = data[data[value] < 0].copy()
    return filtered.sort_values(value, ascending=True)


def positive_flows(
    data: pd.DataFrame,
    value: str = "net_flows",
) -> pd.DataFrame:
    """
    Filter to countries with positive net flows.

    Args:
        data: Country-level DataFrame.
        value: Which value column to check.

    Returns:
        Countries with positive values, sorted from largest.
    """
    filtered = data[data[value] > 0].copy()
    return filtered.sort_values(value, ascending=False)


def count_negative(
    data: pd.DataFrame,
    value: str = "net_flows",
) -> int:
    """Count countries with negative net flows."""
    return (data[value] < 0).sum()


def count_positive(
    data: pd.DataFrame,
    value: str = "net_flows",
) -> int:
    """Count countries with positive net flows."""
    return (data[value] > 0).sum()


def movers(
    data: pd.DataFrame,
    from_year: int,
    to_year: int,
    n: int = 10,
    by: str = "net_flows",
    billions: bool = True,
) -> pd.DataFrame:
    """
    Get biggest movers (gainers and losers) between two years.

    Args:
        data: Raw data from get_flows() (not aggregated).
        from_year: Starting year.
        to_year: Ending year.
        n: Number of gainers/losers to return.
        by: Which value to compare.
        billions: Express in billions.

    Returns:
        DataFrame with top N gainers and bottom N losers, with change values.
    """
    # Aggregate to country level for each year
    from_data = (
        data[data["year"] == from_year]
        .groupby(["entity_name", "income_level"], observed=True)[by]
        .sum()
        .reset_index()
        .rename(columns={by: f"{by}_{from_year}"})
    )

    to_data = (
        data[data["year"] == to_year]
        .groupby(["entity_name", "income_level"], observed=True)[by]
        .sum()
        .reset_index()
        .rename(columns={by: f"{by}_{to_year}"})
    )

    # Merge
    merged = from_data.merge(
        to_data, on=["entity_name", "income_level"], how="outer"
    ).fillna(0)

    # Calculate change
    merged["change"] = merged[f"{by}_{to_year}"] - merged[f"{by}_{from_year}"]

    if billions:
        for col in [f"{by}_{from_year}", f"{by}_{to_year}", "change"]:
            merged[col] = (merged[col] / 1e9).round(2)

    # Get top gainers and losers
    gainers = merged.nlargest(n, "change")
    losers = merged.nsmallest(n, "change")

    # Combine
    result = pd.concat([gainers, losers]).drop_duplicates()
    return result.sort_values("change", ascending=False)


def by_source_share(
    data: pd.DataFrame,
    value: str = "net_flows",
    min_total: float = 0,
    billions: bool = True,
) -> pd.DataFrame:
    """
    Calculate each counterpart type's share per country.

    Args:
        data: Raw data from get_flows().
        value: Which value to analyze.
        min_total: Minimum total net flows to include country.
        billions: Express totals in billions.

    Returns:
        DataFrame with country, totals by source, and shares.
    """
    # Aggregate by country and counterpart type
    by_source = (
        data.groupby(
            ["entity_name", "income_level", "counterpart_type"], observed=True
        )[value]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
    )

    # Calculate total
    source_cols = [
        c for c in by_source.columns if c not in ["entity_name", "income_level"]
    ]
    by_source["total"] = by_source[source_cols].sum(axis=1)

    # Filter by minimum
    if billions:
        by_source = by_source[by_source["total"] >= min_total * 1e9]
        for col in [*source_cols, "total"]:
            by_source[col] = (by_source[col] / 1e9).round(2)
    else:
        by_source = by_source[by_source["total"] >= min_total]

    # Calculate shares
    for col in source_cols:
        share_col = f"{col}_share"
        by_source[share_col] = (by_source[col] / by_source["total"] * 100).round(1)

    return by_source.sort_values("total", ascending=False)


def dependency(
    data: pd.DataFrame,
    counterpart_type: str = "Multilateral",
    value: str = "net_flows",
    min_total: float = 1.0,
    threshold: float = 50.0,
) -> pd.DataFrame:
    """
    Find countries highly dependent on a specific counterpart type.

    Args:
        data: Raw data from get_flows().
        counterpart_type: Which type to check dependency on.
        value: Which value to analyze.
        min_total: Minimum total net flows in billions.
        threshold: Minimum share (%) to be considered "dependent".

    Returns:
        Countries with dependency >= threshold, sorted by share.
    """
    shares = by_source_share(data, value=value, min_total=min_total)

    share_col = f"{counterpart_type}_share"
    if share_col not in shares.columns:
        return pd.DataFrame()

    dependent = shares[shares[share_col] >= threshold].copy()
    return dependent.sort_values(share_col, ascending=False)
