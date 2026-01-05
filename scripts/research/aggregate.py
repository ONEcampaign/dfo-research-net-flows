"""Aggregation functions for research module.

Provides composable functions to aggregate data along different dimensions.
"""

import pandas as pd

from scripts.research.data import VALUE_COLS

# Metadata columns to preserve when aggregating by country
ENTITY_METADATA = [
    "entity_code",
    "entity_name",
    "income_level",
    "region",
    "sub_region",
    "debt_distress_risk",
]


def totals(
    data: pd.DataFrame,
    group_by: list[str] | None = None,
    values: list[str] | None = None,
    billions: bool = True,
) -> pd.DataFrame:
    """
    Aggregate values by specified dimensions.

    Args:
        data: Input DataFrame from get_flows() or filtered subset.
        group_by: Columns to group by. None for grand total.
        values: Value columns to aggregate. Defaults to VALUE_COLS.
        billions: If True, divide by 1e9 for billions.

    Returns:
        Aggregated DataFrame with totals.

    Examples:
        totals(data, group_by=["counterpart_type"])
        totals(data, group_by=["year", "income_level"])
        totals(data, group_by=None)  # Grand total
    """
    if values is None:
        values = VALUE_COLS

    if group_by is None or len(group_by) == 0:
        # Grand total
        result = pd.DataFrame([data[values].sum()])
    else:
        result = (
            data.groupby(group_by, dropna=False, observed=True)[values]
            .sum()
            .reset_index()
        )

    if billions:
        result[values] = result[values].div(1e9).round(2)

    return result


def by_period(
    data: pd.DataFrame,
    periods: list[tuple[int, int]],
    group_by: list[str] | None = None,
    values: list[str] | None = None,
    annualize: bool = False,
    billions: bool = True,
) -> pd.DataFrame:
    """
    Aggregate by time periods instead of years.

    Args:
        data: Input DataFrame from get_flows().
        periods: List of (start_year, end_year) tuples.
                 Example: [(2010, 2014), (2015, 2019), (2020, 2024)]
        group_by: Additional columns to group by (besides period).
        values: Value columns to aggregate. Defaults to VALUE_COLS.
        annualize: If True, divide by period length for yearly average.
        billions: If True, divide by 1e9 for billions.

    Returns:
        DataFrame with 'period' column instead of 'year'.
    """
    if values is None:
        values = VALUE_COLS

    period_results = []

    for start_year, end_year in periods:
        period_length = end_year - start_year + 1
        period_label = f"{start_year}-{end_year}"

        # Filter to this period
        period_data = data[data["year"].between(start_year, end_year)]

        # Aggregate
        if group_by is None or len(group_by) == 0:
            result = pd.DataFrame([period_data[values].sum()])
        else:
            result = (
                period_data.groupby(group_by, dropna=False, observed=True)[values]
                .sum()
                .reset_index()
            )

        # Scale
        if billions:
            result[values] = result[values].div(1e9)

        if annualize:
            result[values] = result[values].div(period_length)

        result[values] = result[values].round(2)
        result["period"] = period_label

        period_results.append(result)

    combined = pd.concat(period_results, ignore_index=True)

    # Reorder columns to put period first
    cols = ["period"] + [c for c in combined.columns if c != "period"]
    return combined[cols]


def by_year(
    data: pd.DataFrame,
    group_by: list[str] | None = None,
    values: list[str] | None = None,
    billions: bool = True,
) -> pd.DataFrame:
    """
    Aggregate by year.

    Shorthand for totals with year in group_by.

    Args:
        data: Input DataFrame from get_flows().
        group_by: Additional columns to group by (besides year).
        values: Value columns to aggregate.
        billions: If True, divide by 1e9 for billions.

    Returns:
        DataFrame aggregated by year.
    """
    all_groups = ["year"]
    if group_by:
        all_groups.extend(group_by)

    return totals(data, group_by=all_groups, values=values, billions=billions)


def by_country(
    data: pd.DataFrame,
    group_by: list[str] | None = None,
    values: list[str] | None = None,
    billions: bool = True,
    preserve_metadata: bool = True,
) -> pd.DataFrame:
    """
    Aggregate to country level.

    Args:
        data: Input DataFrame from get_flows().
        group_by: Additional columns to group by (besides entity_name).
        values: Value columns to aggregate.
        billions: If True, divide by 1e9 for billions.
        preserve_metadata: If True, preserve entity metadata columns.

    Returns:
        DataFrame at country level with totals.
    """
    if values is None:
        values = VALUE_COLS

    # Build groupby columns
    all_groups = ["entity_name"]
    if preserve_metadata:
        # Add metadata columns that exist in data
        for col in [
            "entity_code",
            "income_level",
            "region",
            "sub_region",
            "debt_distress_risk",
        ]:
            if col in data.columns and col not in all_groups:
                all_groups.append(col)

    if group_by:
        for col in group_by:
            if col not in all_groups:
                all_groups.append(col)

    result = (
        data.groupby(all_groups, dropna=False, observed=True)[values]
        .sum()
        .reset_index()
    )

    if billions:
        result[values] = result[values].div(1e9).round(2)

    return result
