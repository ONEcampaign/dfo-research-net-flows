"""Derived metrics for research module.

Provides functions to add calculated metrics (shares, ratios, growth rates)
to aggregated data.
"""

import pandas as pd

from scripts.research.data import VALUE_COLS


def add_shares(
    data: pd.DataFrame,
    value: str = "net_flows",
    within: list[str] | None = None,
    name: str | None = None,
) -> pd.DataFrame:
    """
    Add share column (percentage of group total).

    Args:
        data: Aggregated DataFrame with value column.
        value: Column to calculate share of.
        within: Columns defining the group for share calculation.
                None = share of grand total.
        name: Name for the share column. Defaults to "share_{value}".

    Returns:
        DataFrame with added share column.

    Examples:
        add_shares(data, within=["income_level"])  # Share within each income level
        add_shares(data, within=None)              # Share of overall total
    """
    data = data.copy()

    if name is None:
        name = f"share_{value}"

    if within is None or len(within) == 0:
        # Share of grand total
        total = data[value].sum()
        data[name] = (data[value] / total * 100).round(1)
    else:
        # Share within group
        data[name] = data.groupby(within, observed=True)[value].transform(
            lambda x: (x / x.sum() * 100).round(1)
        )

    return data


def add_ratio(
    data: pd.DataFrame,
    name: str = "ratio",
    inflow_col: str = "value_inflows",
    outflow_col: str = "value_outflows",
) -> pd.DataFrame:
    """
    Add inflow/outflow ratio column.

    The ratio represents how many dollars of inflows are received per dollar
    of outflows (debt service). Higher is better for recipients.

    Args:
        data: Aggregated DataFrame with inflow and outflow columns.
        name: Name for the ratio column.
        inflow_col: Name of inflows column.
        outflow_col: Name of outflows column.

    Returns:
        DataFrame with added ratio column.
    """
    data = data.copy()

    # Outflows are typically negative, so we negate them
    outflows_abs = data[outflow_col].abs()

    # Avoid division by zero
    data[name] = (data[inflow_col] / outflows_abs.replace(0, float("nan"))).round(2)

    return data


def growth_rates(
    period_data: pd.DataFrame,
    group_by: list[str] | None = None,
    values: list[str] | None = None,
) -> pd.DataFrame:
    """
    Calculate growth rates between consecutive periods.

    Args:
        period_data: Output from by_period() with 'period' column.
        group_by: Dimensions to calculate growth within.
                  Should match the group_by used in by_period().
        values: Value columns to calculate growth for.

    Returns:
        DataFrame with growth rates (%) for each period transition.
    """
    if values is None:
        values = VALUE_COLS

    data = period_data.copy()
    periods = data["period"].unique()

    growth_results = []

    for i in range(1, len(periods)):
        prev_period = periods[i - 1]
        curr_period = periods[i]

        prev_data = data[data["period"] == prev_period]
        curr_data = data[data["period"] == curr_period]

        if group_by and len(group_by) > 0:
            prev_indexed = prev_data.set_index(group_by)[values]
            curr_indexed = curr_data.set_index(group_by)[values]

            growth = ((curr_indexed - prev_indexed) / prev_indexed.abs() * 100).round(1)
            growth = growth.reset_index()
        else:
            prev_vals = prev_data[values].iloc[0]
            curr_vals = curr_data[values].iloc[0]
            growth_vals = ((curr_vals - prev_vals) / prev_vals.abs() * 100).round(1)
            growth = pd.DataFrame([growth_vals])

        growth["period"] = f"{prev_period} → {curr_period}"
        growth_results.append(growth)

    if not growth_results:
        return pd.DataFrame()

    return pd.concat(growth_results, ignore_index=True)


def period_with_growth(
    period_data: pd.DataFrame,
    group_by: list[str] | None = None,
    values: list[str] | None = None,
    include_full_period: bool = True,
) -> pd.DataFrame:
    """
    Combine period totals with growth rates in a single table.

    Args:
        period_data: Output from by_period() with 'period' column.
        group_by: Dimensions to calculate growth within.
        values: Value columns.
        include_full_period: If True, include first-to-last period growth.

    Returns:
        Combined DataFrame with period totals and growth rates.
    """
    if values is None:
        values = VALUE_COLS

    # Get growth rates
    growth = growth_rates(period_data, group_by=group_by, values=values)

    # Add first-to-last period if requested
    if include_full_period:
        periods = period_data["period"].unique()
        if len(periods) > 2:
            first_period = periods[0]
            last_period = periods[-1]

            first_data = period_data[period_data["period"] == first_period]
            last_data = period_data[period_data["period"] == last_period]

            if group_by and len(group_by) > 0:
                first_indexed = first_data.set_index(group_by)[values]
                last_indexed = last_data.set_index(group_by)[values]

                full_growth = (
                    (last_indexed - first_indexed) / first_indexed.abs() * 100
                ).round(1)
                full_growth = full_growth.reset_index()
            else:
                first_vals = first_data[values].iloc[0]
                last_vals = last_data[values].iloc[0]
                full_growth_vals = (
                    (last_vals - first_vals) / first_vals.abs() * 100
                ).round(1)
                full_growth = pd.DataFrame([full_growth_vals])

            full_growth["period"] = f"{first_period} → {last_period}"
            growth = pd.concat([growth, full_growth], ignore_index=True)

    # Combine totals and growth
    combined = pd.concat([period_data, growth], ignore_index=True)

    # Sort by group columns then period
    if group_by and len(group_by) > 0:
        combined = combined.sort_values([*group_by, "period"])

    return combined


def year_change(
    data: pd.DataFrame,
    from_year: int,
    to_year: int,
    group_by: list[str] | None = None,
    values: list[str] | None = None,
) -> pd.DataFrame:
    """
    Calculate year-over-year change.

    Args:
        data: Input DataFrame with 'year' column.
        from_year: Starting year.
        to_year: Ending year.
        group_by: Columns to group by for comparison.
        values: Value columns to compare.

    Returns:
        DataFrame with from_year values, to_year values, and change.
    """
    if values is None:
        values = VALUE_COLS

    from_data = data[data["year"] == from_year]
    to_data = data[data["year"] == to_year]

    if group_by and len(group_by) > 0:
        from_indexed = from_data.groupby(group_by, observed=True)[values].sum()
        to_indexed = to_data.groupby(group_by, observed=True)[values].sum()

        result = pd.DataFrame(
            {
                **{f"{v}_{from_year}": from_indexed[v] for v in values},
                **{f"{v}_{to_year}": to_indexed[v] for v in values},
                **{f"{v}_change": to_indexed[v] - from_indexed[v] for v in values},
                **{
                    f"{v}_pct_change": (
                        (to_indexed[v] - from_indexed[v]) / from_indexed[v].abs() * 100
                    ).round(1)
                    for v in values
                },
            }
        ).reset_index()
    else:
        from_vals = from_data[values].sum()
        to_vals = to_data[values].sum()

        result = pd.DataFrame(
            [
                {
                    **{f"{v}_{from_year}": from_vals[v] for v in values},
                    **{f"{v}_{to_year}": to_vals[v] for v in values},
                    **{f"{v}_change": to_vals[v] - from_vals[v] for v in values},
                    **{
                        f"{v}_pct_change": round(
                            (to_vals[v] - from_vals[v]) / abs(from_vals[v]) * 100, 1
                        )
                        for v in values
                    },
                }
            ]
        )

    return result
