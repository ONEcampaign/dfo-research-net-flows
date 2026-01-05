"""Counterfactual analysis for research module.

Provides functions to calculate "what if" scenarios, particularly for
analyzing the impact of multilateral finance scale-up.
"""

import pandas as pd

from scripts.research.data import VALUE_COLS


def with_baseline(
    data: pd.DataFrame,
    baseline_years: tuple[int, int] = (2010, 2014),
    apply_from: int = 2015,
    counterpart_type: str = "Multilateral",
    values: list[str] | None = None,
) -> pd.DataFrame:
    """
    Replace actual values with baseline average for specified counterpart type.

    Calculates yearly average at entity+indicator level for baseline period,
    then replaces values from apply_from onwards with that average.

    Args:
        data: Input DataFrame from get_flows().
        baseline_years: Tuple of (start, end) for baseline period.
        apply_from: Year from which to apply the baseline.
        counterpart_type: Which counterpart type to apply baseline to.
        values: Value columns to transform.

    Returns:
        Data with counterfactual values (same structure as input).
    """
    if values is None:
        values = VALUE_COLS

    data = data.copy()

    # Identify rows for the target counterpart type
    type_mask = data["counterpart_type"] == counterpart_type

    # Calculate baseline yearly totals per entity + indicator
    baseline_mask = type_mask & data["year"].between(
        baseline_years[0], baseline_years[1]
    )
    yearly_totals = (
        data.loc[baseline_mask]
        .groupby(["entity_name", "indicator", "year"], observed=True)[values]
        .sum()
        .reset_index()
    )

    # Average across years to get yearly average
    baseline_yearly_avg = (
        yearly_totals.groupby(["entity_name", "indicator"], observed=True)[values]
        .mean()
        .reset_index()
    )

    # For years >= apply_from, scale values to match baseline
    future_mask = type_mask & (data["year"] >= apply_from)

    # Calculate actual yearly totals for future years
    future_yearly_totals = (
        data.loc[future_mask]
        .groupby(["entity_name", "indicator", "year"], observed=True)[values]
        .sum()
        .reset_index()
    )

    # Merge with baseline
    future_yearly_totals = future_yearly_totals.merge(
        baseline_yearly_avg,
        on=["entity_name", "indicator"],
        how="left",
        suffixes=("_actual", "_baseline"),
    )

    # Calculate target values (use baseline, or 0 if no baseline)
    for col in values:
        future_yearly_totals[f"{col}_target"] = future_yearly_totals[
            f"{col}_baseline"
        ].fillna(0)

    # Apply scaling to each entity+indicator+year group
    for (entity, indicator, year), group in data.loc[future_mask].groupby(
        ["entity_name", "indicator", "year"], observed=True
    ):
        target_row = future_yearly_totals[
            (future_yearly_totals["entity_name"] == entity)
            & (future_yearly_totals["indicator"] == indicator)
            & (future_yearly_totals["year"] == year)
        ]
        if target_row.empty:
            continue

        row_indices = group.index
        n_rows = len(row_indices)

        for col in values:
            actual_total = target_row[f"{col}_actual"].iloc[0]
            target_total = target_row[f"{col}_target"].iloc[0]

            if actual_total != 0:
                scale = target_total / actual_total
                data.loc[row_indices, col] = data.loc[row_indices, col] * scale
            else:
                # Distribute evenly if actual was 0
                data.loc[row_indices, col] = target_total / n_rows

    return data


def gap(
    data: pd.DataFrame,
    baseline_years: tuple[int, int] = (2010, 2014),
    apply_from: int = 2015,
    counterpart_type: str = "Multilateral",
    periods: list[tuple[int, int]] | None = None,
    group_by: list[str] | None = None,
    values: list[str] | None = None,
    billions: bool = True,
) -> pd.DataFrame:
    """
    Calculate the gap between actual and counterfactual.

    The "gap" represents the extra flows from the scale-up beyond baseline.

    Args:
        data: Input DataFrame from get_flows().
        baseline_years: Tuple of (start, end) for baseline period.
        apply_from: Year from which to apply the baseline.
        counterpart_type: Which counterpart type to analyze.
        periods: If provided, aggregate by these periods. Otherwise by year.
        group_by: Additional columns to group by.
        values: Value columns to analyze.
        billions: If True, express in billions.

    Returns:
        DataFrame with columns: actual, counterfactual, gap, gap_share
    """
    if values is None:
        values = VALUE_COLS

    # Get counterfactual data
    counterfactual_data = with_baseline(
        data,
        baseline_years=baseline_years,
        apply_from=apply_from,
        counterpart_type=counterpart_type,
        values=values,
    )

    # Filter to the counterpart type being analyzed and years from apply_from
    type_mask = data["counterpart_type"] == counterpart_type
    year_mask = data["year"] >= apply_from

    actual_filtered = data.loc[type_mask & year_mask]
    counterfactual_filtered = counterfactual_data.loc[type_mask & year_mask]

    # Handle periods - process each period separately to handle overlaps
    if periods:
        period_results = []
        for start, end in periods:
            period_label = f"{start}-{end}"
            period_mask = actual_filtered["year"].between(start, end)

            actual_period = actual_filtered.loc[period_mask]
            cf_period = counterfactual_filtered.loc[period_mask]

            # Aggregate for this period
            if group_by and len(group_by) > 0:
                actual_agg = actual_period.groupby(group_by, observed=True)[
                    values
                ].sum()
                cf_agg = cf_period.groupby(group_by, observed=True)[values].sum()
            else:
                actual_agg = pd.DataFrame([actual_period[values].sum()])
                cf_agg = pd.DataFrame([cf_period[values].sum()])
                actual_agg.index = [0]
                cf_agg.index = [0]

            # Calculate gap for this period
            result_data: dict[str, object] = {"period": period_label}
            for val in values:
                if group_by and len(group_by) > 0:
                    actual_val = actual_agg[val]
                    cf_val = cf_agg[val]
                else:
                    actual_val = actual_agg[val].iloc[0]
                    cf_val = cf_agg[val].iloc[0]

                gap_val = actual_val - cf_val
                gap_share = (
                    (gap_val / actual_val * 100).round(1)
                    if hasattr(gap_val, "__iter__")
                    else round(gap_val / actual_val * 100, 1)
                    if actual_val != 0
                    else 0
                )

                if group_by and len(group_by) > 0:
                    result_data[f"{val}_actual"] = actual_val.values
                    result_data[f"{val}_counterfactual"] = cf_val.values
                    result_data[f"{val}_gap"] = gap_val.values
                    result_data[f"{val}_gap_share"] = (
                        gap_share.values if hasattr(gap_share, "values") else gap_share
                    )
                else:
                    result_data[f"{val}_actual"] = actual_val
                    result_data[f"{val}_counterfactual"] = cf_val
                    result_data[f"{val}_gap"] = gap_val
                    result_data[f"{val}_gap_share"] = gap_share

            if group_by and len(group_by) > 0:
                result_df = pd.DataFrame(result_data)
                result_df[group_by] = actual_agg.reset_index()[group_by].values
            else:
                result_df = pd.DataFrame([result_data])

            period_results.append(result_df)

        combined = pd.concat(period_results, ignore_index=True)
    else:
        # No periods - aggregate by year
        time_col = "year"
        full_group_by = [time_col]
        if group_by:
            full_group_by.extend(group_by)

        actual_agg = actual_filtered.groupby(full_group_by, observed=True)[values].sum()
        counterfactual_agg = counterfactual_filtered.groupby(
            full_group_by, observed=True
        )[values].sum()

        # Calculate gap
        result_dfs = []
        for val in values:
            result = pd.DataFrame(
                {
                    f"{val}_actual": actual_agg[val],
                    f"{val}_counterfactual": counterfactual_agg[val],
                    f"{val}_gap": actual_agg[val] - counterfactual_agg[val],
                }
            )
            result[f"{val}_gap_share"] = (
                result[f"{val}_gap"] / result[f"{val}_actual"] * 100
            ).round(1)
            result_dfs.append(result)

        combined = pd.concat(result_dfs, axis=1).reset_index()

    if billions:
        for val in values:
            for suffix in ["_actual", "_counterfactual", "_gap"]:
                col = f"{val}{suffix}"
                if col in combined.columns:
                    combined[col] = (combined[col] / 1e9).round(2)

    return combined


def gap_summary(
    data: pd.DataFrame,
    baseline_years: tuple[int, int] = (2010, 2014),
    apply_from: int = 2015,
    counterpart_type: str = "Multilateral",
    periods: list[tuple[int, int]] | None = None,
    value: str = "net_flows",
    billions: bool = True,
) -> pd.DataFrame:
    """
    Simplified gap summary for the most common use case.

    Returns a clean table with: period, total_actual, extra_from_scaleup, share.

    Args:
        data: Input DataFrame from get_flows().
        baseline_years: Baseline period.
        apply_from: Year from which counterfactual applies.
        counterpart_type: Which type to analyze.
        periods: Periods to summarize.
        value: Which value column to use.
        billions: Express in billions.

    Returns:
        Simple summary DataFrame.
    """
    if periods is None:
        periods = [(2015, 2019), (2020, 2024)]

    # Calculate gap (in raw units, we'll convert later)
    gap_data = gap(
        data,
        baseline_years=baseline_years,
        apply_from=apply_from,
        counterpart_type=counterpart_type,
        periods=periods,
        values=[value],
        billions=False,  # Get raw values first
    )

    # Calculate total net flows (ALL counterpart types) for each period
    # Process each period separately to handle overlaps correctly
    total_by_period = {}
    for start, end in periods:
        period_label = f"{start}-{end}"
        period_data = data[(data["year"] >= start) & (data["year"] <= end)]
        total_by_period[period_label] = period_data[value].sum()

    # Build summary with correct share calculation
    gap_values = gap_data.set_index("period")[f"{value}_gap"]

    summary_data = []
    for period_label in gap_data["period"]:
        gap_val = gap_values[period_label]
        total_val = total_by_period[period_label]
        share = (gap_val / total_val * 100) if total_val != 0 else 0

        if billions:
            gap_val = round(gap_val / 1e9, 2)
            total_val = round(total_val / 1e9, 2)

        summary_data.append(
            {
                "period": period_label,
                "total_net_flows": total_val,
                f"extra_from_{counterpart_type.lower()}_scaleup": gap_val,
                "share_of_total": round(share, 1),
            }
        )

    return pd.DataFrame(summary_data)
