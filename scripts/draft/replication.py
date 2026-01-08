from collections.abc import Sequence

import pandas as pd

from scripts.analysis.net import read_net_flows
from scripts.analysis.tools import CONCESSIONAL_INDICATOR_MAP
from scripts.config import OUTLIERS, NEW_DONORS, DAC_COUNTRIES
from scripts.tools import (
    _correct_ethiopia_classification,
    _correct_multiple_classification,
    add_counterpart_type,
)


def _prepare(data, exclude_hic, exclude_umic, exclude_outliers, africa_only):
    net_flows = data.loc[lambda d: d.region.notna()]

    if exclude_hic:
        net_flows = net_flows.loc[lambda d: d.income_level != "HIC"].loc[
            lambda d: d.income_level != "NC"
        ]
    if exclude_umic:
        net_flows = net_flows.loc[lambda d: d.income_level != "UMC"].loc[
            lambda d: d.income_level != "NC"
        ]
    if exclude_outliers:
        net_flows = net_flows.loc[lambda d: ~d.entity_name.isin(OUTLIERS)]
    if africa_only:
        net_flows = net_flows.loc[lambda d: d.region == "Africa"]
    return (
        net_flows.pipe(add_counterpart_type)
        .pipe(_correct_ethiopia_classification)
        .pipe(_correct_multiple_classification)
    )


def _apply_multilateral_counterfactual(data: pd.DataFrame) -> pd.DataFrame:
    """Replace multilateral flows from 2015+ with 2010-2014 yearly average.

    Calculates the yearly average at the entity + indicator level,
    then replaces actual yearly totals for years >= 2015 with that baseline.
    """
    value_cols = ["value_inflows", "value_outflows", "net_flows"]

    # Identify multilateral rows
    multi_mask = data["counterpart_type"] == "Multilateral"

    # Calculate 2010-2014 YEARLY totals per entity + indicator, then average across years
    baseline_mask = multi_mask & data["year"].between(2010, 2014)
    yearly_totals = (
        data.loc[baseline_mask]
        .groupby(["entity_name", "indicator", "year"], observed=True)[value_cols]
        .sum()
        .reset_index()
    )
    # Average across the 5 years to get the yearly average
    baseline_yearly_avg = (
        yearly_totals.groupby(["entity_name", "indicator"], observed=True)[value_cols]
        .mean()
        .reset_index()
    )

    # For years >= 2015, we need to:
    # 1. Calculate actual yearly totals per entity+indicator
    # 2. Compute scaling factor: baseline_yearly_avg / actual_yearly_total
    # 3. Apply that scaling to each row

    future_mask = multi_mask & (data["year"] >= 2015)
    data = data.copy()

    # Calculate actual yearly totals for 2015+
    future_yearly_totals = (
        data.loc[future_mask]
        .groupby(["entity_name", "indicator", "year"], observed=True)[value_cols]
        .sum()
        .reset_index()
    )

    # Merge with baseline to get scaling factors
    future_yearly_totals = future_yearly_totals.merge(
        baseline_yearly_avg,
        on=["entity_name", "indicator"],
        how="left",
        suffixes=("_actual", "_baseline"),
    )

    # For each entity+indicator+year, calculate what we want the total to be
    # If no baseline exists, use 0
    for col in value_cols:
        future_yearly_totals[f"{col}_target"] = future_yearly_totals[
            f"{col}_baseline"
        ].fillna(0)

    # Now apply the counterfactual by scaling each row
    # For simplicity, replace all future multilateral rows with scaled values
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

        actual_total = {col: target_row[f"{col}_actual"].iloc[0] for col in value_cols}
        target_total = {col: target_row[f"{col}_target"].iloc[0] for col in value_cols}

        # Scale each row proportionally, or set to equal share if actual was 0
        row_indices = group.index
        n_rows = len(row_indices)

        for col in value_cols:
            if actual_total[col] != 0:
                scale = target_total[col] / actual_total[col]
                data.loc[row_indices, col] = data.loc[row_indices, col] * scale
            else:
                # Distribute evenly if actual was 0
                data.loc[row_indices, col] = target_total[col] / n_rows

    return data


def period_change_summary(
    periods: Sequence[int | tuple[int, int]] | tuple[int, int] | int = [
        (2010, 2014),
        (2020, 2024),
    ],
    counterpart: str | list[str] | None = None,
    exclude_hic: bool = True,
    exclude_umic: bool = True,
    exclude_outliers: bool = True,
    africa_only: bool = False,
    income_levels: list[str] | None = None,
    by_region: bool = False,
    by_income_level: bool = False,
    by_counterpart_type: bool = False,
    by_concessionality: bool = False,
    annualize: bool = False,
    counterfactual_multilateral: bool = False,
    include_percent_change: bool = False,
    include_absolute_change: bool = False,
) -> pd.DataFrame:
    """
    Calculate period totals and percent/absolute changes between them.

    Args:
        periods: Period definitions. Accepts:
            * sequence of tuples (start_year, end_year)
            * sequence of single years (each treated as its own period)
            * a single tuple or single year
            Defaults to [(2010, 2014), (2015, 2019), (2020, 2024)].
        exclude_hic: Exclude high-income countries.
        exclude_umic: Exclude upper-middle-income countries.
        exclude_outliers: Exclude outlier countries (Afghanistan, China, etc.).
        africa_only: Only include African countries.
        income_levels: Filter to specific income levels (e.g., ["LIC"], ["LIC", "LMC"]).
                       If None, includes all (LIC, LMC, UMC).
        counterpart: Filter to one or more counterpart types (e.g., "World Bank - IDA" or
            ["China", "UNICEF"]). If None, includes all counterparts.
        by_region: Break down results by region (Africa, Asia, Europe, America, Oceania).
        by_income_level: Break down results by income level (LIC, LMC, UMC).
        by_counterpart_type: Break down by counterpart type (Bilateral, Multilateral, Private).
        by_concessionality: Break down by concessionality (Concessional, Non-Concessional).
        annualize: If True, show yearly averages instead of period totals.
        counterfactual_multilateral: If True, replace multilateral flows from 2015 onwards
            with the 2010-2014 yearly average (at the most granular level).
        include_percent_change: Include percentage change rows between periods.
        include_absolute_change: Include absolute change rows (in billions) between periods.

    Returns:
        DataFrame with period totals and requested change metrics between periods.
    """

    def _coerce_periods(value):
        if isinstance(value, int):
            return [value]
        if isinstance(value, tuple):
            if len(value) == 2 and all(isinstance(v, int) for v in value):
                return [value]
            return list(value)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return list(value)
        return [value]

    def _normalize_period_spec(spec):
        if isinstance(spec, int):
            return spec, spec
        if isinstance(spec, range):
            years = list(spec)
        elif isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
            years = list(spec)
        else:
            raise TypeError(
                "Each period must be an int, tuple[int, int], or sequence of years"
            )

        if len(years) == 0:
            raise ValueError("Period sequences cannot be empty")

        if len(years) == 1:
            year = years[0]
            if not isinstance(year, int):
                raise TypeError("Year values must be integers")
            return year, year

        if not all(isinstance(year, int) for year in years):
            raise TypeError("Year values must be integers")

        start_year = min(years)
        end_year = max(years)
        return start_year, end_year

    normalized_periods = [
        _normalize_period_spec(spec) for spec in _coerce_periods(periods)
    ]

    if not normalized_periods:
        raise ValueError("At least one period must be specified")

    net_flows = read_net_flows().pipe(
        _prepare,
        exclude_hic=exclude_hic,
        exclude_umic=exclude_umic,
        exclude_outliers=exclude_outliers,
        africa_only=africa_only,
    )

    # Filter to specific income levels if requested
    if income_levels is not None:
        net_flows = net_flows[net_flows["income_level"].isin(income_levels)]

    if counterpart is not None:
        counterparts = [counterpart] if isinstance(counterpart, str) else counterpart
        net_flows = net_flows[net_flows["counterpart_name"].isin(counterparts)]

    # Apply counterfactual: replace multilateral 2015+ with 2010-2014 average
    if counterfactual_multilateral:
        net_flows = _apply_multilateral_counterfactual(net_flows)

    # Add concessionality if requested
    if by_concessionality:
        net_flows["concessionality"] = net_flows["indicator"].map(
            CONCESSIONAL_INDICATOR_MAP
        )

    # Define groupby columns
    group_cols: list[str] = []
    if by_region:
        group_cols.append("region")
    if by_income_level:
        group_cols.append("income_level")
    if counterpart:
        group_cols.append("counterpart_name")
    if by_counterpart_type:
        group_cols.append("counterpart_type")
    if by_concessionality:
        group_cols.append("concessionality")

    # Calculate totals for each period
    period_totals = []
    value_cols = ["value_inflows", "value_outflows", "net_flows"]
    for idx, (start_year, end_year) in enumerate(normalized_periods):
        period_length = end_year - start_year + 1
        period_mask = net_flows.year.between(start_year, end_year)
        filtered = net_flows.loc[period_mask]

        if group_cols:
            period_data = (
                filtered.groupby(group_cols, dropna=False, observed=True)[value_cols]
                .sum()
                .div(1e9)
            )
        else:
            # No grouping - aggregate everything
            period_data = pd.DataFrame([filtered[value_cols].sum().div(1e9)])

        if annualize:
            period_data = period_data.div(period_length)
        period_data = period_data.round(2).reset_index(drop=not group_cols)
        # Keep base period for matching, display period for output
        if start_year == end_year:
            base_period = f"{start_year}"
        else:
            base_period = f"{start_year}-{end_year}"
        period_data["base_period"] = base_period
        period_data["period"] = f"{base_period} (avg/yr)" if annualize else base_period
        period_data["period_order"] = idx
        period_totals.append(period_data)

    all_periods = pd.concat(period_totals, ignore_index=True)

    change_types: list[str] = []
    if include_percent_change:
        change_types.append("percent")
    if include_absolute_change:
        change_types.append("absolute")

    # Helper to calculate change between two periods
    def calc_change(prev_base: str, curr_base: str, change_type: str) -> pd.DataFrame:
        prev_rows = all_periods[all_periods["base_period"] == prev_base]
        curr_rows = all_periods[all_periods["base_period"] == curr_base]

        if group_cols:
            prev_data = prev_rows.set_index(group_cols)[value_cols]
            curr_data = curr_rows.set_index(group_cols)[value_cols]
            diff = curr_data - prev_data
            if change_type == "percent":
                change = (diff / prev_data * 100).round(1)
            else:
                change = diff.round(2)
            return change.reset_index()
        else:
            # No grouping - single row calculation
            prev_vals = prev_rows[value_cols].iloc[0]
            curr_vals = curr_rows[value_cols].iloc[0]
            diff_vals = curr_vals - prev_vals
            if change_type == "percent":
                change_vals = (diff_vals / prev_vals * 100).round(1)
            else:
                change_vals = diff_vals.round(2)
            return pd.DataFrame([change_vals])

    # Calculate requested changes between consecutive periods
    growth_rates = []
    order_counter = len(normalized_periods)
    for i in range(1, len(normalized_periods)):
        prev_start, prev_end = normalized_periods[i - 1]
        curr_start, curr_end = normalized_periods[i]
        prev_base = (
            f"{prev_start}" if prev_start == prev_end else f"{prev_start}-{prev_end}"
        )
        curr_base = (
            f"{curr_start}" if curr_start == curr_end else f"{curr_start}-{curr_end}"
        )

        for change_type in change_types:
            growth = calc_change(prev_base, curr_base, change_type)
            suffix = "(%)" if change_type == "percent" else "(abs)"
            growth["period"] = f"{prev_base} → {curr_base} {suffix}"
            order_counter += 1
            growth["period_order"] = order_counter
            growth_rates.append(growth)

    # Add first-to-last period comparison if more than 2 periods
    if len(normalized_periods) > 2 and change_types:
        first_start, first_end = normalized_periods[0]
        last_start, last_end = normalized_periods[-1]
        first_base = (
            f"{first_start}"
            if first_start == first_end
            else f"{first_start}-{first_end}"
        )
        last_base = (
            f"{last_start}" if last_start == last_end else f"{last_start}-{last_end}"
        )

        for change_type in change_types:
            full_growth = calc_change(first_base, last_base, change_type)
            suffix = "(%)" if change_type == "percent" else "(abs)"
            full_growth["period"] = f"{first_base} → {last_base} {suffix}"
            order_counter += 1
            full_growth["period_order"] = order_counter
            growth_rates.append(full_growth)

    # Combine totals and growth rates
    result = pd.concat([all_periods, *growth_rates], ignore_index=True)

    # Define sort columns
    sort_cols = [*group_cols, "period_order"] if group_cols else ["period_order"]

    # Drop helper columns
    drop_cols = ["period_order", "base_period"]
    drop_cols = [c for c in drop_cols if c in result.columns]

    return result.sort_values(sort_cols).drop(columns=drop_cols)


def add_totals_with_shares(
    data: pd.DataFrame,
    group_cols: list[str],
    total_column: str,
    value_cols: list[str] | None = None,
    total_label: str = "Total",
    share_column: str = "net_flows_share",
) -> pd.DataFrame:
    """Append total rows (and net flow shares) for the specified dimension.

    Args:
        data: Output DataFrame from ``period_change_summary`` or similar.
        group_cols: Columns that should be preserved when calculating totals.
            Must include ``total_column``.
        total_column: Column whose values will be replaced by ``total_label`` for
            the aggregated rows (e.g., "counterpart_type").
        value_cols: Columns to sum when creating totals. Defaults to
            value_inflows/value_outflows/net_flows.
        total_label: Value to assign to ``total_column`` for total rows.
        share_column: Name of the column that will store net_flow shares
            (expressed as ratios, 0-1) within each group excluding ``total_column``.

    Returns:
        DataFrame containing original rows plus appended total rows with
        ``share_column`` describing each row's share of the total net flows.
    """

    if total_column not in group_cols:
        raise ValueError("total_column must be part of group_cols")

    if value_cols is None:
        value_cols = ["value_inflows", "value_outflows", "net_flows"]

    missing = [col for col in [*group_cols, *value_cols] if col not in data.columns]
    if missing:
        missing_str = ", ".join(missing)
        raise ValueError(f"Missing columns required for aggregation: {missing_str}")

    base_cols = [col for col in group_cols if col != total_column]
    df = data.copy()

    # Calculate net flow totals for share computation (avoid divide-by-zero).
    if base_cols:
        net_totals = df.groupby(base_cols, dropna=False, observed=True)[
            "net_flows"
        ].transform("sum")
    else:
        net_totals = pd.Series(df["net_flows"].sum(), index=df.index)

    df[share_column] = df["net_flows"].div(net_totals.replace(0, pd.NA)).fillna(0)

    # Build total rows for the requested grouping (drop the total column before summing).
    if base_cols:
        totals = (
            df.groupby(base_cols, dropna=False, observed=True)[value_cols]
            .sum()
            .reset_index()
        )
    else:
        totals = pd.DataFrame([df[value_cols].sum()])

    totals[total_column] = total_label
    totals[share_column] = 1.0

    # Ensure totals columns follow group/value column order for readability.
    ordered_cols = [*group_cols, *value_cols, share_column]
    totals = totals[ordered_cols]

    result = pd.concat([df, totals], ignore_index=True, sort=False)

    return result


if __name__ == "__main__":
    flows_by_source = period_change_summary(
        by_counterpart_type=True,
        include_percent_change=True,
    ).pipe(
        add_totals_with_shares,
        group_cols=["counterpart_type", "period"],
        total_column="counterpart_type",
    )

    china_flows_by_region = period_change_summary(
        counterpart="China",
        by_region=True,
        include_absolute_change=True,
    )

    non_dac_flows = period_change_summary(
        counterpart=NEW_DONORS,
        annualize=True,
        include_absolute_change=True,
    ).pipe(
        add_totals_with_shares,
        group_cols=["counterpart_name", "period"],
        total_column="counterpart_name",
    )

    flows_by_income_level_and_source = period_change_summary(
        periods=[(2020, 2024)],
        by_income_level=True,
        by_counterpart_type=True,
    ).pipe(
        add_totals_with_shares,
        group_cols=["income_level", "counterpart_type"],
        total_column="counterpart_type",
    )

    china_net_flows = (
        read_net_flows()
        .pipe(
            _prepare,
            exclude_hic=True,
            exclude_umic=True,
            exclude_outliers=True,
            africa_only=False,
        )
        .query("counterpart_name == 'China' and year >= 2020 and year <= 2024")
        .groupby("entity_name")["net_flows"]
        .sum()
        .reset_index()
    )
