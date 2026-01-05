"""Counterfactual analysis of multilateral finance flows.

This module analyzes what net flows would look like under different scenarios:
1. No multilateral finance (complete removal)
2. Multilateral finance following bilateral growth trends

Outputs are broken down by income group and debt distress status.
"""

import pandas as pd

from scripts import config
from scripts.analysis.inflows import read_inflows
from scripts.analysis.outflows import read_outflows
from scripts.logger import logger
from scripts.tools import add_counterpart_type, add_dsa_risk, add_income_level

# Output files
COUNTERFACTUAL_FILE = config.Paths.output / "counterfactual_analysis.parquet"
COUNTERFACTUAL_SUMMARY_FILE = config.Paths.output / "counterfactual_summary.parquet"

# Income levels to include (low and middle income)
# Codes: LIC=Low income, LMC=Lower middle income, UMC=Upper middle income
INCOME_LEVELS = ["LIC", "LMC", "UMC"]

# Debt distress categories of interest
HIGH_RISK_CATEGORIES = ["High", "In Distress"]

# Key crisis periods for analysis
CRISIS_PERIODS = {
    "global_financial_crisis": (2008, 2010),
    "commodity_crash": (2014, 2016),
    "covid_pandemic": (2020, 2022),
}


def load_and_prepare_inflows() -> pd.DataFrame:
    """Load inflows and add counterpart type classification."""
    inflows = read_inflows()

    # Add counterpart type (Bilateral, Multilateral, Private)
    inflows = add_counterpart_type(inflows)

    # Add metadata for filtering
    inflows = add_income_level(inflows)
    inflows = add_dsa_risk(inflows)

    # Filter to low and middle income countries only
    inflows = inflows[inflows["income_level"].isin(INCOME_LEVELS)]

    return inflows


def load_and_prepare_outflows() -> pd.DataFrame:
    """Load outflows and add counterpart type classification."""
    outflows = read_outflows()

    # Add counterpart type
    outflows = add_counterpart_type(outflows)

    # Add metadata for filtering
    outflows = add_income_level(outflows)
    outflows = add_dsa_risk(outflows)

    # Filter to low and middle income countries only
    outflows = outflows[outflows["income_level"].isin(INCOME_LEVELS)]

    return outflows


def aggregate_by_counterpart_type(
    data: pd.DataFrame,
    group_cols: list[str],
    value_col: str = "value",
) -> pd.DataFrame:
    """Aggregate flows by counterpart type (Bilateral, Multilateral, Private)."""
    return (
        data.groupby(group_cols, dropna=False, observed=True)[[value_col]]
        .sum()
        .reset_index()
    )


def calculate_bilateral_growth_rates(bilateral_flows: pd.DataFrame) -> pd.DataFrame:
    """Calculate year-over-year growth rates for bilateral flows."""
    yearly = bilateral_flows.groupby("year", observed=True)["value"].sum().reset_index()
    yearly["growth_rate"] = yearly["value"].pct_change()
    yearly["cumulative_growth"] = (1 + yearly["growth_rate"].fillna(0)).cumprod()
    return yearly


def apply_bilateral_growth_to_multilateral(
    multilateral_flows: pd.DataFrame,
    bilateral_growth: pd.DataFrame,
    base_year: int,
) -> pd.DataFrame:
    """Apply bilateral growth rates to multilateral flows from a base year."""
    # Get multilateral total in base year
    multi_yearly = (
        multilateral_flows.groupby("year", observed=True)["value"].sum().reset_index()
    )

    base_value = multi_yearly.loc[multi_yearly["year"] == base_year, "value"]
    if base_value.empty:
        logger.warning(f"No multilateral data for base year {base_year}")
        return multi_yearly.assign(counterfactual_value=lambda d: d["value"])

    base_value = base_value.iloc[0]

    # Get bilateral cumulative growth relative to base year
    bilateral_base_growth = bilateral_growth.loc[
        bilateral_growth["year"] == base_year, "cumulative_growth"
    ]
    if bilateral_base_growth.empty:
        logger.warning(f"No bilateral data for base year {base_year}")
        return multi_yearly.assign(counterfactual_value=lambda d: d["value"])

    bilateral_base_growth = bilateral_base_growth.iloc[0]

    # Merge and calculate counterfactual
    result = multi_yearly.merge(
        bilateral_growth[["year", "cumulative_growth"]], on="year"
    )
    result["counterfactual_value"] = (
        base_value * result["cumulative_growth"] / bilateral_base_growth
    )

    return result[["year", "value", "counterfactual_value"]]


def run_baseline_analysis(
    inflows: pd.DataFrame,
    outflows: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate baseline bilateral vs multilateral trends."""
    # Aggregate inflows by counterpart type and year
    inflow_agg = aggregate_by_counterpart_type(
        inflows,
        ["year", "counterpart_type", "income_level"],
    )

    # Aggregate outflows by counterpart type and year
    outflow_agg = aggregate_by_counterpart_type(
        outflows,
        ["year", "counterpart_type", "income_level"],
    ).rename(columns={"value": "outflow_value"})

    # Combine
    baseline = inflow_agg.merge(
        outflow_agg,
        on=["year", "counterpart_type", "income_level"],
        how="outer",
    ).fillna(0)

    baseline["net_flows"] = baseline["value"] - baseline["outflow_value"]
    baseline = baseline.rename(columns={"value": "inflow_value"})

    return baseline


def run_counterfactual_no_multilateral(
    inflows: pd.DataFrame,
    outflows: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate counterfactual: remove all multilateral flows."""
    # Filter out multilateral
    inflows_no_multi = inflows[inflows["counterpart_type"] != "Multilateral"]
    outflows_no_multi = outflows[outflows["counterpart_type"] != "Multilateral"]

    # Aggregate by year and income level
    inflow_agg = aggregate_by_counterpart_type(
        inflows_no_multi,
        ["year", "income_level"],
    ).rename(columns={"value": "inflow_no_multi"})

    outflow_agg = aggregate_by_counterpart_type(
        outflows_no_multi,
        ["year", "income_level"],
    ).rename(columns={"value": "outflow_no_multi"})

    result = inflow_agg.merge(
        outflow_agg,
        on=["year", "income_level"],
        how="outer",
    ).fillna(0)

    result["net_no_multi"] = result["inflow_no_multi"] - result["outflow_no_multi"]

    return result


def run_counterfactual_bilateral_growth(
    inflows: pd.DataFrame,
    outflows: pd.DataFrame,
    base_year: int,
) -> pd.DataFrame:
    """Calculate counterfactual: multilateral follows bilateral growth."""
    results = []

    for income_level in INCOME_LEVELS:
        # Filter by income level
        inflows_inc = inflows[inflows["income_level"] == income_level]
        outflows_inc = outflows[outflows["income_level"] == income_level]

        # Separate bilateral and multilateral inflows
        bilateral_in = inflows_inc[inflows_inc["counterpart_type"] == "Bilateral"]
        multilateral_in = inflows_inc[inflows_inc["counterpart_type"] == "Multilateral"]

        # Calculate bilateral growth rates
        bilateral_growth = calculate_bilateral_growth_rates(bilateral_in)

        # Apply to multilateral inflows
        multi_counterfactual_in = apply_bilateral_growth_to_multilateral(
            multilateral_in, bilateral_growth, base_year
        )
        multi_counterfactual_in["flow_type"] = "inflows"
        multi_counterfactual_in["income_level"] = income_level

        # Separate bilateral and multilateral outflows
        bilateral_out = outflows_inc[outflows_inc["counterpart_type"] == "Bilateral"]
        multilateral_out = outflows_inc[
            outflows_inc["counterpart_type"] == "Multilateral"
        ]

        # Calculate bilateral outflow growth rates
        bilateral_out_growth = calculate_bilateral_growth_rates(bilateral_out)

        # Apply to multilateral outflows
        multi_counterfactual_out = apply_bilateral_growth_to_multilateral(
            multilateral_out, bilateral_out_growth, base_year
        )
        multi_counterfactual_out["flow_type"] = "outflows"
        multi_counterfactual_out["income_level"] = income_level

        results.extend([multi_counterfactual_in, multi_counterfactual_out])

    return pd.concat(results, ignore_index=True)


def calculate_aggregate_counterfactuals(
    inflows: pd.DataFrame,
    outflows: pd.DataFrame,
    base_years: list[int],
) -> pd.DataFrame:
    """Calculate full counterfactual analysis with all scenarios."""
    results = []

    # Baseline: actual flows by counterpart type
    baseline = run_baseline_analysis(inflows, outflows)
    baseline["scenario"] = "actual"
    results.append(baseline)

    # Counterfactual 1: No multilateral
    no_multi = run_counterfactual_no_multilateral(inflows, outflows)

    # Merge with actual totals for comparison
    actual_totals = (
        baseline.groupby(["year", "income_level"], observed=True)
        .agg({"inflow_value": "sum", "outflow_value": "sum", "net_flows": "sum"})
        .reset_index()
    )

    no_multi_compare = no_multi.merge(
        actual_totals,
        on=["year", "income_level"],
        how="left",
    )
    no_multi_compare["inflow_gap"] = (
        no_multi_compare["inflow_value"] - no_multi_compare["inflow_no_multi"]
    )
    no_multi_compare["net_gap"] = (
        no_multi_compare["net_flows"] - no_multi_compare["net_no_multi"]
    )
    no_multi_compare["scenario"] = "no_multilateral"
    results.append(no_multi_compare)

    # Counterfactual 2: Multilateral follows bilateral growth
    for base_year in base_years:
        bilateral_growth = run_counterfactual_bilateral_growth(
            inflows, outflows, base_year
        )
        bilateral_growth["scenario"] = f"bilateral_growth_base_{base_year}"
        bilateral_growth["base_year"] = base_year
        results.append(bilateral_growth)

    return pd.concat(results, ignore_index=True)


def add_debt_distress_breakdown(
    inflows: pd.DataFrame,
    outflows: pd.DataFrame,
) -> pd.DataFrame:
    """Add breakdown by debt distress status."""
    # Filter to high risk / in distress countries
    high_risk_in = inflows[inflows["debt_distress_risk"].isin(HIGH_RISK_CATEGORIES)]
    high_risk_out = outflows[outflows["debt_distress_risk"].isin(HIGH_RISK_CATEGORIES)]

    # Run baseline for high-risk countries
    baseline = run_baseline_analysis(high_risk_in, high_risk_out)
    baseline["debt_distress_group"] = "high_risk_or_distress"
    baseline["scenario"] = "actual_high_risk"

    # Counterfactual 1: No multilateral for high-risk
    no_multi = run_counterfactual_no_multilateral(high_risk_in, high_risk_out)
    no_multi["debt_distress_group"] = "high_risk_or_distress"
    no_multi["scenario"] = "no_multilateral_high_risk"

    # Merge with actual totals for comparison
    actual_totals = (
        baseline.groupby(["year", "income_level"], observed=True)
        .agg({"inflow_value": "sum", "outflow_value": "sum", "net_flows": "sum"})
        .reset_index()
    )

    no_multi = no_multi.merge(
        actual_totals,
        on=["year", "income_level"],
        how="left",
        suffixes=("", "_actual"),
    )
    no_multi["inflow_gap"] = no_multi["inflow_value"] - no_multi["inflow_no_multi"]
    no_multi["net_gap"] = no_multi["net_flows"] - no_multi["net_no_multi"]

    return pd.concat([baseline, no_multi], ignore_index=True)


def calculate_period_summaries(
    data: pd.DataFrame,
    periods: dict[str, tuple[int, int]],
) -> pd.DataFrame:
    """Calculate summary statistics for key periods."""
    summaries = []

    for period_name, (start_year, end_year) in periods.items():
        period_data = data[data["year"].between(start_year, end_year)]

        if period_data.empty:
            continue

        # Aggregate by scenario and income level
        summary = (
            period_data.groupby(
                ["scenario", "income_level"],
                dropna=False,
                observed=True,
            )
            .agg(
                {
                    col: "sum"
                    for col in period_data.select_dtypes(include="number").columns
                    if col != "year"
                }
            )
            .reset_index()
        )
        summary["period"] = period_name
        summary["period_start"] = start_year
        summary["period_end"] = end_year
        summaries.append(summary)

    if not summaries:
        return pd.DataFrame()

    return pd.concat(summaries, ignore_index=True)


def build_counterfactual_analysis(
    base_years: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build full counterfactual analysis."""
    if base_years is None:
        base_years = [2005, 2010]

    logger.info("Loading and preparing data...")
    inflows = load_and_prepare_inflows()
    outflows = load_and_prepare_outflows()

    logger.info("Running counterfactual scenarios...")
    main_analysis = calculate_aggregate_counterfactuals(inflows, outflows, base_years)

    logger.info("Adding debt distress breakdown...")
    debt_distress = add_debt_distress_breakdown(inflows, outflows)

    logger.info("Calculating period summaries...")
    period_summaries = calculate_period_summaries(main_analysis, CRISIS_PERIODS)

    # Combine all results
    full_analysis = pd.concat([main_analysis, debt_distress], ignore_index=True)

    return full_analysis, period_summaries


def rebuild_counterfactual_analysis(
    base_years: list[int] | None = None,
) -> None:
    """Rebuild and save counterfactual analysis outputs."""
    full_analysis, summaries = build_counterfactual_analysis(base_years)

    logger.info(f"Saving full analysis to {COUNTERFACTUAL_FILE}")
    full_analysis.to_parquet(COUNTERFACTUAL_FILE, index=False)

    logger.info(f"Saving summaries to {COUNTERFACTUAL_SUMMARY_FILE}")
    summaries.to_parquet(COUNTERFACTUAL_SUMMARY_FILE, index=False)

    logger.info("Counterfactual analysis complete.")


def read_counterfactual_analysis() -> pd.DataFrame:
    """Read the saved counterfactual analysis."""
    return pd.read_parquet(COUNTERFACTUAL_FILE)


def read_counterfactual_summary() -> pd.DataFrame:
    """Read the saved counterfactual summary."""
    return pd.read_parquet(COUNTERFACTUAL_SUMMARY_FILE)


if __name__ == "__main__":
    rebuild_counterfactual_analysis()
