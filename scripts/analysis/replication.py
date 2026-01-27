"""Statement-driven replication analysis module.

Transforms statistical claims into replicable, exportable data with backing evidence.
Each claim becomes a Statement object with an ID (Excel sheet name), narrative, and
compute function that returns the supporting DataFrame.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from scripts.analysis.tools import convert_to_constant
from scripts.config import NEW_DONORS, Paths
from scripts.research.aggregate import by_period, by_year, totals
from scripts.research.data import VALUE_COLS, get_flows
from scripts.research.metrics import add_shares, period_with_growth

# Default income level filter: only LIC and LMC (excludes HIC, UMIC, NC)
DEFAULT_INCOME_LEVELS = ["LIC", "LMC"]

# =============================================================================
# Statement Dataclass
# =============================================================================


@dataclass
class Statement:
    """A replicable statistical statement with backing data."""

    id: str
    title: str
    narrative: str
    compute: Callable[[], pd.DataFrame]


STATEMENTS: list[Statement] = []


# =============================================================================
# Utility Functions
# =============================================================================


def _filter_counterparts(
    data: pd.DataFrame, counterparts: list[str] | None
) -> pd.DataFrame:
    """Filter data to specific counterparts."""
    if counterparts is None:
        return data
    return data[data["counterpart_name"].isin(counterparts)]


def _rank_by_metric(
    data: pd.DataFrame,
    entity: str,
    metric: str,
    entity_col: str = "counterpart_name",
    ascending: bool = False,
) -> int:
    """Get rank of an entity by a metric (1-indexed)."""
    sorted_df = data.sort_values(metric, ascending=ascending).reset_index(drop=True)
    idx = sorted_df[sorted_df[entity_col] == entity].index
    return idx[0] + 1 if len(idx) > 0 else -1


def _period_summary(
    periods: list[tuple[int, int]],
    group_by: list[str] | None = None,
    counterparts: list[str] | None = None,
    base_year: int | None = None,
    annualize: bool = False,
    include_growth: bool = False,
    regions: list[str] | None = None,
    income_levels: list[str] | None = None,
    include_outliers: bool = False,
) -> pd.DataFrame:
    """Simplified period summary using research module.

    Args:
        periods: List of (start_year, end_year) tuples.
        group_by: Columns to group by.
        counterparts: Filter to specific counterpart names.
        base_year: Convert to constant prices in this base year.
        annualize: If True, show yearly averages instead of totals.
        include_growth: If True, add growth rate rows between periods.
        regions: Filter to specific regions.
        income_levels: Filter to specific income levels. Defaults to LIC and LMC only.
        include_outliers: If True, include outlier countries.

    Returns:
        DataFrame with period totals and optionally growth rates.
    """
    # Default to LIC and LMC only (exclude UMIC)
    if income_levels is None:
        income_levels = DEFAULT_INCOME_LEVELS

    data = get_flows(
        regions=regions, income_levels=income_levels, include_outliers=include_outliers
    )

    # Filter by counterpart if specified
    data = _filter_counterparts(data, counterparts)

    # Convert to constant prices
    if base_year:
        data = convert_to_constant(data, VALUE_COLS, base_year)

    # Aggregate by period
    result = by_period(data, periods, group_by=group_by, annualize=annualize)

    # Add growth rates if requested
    if include_growth:
        result = period_with_growth(result, group_by=group_by)

    return result


# =============================================================================
# Compute Functions (one per statement)
# =============================================================================


def _compute_headline_lic_lmc() -> pd.DataFrame:
    """Net flows to LIC+LMC increased by 14%."""
    return _period_summary(
        periods=[(2010, 2014), (2020, 2024)],
        base_year=2024,
        include_growth=True,
    )


def _compute_bilateral_decline() -> pd.DataFrame:
    """Bilateral net flows fell by $19 billion."""
    result = _period_summary(
        periods=[(2010, 2014), (2020, 2024)],
        group_by=["counterpart_type"],
        base_year=2024,
        annualize=False,
        include_growth=True,
    )
    return result.loc[lambda d: (d["counterpart_type"] == "Bilateral")]


def _compute_multilateral_share() -> pd.DataFrame:
    """Multilateral share of net flows (56% up from 28%)."""
    result = _period_summary(
        periods=[(2010, 2014), (2020, 2024)],
        group_by=["counterpart_type"],
        base_year=2024,
    )
    # Add shares within each period
    result = add_shares(result, value="net_flows", within=["period"])
    return result


def _compute_multilateral_growth() -> pd.DataFrame:
    """Multilateral institutions increased financing by 124%."""
    result = _period_summary(
        periods=[(2010, 2014), (2020, 2024)],
        group_by=["counterpart_type"],
        base_year=2024,
        include_growth=True,
    )
    return result[(result["counterpart_type"] == "Multilateral")]


def _compute_covid_peak() -> pd.DataFrame:
    """Net flows peaked at $164 billion in 2021, fell to $112 billion in 2024."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS)
    data = convert_to_constant(data, VALUE_COLS, 2024)
    return by_year(data).sort_values("year")


def _compute_private_collapse() -> pd.DataFrame:
    """Private finance collapsed from 19% to 1%, from $115B to $7.3B - PERIOD TOTALS."""
    result = _period_summary(
        periods=[(2010, 2014), (2020, 2024)],
        group_by=["counterpart_type"],
        base_year=2024,
        annualize=False,  # Period totals
        include_growth=True,
    )
    # Add shares for period rows only
    period_rows = result[~result["period"].str.contains("→")].copy()
    period_rows = add_shares(period_rows, value="net_flows", within=["period"])

    growth_rows = result[result["period"].str.contains("→")]

    combined = pd.concat([period_rows, growth_rows], ignore_index=True)
    return combined[(combined["counterpart_type"] == "Private")]


def _compute_china_reversal() -> pd.DataFrame:
    """China from $48B provider to -$24B extractor - PERIOD TOTALS."""
    # China appears as counterpart (provider), not entity (recipient)
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS)
    data = _filter_counterparts(data, ["China"])
    data = convert_to_constant(data, VALUE_COLS, 2024)
    result = by_period(
        data,
        periods=[(2010, 2014), (2015, 2019), (2020, 2024)],
        annualize=False,  # Period totals
    )
    return period_with_growth(result)


def _combine_world_bank(data: pd.DataFrame) -> pd.DataFrame:
    """Combine WB-IDA and WB-IBRD into single 'World Bank' entity."""
    data = data.copy()
    data["counterpart_name"] = data["counterpart_name"].replace(
        {"World Bank-IDA": "World Bank", "World Bank-IBRD": "World Bank"}
    )
    return data


def _compute_china_rank() -> pd.DataFrame:
    """China from 4th largest net provider to largest net extractor."""
    # Period 2010-2014
    data_early = get_flows(income_levels=DEFAULT_INCOME_LEVELS, years=(2010, 2014))
    data_early = convert_to_constant(data_early, VALUE_COLS, 2024)
    data_early = _combine_world_bank(data_early)
    by_counterpart_early = totals(
        data_early, group_by=["counterpart_name"], billions=True
    )

    # Period 2020-2024
    data_late = get_flows(income_levels=DEFAULT_INCOME_LEVELS, years=(2020, 2024))
    data_late = convert_to_constant(data_late, VALUE_COLS, 2024)
    data_late = _combine_world_bank(data_late)
    by_counterpart_late = totals(
        data_late, group_by=["counterpart_name"], billions=True
    )

    # Calculate ranks - for net_flows, higher positive = better provider
    china_netflows_rank_early = _rank_by_metric(
        by_counterpart_early, "China", "net_flows", ascending=False
    )
    # For extractor, lower (more negative) = biggest extractor
    china_netflows_rank_late = _rank_by_metric(
        by_counterpart_late, "China", "net_flows", ascending=True
    )

    # Get China's values
    china_early = by_counterpart_early[
        by_counterpart_early["counterpart_name"] == "China"
    ]["net_flows"].iloc[0]
    china_late = by_counterpart_late[
        by_counterpart_late["counterpart_name"] == "China"
    ]["net_flows"].iloc[0]

    return pd.DataFrame(
        {
            "period": ["2010-2014", "2020-2024"],
            "net_flows_rank": [china_netflows_rank_early, china_netflows_rank_late],
            "net_flows_value": [china_early, china_late],
            "rank_description": [
                f"{china_netflows_rank_early}th largest net provider",
                f"{china_netflows_rank_late}st largest net extractor",
            ],
        }
    )


def _compute_china_2024() -> pd.DataFrame:
    """In 2024, China extracted $12.3 billion."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS, years=(2024, 2024))
    data = convert_to_constant(data, VALUE_COLS, 2024)
    result = totals(data, group_by=["counterpart_name"]).sort_values(
        "net_flows", ascending=True
    )
    # Add rank column
    result = result.reset_index(drop=True)
    result["rank_extractor"] = range(1, len(result) + 1)
    return result


def _compute_china_trend() -> pd.DataFrame:
    """Chinese inflows collapsed from $26.5B (2018) to $5.1B (2024); debt service rose."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS, years=(2010, 2024))
    data = _filter_counterparts(data, ["China"])
    data = convert_to_constant(data, VALUE_COLS, 2024)
    return by_year(data).sort_values("year")


def _compute_china_countries() -> pd.DataFrame:
    """20 countries with net outflows to China (2020-2024), $33.8B total extraction."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS, years=(2020, 2024))
    data = _filter_counterparts(data, ["China"])
    data = convert_to_constant(data, VALUE_COLS, 2024)

    # Group by entity - use period total
    by_entity = totals(data, group_by=["entity_name"])

    # Round to 1 decimal place, then filter for negative values
    by_entity["net_flows_rounded"] = by_entity["net_flows"].round(1)
    negative_flows = by_entity[by_entity["net_flows_rounded"] < 0].sort_values(
        "net_flows"
    )
    negative_flows = negative_flows.drop(columns=["net_flows_rounded"])

    # Summary row
    summary = pd.DataFrame(
        {
            "entity_name": ["TOTAL (countries with outflows)"],
            "value_inflows": [negative_flows["value_inflows"].sum()],
            "value_outflows": [negative_flows["value_outflows"].sum()],
            "net_flows": [negative_flows["net_flows"].sum()],
            "count": [len(negative_flows)],
        }
    )

    negative_flows["count"] = None
    return pd.concat([negative_flows, summary], ignore_index=True)


def _compute_africa_china() -> pd.DataFrame:
    """Africa from $30.4B to -$22.1B, $52.5B swing - PERIOD TOTALS."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS, regions=["Africa"])
    data = _filter_counterparts(data, ["China"])
    data = convert_to_constant(data, VALUE_COLS, 2024)
    result = by_period(
        data,
        periods=[(2010, 2014), (2020, 2024)],
        annualize=False,  # Period totals
    )
    # Add swing calculation
    if len(result) >= 2:
        swing = result.iloc[1]["net_flows"] - result.iloc[0]["net_flows"]
        result["swing"] = [None, swing]
    return result


def _compute_china_regional() -> pd.DataFrame:
    """Regional impact of China's Great Reversal - PERIOD TOTALS."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS)
    data = _filter_counterparts(data, ["China"])
    data = convert_to_constant(data, VALUE_COLS, 2024)
    result = by_period(
        data,
        periods=[(2010, 2014), (2020, 2024)],
        group_by=["region"],
        annualize=False,  # Period totals
    )

    # Calculate swing for each region
    pivot = result.pivot(index="region", columns="period", values="net_flows")
    pivot["swing"] = pivot["2020-2024"] - pivot["2010-2014"]
    pivot = pivot.reset_index()
    pivot.columns = ["region", "2010-2014 Net", "2020-2024 Net", "Change"]

    return pivot


def _compute_non_dac() -> pd.DataFrame:
    """Non-DAC providers $17.1B → $30.2B - PERIOD TOTALS."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS)
    data = _filter_counterparts(data, NEW_DONORS)
    data = convert_to_constant(data, VALUE_COLS, 2024)
    result = by_period(
        data,
        periods=[(2010, 2014), (2020, 2024)],
        annualize=False,  # Period totals
    )
    return period_with_growth(result)


def _compute_flows_by_source() -> pd.DataFrame:
    """Net flows by source table - PERIOD TOTALS.

    Bilateral: $311.0B → $292.3B (-6%)
    Multilateral: $168.7B → $378.7B (+124%)
    Private: $114.7B → $7.3B (-94%)
    Total: $594.4B → $678.3B (+14%)
    """
    result = _period_summary(
        periods=[(2010, 2014), (2015, 2019), (2020, 2024)],
        group_by=["counterpart_type"],
        base_year=2024,
        annualize=False,  # Period totals
        include_growth=True,
    )
    return result


def _compute_flows_by_income() -> pd.DataFrame:
    """Net flows by income group (2020-2024 totals)."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS, years=(2020, 2024))
    data = convert_to_constant(data, VALUE_COLS, 2024)

    # Aggregate by income level and counterpart type
    result = totals(data, group_by=["income_level", "counterpart_type"])

    # Pivot to get counterpart types as columns
    pivot = result.pivot(
        index="income_level", columns="counterpart_type", values="net_flows"
    ).reset_index()

    # Calculate totals and shares
    pivot["Total"] = pivot[["Bilateral", "Multilateral", "Private"]].sum(axis=1)

    for col in ["Bilateral", "Multilateral", "Private"]:
        pivot[f"{col}_share"] = (pivot[col] / pivot["Total"] * 100).round(1)

    # Reorder columns
    cols = [
        "income_level",
        "Total",
        "Bilateral",
        "Bilateral_share",
        "Multilateral",
        "Multilateral_share",
        "Private",
        "Private_share",
    ]
    return pivot[cols]


# =============================================================================
# Statement Registry
# =============================================================================

STATEMENTS = [
    Statement(
        id="headline_lic_lmc",
        title="Net Flows to LIC+LMC (14% increase)",
        narrative=(
            "Net flows to low- and lower-middle-income countries increased by 14% "
            "(low and lower middle income countries)."
        ),
        compute=_compute_headline_lic_lmc,
    ),
    Statement(
        id="bilateral_decline",
        title="Bilateral Net Flows Decline",
        narrative=(
            "Aggregate bilateral net flows for the last five years fell by $19 billion "
            "compared to the 2010-2014 period"
        ),
        compute=_compute_bilateral_decline,
    ),
    Statement(
        id="covid_peak",
        title="COVID-19 Peak and Decline",
        narrative=(
            "Net flows peaked at $164 billion in 2021, "
            "but fell to $112 billion in 2024."
        ),
        compute=_compute_covid_peak,
    ),
    Statement(
        id="private_collapse",
        title="Private Finance Collapse",
        narrative=(
            "Private finance collapsed from 19% of net flows to 1%. "
            "This type of debt collapsed from $115 billion in net new resources "
            "over the 2010-2014 period to $7.3 billion in the last five years."
        ),
        compute=_compute_private_collapse,
    ),
    Statement(
        id="multilateral_share",
        title="Multilateral Share of Net Flows",
        narrative=(
            "Multilateral providers now account for 56% of net flows, "
            "up from 28% a decade ago."
        ),
        compute=_compute_multilateral_share,
    ),
    Statement(
        id="multilateral_growth",
        title="Multilateral Financing Growth (+124%)",
        narrative="Multilateral institutions increased financing by 124%.",
        compute=_compute_multilateral_growth,
    ),
    Statement(
        id="china_reversal",
        title="China Great Reversal",
        narrative=(
            "China went from being a net provider of finance—transferring $48 billion "
            "to low- and lower-middle-income countries a decade ago—to a net extractor "
            "of $24 billion."
        ),
        compute=_compute_china_reversal,
    ),
    Statement(
        id="china_rank",
        title="China Rank Change",
        narrative=(
            "China went from the 4th largest net provider in 2010-2014 "
            "to the largest net extractor in 2020-2024."
        ),
        compute=_compute_china_rank,
    ),
    Statement(
        id="china_2024",
        title="China 2024 Extraction",
        narrative=(
            "In 2024 alone, China extracted $12.3 billion. That's more than any single "
            "DAC country, other than the US, contributed."
        ),
        compute=_compute_china_2024,
    ),
    Statement(
        id="china_trend",
        title="China Inflow/Outflow Trend",
        narrative=(
            "Chinese inflows to low- and lower-middle-income countries collapsed "
            "(from $26.5 billion in 2018 to $5.1 billion in 2024) while debt service "
            "outflows to China rose (from $10.6 billion to $17.4 billion)."
        ),
        compute=_compute_china_trend,
    ),
    Statement(
        id="china_countries",
        title="Countries with China Outflows",
        narrative=(
            "In 2020-2024, 20 of these countries experienced net outflows to China, "
            "with total extraction of $33.8 billion."
        ),
        compute=_compute_china_countries,
    ),
    Statement(
        id="africa_china",
        title="Africa-China Swing",
        narrative=(
            "Africa went from receiving $30.4 billion in net flows from China in 2010-14 "
            "to paying out $22.1 billion in net flows to China over the last five years, "
            "a $52.5 billion swing."
        ),
        compute=_compute_africa_china,
    ),
    Statement(
        id="china_regional",
        title="China Regional Impact Table",
        narrative=(
            "The regional impact of China's 'Great Reversal' (period totals): "
            "Africa ($30.4B → -$22.1B = -$52.5B swing), "
            "Asia ($16.5B → -$1.7B = -$18.2B swing), "
            "Americas ($0.5B → -$0.2B = -$0.7B swing)."
        ),
        compute=_compute_china_regional,
    ),
    Statement(
        id="non_dac",
        title="Non-DAC Providers",
        narrative=(
            "Non-DAC providers (including Kuwait, Qatar, Saudi Arabia, Turkey, and UAE) "
            "increased their net financing levels, totalling $30.2 billion over the last "
            "five years, up from $17.1 billion in 2010-2014."
        ),
        compute=_compute_non_dac,
    ),
    Statement(
        id="flows_by_source",
        title="Net Flows by Source Table",
        narrative=(
            "Net flows by source (period totals, USD billions): "
            "Bilateral ($311.0B → $292.3B, -6%), "
            "Multilateral ($168.7B → $378.7B, +124%), "
            "Private ($114.7B → $7.3B, -94%), "
            "Total ($594.4B → $678.3B, +14%)."
        ),
        compute=_compute_flows_by_source,
    ),
    Statement(
        id="flows_by_income",
        title="Net Flows by Income Group (2020-2024)",
        narrative=(
            "Net flows by source and country income grouping (2020-2024 totals): "
            "LIC: $269B (44% bilateral, 57% multilateral, -$3B private); "
            "LMC: $409B (42.2% bilateral, 55.3% multilateral, 2.5% private)."
        ),
        compute=_compute_flows_by_income,
    ),
]


# =============================================================================
# Export Functions
# =============================================================================


def export_to_excel(
    statements: list[Statement] | None = None,
    output_path: Path | None = None,
) -> Path:
    """Export all statements to multi-sheet Excel.

    Args:
        statements: List of statements to export. Defaults to all STATEMENTS.
        output_path: Path for output file. Defaults to output/replication_analysis.xlsx.

    Returns:
        Path to the generated Excel file.
    """
    if statements is None:
        statements = STATEMENTS
    if output_path is None:
        output_path = Paths.output / "replication_analysis.xlsx"

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for stmt in statements:
            df = stmt.compute()
            sheet_name = stmt.id[:31]  # Excel sheet name limit

            # Write narrative as header rows
            header_df = pd.DataFrame({"": [stmt.title, stmt.narrative, ""]})
            header_df.to_excel(writer, sheet_name=sheet_name, index=False, header=False)

            # Write data below header (starting at row 4)
            df.to_excel(writer, sheet_name=sheet_name, startrow=4, index=False)

    return output_path


def run_all() -> dict[str, pd.DataFrame]:
    """Run all statements and return dict of results.

    Returns:
        Dictionary mapping statement IDs to their computed DataFrames.
    """
    return {stmt.id: stmt.compute() for stmt in STATEMENTS}


# =============================================================================
# Main Entry Point
# =============================================================================


def main() -> None:
    """Generate replication spreadsheet."""
    print("Computing all statements...")
    path = export_to_excel()
    print(f"Exported to: {path}")
    print(f"Generated {len(STATEMENTS)} sheets.")


if __name__ == "__main__":
    main()
