"""Statement-driven replication analysis module.

Transforms statistical claims into replicable, exportable data with backing evidence.
Each claim becomes a Statement object with an ID (Excel sheet name), narrative, and
compute function that returns the supporting DataFrame.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from scripts.analysis.tools import CONCESSIONAL_INDICATOR_MAP, convert_to_constant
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


def _add_concessionality(data: pd.DataFrame) -> pd.DataFrame:
    """Add concessionality column based on indicator."""
    data = data.copy()
    data["concessionality"] = data["indicator"].map(CONCESSIONAL_INDICATOR_MAP)
    return data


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


def _compute_01_net_flows_10yr() -> pd.DataFrame:
    """Net flows 10-year change calculation."""
    return _period_summary(
        periods=[(2010, 2014), (2020, 2024)],
        base_year=2024,
        include_growth=True,
    )


def _compute_02_multilateral_share() -> pd.DataFrame:
    """Multilateral share of net flows."""
    result = _period_summary(
        periods=[(2010, 2014), (2020, 2024)],
        group_by=["counterpart_type"],
        base_year=2024,
    )
    # Add shares within each period
    result = add_shares(result, value="net_flows", within=["period"])
    return result


def _compute_03_flows_by_source() -> pd.DataFrame:
    """Net flows by counterpart type across periods."""
    return _period_summary(
        periods=[(2010, 2014), (2015, 2019), (2020, 2024)],
        group_by=["counterpart_type"],
        base_year=2024,
        annualize=True,
    )


def _compute_04_bilateral_decline() -> pd.DataFrame:
    """Bilateral net flows decline."""
    result = _period_summary(
        periods=[(2010, 2014), (2020, 2024)],
        group_by=["counterpart_type"],
        base_year=2024,
        annualize=True,
        include_growth=True,
    )
    return result[result["counterpart_type"] == "Bilateral"]


def _compute_05_covid_peak() -> pd.DataFrame:
    """COVID-19 peak in net flows."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS)
    data = convert_to_constant(data, VALUE_COLS, 2024)
    return by_year(data).sort_values("net_flows", ascending=False)


def _compute_06_private_collapse() -> pd.DataFrame:
    """Private sector collapse in net flows."""
    result = _period_summary(
        periods=[(2010, 2014), (2020, 2024)],
        group_by=["counterpart_type"],
        base_year=2024,
        annualize=True,
        include_growth=True,
    )
    # Add shares
    period_result = result[~result["period"].str.contains("→")]
    period_result = add_shares(period_result, value="net_flows", within=["period"])
    return period_result[period_result["counterpart_type"] == "Private"]


def _compute_07_china_reversal() -> pd.DataFrame:
    """China great reversal from provider to extractor."""
    # China appears as counterpart (provider), not entity (recipient)
    # Outlier exclusion only applies to entities, so default exclusions are fine
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS)
    data = _filter_counterparts(data, ["China"])
    data = convert_to_constant(data, VALUE_COLS, 2024)
    return by_period(
        data, periods=[(2010, 2014), (2015, 2019), (2020, 2024)], annualize=True
    )


def _compute_08_africa_china() -> pd.DataFrame:
    """Africa-China swing calculation."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS, regions=["Africa"])
    data = _filter_counterparts(data, ["China"])
    data = convert_to_constant(data, VALUE_COLS, 2024)
    result = by_period(data, periods=[(2010, 2014), (2020, 2024)], annualize=True)
    # Add swing calculation
    if len(result) >= 2:
        swing = result.iloc[1]["net_flows"] - result.iloc[0]["net_flows"]
        result["swing"] = [None, swing]
    return result


def _compute_09_non_dac() -> pd.DataFrame:
    """Non-DAC providers net flows."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS)
    data = _filter_counterparts(data, NEW_DONORS)
    data = convert_to_constant(data, VALUE_COLS, 2024)
    result = by_period(data, periods=[(2010, 2014), (2020, 2024)], annualize=True)
    return result


def _compute_10_china_rank() -> pd.DataFrame:
    """China rank change from provider to extractor."""
    # Period 2010-2014
    data_early = get_flows(income_levels=DEFAULT_INCOME_LEVELS, years=(2010, 2014))
    data_early = convert_to_constant(data_early, VALUE_COLS, 2024)
    by_counterpart_early = totals(
        data_early, group_by=["counterpart_name"], billions=True
    )

    # Period 2020-2024
    data_late = get_flows(income_levels=DEFAULT_INCOME_LEVELS, years=(2020, 2024))
    data_late = convert_to_constant(data_late, VALUE_COLS, 2024)
    by_counterpart_late = totals(
        data_late, group_by=["counterpart_name"], billions=True
    )

    # Calculate ranks
    china_inflows_rank_early = _rank_by_metric(
        by_counterpart_early, "China", "value_inflows", ascending=False
    )
    china_netflows_rank_early = _rank_by_metric(
        by_counterpart_early, "China", "net_flows", ascending=False
    )
    china_inflows_rank_late = _rank_by_metric(
        by_counterpart_late, "China", "value_inflows", ascending=False
    )
    china_netflows_rank_late = _rank_by_metric(
        by_counterpart_late, "China", "net_flows", ascending=True
    )  # ascending for extractor

    return pd.DataFrame(
        {
            "period": ["2010-2014", "2020-2024"],
            "inflows_rank": [china_inflows_rank_early, china_inflows_rank_late],
            "net_flows_rank": [china_netflows_rank_early, china_netflows_rank_late],
            "rank_type": ["highest provider", "largest extractor"],
        }
    )


def _compute_11_china_2024() -> pd.DataFrame:
    """China 2024 extraction vs DAC countries."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS, years=(2024, 2024))
    data = convert_to_constant(data, VALUE_COLS, 2024)
    return totals(data, group_by=["counterpart_name"]).sort_values(
        "net_flows", ascending=True
    )


def _compute_12_china_trend() -> pd.DataFrame:
    """China inflow/outflow trend over time."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS, years=(2010, 2024))
    data = _filter_counterparts(data, ["China"])
    data = convert_to_constant(data, VALUE_COLS, 2024)
    return by_year(data).sort_values("year")


def _compute_13_china_countries() -> pd.DataFrame:
    """Countries with net outflows to China (2020-2024)."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS, years=(2020, 2024))
    data = _filter_counterparts(data, ["China"])
    data = convert_to_constant(data, VALUE_COLS, 2024)

    # Group by entity
    by_entity = totals(data, group_by=["entity_name"])
    negative_flows = by_entity[by_entity["net_flows"] < 0].sort_values("net_flows")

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

    return pd.concat([negative_flows, summary], ignore_index=True)


def _compute_14_africa_china_regional() -> pd.DataFrame:
    """Africa-China regional breakdown."""
    data = get_flows(income_levels=DEFAULT_INCOME_LEVELS)
    data = _filter_counterparts(data, ["China"])
    data = convert_to_constant(data, VALUE_COLS, 2024)
    result = by_period(
        data, periods=[(2010, 2014), (2020, 2024)], group_by=["region"], annualize=True
    )
    return result


# =============================================================================
# Statement Registry
# =============================================================================

STATEMENTS = [
    Statement(
        id="01_net_flows_10yr",
        title="Net Flows 10-Year Change",
        narrative=(
            "Net flows to low and lower middle income countries have increased "
            "by 14%, in real terms, over the last 10 years."
        ),
        compute=_compute_01_net_flows_10yr,
    ),
    Statement(
        id="02_multilateral_share",
        title="Multilateral Share of Net Flows",
        narrative=(
            "Multilateral institutions have become the bedrock of development "
            "finance and now account for 56% of net flows up from 28% a decade earlier."
        ),
        compute=_compute_02_multilateral_share,
    ),
    Statement(
        id="03_flows_by_source",
        title="Net Flows by Source",
        narrative="Net flows by source (annual averages, USD billions).",
        compute=_compute_03_flows_by_source,
    ),
    Statement(
        id="04_bilateral_decline",
        title="Bilateral Net Flows Decline",
        narrative=(
            "Average yearly bilateral net flows fell by $4 billion in real terms - "
            "a drop which will get worse from 2025 given the aid cuts."
        ),
        compute=_compute_04_bilateral_decline,
    ),
    Statement(
        id="05_covid_peak",
        title="COVID-19 Peak in Net Flows",
        narrative=(
            "The COVID-19 spike saw net flows peak at $164 billion in 2021 "
            "but fell to $112 billion in 2024."
        ),
        compute=_compute_05_covid_peak,
    ),
    Statement(
        id="06_private_collapse",
        title="Private Sector Collapse",
        narrative=(
            "The private sector went from providing 22.9 billion per year in net "
            "new resources to 1.4 billion per year."
        ),
        compute=_compute_06_private_collapse,
    ),
    Statement(
        id="07_china_reversal",
        title="China Great Reversal",
        narrative=(
            "China has undergone a 'great-reversal' from being a net provider of "
            "finance transferring 48 billion to low and lower-middle income countries "
            "over the 2010-2014 period, to becoming a net extractor of $24 billion "
            "in the last 5 years."
        ),
        compute=_compute_07_china_reversal,
    ),
    Statement(
        id="08_africa_china",
        title="Africa-China Swing",
        narrative=(
            "Africa has experienced the most dramatic reversal as it went from "
            "receiving an average of $30 billion per year from China to paying out "
            "$22 billion, a $52 billion swing."
        ),
        compute=_compute_08_africa_china,
    ),
    Statement(
        id="09_non_dac",
        title="Non-DAC Providers",
        narrative=(
            "Non-DAC providers (Turkey, UAE, Saudi Arabia, Kuwait and Qatar) "
            "increased their net-financing levels, averaging $12bn a year between "
            "2020 and 2024 (up from 7 billion)."
        ),
        compute=_compute_09_non_dac,
    ),
    Statement(
        id="10_china_rank",
        title="China Rank Change",
        narrative=(
            "China went from the 2nd largest bilateral net provider in 2010-2014, "
            "to the largest net extractor in 2020-2024."
        ),
        compute=_compute_10_china_rank,
    ),
    Statement(
        id="11_china_2024",
        title="China 2024 Extraction",
        narrative=(
            "In 2024 alone, China extracted $7.5 billion - more than any single "
            "DAC country other than the US contributed."
        ),
        compute=_compute_11_china_2024,
    ),
    Statement(
        id="12_china_trend",
        title="China Inflow/Outflow Trend",
        narrative=(
            "Chinese bilateral inflows collapsed (from $21.6B in 2018 to $4.7B "
            "in 2024) while debt service kept rising ($6.8B to $12.1B)."
        ),
        compute=_compute_12_china_trend,
    ),
    Statement(
        id="13_china_countries",
        title="Countries with China Outflows",
        narrative=(
            "During 2020-2024, 31 countries experienced net outflows to China, "
            "with total extraction of $19.5 billion."
        ),
        compute=_compute_13_china_countries,
    ),
    Statement(
        id="14_africa_china_regional",
        title="Africa-China Regional",
        narrative=(
            "China's 'great reversal' has hit the African continent particularly hard. "
            "It went from receiving $4.5 billion on average per year in 2010-14 to "
            "paying out $2.2 billion in 2020-24, a $6.7 billion swing."
        ),
        compute=_compute_14_africa_china_regional,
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
