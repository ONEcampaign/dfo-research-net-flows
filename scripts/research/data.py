"""Core data layer for research module.

Provides a single entry point for prepared, filtered data with all
dimensions attached and corrections applied.
"""

import pandas as pd

from scripts.analysis.net import read_net_flows
from scripts.analysis.tools import CONCESSIONAL_INDICATOR_MAP
from scripts.config import OUTLIERS
from scripts.tools import add_counterpart_type

# Constants
VALUE_COLS = ["value_inflows", "value_outflows", "net_flows"]


def _correct_ethiopia(data: pd.DataFrame) -> pd.DataFrame:
    """Fix Ethiopia income level classification to LIC."""
    data = data.copy()
    mask = data["entity_name"] == "Ethiopia"
    data.loc[mask, "income_level"] = "LIC"
    return data


def _correct_multiple_counterpart(data: pd.DataFrame) -> pd.DataFrame:
    """Correct counterpart_type based on indicator names.

    Two corrections are applied:
    1. Private indicators should always be classified as Private, regardless
       of the counterpart_code mapping. This fixes a bug where WB IDS private
       flows from countries like France/China get mapped to "Bilateral" based
       on country code.
    2. For "Multiple" counterparts, use indicator to disambiguate between
       Multilateral and Bilateral.
    """
    data = data.copy()

    indicator_lower = data["indicator"].str.lower()

    # All private indicators → Private (regardless of counterpart_code mapping)
    private_indicator_mask = indicator_lower.str.contains("private", na=False)
    data.loc[private_indicator_mask, "counterpart_type"] = "Private"

    # For "Multiple" counterparts, disambiguate using indicator
    multi_mask = (data["counterpart_type"] == "Multiple") & (
        indicator_lower.str.contains("multilateral", na=False)
    )
    bi_mask = (data["counterpart_type"] == "Multiple") & (
        indicator_lower.str.contains("bilateral", na=False)
    )

    data.loc[multi_mask, "counterpart_type"] = "Multilateral"
    data.loc[bi_mask, "counterpart_type"] = "Bilateral"

    return data


def _add_concessionality(data: pd.DataFrame) -> pd.DataFrame:
    """Map indicator to Concessional/Non-Concessional."""
    data = data.copy()
    data["concessionality"] = data["indicator"].map(CONCESSIONAL_INDICATOR_MAP)
    return data


def get_flows(
    # Time filtering
    years: tuple[int, int] | None = None,
    # Entity filtering
    countries: list[str] | None = None,
    exclude_countries: list[str] | None = None,
    include_outliers: bool = False,
    # Dimension filtering
    income_levels: list[str] | None = None,
    regions: list[str] | None = None,
    counterpart_types: list[str] | None = None,
    debt_distress: list[str] | None = None,
    concessionality: list[str] | None = None,
) -> pd.DataFrame:
    """
    Load and prepare net flows data with all dimensions and corrections.

    Args:
        years: Tuple of (start_year, end_year) to filter. None for all years.
        countries: List of country names to include (positive filter).
                   If provided, only these countries are included.
        exclude_countries: List of country names to exclude.
        include_outliers: If False (default), excludes OUTLIERS.
        income_levels: Filter to specific income levels (e.g., ["LIC", "LMC"]).
        regions: Filter to specific regions (e.g., ["Africa"]).
        counterpart_types: Filter to specific types (e.g., ["Multilateral"]).
        debt_distress: Filter to specific risk levels (e.g., ["High", "In Distress"]).
        concessionality: Filter to ["Concessional"] or ["Non-Concessional"].

    Returns:
        DataFrame at entity-year-indicator level with columns:
        - Identifiers: year, entity_code, entity_name, indicator
        - Values: value_inflows, value_outflows, net_flows
        - Dimensions: counterpart_type, income_level, region, sub_region,
                      concessionality, debt_distress_risk
    """
    # Load raw data
    data = read_net_flows()

    # Apply corrections
    data = (
        data.pipe(add_counterpart_type)
        .pipe(_correct_ethiopia)
        .pipe(_correct_multiple_counterpart)
        .pipe(_add_concessionality)
    )

    # Filter to valid regions (exclude unclassified)
    data = data[data["region"].notna()]

    # Exclude HIC and NC by default
    data = data[~data["income_level"].isin(["HIC", "NC"])]

    # Handle outliers - exclude default outliers unless overridden by countries filter
    if not include_outliers and countries is None:
        data = data[~data["entity_name"].isin(OUTLIERS)]

    # Apply country filters
    if countries is not None:
        data = data[data["entity_name"].isin(countries)]

    if exclude_countries is not None:
        data = data[~data["entity_name"].isin(exclude_countries)]

    # Apply dimension filters
    if years is not None:
        data = data[data["year"].between(years[0], years[1])]

    if income_levels is not None:
        data = data[data["income_level"].isin(income_levels)]

    if regions is not None:
        # Support partial matching for regions (e.g., "Africa" matches "Sub-Saharan Africa")
        region_mask = data["region"].str.contains(
            "|".join(regions), case=False, na=False
        )
        data = data[region_mask]

    if counterpart_types is not None:
        data = data[data["counterpart_type"].isin(counterpart_types)]

    if debt_distress is not None:
        data = data[data["debt_distress_risk"].isin(debt_distress)]

    if concessionality is not None:
        data = data[data["concessionality"].isin(concessionality)]

    return data.reset_index(drop=True)
