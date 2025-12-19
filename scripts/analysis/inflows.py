import pandas as pd

from scripts import config
from scripts.sources.debt import get_debt_inflows
from scripts.sources.oda import get_historical_dac


def get_inflow_type_yoy_ranking(
    inflow_type: str = "bonds", base_year: int | None = None
) -> pd.DataFrame:
    """
    Get countries sorted by year-over-year rise in `type` inflows.

    Calculates the change in `type` inflows between the latest year
    and the previous year, returning countries sorted by largest increase.

    Args:
        inflow_type: The type of inflow to analyze (e.g., 'bonds', 'banks').
        base_year: Optional base year for price deflation. If None, uses current prices.

    Returns:
        DataFrame with columns: entity_name, previous_year, latest_year, yoy_change, pct_change
        Sorted by yoy_change descending (largest increase first).
    """
    # Get `type` inflows data and filter for bonds
    filtered = (
        get_debt_inflows(base_year=base_year)
        .query(f"indicator == '{inflow_type}'")
        .groupby(["entity_name", "year"], as_index=False, dropna=False)["value"]
        .sum()
    )

    # Get the latest two years
    latest_year = filtered["year"].max()
    prev_year = latest_year - 1

    # Pivot and calculate changes
    result = (
        filtered.assign(value=lambda d: d.value / 1e6)
        .pivot(index="entity_name", columns="year", values="value")
        .fillna(0)
        .rename(columns={prev_year: "previous_year", latest_year: "latest_year"})[
            ["previous_year", "latest_year"]
        ]
        .assign(
            yoy_change=lambda d: (d["latest_year"] - d["previous_year"]),
            pct_change=lambda d: d["yoy_change"].div(
                d["previous_year"].replace(0, pd.NA)
            )
            * 100,
        )
        .round(2)
        .sort_values("yoy_change", ascending=False)
        .reset_index()
    )

    return result


def get_inflows_by_source_and_type(
    start_year: int = config.START_YEAR,
    end_year: int = config.END_YEAR,
    base_year: int | None = None,
) -> pd.DataFrame:
    """
    Get debt inflows grouped by source and type over a specified period.

    Args:
        start_year: The starting year of the period.
        end_year: The ending year of the period.
        base_year: Optional base year for price deflation. If None, uses current prices.
    """

    # Grant data from the OECD
    grant_inflows = get_historical_dac(
        start_year=start_year, end_year=end_year, base_year=base_year
    )

    # Additional grant data from TOSSD
    tossd_grant_inflows = ...

    print(tossd_grant_inflows, grant_inflows)

    raise NotImplementedError("Function not yet complete")
