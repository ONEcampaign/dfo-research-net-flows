import pandas as pd

from scripts import config
from scripts.analysis import DAC_ONLY, TOSSD_NOT_IDS
from scripts.analysis.metadata import (
    get_aggregate_dac_inflows,
    get_aggregate_debt_inflows,
    get_aggregate_tossd_inflows,
)
from scripts.sources.debt import get_debt_inflows
from scripts.sources.oda import get_historical_dac
from scripts.sources.tossd import get_tossd
from scripts.tools import align_entity_names

grant_flows = [
    "ODA Grants",
    "Equity Investment",
    "Private Sector Instruments (PSI)",
]

tossd_grants = [
    "Standard grant",
    "Guarantees/insurance",
    "Direct provider spending",
    "Shares in collective investment vehicles",
    "Reimbursable grant",
]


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


def _filter_dac_grants(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter DAC data to include only grant components.

    Args:
        df: DataFrame containing DAC data with 'flow_name' column.

    Returns:
        Filtered DataFrame with only grant components.
    """

    return df.loc[df["flow_name"].isin(grant_flows)]


def _filter_tossd_grants(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter TOSSD data to include only grant components.

    Args:
        df: DataFrame containing TOSSD data with 'financial_instrument_name' column.

    Returns:
        Filtered DataFrame with only grant components.
    """

    return df.loc[df["financial_instrument_name"].isin(tossd_grants)]


def _filter_dac_non_grants(df: pd.DataFrame, exclude_pdf: bool = True) -> pd.DataFrame:
    """
    Filter DAC data to exclude grant components.

    Args:
        df: DataFrame containing DAC data with 'flow_name' column.

    Returns:
        Filtered DataFrame excluding grant components.
    """

    if exclude_pdf:
        grants = [*grant_flows, "Private Development Finance"]
    else:
        grants = grant_flows

    return df.loc[lambda d: ~d["flow_name"].isin(grants)].loc[
        lambda d: d.donor_code.isin(DAC_ONLY)
    ]


def _filter_tossd_non_grants(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter TOSSD data to exclude grant components.

    Args:
        df: DataFrame containing TOSSD data with 'financial_instrument_name' column.

    Returns:
        Filtered DataFrame excluding grant components.
    """

    return df.loc[lambda d: ~d["financial_instrument_name"].isin(tossd_grants)].loc[
        lambda d: d.donor_code.isin(TOSSD_NOT_IDS)
    ]


def _log_latest_value(data: pd.DataFrame, dataset: str) -> None:
    """
    Log the total value for latest from the provided DataFrame.

    Args:
        data: DataFrame containing a 'year' column and a 'value' column.
    """
    max_year = data["year"].max()
    total = data.loc[data["year"] == max_year, "value"].div(1e6).sum()
    print(f"Total value for {max_year} for {dataset}: {total:,.2f} million")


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

    # OECD Data
    dac_inflows = get_historical_dac(
        start_year=start_year, end_year=end_year, base_year=base_year, oda_only=False
    )

    dac_grants = (
        _filter_dac_grants(dac_inflows)
        .pipe(get_aggregate_dac_inflows)
        .pipe(align_entity_names, source="dac")
    )
    dac_non_grants = (
        _filter_dac_non_grants(dac_inflows)
        .pipe(get_aggregate_dac_inflows)
        .pipe(align_entity_names, source="dac")
    )

    ids_inflows = (
        get_debt_inflows(start_year=start_year, end_year=end_year, base_year=base_year)
        .pipe(get_aggregate_debt_inflows)
        .pipe(align_entity_names, source="wb")
    )

    # Additional grant data from TOSSD
    tossd_inflows = get_tossd(
        start_year=start_year, end_year=end_year, base_year=base_year
    )

    tossd_grants = (
        _filter_tossd_grants(tossd_inflows)
        .pipe(get_aggregate_tossd_inflows)
        .pipe(align_entity_names, source="tossd")
    )
    tossd_non_grants = (
        _filter_tossd_non_grants(tossd_inflows)
        .pipe(get_aggregate_tossd_inflows)
        .pipe(align_entity_names, source="tossd")
    )

    data = pd.concat(
        [dac_grants, dac_non_grants, ids_inflows, tossd_grants, tossd_non_grants],
        ignore_index=True,
    )

    return data


if __name__ == "__main__":
    t = get_inflows_by_source_and_type()
    recipients = (
        t.filter(["entity_code", "entity_name", "source"])
        .drop_duplicates()
        .pivot(index=["entity_name"], columns="source", values="entity_code")
        .reset_index()
    )
