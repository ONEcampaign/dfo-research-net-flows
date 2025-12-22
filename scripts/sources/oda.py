import numpy as np
import pandas as pd
from oda_data import CRSData, provider_groupings, set_data_path
from oda_data.clean_data.common import dac_deflate

from scripts.config import END_YEAR, START_YEAR, Paths
from scripts.tools import add_dac_code

set_data_path(Paths.raw_data)

OFFICIAL_PROVIDERS = provider_groupings()["all_official"]

CRS_COLUMNS = [
    "year",
    "donor_code",
    "donor_name",
    "de_recipientcode",
    "recipient_code",
    "recipient_name",
    "recipient_region",
    "flow_name",
]
INFLOW_COLUMNS: list[str] = [*CRS_COLUMNS, "usd_disbursement"]
OUTFLOW_COLUMNS: list[str] = [*CRS_COLUMNS, "usd_received", "usd_interest"]


def _oda_filter() -> tuple:
    return "flow_code", "in", [11, 13, 19, 60]


def _adjust_prices(data: pd.DataFrame, base_year: int | None = None) -> pd.DataFrame:
    if base_year:
        return (
            dac_deflate(data=data, base_year=base_year)
            .assign(prices="constant")
            .assign(value=lambda d: d.value.round(2))
        )
    return data.assign(prices="current")


def get_historical_inflows_dac(
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
    base_year: int | None = None,
    oda_only: bool = True,
    official_only: bool = True,
) -> pd.DataFrame:
    """
    Retrieve oda inflows from OECD ODA data, from all official providers (recipient perspective)

    Args:
        - start_year (int): The starting year for data retrieval.
        - end_year (int): The ending year for data retrieval.
        - base_year (int | None): The base year for constant prices. If None, current prices are used.
        - oda_only (bool): If True, filters data to include only ODA flows.
        - official_only (bool): If True, includes only official providers.
    Returns:
        pd.DataFrame: DataFrame containing grants inflows data.
    """

    filters = []

    if oda_only:
        filters.append(_oda_filter())

    providers = list(OFFICIAL_PROVIDERS) if official_only else None

    crs = CRSData(years=range(start_year, end_year + 1), providers=providers)

    data = (
        crs.read(
            using_bulk_download=True,
            additional_filters=None or filters,
            columns=INFLOW_COLUMNS,
        )
        .rename(columns={"usd_disbursement": "value"})
        .assign(value=lambda d: d.value * 1e6)
        .dropna(subset=["value"])
        .loc[lambda d: d["value"] != 0]
    )

    data = (
        data.groupby(
            [c for c in data.columns if c != "value"], observed=True, dropna=False
        )["value"]
        .sum()
        .round(2)
        .reset_index()
    )

    return data.pipe(_adjust_prices, base_year=base_year)


def get_outflows_dac(
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
    base_year: int | None = None,
    oda_only: bool = True,
    official_only: bool = True,
) -> pd.DataFrame:
    """
    Retrieve oda inflows from OECD ODA data, from all official providers (recipient perspective)

    Args:
        - start_year (int): The starting year for data retrieval.
        - end_year (int): The ending year for data retrieval.
        - base_year (int | None): The base year for constant prices. If None, current prices are used.
        - oda_only (bool): If True, filters data to include only ODA flows.
        - official_only (bool): If True, includes only official providers.
    Returns:
        pd.DataFrame: DataFrame containing grants inflows data.
    """

    filters = []

    if oda_only:
        filters.append(_oda_filter())

    providers = list(OFFICIAL_PROVIDERS) if official_only else None

    crs = CRSData(years=range(start_year, end_year + 1), providers=providers)

    data = crs.read(
        using_bulk_download=True,
        additional_filters=None or filters,
        columns=OUTFLOW_COLUMNS,
    )

    data = (
        data.assign(value=lambda d: (d.usd_received + d.usd_interest) * 1e6)
        .dropna(subset=["value"])
        .loc[lambda d: d["value"] != 0]
        .drop(columns=["usd_received", "usd_interest"])
    )

    data = (
        data.groupby(
            [c for c in data.columns if c != "value"], observed=True, dropna=False
        )["value"]
        .sum()
        .round(2)
        .reset_index()
    )

    return data.pipe(_adjust_prices, base_year=base_year)


def get_dac_projections() -> pd.DataFrame:
    """"""
    data = pd.read_excel(
        Paths.raw_data / "oda_projections_2025.xlsx",
        sheet_name="TABLE",
        skiprows=3,
        skipfooter=1,
    )

    columns = [
        "donor_name",
        "2022",
        "2023",
        "2024",
        "2025",
        "2026",
        "2027",
        "basis_for_projection",
    ]

    data.columns = pd.Index(columns)

    data = data.melt(
        id_vars=["donor_name", "basis_for_projection"],
        var_name="year",
        value_name="value",
    )
    data["indicator"] = np.where(
        data.donor_name.str.contains("lower"),
        "lower_bound",
        np.where(
            data.donor_name.str.contains("high"), "upper_bound", "central_projection"
        ),
    )

    data["donor_name"] = data["donor_name"].str.split("(").str[0].str.strip()

    data = add_dac_code(
        data,
        id_column="donor_name",
        id_type=None,
        custom_mapping={"EU Institutions": 918, "Total, DAC countries": 20001},
    )

    return data


if __name__ == "__main__":
    df = get_outflows_dac(oda_only=False)
