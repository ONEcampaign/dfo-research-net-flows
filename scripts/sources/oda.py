"""OECD CRS flows via oda-reader's bulk CRS file."""

import re

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from oda_data import provider_groupings
from oda_data.clean_data.common import dac_deflate

from scripts.config import END_YEAR, START_YEAR, Paths
from scripts.logger import logger
from scripts.sources.crs_bulk import scan_crs
from scripts.tools import add_dac_code

OFFICIAL_PROVIDERS = provider_groupings()["all_official"]
ODA_FLOW_CODES: list[int] = [11, 13, 19, 60]
USD_MILLION: float = 1e6

# Pipeline column -> bulk CRS header. Headers are matched ignoring case and
# underscores because OECD has changed their casing between releases.
CRS_COLUMNS: dict[str, str] = {
    "year": "Year",
    "donor_code": "DonorCode",
    "donor_name": "DonorName",
    "de_recipientcode": "DERecipientcode",
    "recipient_code": "RecipientCode",
    "recipient_name": "RecipientName",
    "recipient_region": "RegionName",
    "flow_code": "FlowCode",
    "flow_name": "FlowName",
}
INFLOW_VALUES: dict[str, str] = {"usd_disbursement": "USD_Disbursement"}
OUTFLOW_VALUES: dict[str, str] = {
    "usd_received": "USD_Received",
    "usd_interest": "USD_Interest",
}


def _normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _resolve_columns(available: list[str], wanted: dict[str, str]) -> dict[str, str]:
    """Map each wanted pipeline column to its header in the bulk file.

    Raises:
        KeyError: A wanted header is not in the file.
    """
    lookup = {_normalise(c): c for c in available}
    resolved = {name: lookup.get(_normalise(header)) for name, header in wanted.items()}
    missing = [wanted[n] for n, header in resolved.items() if header is None]
    if missing:
        raise KeyError(
            f"CRS bulk file is missing columns {missing}. Available: {available}"
        )
    return {header: name for name, header in resolved.items()}  # type: ignore[misc]


def _read_crs(
    start_year: int,
    end_year: int,
    value_columns: dict[str, str],
    oda_only: bool,
    official_only: bool,
) -> pd.DataFrame:
    """Read the bulk CRS file, filtered to years, providers and flows.

    The file comes from the oda-dashboard release copy (see crs_bulk.py).
    """
    table = scan_crs()
    logger.info(f"Reading CRS release {table.label_release or table.release}")
    dataset = ds.dataset(table.path, format="parquet")
    rename = _resolve_columns(dataset.schema.names, CRS_COLUMNS | value_columns)
    raw = {name: header for header, name in rename.items()}

    expr = (ds.field(raw["year"]) >= start_year) & (ds.field(raw["year"]) <= end_year)
    if official_only:
        expr &= ds.field(raw["donor_code"]).isin(list(OFFICIAL_PROVIDERS))
    if oda_only:
        expr &= ds.field(raw["flow_code"]).isin(ODA_FLOW_CODES)

    data = (
        dataset.to_table(columns=list(rename), filter=expr)
        .to_pandas()
        .rename(columns=rename)
    )
    if data.empty:
        raise ValueError(f"CRS returned no rows for {start_year}-{end_year}")
    return data.drop(columns=["flow_code"])


def _adjust_prices(data: pd.DataFrame, base_year: int | None = None) -> pd.DataFrame:
    if base_year:
        return (
            dac_deflate(data=data, base_year=base_year)
            .assign(prices="constant")
            .assign(value=lambda d: d.value.round(2))
        )
    return data.assign(prices="current")


def _sum_by_keys(data: pd.DataFrame) -> pd.DataFrame:
    """Drop missing and zero values, then sum `value` over all other columns."""
    data = data.dropna(subset=["value"]).loc[lambda d: d["value"] != 0]
    return (
        data.groupby(
            [c for c in data.columns if c != "value"], observed=True, dropna=False
        )["value"]
        .sum()
        .round(2)
        .reset_index()
    )


def get_historical_inflows_dac(
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
    base_year: int | None = None,
    oda_only: bool = True,
    official_only: bool = True,
) -> pd.DataFrame:
    """Retrieve CRS gross disbursements to recipients (USD, recipient perspective).

    Args:
        start_year: The starting year for data retrieval.
        end_year: The ending year for data retrieval.
        base_year: The base year for constant prices. If None, current prices are used.
        oda_only: If True, filters data to include only ODA flows.
        official_only: If True, includes only official providers.

    Returns:
        DataFrame with CRS key columns and `value` in USD.
    """
    data = _read_crs(
        start_year,
        end_year,
        INFLOW_VALUES,
        oda_only=oda_only,
        official_only=official_only,
    )
    data = data.rename(columns={"usd_disbursement": "value"}).assign(
        value=lambda d: d.value * USD_MILLION
    )

    return data.pipe(_sum_by_keys).pipe(_adjust_prices, base_year=base_year)


def get_outflows_dac(
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
    base_year: int | None = None,
    oda_only: bool = True,
    official_only: bool = True,
) -> pd.DataFrame:
    """Retrieve CRS reflows (principal received plus interest) from recipients, in USD.

    Args:
        start_year: The starting year for data retrieval.
        end_year: The ending year for data retrieval.
        base_year: The base year for constant prices. If None, current prices are used.
        oda_only: If True, filters data to include only ODA flows.
        official_only: If True, includes only official providers.

    Returns:
        DataFrame with CRS key columns and `value` in USD.
    """
    data = _read_crs(
        start_year,
        end_year,
        OUTFLOW_VALUES,
        oda_only=oda_only,
        official_only=official_only,
    )
    data = data.assign(
        value=(data.pop("usd_received") + data.pop("usd_interest")) * USD_MILLION
    )

    return data.pipe(_sum_by_keys).pipe(_adjust_prices, base_year=base_year)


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
    df = get_historical_inflows_dac(oda_only=False)
    logger.info(f"CRS inflows: {df.shape}")
