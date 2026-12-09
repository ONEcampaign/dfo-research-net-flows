"""TOSSD activity data via tossd-reader."""

import pandas as pd
import tossd_reader
from oda_data import set_data_path
from oda_data.clean_data.common import dac_deflate

from scripts import config
from scripts.logger import logger

set_data_path(config.Paths.raw_data)

# tossd-reader also serves 2019; 2020 keeps the coverage the report was built on.
TOSSD_FIRST_YEAR: int = 2020
PILLAR_I: int = 1  # Cross-border flows to recipient countries
TOSSD_SOURCE: str = "TOSSD"  # Rows reported only to TOSSD (not also to the CRS)

# tossd-reader column -> pipeline column
COLUMN_MAPPING: dict[str, str] = {
    "year": "year",
    "provider_code": "donor_code",
    "provider_name": "donor_name",
    "recipient_code": "recipient_code",
    "recipient_name": "recipient_name",
    "finance_instrument_name": "financial_instrument_name",
    "usd_disbursement": "value",
    "usd_reflow": "reflows",
    "source_name": "source_name",
}
STRING_COLUMNS: list[str] = [
    "donor_name",
    "recipient_name",
    "financial_instrument_name",
    "source_name",
]


def _adjust_prices(data: pd.DataFrame, base_year: int | None = None) -> pd.DataFrame:
    if base_year:
        return (
            dac_deflate(data=data, base_year=base_year)
            .assign(prices="constant")
            .assign(value=lambda d: d.value.round(2))
        )
    return data.assign(prices="current")


def _clean_tossd(df: pd.DataFrame) -> pd.DataFrame:
    """Rename reader columns to pipeline names and normalise label text.

    Some published years carry trailing spaces in labels (e.g. "Reimbursable
    grant "), which would silently fail exact-match filters downstream.
    """
    missing = set(COLUMN_MAPPING) - set(df.columns)
    if missing:
        raise KeyError(f"tossd-reader output is missing columns: {sorted(missing)}")

    df = df.filter(list(COLUMN_MAPPING)).rename(columns=COLUMN_MAPPING)
    for col in STRING_COLUMNS:
        df[col] = df[col].astype("string").str.strip()

    return df.astype(
        {"year": "int64", "donor_code": "int64", "recipient_code": "Int64"}
    )


def get_tossd(
    start_year: int = TOSSD_FIRST_YEAR,
    end_year: int = config.END_YEAR,
    base_year: int | None = None,
    tossd_only: bool = True,
) -> pd.DataFrame:
    """Retrieve TOSSD Pillar I disbursements (USD, current prices unless deflated).

    Provider-level aggregate rows (provider_code 0) are excluded.

    Args:
        start_year: First year to retrieve. Clipped to the first TOSSD year.
        end_year: Last year to retrieve (inclusive).
        base_year: Base year for constant prices. If None, current prices are used.
        tossd_only: If True, keep only rows sourced from TOSSD reporting, dropping
            rows also reported to the CRS (already counted via DAC data).

    Returns:
        DataFrame with one row per activity and a `value` column in USD.
    """
    years = range(max(start_year, TOSSD_FIRST_YEAR), end_year + 1)
    if not years:
        raise ValueError(f"No TOSSD years in {start_year}-{end_year}")

    raw = tossd_reader.get_tossd(
        years=years,
        pillars=PILLAR_I,
        columns=[c for c in COLUMN_MAPPING if c != "year"],
        units="usd",
        include_aggregates=False,
    )
    logger.info(f"TOSSD vintage: {tossd_reader.get_provenance(raw)}")
    df = _clean_tossd(raw)

    if tossd_only:
        df = df.loc[lambda d: d["source_name"] == TOSSD_SOURCE]

    no_disbursement = df["value"].isna()
    if no_disbursement.any():
        logger.info(
            f"TOSSD: dropping {no_disbursement.sum():,} rows with no disbursement"
        )
        df = df.loc[~no_disbursement]

    logger.info(f"TOSSD: {len(df):,} rows for {sorted(df.year.unique().tolist())}")
    return df.reset_index(drop=True).pipe(_adjust_prices, base_year=base_year)
