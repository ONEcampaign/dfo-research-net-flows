import numpy as np
import pandas as pd
from bblocks.places import resolve_places
from oda_data import provider_groupings
from pydeflate import imf_gdp_deflate

from scripts.sources.debt import get_debt_inflows, get_debt_outflows
from scripts.sources.oda import get_historical_inflows_dac
from scripts.sources.tossd import get_tossd
from scripts.tools import add_iso3_code, align_counterpart_names

DEBT_TO_INDICATOR: dict = {
    "bilateral_concessional": "Bilateral Concessional",
    "bilateral_non_concessional": "Bilateral Non-Concessional",
    "multilateral_concessional": "Multilateral Concessional",
    "multilateral_non_concessional": "Multilateral Non-Concessional",
    "bonds": "Private - Bonds",
    "banks": "Private - Banks",
    "other_private": "Private - Other",
}
DAC_TO_TYPE: dict = {
    "ODA Grants": "Concessional",
    "Equity Investment": "Concessional",
    "ODA Loans": "Concessional",
    "Other Official Flows (non Export Credit)": "Non-Concessional",
    "Private Sector Instruments": "Concessional",
    "Private Sector Instruments (PSI)": "Concessional",
    "Private Development Finance": "Concessional",
}
DAC_TO_INDICATOR: dict = {
    "ODA Grants": "Grant",
    "Equity Investment": "Other",
    "ODA Loans": "Debt",
    "Other Official Flows (non Export Credit)": "Debt",
    "Private Sector Instruments": "Other",
    "Private Sector Instruments (PSI)": "Other",
    "Private Development Finance": "Grant",
}
TOSSD_TO_INDICATOR: dict = {
    "Standard grant": "Concessional",
    "Standard loan": "Other",
    "Guarantees/insurance": "Other",
    "Direct provider spending": "Other",
    "Common equity": "Other",
    "Bonds": "Non-Concessional",
    "Subordinated loan": "Non-Concessional",
    "Other debt securities": "Non-Concessional",
    "Shares in collective investment vehicles": "Other",
    "Reimbursable grant": "Concessional",
}
TOSSD_TO_TYPE: dict = {
    "Standard grant": "Grant",
    "Standard loan": "Debt",
    "Guarantees/insurance": "Other",
    "Direct provider spending": "Other",
    "Common equity": "Other",
    "Bonds": "Debt",
    "Subordinated loan": "Debt",
    "Other debt securities": "Debt",
    "Shares in collective investment vehicles": "Other",
    "Reimbursable grant": "Grant",
}
TOSSD_ADDITIONAL_CATEGORIES: dict = {
    "bilateral": dict.fromkeys(
        [139, 261, 336, 340, 347, 425, 431, 434, 440, 454, 460, 551, 738]
    ),
    "multilateral": dict.fromkeys([1022, 1026, 1040, 1042, 1043, 1051, 1056]),
}
IDX: list[str] = [
    "year",
    "counterpart_code",
    "counterpart_name",
    "entity_code",
    "entity_name",
    "prices",
    "indicator",
    "indicator_type",
]

CONCESSIONAL_INDICATOR_MAP: dict = {
    "Concessional": "Concessional",
    "Bilateral Concessional": "Concessional",
    "Bilateral Non-Concessional": "Non-Concessional",
    "Multilateral Concessional": "Concessional",
    "Multilateral Non-Concessional": "Non-Concessional",
    "Private - Banks": "Non-Concessional",
    "Private - Bonds": "Non-Concessional",
    "Private - Other": "Non-Concessional",
    "Non-Concessional": "Non-Concessional",
    "Grant": "Concessional",
    "Other": "Non-Concessional",
    "Debt": "Non-Concessional",
}


def get_country_list(
    data: pd.DataFrame, entity_column: str, additional_mapping: dict | None = None
) -> list[str]:
    data = add_iso3_code(
        data, id_column=entity_column, additional_mapping=additional_mapping
    )
    return data["iso3_code"].dropna().unique().tolist()


def assign_indicator_type_debt(data: pd.DataFrame) -> pd.DataFrame:
    data["indicator"] = data["indicator"].map(DEBT_TO_INDICATOR)
    data["indicator_type"] = "Debt"

    return data


def assign_indicator_type_dac(data: pd.DataFrame) -> pd.DataFrame:
    groupings = provider_groupings()

    prefix_map = (
        dict.fromkeys(groupings["all_bilateral"], "Bilateral ")
        | dict.fromkeys(groupings["multilateral"], "Multilateral ")
        | dict.fromkeys(groupings["private_donors"], "Private ")
    )

    data = data.copy()

    prefix = data.copy()["donor_code"].map(prefix_map)  # Series with NaN for "Other"
    flow_type = data.copy()["flow_name"].map(DAC_TO_INDICATOR)  # compute once

    data["indicator_type"] = np.where(
        prefix.notna(),
        prefix + flow_type,
        "Other",
    )

    data["indicator"] = data.copy()["flow_name"].map(DAC_TO_TYPE)

    return data


def assign_indicator_type_tossd(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    groupings = provider_groupings()

    prefix_map = (
        dict.fromkeys(
            groupings["all_bilateral"] | TOSSD_ADDITIONAL_CATEGORIES["bilateral"],
            "Bilateral ",
        )
        | dict.fromkeys(
            groupings["multilateral"] | TOSSD_ADDITIONAL_CATEGORIES["multilateral"],
            "Multilateral ",
        )
        | dict.fromkeys(groupings["private_donors"], "Private ")
    )

    prefix = data["donor_code"].map(prefix_map)
    flow_type = data["financial_instrument_name"].map(TOSSD_TO_INDICATOR)

    data["indicator_type"] = np.where(
        prefix.notna(),
        prefix + flow_type,
        "MISSING",
    )

    data["indicator"] = data["financial_instrument_name"].map(TOSSD_TO_TYPE)

    return data


def get_aggregate_debt_flows(
    data: pd.DataFrame | None = None, inflows: bool = True
) -> pd.DataFrame:
    if data is None:
        data = get_debt_inflows() if inflows else get_debt_outflows()

    wb_flows = (
        data.pipe(assign_indicator_type_debt)
        .pipe(align_counterpart_names, source="wb", use_codes=True)
        .groupby(IDX, dropna=False, observed=True)[["value"]]
        .sum()
        .reset_index()
        .assign(source="World Bank IDS")
    )

    return wb_flows


def get_aggregate_dac_flows(data: pd.DataFrame | None = None) -> pd.DataFrame:
    if data is None:
        data = get_historical_inflows_dac(oda_only=False, official_only=False)
    dac_inflows = (
        data.pipe(assign_indicator_type_dac)
        .rename(
            columns={
                "de_recipientcode": "entity_code",
                "recipient_name": "entity_name",
                "donor_name": "counterpart_name",
                "donor_code": "counterpart_code",
            }
        )
        .pipe(align_counterpart_names, source="dac", use_codes=True)
        .groupby(IDX, dropna=False, observed=True)[["value"]]
        .sum()
        .reset_index()
        .assign(source="DAC")
    )

    return dac_inflows


def get_aggregate_tossd_inflows(data: pd.DataFrame | None = None) -> pd.DataFrame:
    if data is None:
        data = get_tossd()

    tossd_inflows = (
        data.pipe(assign_indicator_type_tossd)
        .pipe(add_iso3_code, id_column="recipient_name", id_type=None)
        .assign(entity_code=lambda d: d["iso3_code"].fillna("REGIONAL"))
        .rename(
            columns={
                "recipient_name": "entity_name",
                "donor_name": "counterpart_name",
                "donor_code": "counterpart_code",
            }
        )
        .pipe(align_counterpart_names, source="tossd", use_codes=True)
        .groupby(IDX, dropna=False, observed=True)[["value"]]
        .sum()
        .reset_index()
        .assign(source="TOSSD")
    )

    return tossd_inflows


def filter_africa(
    data: pd.DataFrame, id_column: str = "iso3_code", id_type: str = "iso3_code"
) -> pd.DataFrame:
    """Filter a DataFrame to include only African countries based on ISO3 codes."""
    data["region"] = resolve_places(
        data[id_column], from_type=id_type, to_type="region", not_found="ignore"
    )

    # noinspection PyTypeChecker
    return data.loc[lambda d: d.region.str.lower().str.contains("africa")].drop(
        columns=["region"]
    )


def convert_to_period(
    data: pd.DataFrame, period_start: int, period_end: int
) -> pd.DataFrame:
    """Convert yearly data to period average data."""
    data = data.loc[lambda d: d.year.between(period_start, period_end)]
    data["period"] = f"{period_start}-{period_end}"

    period_data = (
        data.groupby(
            [c for c in data.columns if c not in ["year", "value"]],
            observed=True,
            dropna=False,
        )["value"]
        .sum()
        .reset_index()
    )

    period_data["value"] = (
        period_data["value"] / (period_end - period_start + 1)
    ).round(2)

    return period_data


def extend_latest_data_by_x_years(data: pd.DataFrame, years: int = 1) -> pd.DataFrame:
    """Extend the DataFrame by duplicating the latest year data for a specified number of years.

    Args:
        data (pd.DataFrame): The input DataFrame containing a 'year' column.
        years (int): The number of years to extend the data.

    Returns:
        pd.DataFrame: The extended DataFrame.
    """
    latest_year = data["year"].max()

    # Create new rows for the next 'years' years
    new_rows = []
    for i in range(1, years + 1):
        new_year = latest_year + i
        new_data = data[data["year"] == latest_year].copy()
        new_data["year"] = new_year
        new_rows.append(new_data)

    if new_rows:
        extended_data = pd.concat([data, *new_rows], ignore_index=True)
    else:
        extended_data = data

    return extended_data


def convert_to_constant(
    data: pd.DataFrame, value_columns: str | list[str], base_year: int = 2024
) -> pd.DataFrame:
    """Convert data to constant prices"""
    data = data.copy()

    for v in [value_columns] if isinstance(value_columns, str) else value_columns:
        if v not in data.columns:
            continue
        data = imf_gdp_deflate(
            data=data,
            base_year=base_year,
            value_column=v,
            target_value_column=v,
            id_column="entity_code",
        )

    data["prices"] = f"constant_{base_year}"

    return data
