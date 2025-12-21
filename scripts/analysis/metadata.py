import numpy as np
import pandas as pd
from oda_data import provider_groupings

from scripts.sources.debt import get_debt_inflows
from scripts.sources.oda import get_historical_dac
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

DAC_TO_INDICATOR: dict = {
    "ODA Grants": "Concessional",
    "Equity Investment": "Concessional",
    "ODA Loans": "Concessional",
    "Other Official Flows (non Export Credit)": "Non-Concessional",
    "Private Sector Instruments": "Concessional",
    "Private Sector Instruments (PSI)": "Concessional",
    "Private Development Finance": "Concessional",
}

DAC_TO_TYPE: dict = {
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


def get_aggregate_debt_inflows(data: pd.DataFrame | None = None) -> pd.DataFrame:
    if data is None:
        data = get_debt_inflows()
    wb_inflows = (
        data.pipe(assign_indicator_type_debt)
        .pipe(align_counterpart_names, source="wb", use_codes=True)
        .groupby(IDX, dropna=False, observed=True)[["value"]]
        .sum()
        .reset_index()
        .assign(source="World Bank IDS")
    )

    return wb_inflows


def get_aggregate_dac_inflows(data: pd.DataFrame | None = None) -> pd.DataFrame:
    if data is None:
        data = get_historical_dac(oda_only=False, official_only=False)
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


def _membership(items_by_source: dict[str, list]) -> dict[frozenset[str], set]:
    """Return {frozenset({'wb','dac'}): {...}, frozenset({'wb'}): {...}, ...}."""
    pairs = ((src, item) for src, items in items_by_source.items() for item in items)
    df = pd.DataFrame(pairs, columns=["source", "item"]).dropna()

    # for each item, collect the set of sources it appears in
    members: dict[str, frozenset[str]] = (
        df.groupby(  # type: ignore[assignment]
            "item", sort=False
        )["source"]
        .agg(frozenset)
        .to_dict()
    )

    # invert: group items by that membership key
    out: dict[frozenset[str], set] = {}
    for item, key in members.items():
        out.setdefault(key, set()).add(item)

    return out


def coverage():
    wb = get_aggregate_debt_inflows()
    dac = get_aggregate_dac_inflows()
    tossd = get_aggregate_tossd_inflows()

    entities = _membership(
        {
            "wb": wb["entity_code"].unique().tolist(),
            "dac": dac["entity_code"].unique().tolist(),
            "tossd": tossd["entity_code"].unique().tolist(),
        }
    )

    counterparts = _membership(
        {
            "wb": wb["counterpart_name"].unique().tolist(),
            "dac": dac["counterpart_name"].unique().tolist(),
            "tossd": tossd["counterpart_name"].unique().tolist(),
        }
    )

    return {"entities": entities, "counterparts": counterparts}


if __name__ == "__main__":
    cov = coverage()
