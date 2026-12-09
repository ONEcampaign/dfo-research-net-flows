"""World Bank International Debt Statistics via the DFO Python SDK."""

from functools import lru_cache

import dfo
import pandas as pd
from pydeflate import set_pydeflate_path, wb_gdp_deflate

from scripts import config
from scripts.logger import logger

set_pydeflate_path(config.Paths.raw_data)

COMPONENT_DISBURSEMENTS: dict[str, str | list[str]] = {
    "bilateral": ["DT.DIS.BLAT.CD", "DT.DIS.BLTC.CD"],
    "multilateral": ["DT.DIS.MLAT.CD", "DT.DIS.MLTC.CD"],
    "bonds": "DT.DIS.PBND.CD",
    "banks": "DT.DIS.PCBK.CD",
    "other_private": "DT.DIS.PROP.CD",
}

COMPONENT_OUTFLOWS: dict = {
    "bilateral_amt": ("DT.AMT.BLAT.CD", "DT.AMT.BLTC.CD"),
    "bilateral_int": ("DT.INT.BLAT.CD", "DT.INT.BLTC.CD"),
    "multilateral_amt": ("DT.AMT.MLAT.CD", "DT.AMT.MLTC.CD"),
    "multilateral_int": ("DT.INT.MLAT.CD", "DT.INT.MLTC.CD"),
    "bonds_amt": "DT.AMT.PBND.CD",
    "bonds_int": "DT.INT.PBND.CD",
    "banks_amt": "DT.AMT.PCBK.CD",
    "banks_int": "DT.INT.PCBK.CD",
    "other_private_amt": "DT.AMT.PROP.CD",
    "other_private_int": "DT.INT.PROP.CD",
}

INDICATOR_TYPES: dict = {
    "banks": "non-concessional",
    "bonds": "non-concessional",
    "other_private": "non-concessional",
    "bilateral_concessional": "concessional",
    "bilateral_non_concessional": "non-concessional",
    "multilateral_concessional": "concessional",
    "multilateral_non_concessional": "non-concessional",
}

# IDS indicator -> the DFO StatVar it resolves to (by creditor, current USD).
# All are PPG long-term external debt: IDS splits creditor types only for PPG.
_FLOWS: dict[str, str] = {
    "DIS": "Disbursement",
    "AMT": "PrincipalRepayment",
    "INT": "InterestPayment",
}
_CREDITORS: dict[str, str] = {
    "BLAT": "IDSCreditorTypeBLAT",
    "BLTC": "IDSConcessional_IDSCreditorTypeBLAT",
    "MLAT": "IDSCreditorTypeMLAT",
    "MLTC": "IDSConcessional_IDSCreditorTypeMLAT",
    "PBND": "IDSCreditorTypePBND",
    "PCBK": "IDSCreditorTypePCBK",
    "PROP": "IDSCreditorTypePROP",
}
IDS_STAT_VARS: dict[str, str] = {
    f"DT.{flow}.{creditor}.CD": f"Amount_FinancialFlow_{flow_sv}_{creditor_sv}_ByCreditor_Nominal"
    for flow, flow_sv in _FLOWS.items()
    for creditor, creditor_sv in _CREDITORS.items()
}
IDS_SOURCE: str = "IDS"
BY_CREDITOR: list[str] = ["origin"]  # One row per creditor
# The SDK fetch otherwise waits indefinitely on a stalled server-side build.
DFO_TIMEOUT_S: float = 600.0

COUNTRY_PREFIX: str = "country/"
# DFO country codes that differ from the World Bank's.
DFO_TO_WB_ISO3: dict[str, str] = {"XKS": "XKX"}  # Kosovo
DFO_COLUMNS: dict[str, str] = {
    "time_period": "year",
    "financingRecipient": "entity_code",
    "financingRecipient_label": "entity_name",
    "financingProvider": "counterpart_code",
    "financingProvider_label": "counterpart_name",
    "value": "value",
}


def _adjust_prices(data: pd.DataFrame, base_year: int | None = None) -> pd.DataFrame:
    if base_year:
        return wb_gdp_deflate(
            data=data,
            id_column="entity_code",
            use_source_codes=True,
            base_year=base_year,
        ).assign(prices="constant")
    return data.assign(prices="current")


@lru_cache
def _ids_specs() -> dict[str, dfo.Spec]:
    """Resolve every IDS series code to its DFO spec, for all debtors, in one Search.

    Raises:
        ValueError: Search did not return one spec per code.
    """
    codes = list(IDS_STAT_VARS)
    answer = dfo.search(
        codes=codes, open_roles=BY_CREDITOR, source=IDS_SOURCE, timeout=DFO_TIMEOUT_S
    )
    if len(answer.specs) != len(codes):
        raise ValueError(
            f"DFO resolved {len(answer.specs)} of {len(codes)} IDS codes: {answer}"
        )
    return dict(zip(codes, answer.specs, strict=True))


@lru_cache
def _fetch_indicator(code: str, start_year: int, end_year: int) -> pd.DataFrame:
    """Fetch one IDS indicator for every debtor and creditor from DFO (current USD).

    Raises:
        ValueError: DFO served a different StatVar.
    """
    stat_var = IDS_STAT_VARS[code]
    dataset = dfo.fetch(
        _ids_specs()[code], window=(start_year, end_year), timeout=DFO_TIMEOUT_S
    )
    data = dataset.to_pandas()

    served = set(data["stat_var"].str.removeprefix("dcid:"))
    if served != {stat_var}:
        raise ValueError(f"{code}: expected {stat_var}, DFO served {sorted(served)}")

    # Debtor aggregates (regions, income groups) are not countries; drop them.
    is_country = data["financingRecipient"].str.startswith(COUNTRY_PREFIX)
    if not is_country.all():
        dropped = sorted(data.loc[~is_country, "financingRecipient"].unique())
        logger.info(f"{code}: dropping {len(dropped)} debtor aggregates: {dropped}")
    data = data.loc[is_country]

    logger.info(f"DFO {code}: {len(data):,} rows, ref {dataset.ref.to_json()}")
    return (
        data.filter(list(DFO_COLUMNS))
        .rename(columns=DFO_COLUMNS)
        .assign(
            entity_code=lambda d: (
                d["entity_code"]
                .str.removeprefix(COUNTRY_PREFIX)
                .replace(DFO_TO_WB_ISO3)
            ),
            year=lambda d: d["year"].astype("int64"),
        )
    )


def get_ids_indicator(
    indicator: str | list[str],
    start_year: int = config.START_YEAR,
    end_year: int = config.END_YEAR,
    base_year: int | None = None,
    value_column: str = "value",
) -> pd.DataFrame:
    """Retrieve IDS indicators by debtor and creditor from DFO, in USD.

    Args:
        indicator: One or more IDS indicator codes (keys of IDS_STAT_VARS).
        start_year: The starting year for data retrieval.
        end_year: The ending year for data retrieval.
        base_year: The base year for deflation. If None, data are in current prices.
        value_column: Name for the value column.

    Returns:
        DataFrame with year, entity, counterpart and indicator columns. Zero and
        missing values are dropped.
    """
    codes = [indicator] if isinstance(indicator, str) else list(indicator)
    unknown = [c for c in codes if c not in IDS_STAT_VARS]
    if unknown:
        raise KeyError(f"No DFO StatVar mapped for IDS indicators {unknown}")

    frames = [
        _fetch_indicator(code, start_year, end_year).assign(
            indicator_code=code, indicator_name=IDS_STAT_VARS[code]
        )
        for code in codes
    ]
    data = (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=["value"])
        .loc[lambda d: d.value != 0]
    )

    return _adjust_prices(data, base_year=base_year).rename(
        columns={"value": value_column}
    )


def get_concessional_non_concessional(
    start_year: int = config.START_YEAR,
    end_year: int = config.END_YEAR,
    base_year: int | None = None,
    *,
    total_indicator: str,
    concessional_indicator: str,
    indicator_prefix: str,
) -> pd.DataFrame:
    """
    Get the concessional and non-concessional data for a given range of years,
    using the specified indicators and indicator prefix.

    Args:
        start_year (int): The starting year for data retrieval.
        end_year (int): The ending year for data retrieval.
        base_year (int | None): The base year for deflation. If None, data
            will be in current prices.
        total_indicator (str): The indicator code for total debt disbursements.
        concessional_indicator (str): The indicator code for concessional debt disbursements.
        indicator_prefix (str): The prefix to use for the resulting indicators.
    Returns:
        pd.DataFrame: DataFrame containing concessional and non-concessional data.

    """

    total = get_ids_indicator(
        indicator=total_indicator,
        start_year=start_year,
        end_year=end_year,
        base_year=base_year,
        value_column=f"{indicator_prefix}_total",
    )

    concessional = get_ids_indicator(
        indicator=concessional_indicator,
        start_year=start_year,
        end_year=end_year,
        base_year=base_year,
        value_column=f"{indicator_prefix}_concessional",
    )

    data = pd.merge(
        total,
        concessional,
        on=[
            "year",
            "entity_code",
            "entity_name",
            "counterpart_code",
            "counterpart_name",
            "prices",
        ],
        how="left",
        suffixes=("_total", "_concessional"),
    )

    data[f"{indicator_prefix}_non_concessional"] = data[
        f"{indicator_prefix}_total"
    ].fillna(0) - data[f"{indicator_prefix}_concessional"].fillna(0)

    # Melt data
    data = data.filter(
        [
            "year",
            "entity_code",
            "entity_name",
            "counterpart_code",
            "counterpart_name",
            "prices",
            f"{indicator_prefix}_concessional",
            f"{indicator_prefix}_non_concessional",
        ]
    )

    data = data.melt(
        [
            c
            for c in data.columns
            if c
            not in [
                f"{indicator_prefix}_concessional",
                f"{indicator_prefix}_non_concessional",
            ]
        ],
        var_name="indicator",
        value_name="value",
    )

    data = data.dropna(subset=["value"])

    return data


def get_debt_inflows(
    start_year: int = config.START_YEAR,
    end_year: int = config.END_YEAR,
    base_year: int | None = None,
) -> pd.DataFrame:
    """
    Retrieve debt inflows data to bilateral, multilateral,
    bonds, banks, and other private entities.

    Note: this is disbursements data, not debt stocks or new commitments.
    """
    # get bilateral data, split by concessional and non-concessional
    bilateral = get_concessional_non_concessional(
        start_year=start_year,
        end_year=end_year,
        total_indicator=COMPONENT_DISBURSEMENTS["bilateral"][0],
        concessional_indicator=COMPONENT_DISBURSEMENTS["bilateral"][1],
        indicator_prefix="bilateral",
        base_year=base_year,
    )

    # get multilateral data, split by concessional and non-concessional
    multilateral = get_concessional_non_concessional(
        start_year=start_year,
        end_year=end_year,
        total_indicator=COMPONENT_DISBURSEMENTS["multilateral"][0],
        concessional_indicator=COMPONENT_DISBURSEMENTS["multilateral"][1],
        indicator_prefix="multilateral",
        base_year=base_year,
    )

    # Get bonds data
    bonds = (
        get_ids_indicator(
            indicator=COMPONENT_DISBURSEMENTS["bonds"],
            start_year=start_year,
            end_year=end_year,
            base_year=base_year,
        )
        .assign(indicator="bonds")
        .drop(columns=["indicator_name", "indicator_code"])
    )

    # Get banks data
    banks = (
        get_ids_indicator(
            indicator=COMPONENT_DISBURSEMENTS["banks"],
            start_year=start_year,
            end_year=end_year,
            base_year=base_year,
        )
        .assign(indicator="banks")
        .drop(columns=["indicator_name", "indicator_code"])
    )

    # Get other private data
    other_private = (
        get_ids_indicator(
            indicator=COMPONENT_DISBURSEMENTS["other_private"],
            start_year=start_year,
            end_year=end_year,
            base_year=base_year,
        )
        .assign(indicator="other_private")
        .drop(columns=["indicator_name", "indicator_code"])
    )

    # combine
    data = pd.concat(
        [bilateral, multilateral, bonds, banks, other_private], ignore_index=True
    )

    return data


def get_debt_outflows(
    start_year: int = config.START_YEAR,
    end_year: int = config.END_YEAR,
    base_year: int | None = None,
) -> pd.DataFrame:
    """Retrieve debt service (principal and interest) by creditor type, in USD.

    DFO serves IDS actuals only, so years past the latest release have no data.
    """
    # get bilateral amt data, split by concessional and non-concessional
    bilateral_amt = get_concessional_non_concessional(
        start_year=start_year,
        end_year=end_year,
        base_year=base_year,
        total_indicator=COMPONENT_OUTFLOWS["bilateral_amt"][0],
        concessional_indicator=COMPONENT_OUTFLOWS["bilateral_amt"][1],
        indicator_prefix="bilateral",
    )
    # get bilateral int data, split by concessional and non-concessional
    bilateral_int = get_concessional_non_concessional(
        start_year=start_year,
        end_year=end_year,
        base_year=base_year,
        total_indicator=COMPONENT_OUTFLOWS["bilateral_int"][0],
        concessional_indicator=COMPONENT_OUTFLOWS["bilateral_int"][1],
        indicator_prefix="bilateral",
    )

    # get multilateral amt data, split by concessional and non-concessional
    multilateral_amt = get_concessional_non_concessional(
        start_year=start_year,
        end_year=end_year,
        base_year=base_year,
        total_indicator=COMPONENT_OUTFLOWS["multilateral_amt"][0],
        concessional_indicator=COMPONENT_OUTFLOWS["multilateral_amt"][1],
        indicator_prefix="multilateral",
    )
    # get multilateral int data, split by concessional and non-concessional
    multilateral_int = get_concessional_non_concessional(
        start_year=start_year,
        end_year=end_year,
        base_year=base_year,
        total_indicator=COMPONENT_OUTFLOWS["multilateral_int"][0],
        concessional_indicator=COMPONENT_OUTFLOWS["multilateral_int"][1],
        indicator_prefix="multilateral",
    )

    # Get bonds data
    bonds = (
        get_ids_indicator(
            [COMPONENT_OUTFLOWS["bonds_amt"], COMPONENT_OUTFLOWS["bonds_int"]],
            start_year=start_year,
            end_year=end_year,
            base_year=base_year,
        )
        .assign(indicator="bonds")
        .drop(columns=["indicator_name", "indicator_code"])
    )

    # Get banks data
    banks = (
        get_ids_indicator(
            [COMPONENT_OUTFLOWS["banks_amt"], COMPONENT_OUTFLOWS["banks_int"]],
            start_year=start_year,
            end_year=end_year,
            base_year=base_year,
        )
        .assign(indicator="banks")
        .drop(columns=["indicator_name", "indicator_code"])
    )

    # Get other private data
    other_private = (
        get_ids_indicator(
            [
                COMPONENT_OUTFLOWS["other_private_amt"],
                COMPONENT_OUTFLOWS["other_private_int"],
            ],
            start_year=start_year,
            end_year=end_year,
            base_year=base_year,
        )
        .assign(indicator="other_private")
        .drop(columns=["indicator_name", "indicator_code"])
    )

    # combine
    data = pd.concat(
        [
            bilateral_amt,
            bilateral_int,
            multilateral_amt,
            multilateral_int,
            bonds,
            banks,
            other_private,
        ],
        ignore_index=True,
    ).assign(indicator_type="outflow")

    return data
