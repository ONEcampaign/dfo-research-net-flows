import pandas as pd
from bblocks.data_importers import InternationalDebtStatistics
from pydeflate import set_pydeflate_path, wb_gdp_deflate

from scripts import config

set_pydeflate_path(config.Paths.raw_data)

TOTAL_DISBURSEMENTS: list[str] = [
    "DT.DIS.DPPG.CD"  # Total Debt Disbursements
]

COMPONENT_DISBURSEMENTS: dict[str, str | list[str]] = {
    "bilateral": ["DT.DIS.BLAT.CD", "DT.DIS.BLTC.CD"],
    "multilateral": ["DT.DIS.MLAT.CD", "DT.DIS.MLTC.CD"],
    "bonds": "DT.DIS.PBND.CD",
    "banks": "DT.DIS.PCBK.CD",
    "other_private": "DT.DIS.PROP.CD",
}

TOTAL_OUTFLOWS: dict[str, str] = {
    "total_amt": "DT.AMT.DPPG.CD",
    "total_int": "DT.INT.DPPG.CD",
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

ids = InternationalDebtStatistics()


def _adjust_prices(data: pd.DataFrame, base_year: int | None = None) -> pd.DataFrame:
    if base_year:
        return wb_gdp_deflate(
            data=data,
            id_column="entity_code",
            use_source_codes=True,
            base_year=base_year,
        ).assign(prices="constant")
    return data.assign(prices="current")


def get_ids_indicator(
    indicator: str | list[str],
    start_year: int = config.START_YEAR,
    end_year: int = config.END_YEAR,
    base_year: int | None = None,
    value_column: str = "value",
) -> pd.DataFrame:
    """Retrieve indicator data from the International Debt Statistics database.

    Args:
        indicator (str | list[str]): The IDS indicator code to retrieve.
        start_year (int): The starting year for data retrieval.
        end_year (int): The ending year for data retrieval.
        base_year (int | None): The base year for deflation. If None, data
            will be in current prices.
    Returns:
        pd.DataFrame: DataFrame containing debt disbursements data.

    """

    data = (
        ids.get_data(
            indicator_code=indicator,
            start_year=start_year,
            end_year=end_year,
            skip_aggs=True,
            include_labels=True,
        )
        .loc[lambda d: d.value != 0]
        .loc[lambda d: d.value.notna()]
        .loc[lambda d: d.counterpart_code != "WLD"]
        .drop(columns=["is_aggregate"])
    )

    data = _adjust_prices(data, base_year=base_year)

    return data.rename(columns={"value": value_column})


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
        start_year=config.START_YEAR,
        end_year=config.END_YEAR,
        total_indicator=COMPONENT_DISBURSEMENTS["multilateral"][0],
        concessional_indicator=COMPONENT_DISBURSEMENTS["multilateral"][1],
        indicator_prefix="multilateral",
        base_year=base_year,
    )

    # Get bonds data
    bonds = (
        get_ids_indicator(
            indicator=COMPONENT_DISBURSEMENTS["bonds"], base_year=base_year
        )
        .assign(indicator="bonds")
        .drop(columns=["indicator_name", "indicator_code"])
    )

    # Get banks data
    banks = (
        get_ids_indicator(
            indicator=COMPONENT_DISBURSEMENTS["banks"], base_year=base_year
        )
        .assign(indicator="banks")
        .drop(columns=["indicator_name", "indicator_code"])
    )

    # Get other private data
    other_private = (
        get_ids_indicator(
            indicator=COMPONENT_DISBURSEMENTS["other_private"], base_year=base_year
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
    end_year: int = config.END_YEAR + config.PROJECTION_YEARS,
    base_year: int | None = None,
) -> pd.DataFrame:
    """
    Get outflow projections data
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
            base_year=base_year,
        )
        .assign(indicator="bonds")
        .drop(columns=["indicator_name", "indicator_code"])
    )

    # Get banks data
    banks = (
        get_ids_indicator(
            [COMPONENT_OUTFLOWS["banks_amt"], COMPONENT_OUTFLOWS["banks_int"]],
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
