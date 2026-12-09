from functools import lru_cache

import pandas as pd
from bblocks.data_importers import WorldBank

from scripts.config import Paths
from scripts.logger import logger

HCI_DB = 63  # World Bank "Human Capital Index" database


def download_owid_poverty() -> None:
    url = (
        "https://ourworldindata.org/grapher/share-of-population-in-extreme-poverty.csv"
        "?v=1&csvType=full&useColumnShortNames=true"
    )

    column = (
        "headcount_ratio__ppp_version_2021__poverty_line_300__welfare_type_income_or_consumption__"
        "table_income_or_consumption_consolidated__survey_comparability_no_spells"
    )

    logger.info("Downloading OWID poverty data...")
    df = pd.read_csv(url, storage_options={"User-Agent": "ONE Data"})

    # noinspection PyArgumentList
    df = (
        df.loc[lambda d: d["Year"] >= 2010]
        .loc[lambda d: d[column].notna()]
        .loc[lambda d: d.Code.notna()]
        .filter(["Code", "Year", column])
        .rename(
            columns={
                "Code": "entity_code",
                "Year": "year",
                column: "poverty_headcount_ratio",
            }
        )
        .sort_values(["entity_code", "year"])
        .drop_duplicates(["entity_code"], keep="last")
    )

    logger.info("Saving OWID poverty data to parquet...")

    df.to_parquet(Paths.source_data / "owid_poverty.parquet")


@lru_cache
def get_income_levels(id_column: str = "entity_code") -> dict:
    """Get a DataFrame of place identifiers and their income levels."""

    entities = WorldBank().get_available_entities()
    entities = (
        entities.loc[lambda d: ~d.is_aggregate]
        .loc[lambda d: d.income_level_code.notna()]
        .set_index(id_column)["income_level_code"]
        .to_dict()
    )

    return entities


@lru_cache
def get_gov_health_pc() -> dict:
    """
    SH.XPD.GHED.PC.CD
    """
    wb = WorldBank()
    return (
        wb.get_data(indicator_code="SH.XPD.GHED.PC.CD", mrnev=1)
        .set_index("entity_code")["value"]
        .to_dict()
    )


@lru_cache
def get_population() -> dict:
    """
    SP.POP.TOTL
    """
    wb = WorldBank()
    return (
        wb.get_data(indicator_code="SP.POP.TOTL", mrnev=1)
        .set_index("entity_code")["value"]
        .to_dict()
    )


@lru_cache
def get_human_capital_index() -> dict:
    """HD.HCI.OVRL from the World Bank's Human Capital Index database.

    The index left WDI (database 2); querying it there returns "data not found".
    """
    wb = WorldBank(db=HCI_DB)
    return (
        wb.get_data(indicator_code="HD.HCI.OVRL", mrnev=1)
        .set_index("entity_code")["value"]
        .to_dict()
    )


@lru_cache
def get_access_to_electricity() -> dict:
    """
    EG.ELC.ACCS.ZS
    """
    wb = WorldBank()
    return (
        wb.get_data(indicator_code="EG.ELC.ACCS.ZS", mrnev=1)
        .set_index("entity_code")["value"]
        .to_dict()
    )


@lru_cache
def get_life_expectancy() -> dict:
    """
    SP.DYN.LE00.IN
    """
    wb = WorldBank()
    return (
        wb.get_data(indicator_code="SP.DYN.LE00.IN", mrnev=1)
        .set_index("entity_code")["value"]
        .to_dict()
    )


@lru_cache
def get_net_trade_goods_services() -> dict:
    """
    BN.GSR.GNFS.CD
    """
    wb = WorldBank()
    return (
        wb.get_data(indicator_code="BN.GSR.GNFS.CD", mrnev=1)
        .set_index("entity_code")["value"]
        .to_dict()
    )


if __name__ == "__main__":
    download_owid_poverty()
