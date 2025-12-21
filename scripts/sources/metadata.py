from functools import lru_cache

import pandas as pd
from bblocks.data_importers import WorldBank, get_dsa

from scripts.config import Paths
from scripts.logger import logger
from scripts.tools import add_iso3_code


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
def get_dsa_mapping() -> dict:
    dsa = (
        get_dsa()
        .pipe(add_iso3_code, id_column="country_name", id_type=None)
        .set_index("iso3_code")["risk_of_debt_distress"]
        .to_dict()
    )
    return dsa


if __name__ == "__main__":
    download_owid_poverty()
