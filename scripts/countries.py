from functools import lru_cache

import pandas as pd
from bblocks.data_importers import WorldBank, get_dsa

from scripts.config import Paths
from scripts.tools import add_iso3_code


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


def add_income_level(
    data: pd.DataFrame, id_column: str = "entity_code"
) -> pd.DataFrame:
    """Add income level column to a DataFrame based on place identifiers."""

    data = data.copy()
    entities = get_income_levels(id_column=id_column)

    data["income_level"] = data[id_column].map(entities).fillna("NC")
    return data


def add_dsa_risk(data: pd.DataFrame, id_column: str = "entity_code") -> pd.DataFrame:
    """Add DSA risk of debt distress column to a DataFrame based on ISO3 codes."""

    data = data.copy()
    dsa_mapping = get_dsa_mapping()

    data["debt_distress_risk"] = data[id_column].map(dsa_mapping).fillna("Not Assessed")

    return data


def add_poverty_headcount(
    data: pd.DataFrame, id_column: str = "entity_code"
) -> pd.DataFrame:
    """Add poverty headcount ratio column to a DataFrame based on place identifiers."""

    data = data.copy()
    poverty_data = pd.read_parquet(Paths.source_data / "owid_poverty.parquet")
    poverty_mapping = poverty_data.set_index("entity_code")[
        "poverty_headcount_ratio"
    ].to_dict()

    data["poverty_headcount_ratio"] = data[id_column].map(poverty_mapping)

    return data
