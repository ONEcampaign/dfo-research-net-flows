import contextlib
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd
from bblocks.data_importers import get_dsa
from bblocks.places import resolve_places

from scripts import config
from scripts.config import Paths
from scripts.sources.metadata import (
    get_access_to_electricity,
    get_gov_health_pc,
    get_human_capital_index,
    get_income_levels,
    get_life_expectancy,
    get_net_trade_goods_services,
    get_population,
)


def _try_int_from_float(f: float | np.floating) -> int | None:
    """Return int if f is a finite whole number, else None."""
    if np.isfinite(f) and float(f).is_integer():
        return int(f)
    return None


def _parse_numeric_string(s: str) -> int | str:
    """Parse string as int if possible (directly or via float), else return string."""
    try:
        return int(s)
    except (ValueError, TypeError):
        pass

    try:
        if (result := _try_int_from_float(float(s))) is not None:
            return result
    except (ValueError, TypeError):
        pass

    return s


def _coerce_int_else_str(x: object) -> object:
    """Try to coerce to int; if not possible, keep as a normalized string."""
    if pd.isna(x):  # type: ignore[call-overload]
        return pd.NA

    # Preserve ints (but not booleans)
    if isinstance(x, int | np.integer) and not isinstance(x, bool):
        return int(x)

    # Handle floats like 123.0 -> 123
    if isinstance(x, float | np.floating):
        result = _try_int_from_float(x)
        return str(x) if result is None else result

    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        return pd.NA

    return _parse_numeric_string(s)


def align_entity_names(
    data: pd.DataFrame, source: Literal["wb", "dac", "tossd"]
) -> pd.DataFrame:
    concord = (
        pd.read_csv(
            config.Paths.scripts / "sources" / "recipient_concordance.csv",
            dtype="string",
        )
        .filter(["entity_name", source])
        .dropna(subset=[source])
        .drop_duplicates()
    )

    # Coerce mapping keys
    concord["_key"] = concord[source].map(_coerce_int_else_str)
    mapping = (
        concord.dropna(subset=["_key"])
        .drop_duplicates(subset=["_key"])
        .set_index("_key")["entity_name"]
        .to_dict()
    )

    # Coerce the column being mapped the same way, then map
    keys = data["entity_code"].map(_coerce_int_else_str)
    data["entity_name"] = keys.map(mapping).fillna("MISSING_NAME")

    return data


def align_counterpart_names(
    data: pd.DataFrame, source: Literal["wb", "dac", "tossd"], use_codes: bool = True
) -> pd.DataFrame:
    col = f"{source}_{'code' if use_codes else 'name'}"

    concord = (
        pd.read_csv(
            config.Paths.scripts / "sources" / "counterpart_concordance.csv",
            dtype="string",
        )
        .filter(["standard_name", col])
        .dropna(subset=[col])
        .drop_duplicates()
    )

    # Coerce mapping keys
    concord["_key"] = concord[col].map(_coerce_int_else_str)
    mapping = (
        concord.dropna(subset=["_key"])
        .drop_duplicates(subset=["_key"])
        .set_index("_key")["standard_name"]
        .to_dict()
    )

    # Coerce the column being mapped the same way, then map
    keys = data["counterpart_code"].map(_coerce_int_else_str)
    data["counterpart_name"] = keys.map(mapping).fillna("MISSING_NAME")

    return data


@lru_cache
def _load_counterpart_concordance() -> pd.DataFrame:
    """Load and cache the counterpart concordance CSV."""
    return pd.read_csv(
        config.Paths.scripts / "sources" / "counterpart_concordance.csv",
        dtype="string",
    )


def get_dac_only_codes() -> list[int]:
    """Get counterpart codes that exist only in DAC (have dac_code but no wb_code)."""
    concord = _load_counterpart_concordance()
    dac_only = concord[concord["wb_code"].isna() & concord["dac_code"].notna()]
    return [
        int(x)
        for x in dac_only["dac_code"].map(_coerce_int_else_str)
        if isinstance(x, int)
    ]


def get_tossd_only_codes() -> list[int]:
    """Get counterpart codes that exist only in TOSSD (have tossd_code but no wb_code and no dac_code)."""
    concord = _load_counterpart_concordance()
    tossd_only = concord[
        concord["wb_code"].isna()
        & concord["dac_code"].isna()
        & concord["tossd_code"].notna()
    ]
    return [
        int(x)
        for x in tossd_only["tossd_code"].map(_coerce_int_else_str)
        if isinstance(x, int)
    ]


def get_tossd_not_ids_codes() -> list[int]:
    """Get TOSSD codes that are not in WB IDS.

    Returns tossd_code values from concordance where wb_code is not set.
    """
    concord = _load_counterpart_concordance()
    tossd_not_ids = concord[concord["wb_code"].isna() & concord["tossd_code"].notna()]

    # Handle compound codes like "909;1019" by splitting
    codes: set[int] = set()
    for val in tossd_not_ids["tossd_code"]:
        for code in str(val).split(";"):
            with contextlib.suppress(ValueError, TypeError):
                codes.add(int(float(code.strip())))

    return sorted(codes)


@lru_cache
def _get_counterpart_type_mapping() -> dict[int | str, str]:
    """Get a mapping from counterpart code to counterpart type.

    Builds a comprehensive mapping from all source codes (wb, dac, tossd)
    to their counterpart type.

    Returns:
        A dictionary mapping counterpart codes to their type
        (Bilateral, Multilateral, Private, or Multiple).
    """
    concord = _load_counterpart_concordance()
    mapping: dict[int | str, str] = {}

    for col in ["wb_code", "dac_code", "tossd_code"]:
        subset = (
            concord.filter([col, "counterpart_type"])
            .dropna(subset=[col, "counterpart_type"])
            .drop_duplicates()
        )
        subset["_key"] = subset[col].map(_coerce_int_else_str)

        for _, row in subset.dropna(subset=["_key"]).iterrows():
            key = row["_key"]
            # Handle compound codes like "909;1019"
            if isinstance(key, str) and ";" in key:
                for part in key.split(";"):
                    parsed_key: int | str = part.strip()
                    with contextlib.suppress(ValueError):
                        parsed_key = int(parsed_key)
                    if parsed_key not in mapping:
                        mapping[parsed_key] = row["counterpart_type"]
            elif key not in mapping:
                mapping[key] = row["counterpart_type"]

    return mapping


def add_counterpart_type(
    data: pd.DataFrame,
    code_column: str = "counterpart_code",
) -> pd.DataFrame:
    """Add counterpart_type column to a DataFrame based on counterpart codes.

    Args:
        data: DataFrame with counterpart codes.
        code_column: The column name containing counterpart codes.

    Returns:
        DataFrame with added 'counterpart_type' column.
    """
    data = data.copy()
    mapping = _get_counterpart_type_mapping()

    keys = data[code_column].map(_coerce_int_else_str)
    data["counterpart_type"] = keys.map(mapping)

    return data


def get_entities(source: Literal["wb", "dac", "tossd"]) -> list[str]:
    """Get unique entities from a specified data source."""
    recipients = pd.read_csv(
        config.Paths.scripts / "sources" / "recipient_concordance.csv"
    )

    return recipients[source].unique().tolist()


def add_iso3_code(
    data: pd.DataFrame,
    id_column: str = "entity_name",
    id_type: str | None = None,
    additional_mapping: dict | None = None,
) -> pd.DataFrame:
    """Add ISO3 code column to a DataFrame based on place identifiers."""
    data = data.copy()
    data["iso3_code"] = resolve_places(
        data[id_column],
        from_type=id_type,
        to_type="iso3_code",
        not_found="ignore",
        custom_mapping=additional_mapping,
    )

    return data


def add_dac_code(
    data: pd.DataFrame,
    id_column: str = "entity_name",
    id_type: str | None = None,
    custom_mapping: dict | None = None,
) -> pd.DataFrame:
    """Add ISO3 code column to a DataFrame based on place identifiers."""
    data["donor_code"] = resolve_places(
        data[id_column],
        from_type=id_type,
        to_type="dac_code",
        not_found="ignore",
        custom_mapping=custom_mapping,
    ).astype("Int32")

    return data


def add_income_level(
    data: pd.DataFrame, id_column: str = "entity_code"
) -> pd.DataFrame:
    """Add income level column to a DataFrame based on place identifiers."""

    data = data.copy()
    entities = get_income_levels(id_column=id_column)

    data["income_level"] = data[id_column].map(entities).fillna("NC")
    return data


def add_gov_health_pc(
    data: pd.DataFrame, id_column: str = "entity_code"
) -> pd.DataFrame:
    """Add government health spending per capita column to a DataFrame based on place identifiers."""

    data = data.copy()
    entities = get_gov_health_pc()

    data["gov_health_pc"] = data[id_column].map(entities)
    return data


def add_population(data: pd.DataFrame, id_column: str = "entity_code") -> pd.DataFrame:
    """Add population column to a DataFrame based on place identifiers."""

    data = data.copy()

    entities = get_population()

    data["population"] = data[id_column].map(entities)
    return data


def add_human_capital_index(
    data: pd.DataFrame, id_column: str = "entity_code"
) -> pd.DataFrame:
    """Add human capital index column to a DataFrame based on place identifiers."""

    data = data.copy()

    entities = get_human_capital_index()

    data["human_capital_index"] = data[id_column].map(entities)
    return data


def add_access_to_electricity(
    data: pd.DataFrame, id_column: str = "entity_code"
) -> pd.DataFrame:
    """Add access to electricity (% of population) column to a DataFrame based on place identifiers."""

    data = data.copy()

    entities = get_access_to_electricity()

    data["access_to_electricity"] = data[id_column].map(entities)
    return data


def add_life_expectancy(
    data: pd.DataFrame, id_column: str = "entity_code"
) -> pd.DataFrame:
    """Add life expectancy at birth column to a DataFrame based on place identifiers."""

    data = data.copy()
    entities = get_life_expectancy()

    data["life_expectancy"] = data[id_column].map(entities)
    return data


def add_net_trade_goods_services(
    data: pd.DataFrame, id_column: str = "entity_code"
) -> pd.DataFrame:
    """Add net trade in goods and services (% of GDP) column to a DataFrame based on place identifiers."""

    data = data.copy()
    entities = get_net_trade_goods_services()

    data["net_trade_goods_services"] = data[id_column].map(entities)
    return data


@lru_cache
def get_dsa_mapping() -> dict:
    dsa = (
        get_dsa()
        .pipe(add_iso3_code, id_column="country_name", id_type=None)
        .set_index("iso3_code")["risk_of_debt_distress"]
        .to_dict()
    )
    return dsa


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


def add_region(
    data: pd.DataFrame, id_column: str = "entity_code", id_type: str = "iso3_code"
) -> pd.DataFrame:
    """Filter a DataFrame to include only African countries based on ISO3 codes."""
    data["region"] = resolve_places(
        data[id_column], from_type=id_type, to_type="region", not_found="ignore"
    )

    return data


def add_sub_region(
    data: pd.DataFrame, id_column: str = "entity_code", id_type: str = "iso3_code"
) -> pd.DataFrame:
    """Filter a DataFrame to include only African countries based on ISO3 codes."""
    data["sub_region"] = resolve_places(
        data[id_column], from_type=id_type, to_type="subregion", not_found="ignore"
    )

    return data


def add_entity_metadata(
    data: pd.DataFrame, id_column: str = "entity_code"
) -> pd.DataFrame:
    """Add various entity metadata columns to a DataFrame based on place identifiers."""
    data = (
        data.pipe(add_population, id_column=id_column)
        .pipe(add_region, id_column=id_column)
        .pipe(add_sub_region, id_column=id_column)
        .pipe(add_poverty_headcount, id_column=id_column)
        .pipe(add_income_level, id_column=id_column)
        .pipe(add_dsa_risk, id_column=id_column)
        .pipe(add_gov_health_pc, id_column=id_column)
        .pipe(add_human_capital_index, id_column=id_column)
        .pipe(add_access_to_electricity, id_column=id_column)
        .pipe(add_life_expectancy, id_column=id_column)
        .pipe(add_net_trade_goods_services, id_column=id_column)
    )

    return data


def _correct_ethiopia_classification(data: pd.DataFrame) -> pd.DataFrame:
    mask = data.entity_name == "Ethiopia"
    data.loc[mask, "income_level"] = "LIC"

    return data


def _correct_multiple_classification(data: pd.DataFrame) -> pd.DataFrame:
    # Private indicators should always be classified as Private,
    # regardless of the counterpart_code mapping (fixes bug where
    # WB IDS private flows from countries like France get mapped
    # to "Bilateral" based on country code)
    private_mask = data.indicator.str.lower().str.contains("private", na=False)
    data.loc[private_mask, "counterpart_type"] = "Private"

    # For "Multiple" counterparts, use indicator to disambiguate
    multi_mask = (data.counterpart_type == "Multiple") & (
        data.indicator.str.lower().str.contains("multilateral", na=False)
    )
    bi_mask = (data.counterpart_type == "Multiple") & (
        data.indicator.str.lower().str.contains("bilateral", na=False)
    )
    data.loc[multi_mask, "counterpart_type"] = "Multilateral"
    data.loc[bi_mask, "counterpart_type"] = "Bilateral"
    return data
