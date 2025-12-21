import contextlib
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd
from bblocks.data_importers import get_dsa
from bblocks.places import resolve_places

from scripts import config
from scripts.config import Paths
from scripts.sources.metadata import get_income_levels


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
