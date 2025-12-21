from typing import Literal

import numpy as np
import pandas as pd
from bblocks.places import resolve_places

from scripts import config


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


def add_income_levels(
    data: pd.DataFrame, id_column: str = "entity_name", id_type: str | None = None
) -> pd.DataFrame:
    """Add income level column to a DataFrame based on place identifiers."""
    data["income_level"] = resolve_places(
        data[id_column], from_type=id_type, to_type="income_level", not_found="ignore"
    )

    return data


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


def filter_africa(
    data: pd.DataFrame, id_column: str = "iso3_code", id_type: str = "iso3_code"
) -> pd.DataFrame:
    """Filter a DataFrame to include only African countries based on ISO3 codes."""
    data["region"] = resolve_places(
        data[id_column], from_type=id_type, to_type="region", not_found="ignore"
    )

    return data.loc[lambda d: d.region.str.lower().str.contains("africa")].drop(
        columns=["region"]
    )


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


def get_entities(source: Literal["wb", "dac", "tossd"]) -> list[str]:
    """Get unique entities from a specified data source."""
    recipients = pd.read_csv(
        config.Paths.scripts / "sources" / "recipient_concordance.csv"
    )

    return recipients[source].unique().tolist()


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
