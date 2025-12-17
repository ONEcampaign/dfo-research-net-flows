import pandas as pd
from bblocks.places import resolve_places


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
    data: pd.DataFrame, id_column: str = "entity_name", id_type: str | None = None
) -> pd.DataFrame:
    """Add ISO3 code column to a DataFrame based on place identifiers."""
    data["iso3_code"] = resolve_places(
        data[id_column], from_type=id_type, to_type="iso3_code", not_found="ignore"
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
