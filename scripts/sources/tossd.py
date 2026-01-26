import pandas as pd
from oda_data import set_data_path
from oda_data.clean_data.common import dac_deflate

from scripts import config

set_data_path(config.Paths.raw_data)


def clean_tossd(df: pd.DataFrame) -> pd.DataFrame:
    column_mapping = {
        "Reporting year": "year",
        "Provider country/institution - code": "donor_code",
        "Provider country/institution - name": "donor_name",
        "Provider agency": "agency",
        "Provider project number": "provider_project_number",
        "TOSSD ID Number": "tossd_id",
        "TOSSD recipient - code": "recipient_code",
        "TOSSD recipient - name": "recipient_name",
        "Region": "region",
        "Purpose code": "purpose_code",
        "Purpose name": "purpose_name",
        "Financial instrument - code": "financial_instrument_code",
        "Financial instrument - name": "financial_instrument_name",
        "Financing arrangement - code": "financing_arrangement_code",
        "Financing arrangement - name": "financing_arrangement_name",
        "Framework of collaboration - code": "collaboration_framework_code",
        "Framework of collaboration - name": "collaboration_framework_name",
        "TOSSD pillar": "tossd_pillar",
        "TOSSD sub-pillar": "tossd_sub_pillar",
        "Amount disbursed (USD thousand)": "gross_disbursement",
        "Reflows to the provider (USD thousand)": "reflows",
        "Amount mobilised  (USD thousand)": "amount_mobilised",
        "Leveraging mechanism": "leveraging_mechanism",
        "Origin of the funds mobilised": "origin_of_mobilised_funds",
        "Source name": "source_name",
    }

    df = df.filter(list(column_mapping)).rename(columns=column_mapping)

    df["gross_disbursement"] = df["gross_disbursement"] * 1_000
    df["reflows"] = df["reflows"] * 1_000
    df["amount_mobilised"] = df["amount_mobilised"] * 1_000

    return df


def _adjust_prices(data: pd.DataFrame, base_year: int | None = None) -> pd.DataFrame:
    if base_year:
        return (
            dac_deflate(data=data, base_year=base_year)
            .assign(prices="constant")
            .assign(value=lambda d: d.value.round(2))
        )
    return data.assign(prices="current")


def get_tossd(
    start_year: int = 2019,
    end_year: int = 2023,
    base_year: int | None = None,
    tossd_only: bool = True,
) -> pd.DataFrame:
    df = (
        pd.read_parquet(config.Paths.source_data / "tossd.parquet")
        .loc[lambda d: d.year.between(start_year, end_year)]
        .rename(columns={"gross_disbursement": "value"})
        .pipe(_adjust_prices, base_year=base_year)
    )

    if tossd_only:
        df = df.loc[lambda d: d["source_name"] == "TOSSD"]

    return df


if __name__ == "__main__":
    data = get_tossd()
    data_all = (
        get_tossd(2023, 2023, tossd_only=False)
        .groupby(
            [
                "year",
                # "donor_code",
                # "donor_name",
                # "recipient_code",
                # "recipient_name",
                # "financial_instrument_name",
                "source_name",
                "prices",
            ],
            observed=True,
            dropna=False,
        )[["value", "reflows"]]
        .sum()
        .div(1e9)
        .round(0)
        .reset_index(drop=False)
    )
