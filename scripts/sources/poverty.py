import pandas as pd

from scripts.config import Paths
from scripts.logger import logger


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


if __name__ == "__main__":
    download_owid_poverty()
