import pandas as pd

from scripts.analysis.net import read_net_flows
from scripts.analysis.tools import CONCESSIONAL_INDICATOR_MAP

OUTLIERS = ["Afghanistan", "China", "Libya", "Ukraine"]


def concessional_non_concessional_chart(
    exclude_hic: bool = True, exclude_outliers: bool = True, africa_only: bool = False
) -> pd.DataFrame:
    net_flows = read_net_flows().loc[lambda d: d.region.notna()]

    if exclude_hic:
        net_flows = net_flows.loc[lambda d: d.income_level != "HIC"]
    if exclude_outliers:
        net_flows = net_flows.loc[lambda d: ~d.entity_name.isin(OUTLIERS)]
    if africa_only:
        net_flows = net_flows.loc[lambda d: d.region == "Africa"]

    net_flows["concessionality"] = net_flows["indicator"].map(
        CONCESSIONAL_INDICATOR_MAP
    )

    grouped = (
        net_flows.groupby(
            ["year", "entity_name", "concessionality"],
            dropna=False,
            observed=True,
        )[["net_flows"]]
        .sum()
        .reset_index()
    )

    total = (
        grouped.assign(entity_name="Low & middle income total")
        .groupby(
            ["year", "entity_name", "concessionality"], dropna=False, observed=True
        )[["net_flows"]]
        .sum()
        .reset_index()
    )

    final = (
        pd.concat([total, grouped], ignore_index=True)
        .pivot(
            index=["year", "entity_name"],
            columns="concessionality",
            values="net_flows",
        )
        .fillna(0)
        .assign(
            total=lambda d: d["Concessional"] + d["Non-Concessional"],
        )
        .reset_index()
    )

    total = final.loc[lambda d: d.entity_name == "Low & middle income total"]
    other = final.loc[lambda d: d.entity_name != "Low & middle income total"]

    final = (
        pd.concat(
            [
                total,
                other,
            ],
            ignore_index=True,
        )
        .rename(
            columns={
                "entity_name": "country",
                "total": "all net flows",
                "Non-Concessional": "net flows excluding concessional finance",
            }
        )
        .filter(
            [
                "year",
                "country",
                "all net flows",
                "net flows excluding concessional finance",
            ]
        )
    )
    return final
