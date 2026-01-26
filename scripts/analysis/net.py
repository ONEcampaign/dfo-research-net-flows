import pandas as pd

from scripts import config
from scripts.analysis.inflows import read_inflows
from scripts.analysis.outflows import read_outflows
from scripts.analysis.tools import convert_to_constant
from scripts.config import OUTLIERS
from scripts.logger import logger
from scripts.tools import (
    _correct_ethiopia_classification,
    _correct_multiple_classification,
    add_counterpart_type,
    add_entity_metadata,
)

IDX = [
    "year",
    "entity_code",
    "entity_name",
    "counterpart_code",
    "counterpart_name",
    "prices",
    "indicator",
]

NET_FLOWS_FILE = config.Paths.output / "net_flows_agg.parquet"


def combine_flows(add_metadata: bool = True) -> pd.DataFrame:
    """Combine inflows and outflows to calculate net flows."""
    all_inflows = (
        read_inflows()
        .groupby(IDX, dropna=False, observed=True)[["value"]]
        .sum()
        .reset_index()
    )
    outflows = (
        read_outflows()
        .groupby(IDX, dropna=False, observed=True)[["value"]]
        .sum()
        .assign(value=lambda d: -d.value)
        .reset_index()
    )

    net = all_inflows.merge(
        outflows,
        on=IDX,
        how="outer",
        suffixes=("_inflows", "_outflows"),
    )

    net["value_inflows"] = net["value_inflows"].fillna(0)
    net["value_outflows"] = net["value_outflows"].fillna(0)

    net["net_flows"] = net["value_inflows"] + net["value_outflows"]

    if add_metadata:
        return net.pipe(add_entity_metadata)
    return net


def rebuild_net_flows(add_metadata: bool = True) -> None:
    """Rebuild the net flows dataset."""
    logger.info("Rebuilding net flows...")
    flows = combine_flows(add_metadata=add_metadata)
    flows.to_parquet(NET_FLOWS_FILE, index=False)


def read_net_flows() -> pd.DataFrame:
    return pd.read_parquet(NET_FLOWS_FILE)


def prep_for_analysis(
    data: pd.DataFrame,
    *,
    exclude_hic: bool = True,
    exclude_umic: bool = False,
    exclude_outliers: bool = True,
    exclude_missing_region: bool = True,
    africa_only: bool = False,
    base_year: int | None = None,
) -> pd.DataFrame:
    if exclude_missing_region:
        data = data.loc[lambda d: d.region.notna()]

    if exclude_hic:
        data = data.loc[lambda d: d.income_level != "HIC"].loc[
            lambda d: d.income_level != "NC"
        ]
    if exclude_umic:
        data = data.loc[lambda d: d.income_level != "UMC"]

    if exclude_outliers:
        data = data.loc[lambda d: ~d.entity_name.isin(OUTLIERS)]
    if africa_only:
        data = data.loc[lambda d: d.region == "Africa"]

    if base_year:
        data = convert_to_constant(
            data,
            value_columns=["value_inflows", "value_outflows", "net_flows", "value"],
            base_year=base_year,
        )
    return (
        data.pipe(add_counterpart_type)
        .pipe(_correct_ethiopia_classification)
        .pipe(_correct_multiple_classification)
    )


if __name__ == "__main__":
    rebuild_net_flows()
