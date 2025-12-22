import pandas as pd

from scripts import config
from scripts.analysis.inflows import read_inflows
from scripts.analysis.outflows import read_outflows
from scripts.logger import logger
from scripts.tools import add_entity_metadata

IDX = [
    "year",
    "entity_code",
    "entity_name",
    # "counterpart_code",
    # "counterpart_name",
    "prices",
    # "indicator",
    # "indicator_type",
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


if __name__ == "__main__":
    rebuild_net_flows()
    net_flows = read_net_flows()
