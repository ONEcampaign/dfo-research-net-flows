import pandas as pd

from scripts import config
from scripts.analysis.tools import get_aggregate_debt_flows
from scripts.logger import logger
from scripts.sources.debt import get_debt_outflows
from scripts.tools import add_entity_metadata, align_entity_names

OUTFLOWS_FILE = config.Paths.output / "outflows_by_source_and_type.parquet"


def get_outflows_by_source_and_type(
    start_year: int = config.START_YEAR,
    end_year: int = config.END_YEAR,
    base_year: int | None = None,
) -> pd.DataFrame:
    """
    Get debt out grouped by source and type over a specified period.

    Args:
        start_year: The starting year of the period.
        end_year: The ending year of the period.
        base_year: Optional base year for price deflation. If None, uses current prices.
    """
    ids_outflows = (
        get_debt_outflows(start_year=start_year, end_year=end_year, base_year=base_year)
        .pipe(get_aggregate_debt_flows)
        .pipe(align_entity_names, source="wb")
    )

    return ids_outflows


def rebuild_outflows(
    start_year: int = config.START_YEAR,
    end_year: int = config.END_YEAR,
    base_year: int | None = config.BASE_YEAR,
    add_metadata: bool = False,
) -> None:
    """Rebuild the debt outflows by source and type dataset."""
    logger.info("Rebuilding debt outflows by source and type...")
    flows = get_outflows_by_source_and_type(
        start_year=start_year, end_year=end_year, base_year=base_year
    )

    if add_metadata:
        flows = flows.pipe(add_entity_metadata)

    flows.to_parquet(OUTFLOWS_FILE, index=False)


def read_outflows() -> pd.DataFrame:
    return pd.read_parquet(OUTFLOWS_FILE)


if __name__ == "__main__":
    rebuild_outflows()
    outflows = read_outflows()
