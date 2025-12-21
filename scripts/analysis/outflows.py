import pandas as pd

from scripts import config
from scripts.analysis.tools import get_aggregate_debt_flows
from scripts.sources.debt import get_debt_outflows
from scripts.tools import align_entity_names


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


if __name__ == "__main__":
    outflows = get_outflows_by_source_and_type()
    outflows.to_parquet(
        config.Paths.output / "debt_outflows_by_source_and_type.parquet", index=False
    )
