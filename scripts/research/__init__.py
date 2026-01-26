"""Research module for net flows analysis.

Provides modular, composable functions for analyzing financial flows
to developing countries.

Example usage:

    from scripts.research import get_flows, totals, add_shares, add_ratio

    # Overall net flows by counterpart type (2020-2024)
    table = (
        get_flows(years=(2020, 2024))
        .pipe(totals, group_by=["counterpart_type"])
        .pipe(add_shares)
        .pipe(add_ratio)
    )

    # Country-level analysis
    from scripts.research import by_country

    countries = get_flows(years=(2020, 2024)).pipe(by_country)
"""

# Core data layer
# Aggregation functions
from scripts.config import OUTLIERS
from scripts.research.aggregate import (
    by_country,
    by_period,
    by_year,
    totals,
)
from scripts.research.data import (
    VALUE_COLS,
    get_flows,
)

# Metrics functions
from scripts.research.metrics import (
    add_ratio,
    add_shares,
    growth_rates,
    period_with_growth,
    year_change,
)

__all__ = [
    # Data
    "get_flows",
    "OUTLIERS",
    "VALUE_COLS",
    # Aggregation
    "totals",
    "by_period",
    "by_year",
    "by_country",
    # Metrics
    "add_shares",
    "add_ratio",
    "growth_rates",
    "period_with_growth",
    "year_change",
]
