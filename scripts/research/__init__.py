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
    from scripts.research import by_country, negative_flows

    countries = get_flows(years=(2020, 2024)).pipe(by_country)
    losers = negative_flows(countries)

    # Counterfactual analysis
    from scripts.research import gap_summary

    summary = gap_summary(get_flows())
"""

# Core data layer
# Aggregation functions
from scripts.research.aggregate import (
    by_country,
    by_period,
    by_year,
    totals,
)

# Correlation analysis
from scripts.research.correlations import (
    contribution_to_change,
    correlation_matrix,
    trend_comparison,
    yoy_correlation,
)

# Counterfactual analysis
from scripts.research.counterfactual import (
    gap,
    gap_summary,
    with_baseline,
)

# Country-level analysis
from scripts.research.countries import (
    bottom,
    by_source_share,
    count_negative,
    count_positive,
    dependency,
    movers,
    negative_flows,
    positive_flows,
    top,
)
from scripts.research.data import (
    DEFAULT_OUTLIERS,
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
    "DEFAULT_OUTLIERS",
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
    # Counterfactual
    "with_baseline",
    "gap",
    "gap_summary",
    # Countries
    "top",
    "bottom",
    "negative_flows",
    "positive_flows",
    "count_negative",
    "count_positive",
    "movers",
    "by_source_share",
    "dependency",
    # Correlations
    "correlation_matrix",
    "yoy_correlation",
    "trend_comparison",
    "contribution_to_change",
]
