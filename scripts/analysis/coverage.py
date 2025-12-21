import pandas as pd

from scripts.analysis.tools import (
    get_aggregate_dac_inflows,
    get_aggregate_debt_inflows,
    get_aggregate_tossd_inflows,
)


def _membership(items_by_source: dict[str, list]) -> dict[frozenset[str], set]:
    """Return {frozenset({'wb','dac'}): {...}, frozenset({'wb'}): {...}, ...}."""
    pairs = ((src, item) for src, items in items_by_source.items() for item in items)
    df = pd.DataFrame(pairs, columns=["source", "item"]).dropna()

    # for each item, collect the set of sources it appears in
    members: dict[str, frozenset[str]] = (
        df.groupby(  # type: ignore[assignment]
            "item", sort=False
        )["source"]
        .agg(frozenset)
        .to_dict()
    )

    # invert: group items by that membership key
    out: dict[frozenset[str], set] = {}
    for item, key in members.items():
        out.setdefault(key, set()).add(item)

    return out


def coverage():
    wb = get_aggregate_debt_inflows()
    dac = get_aggregate_dac_inflows()
    tossd = get_aggregate_tossd_inflows()

    entities = _membership(
        {
            "wb": wb["entity_code"].unique().tolist(),
            "dac": dac["entity_code"].unique().tolist(),
            "tossd": tossd["entity_code"].unique().tolist(),
        }
    )

    counterparts = _membership(
        {
            "wb": wb["counterpart_name"].unique().tolist(),
            "dac": dac["counterpart_name"].unique().tolist(),
            "tossd": tossd["counterpart_name"].unique().tolist(),
        }
    )

    return {"entities": entities, "counterparts": counterparts}


if __name__ == "__main__":
    cov = coverage()
