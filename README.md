# Net Financial Flows to Developing Countries

Data and code for [**The Great Reversal**](https://data.one.org/greatreversal/) report.

**Development Finance Observatory** | [ONE DATA](https://data.one.org)

______________________________________________________________________

## Overview

This project analyzes net financial flows to low and lower-middle income countries by combining:

- **Official Development Assistance (ODA) and Other Official Flows data** from OECD DAC
- **Total Official Support for Sustainable Development (TOSSD)**
- **Debt statistics** from World Bank International Debt Statistics

## Data Sources

| Source                            | Provider                     | Read with                                        | What It Contains                                            |
| --------------------------------- | ---------------------------- | ------------------------------------------------ | ----------------------------------------------------------- |
| **OECD DAC/CRS**                  | OECD                         | [`oda-reader`](https://developmentfinance.org/docs/tools/oda-reader) (bulk CRS file) | ODA grants, loans, equity investments, other official flows |
| **TOSSD**                         | International Forum on TOSSD | [`tossd-reader`](https://developmentfinance.org/docs/tools/tossd-reader) (Pillar I) | TOSSD                                                       |
| **International Debt Statistics** | World Bank                   | [DFO Python SDK](https://developmentfinance.org/docs/start/quickstart) (`dfo`) | PPG long-term external debt disbursements and debt service  |

## Key Concepts

**Net flows** = Gross inflows − Debt service payments

- **PPG debt**: Public and Publicly Guaranteed long-term external debt
- **Country coverage**: Low Income Countries (LIC) and Lower-Middle Income Countries (LMIC) only
- **Excluded**: Upper-middle income countries, high income countries
- **Outliers excluded**: China, Libya, Ukraine, Venezuela (as recipients)
- **Special cases**: Ethiopia classified as LIC throughout
- **Prices**: Constant 2024 USD using `pydeflate`

## Quick Start

```bash
# Prerequisites: Python 3.13+, uv package manager
git clone https://github.com/ONEcampaign/DFO-Net-Flows.git
cd DFO-Net-Flows
uv sync

# Generate the analysis
uv run python scripts/analysis/inflows.py
uv run python scripts/analysis/outflows.py
uv run python scripts/analysis/net.py
uv run python scripts/analysis/replication.py

# Output: output/replication_analysis.xlsx
```

### Data access notes

- **CRS bulk file.** OECD serves `CRS.parquet` behind a Cloudflare challenge, so scripts
  cannot download it. The pipeline uses the browser-downloaded copy that
  [oda-dashboard](https://github.com/ONEcampaign/oda-dashboard) keeps on its public
  `oecd-bulk-data` release (`scripts/sources/crs_bulk.py`). The first run downloads it
  (about 1.2 GB), checks its sha256 digest and registers it with `oda-reader`. Later runs read
  the cached copy, and a new upload to the release is downloaded automatically. To refresh
  the CRS data, upload a new browser copy to that release.

- **IMF debt sustainability list.** imf.org no longer serves the DSA list PDF to scripts
  ([bblocks_data_importers#102](https://github.com/ONEcampaign/bblocks_data_importers/issues/102)),
  so a browser-saved copy is committed at `raw_data/imf_dsa_list.pdf` (list as of 30 September
  2026). To refresh it, save <https://www.imf.org/external/pubs/ft/dsa/dsalist.pdf> from a
  browser over that file.

- **DFO API key.** IDS needs 22 DFO requests per run. Anonymous access allows 20 a minute,
  so a keyless run pauses at the limit (about 30 seconds in testing). Run `uv run dfo auth login` to store a free key
  with a higher limit.

## Data Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                     DATA SOURCES                            │
├─────────────────────────────────────────────────────────────┤
│  OECD DAC/CRS      TOSSD            World Bank IDS          │
│  (oda.py)          (tossd.py)       (debt.py)               │
└──────────┬─────────────┬────────────────┬───────────────────┘
           │             │                │
           ▼             ▼                ▼
┌─────────────────────────────────────────────────────────────┐
│                    ANALYSIS LAYER                           │
├─────────────────────────────────────────────────────────────┤
│  inflows.py → Combines grants + debt + other disbursements  │
│  outflows.py → Debt service payments (principal + interest) │
│  net.py → Merges inflows/outflows + adds metadata           │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                    OUTPUT FILES                             │
├─────────────────────────────────────────────────────────────┤
│  net_flows_agg.parquet     - Main dataset                   │
│  replication_analysis.xlsx - Report figures with data       │
└─────────────────────────────────────────────────────────────┘
```

## Replicating Report Figures

The `replication.py` module provides statement-driven analysis that matches claims from The Great Reversal report. Each
statement generates an Excel sheet with:

- Title and narrative explaining the finding
- Backing data that supports the claim

Run `uv run python scripts/analysis/replication.py` to generate all statement sheets.

## Output Files

| File                                  | Description                          |
| ------------------------------------- | ------------------------------------ |
| `inflows_by_source_and_type.parquet`  | Inflows by source (DAC, TOSSD, IDS)  |
| `outflows_by_source_and_type.parquet` | Debt service payments                |
| `net_flows_agg.parquet`               | Combined flows with country metadata |
| `replication_analysis.xlsx`           | Report figures with backing data     |

## For Researchers: Custom Analysis

Use the research module for flexible queries:

```python
from scripts.research.data import get_flows
from scripts.research.aggregate import by_year, by_period, totals

# Get all LIC/LMIC flows (excludes outliers by default)
data = get_flows()

# Filter by region and time
africa = get_flows(regions=["Africa"], years=(2020, 2024))

# Filter by counterpart type
bilateral = get_flows(counterpart_types=["Bilateral"])

# Filter by debt distress risk
high_risk = get_flows(debt_distress=["High", "In Distress"])

# Aggregate by year
yearly = by_year(data)

# Compare periods
periods = by_period(data, periods=[(2010, 2014), (2020, 2024)])
```

**Available filters:**

| Parameter           | Description                | Example                                    |
| ------------------- | -------------------------- | ------------------------------------------ |
| `years`             | Time range tuple           | `(2020, 2024)`                             |
| `income_levels`     | Income classification      | `["LIC", "LMC"]`                           |
| `regions`           | Geographic region          | `["Africa", "Asia"]`                       |
| `counterpart_types` | Source type                | `["Bilateral", "Multilateral", "Private"]` |
| `countries`         | Specific countries         | `["Kenya", "Nigeria"]`                     |
| `debt_distress`     | DSA risk level             | `["High", "In Distress"]`                  |
| `include_outliers`  | Include China, Libya, etc. | `True`                                     |

## Project Structure

```
DFO-Net-Flows/
├── scripts/
│   ├── sources/          # Data fetching
│   │   ├── oda.py        # OECD DAC/CRS data
│   │   ├── debt.py       # World Bank IDS
│   │   ├── tossd.py      # TOSSD data
│   │   └── metadata.py   # Income levels, DSA risk
│   ├── analysis/         # Processing pipeline
│   │   ├── inflows.py    # Combine inflow sources
│   │   ├── outflows.py   # Debt service payments
│   │   ├── net.py        # Main pipeline
│   │   └── replication.py # Report figures
│   ├── research/         # Researcher-facing API
│   │   ├── data.py       # get_flows() function
│   │   ├── aggregate.py  # by_year, by_period, totals
│   │   └── metrics.py    # Shares, ratios, growth
│   └── config.py         # Configuration
├── raw_data/             # Input data files
├── output/               # Generated outputs
└── pyproject.toml        # Dependencies
```

## Dependencies

Key libraries:

| Library                  | Purpose                           |
| ------------------------ | --------------------------------- |
| `oda-reader`             | OECD CRS bulk data                |
| `development-finance`    | DFO SDK: World Bank IDS data      |
| `tossd-reader`           | TOSSD activity data               |
| `oda-data`               | DAC provider groupings            |
| `bblocks-data-importers` | World Bank metadata, IMF DSA      |
| `resolvekit`             | Place names and codes to ISO3     |
| `pydeflate`              | GDP deflation for constant prices |
| `pandas`                 | Data manipulation                 |

Install with: `uv sync`

## Differences from the published report

Rebuilding the data today will not reproduce *The Great Reversal* figures exactly. The report
was built from earlier releases of each source, and this version of the pipeline fixes some
errors in the old one.

- **IDS revisions.** The World Bank revises past years with each International Debt
  Statistics release, and DFO serves the latest one. Totals for 2000-2020 match the report's
  data within 1%. Recent years differ by up to 3% (2.4% for 2023 inflows, 2.6% for 2024 debt
  service), with larger changes for single countries, such as Colombia's bond disbursements
  in 2023 ($12.4bn now, $8.8bn before).
- **TOSSD 2024 and revisions.** The report filled 2024 TOSSD with the 2020-2023 average,
  because 2024 had not been published. The pipeline now uses the published 2024 data ($27.9bn
  of TOSSD inflows, against $28.6bn imputed). The current TOSSD release also revises 2022
  upward by about $6.2bn.
- **Central African Republic and Somalia.** The recipient concordance gave them the codes
  `CALF` and `SOME` instead of `CAF` and `SOM`, so their rows carried no country name. Their
  values were counted in totals but appeared as `MISSING_NAME` in country tables. They now
  carry their names.
- **CRS release.** These figures use the CRS copy uploaded on 15 October 2026; the pipeline
  always reads the latest upload, so they will shift with the next one. For
  2000-2023, country-level DAC values match the report's data within $8m a year. For 2024
  they are 1.8% higher ($132.9bn against $130.6bn), mostly Ukraine (+$0.6bn). The
  "Bilateral, unspecified" line is larger from 2005 on, by $37-55bn a year since 2010. It has no
  recipient country, so it does not enter country or regional results.

- **Debt distress ratings.** Ratings come from the IMF list as of 30 September 2026. Five
  countries differ from the report's data: Côte d'Ivoire (Moderate to Low), Ghana and the
  Marshall Islands (High to Moderate), Yemen (Moderate to In debt distress), and the Bahamas,
  newly in the data, shown as Not Assessed.

## Data Limitations

- **TOSSD**: Pillar I, 2020-2024, rows reported only to TOSSD (rows also in the CRS come from DAC data)
- **Chinese development finance**: Based on debt service data; AidData commitment tracking captures different flows
- **Not included**: Philanthropic flows, remittances, illicit financial flows
- **Not covered**: Private capital flows (FDI, portfolio investment)

## Development

```bash
# Lint and format
uv run ruff check scripts/
uv run ruff format scripts/

# Type checking
uv run mypy scripts/

# Run all pre-commit hooks
pre-commit run --all-files
```

## Citation

```
Development Finance Observatory | ONE Data (2025). The Great Reversal.
```

## Contact

Questions or feedback? Open an issue on GitHub or contact [ONE Data](https://data.one.org).
