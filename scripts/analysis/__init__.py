from scripts.tools import (
    get_dac_only_codes,
    get_tossd_not_ids_codes,
    get_tossd_only_codes,
)

DAC_ONLY = get_dac_only_codes()
TOSSD_ONLY = get_tossd_only_codes()
TOSSD_NOT_IDS = get_tossd_not_ids_codes()
DAC_GRANTS = ["ODA Grants", "Equity Investment"]
TOSSD_GRANTS = [
    "Standard grant",
    "Guarantees/insurance",
    "Direct provider spending",
    "Shares in collective investment vehicles",
    "Reimbursable grant",
]
