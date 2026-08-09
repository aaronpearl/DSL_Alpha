"""SIC -> GICS sector mapping.

Approximate by construction. SIC is a coarse, dated taxonomy and does not map
cleanly onto GICS; this table resolves to the 11 GICS *sectors* only, never to
sub-industries. Rows derived through this mapping are tagged `edgar_sic` so
downstream code can treat them as lower-confidence than `wikipedia_gics`.

Four-digit overrides are applied before two-digit major groups, and exist for the
cases where the major group is actively misleading (pharma inside Chemicals,
computers inside Industrial Machinery, REITs inside Finance, and so on).
"""

GICS_SECTORS = frozenset(
    {
        "Communication Services",
        "Consumer Discretionary",
        "Consumer Staples",
        "Energy",
        "Financials",
        "Health Care",
        "Industrials",
        "Information Technology",
        "Materials",
        "Real Estate",
        "Utilities",
    }
)

# Exact 4-digit SIC -> sector, applied first.
SIC4 = {
    "2833": "Health Care",
    "2834": "Health Care",
    "2835": "Health Care",
    "2836": "Health Care",
    "8731": "Health Care",
    "3571": "Information Technology",
    "3572": "Information Technology",
    "3575": "Information Technology",
    "3576": "Information Technology",
    "3577": "Information Technology",
    "3578": "Information Technology",
    "3579": "Information Technology",
    "3841": "Health Care",
    "3842": "Health Care",
    "3843": "Health Care",
    "3844": "Health Care",
    "3845": "Health Care",
    "3851": "Health Care",
    "3711": "Consumer Discretionary",
    "3713": "Consumer Discretionary",
    "3714": "Consumer Discretionary",
    "3715": "Consumer Discretionary",
    "3716": "Consumer Discretionary",
    "3751": "Consumer Discretionary",
    "3826": "Health Care",
    "3827": "Health Care",
    "3829": "Health Care",
    "6798": "Real Estate",
    "5912": "Consumer Staples",
    "2911": "Energy",
    "7381": "Industrials",
    "7382": "Industrials",
    "7389": "Industrials",
}

# 2-digit SIC major group -> sector.
SIC2 = {
    "01": "Consumer Staples",
    "02": "Consumer Staples",
    "07": "Consumer Staples",
    "08": "Materials",
    "09": "Consumer Staples",
    "10": "Materials",
    "12": "Materials",
    "13": "Energy",
    "14": "Materials",
    "15": "Industrials",
    "16": "Industrials",
    "17": "Industrials",
    "20": "Consumer Staples",
    "21": "Consumer Staples",
    "22": "Consumer Discretionary",
    "23": "Consumer Discretionary",
    "24": "Materials",
    "25": "Consumer Discretionary",
    "26": "Materials",
    "27": "Communication Services",
    "28": "Materials",
    "29": "Energy",
    "30": "Materials",
    "31": "Consumer Discretionary",
    "32": "Materials",
    "33": "Materials",
    "34": "Industrials",
    "35": "Industrials",
    "36": "Information Technology",
    "37": "Industrials",
    "38": "Information Technology",
    "39": "Consumer Discretionary",
    "40": "Industrials",
    "41": "Industrials",
    "42": "Industrials",
    "44": "Industrials",
    "45": "Industrials",
    "46": "Energy",
    "47": "Industrials",
    "48": "Communication Services",
    "49": "Utilities",
    "50": "Industrials",
    "51": "Consumer Staples",
    "52": "Consumer Discretionary",
    "53": "Consumer Discretionary",
    "54": "Consumer Staples",
    "55": "Consumer Discretionary",
    "56": "Consumer Discretionary",
    "57": "Consumer Discretionary",
    "58": "Consumer Discretionary",
    "59": "Consumer Discretionary",
    "60": "Financials",
    "61": "Financials",
    "62": "Financials",
    "63": "Financials",
    "64": "Financials",
    "65": "Real Estate",
    "67": "Financials",
    "70": "Consumer Discretionary",
    "72": "Consumer Discretionary",
    "73": "Information Technology",
    "75": "Consumer Discretionary",
    "78": "Communication Services",
    "79": "Communication Services",
    "80": "Health Care",
    "82": "Consumer Discretionary",
    "83": "Health Care",
    "87": "Industrials",
    "89": "Industrials",
}


def sic_to_sector(sic: str | int | None) -> str | None:
    """Map a SIC code to a GICS sector, or None if unmappable."""
    if sic is None:
        return None
    code = str(sic).strip()
    if not code.isdigit():
        return None
    code = code.zfill(4)
    return SIC4.get(code) or SIC2.get(code[:2])
