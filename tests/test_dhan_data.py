import pandas as pd

from dhan_data import _standard_mcx_contract_mask


def test_standard_gold_excludes_named_subproducts():
    symbols = pd.Series([
        "GOLD-31DEC2026-FUT",
        "GOLDTEN-31DEC2026-FUT",
        "GOLDGUINEA-31DEC2026-FUT",
        "GOLD_31DEC2026_FUT",
    ])

    assert _standard_mcx_contract_mask(symbols, "GOLD").tolist() == [
        True, False, False, True
    ]


def test_standard_silver_excludes_mini_and_micro_symbols():
    symbols = pd.Series([
        "SILVER-05MAR2027-FUT",
        "SILVERM-05MAR2027-FUT",
        "SILVERMIC-05MAR2027-FUT",
    ])

    assert _standard_mcx_contract_mask(symbols, "SILVER").tolist() == [
        True, False, False
    ]
