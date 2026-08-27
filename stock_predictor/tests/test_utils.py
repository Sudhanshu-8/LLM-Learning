"""Tests for NSE symbol validation."""

from __future__ import annotations

import unittest

from app.config import NIFTY_50_SYMBOLS, NSE_STOCK_CATALOG
from app.utils import normalize_symbol


class SymbolValidationTests(unittest.TestCase):
    """Verify safe NSE symbol normalization."""

    def test_ns_suffix_is_added(self) -> None:
        self.assertEqual("RELIANCE.NS", normalize_symbol(" reliance "))

    def test_existing_ns_symbol_is_preserved(self) -> None:
        self.assertEqual("M&M.NS", normalize_symbol("m&m.ns"))

    def test_non_nse_and_invalid_symbols_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_symbol("RELIANCE.BO")
        with self.assertRaises(ValueError):
            normalize_symbol("../RELIANCE.NS")

    def test_stock_catalog_contains_unique_valid_symbols(self) -> None:
        symbols = [symbol for symbol, _ in NSE_STOCK_CATALOG]
        self.assertGreaterEqual(len(symbols), 50)
        self.assertEqual(len(symbols), len(set(symbols)))
        self.assertTrue(
            all(normalize_symbol(symbol) == symbol for symbol in symbols)
        )

    def test_nifty_50_has_exactly_50_catalog_symbols(self) -> None:
        catalog_symbols = {
            symbol for symbol, _ in NSE_STOCK_CATALOG
        }
        self.assertEqual(50, len(NIFTY_50_SYMBOLS))
        self.assertEqual(50, len(set(NIFTY_50_SYMBOLS)))
        self.assertTrue(set(NIFTY_50_SYMBOLS).issubset(catalog_symbols))


if __name__ == "__main__":
    unittest.main()
