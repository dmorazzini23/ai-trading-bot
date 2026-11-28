#!/usr/bin/env python3
"""
Focused tests for critical trading bot datetime and MetaLearning fixes.
Tests the specific issues identified in the problem statement.
"""

import os
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pandas as pd


class TestDatetimeTimezoneAwareness(unittest.TestCase):
    """Test that datetime objects are timezone-aware for Alpaca API compatibility."""

    def test_ensure_datetime_returns_timezone_aware(self):
        """Test that ensure_datetime returns timezone-aware datetime objects."""
        from ai_trading.data.fetch import ensure_datetime

        # Test with naive datetime
        naive_dt = datetime(2025, 1, 1, 12, 0, 0)
        result = ensure_datetime(naive_dt)

        # After fix, this should be timezone-aware
        self.assertIsNotNone(result.tzinfo, "ensure_datetime should return timezone-aware datetime")

    def test_alpaca_api_format_compatibility(self):
        """Test that datetime format is compatible with Alpaca API RFC3339 requirements."""
        from ai_trading.data.fetch import ensure_datetime

        # Test various input formats
        test_inputs = [
            datetime.now(UTC).replace(tzinfo=None),  # AI-AGENT-REF: Fixed naive datetime by creating from UTC
            "2025-01-01 12:00:00",  # string format
            datetime.now(UTC),  # already timezone-aware
        ]

        for input_dt in test_inputs:
            with self.subTest(input_dt=input_dt):
                result = ensure_datetime(input_dt)

                # Should be timezone-aware
                self.assertIsNotNone(result.tzinfo, f"Input {input_dt} should produce timezone-aware result")

                # Should be able to format as RFC3339 for Alpaca API
                rfc3339_str = result.isoformat()
                self.assertIn("T", rfc3339_str, "Should produce valid RFC3339 format")

    def test_get_bars_datetime_parameters(self):
        """Test timezone-aware parameters through a local Alpaca-style client."""
        from ai_trading.data.fetch import get_bars

        start_dt = datetime.now(UTC)
        end_dt = start_dt + timedelta(hours=1)
        observed: dict[str, Any] = {}

        class LocalBarsClient:
            def get_bars(self, symbol, *, start, end, timeframe):
                observed.update(symbol=symbol, start=start, end=end, timeframe=timeframe)
                return pd.DataFrame({
                    "timestamp": [start], "open": [1.0], "high": [1.0],
                    "low": [1.0], "close": [1.0], "volume": [1],
                })

        result = get_bars("AAPL", "1Min", start_dt, end_dt, feed=cast(Any, LocalBarsClient()))
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(observed, {
            "symbol": "AAPL", "start": start_dt, "end": end_dt, "timeframe": "1Min"
        })
        self.assertIsNotNone(observed["start"].tzinfo)
        self.assertIsNotNone(observed["end"].tzinfo)


if __name__ == "__main__":
    unittest.main()
