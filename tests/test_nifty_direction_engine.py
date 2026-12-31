import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from nifty_direction_engine import (
    evaluate_nifty_direction,
    make_option_chain_snapshot,
)

IST = ZoneInfo("Asia/Kolkata")


def candles(start, count, base, step, volume=1000, oi_start=None):
    index = pd.date_range(start=start, periods=count, freq="1min", tz=IST)
    close = [base + i * step for i in range(count)]
    frame = pd.DataFrame({
        "Open": [v - 0.5 for v in close],
        "High": [v + 1.0 for v in close],
        "Low": [v - 1.0 for v in close],
        "Close": close,
        "Volume": [volume] * count,
    }, index=index)
    if oi_start is not None:
        frame["OI"] = [oi_start + i * 100 for i in range(count)]
    return frame


def chain(underlying, call_oi, put_oi, call_premium, put_premium, volume):
    oc = {}
    for strike in (underlying - 100, underlying - 50, underlying, underlying + 50, underlying + 100):
        oc[str(strike)] = {
            "ce": {"oi": call_oi, "volume": volume, "last_price": call_premium},
            "pe": {"oi": put_oi, "volume": volume, "last_price": put_premium},
        }
    return {"last_price": underlying, "oc": oc}


class NiftyDirectionalEngineTests(unittest.TestCase):
    def test_first_chain_snapshot_does_not_force_direction(self):
        now = datetime(2026, 12, 31, 9, 25, tzinfo=IST)
        start = datetime(2026, 12, 31, 9, 15, tzinfo=IST)
        spot = candles(start, 10, 25100, 3, volume=0)
        futures = candles(start, 10, 25110, 3, volume=1000, oi_start=100000)
        current = chain(25130, 10000, 10000, 100, 100, 1000)
        result = evaluate_nifty_direction(
            spot, futures, current, None, previous_close=25050, now=now
        )
        self.assertEqual(result["Signal"], "NO TRADE")
        self.assertIn("two comparable option-chain snapshots", result["Option Flow"])

    def test_confirmed_bullish_flow_can_generate_buy(self):
        now = datetime(2026, 12, 31, 9, 25, tzinfo=IST)
        start = datetime(2026, 12, 31, 9, 15, tzinfo=IST)
        spot = candles(start, 10, 25100, 3, volume=0)
        futures = candles(start, 10, 25110, 3, volume=2500, oi_start=100000)
        previous_spot = candles(datetime(2026, 12, 30, 15, 0, tzinfo=IST), 30, 25000, 1, volume=0)
        spot = pd.concat([previous_spot, spot])
        futures = candles(start, 10, 25110, 3, volume=1000, oi_start=100000)
        futures.iloc[-1, futures.columns.get_loc("Volume")] = 3000
        previous = chain(25130, 10000, 10000, 100, 100, 1000)
        current = chain(25130, 9000, 11000, 112, 88, 1400)
        previous_snapshot = make_option_chain_snapshot(previous)
        result = evaluate_nifty_direction(
            spot, futures, current, previous_snapshot,
            previous_close=25050, now=now
        )
        self.assertEqual(result["Signal"], "BUY")
        self.assertIsNotNone(result["Target 1"])
        self.assertGreater(result["Target 3"], result["Target 2"])
        self.assertGreaterEqual(result["Bullish Score"], 70)

    def test_snapshot_contains_oi_volume_and_premium(self):
        snap = make_option_chain_snapshot(chain(25000, 1000, 2000, 100, 120, 500))
        self.assertIn("25000.0", snap["strikes"])
        self.assertEqual(snap["strikes"]["25000.0"]["ce"]["oi"], 1000)
        self.assertEqual(snap["strikes"]["25000.0"]["pe"]["volume"], 500)


if __name__ == "__main__":
    unittest.main()
