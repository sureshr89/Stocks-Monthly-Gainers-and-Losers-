import unittest

import pandas as pd

from scanner_logic import (
    confirm_immediate_breakout,
    confirm_pattern_volume,
    confirm_breakout_volume,
    breakout_volume_ratio,
    validate_ohlcv,
    detect_reversal_setup,
    fetch_constituent_safely,
    parse_constituents_csv,
    latest_common_timestamp,
    valid_stop_for_direction,
    has_consecutive_bars,
    classify_breadth,
    calculate_mcx_position_size,
    MCX_RUPEES_PER_POINT_PER_LOT,
)


def candle(open_, high, low, close):
    return {"Open": open_, "High": high, "Low": low, "Close": close}


class ReversalPatternTests(unittest.TestCase):
    def test_bullish_engulfing(self):
        result = detect_reversal_setup(
            candle(12, 13, 11, 12), candle(10, 11, 9, 10),
            candle(10, 10.5, 8, 9), candle(8.5, 12, 8, 11.5),
        )
        self.assertEqual(result[:2], ("Bullish Engulfing", "BUY"))

    def test_bearish_engulfing(self):
        result = detect_reversal_setup(
            candle(8, 9, 7, 8), candle(10, 11, 9, 10),
            candle(10, 12, 9.5, 11.5), candle(11.5, 12, 8, 8.5),
        )
        self.assertEqual(result[:2], ("Bearish Engulfing", "SELL"))

    def test_hammer_requires_downtrend_and_long_lower_wick(self):
        result = detect_reversal_setup(
            candle(12, 13, 11, 12), candle(11, 12, 10, 11),
            candle(10, 11, 9, 10), candle(9.8, 10, 7, 9.5),
        )
        self.assertEqual(result[:2], ("Hammer", "BUY"))

    def test_shooting_star_requires_uptrend_and_long_upper_wick(self):
        result = detect_reversal_setup(
            candle(8, 9, 7, 8), candle(9, 10, 8, 9),
            candle(10, 11, 9, 10), candle(10.5, 13, 10, 10.2),
        )
        self.assertEqual(result[:2], ("Shooting Star", "SELL"))

    def test_morning_star(self):
        result = detect_reversal_setup(
            candle(12, 13, 11, 12), candle(12, 13, 8, 9),
            candle(8.8, 9.0, 8.5, 8.7), candle(9.2, 12, 9.1, 11.5),
        )
        self.assertEqual(result[:2], ("Morning Star", "BUY"))


    def test_piercing_line(self):
        result = detect_reversal_setup(
            candle(14, 15, 13, 14), candle(12, 13, 11, 12),
            candle(11, 11.5, 9, 9.5), candle(8.9, 11.5, 8.8, 10.8),
        )
        self.assertEqual(result[:2], ("Piercing Line", "BUY"))

    def test_dark_cloud_cover(self):
        result = detect_reversal_setup(
            candle(8, 9, 7, 8), candle(10, 11, 9, 10),
            candle(11, 12, 10.5, 11.5), candle(12.2, 12.5, 10.8, 11.1),
        )
        self.assertEqual(result[:2], ("Dark Cloud Cover", "SELL"))

    def test_tweezer_bottom(self):
        result = detect_reversal_setup(
            candle(14, 15, 13, 14), candle(12, 13, 11, 12),
            candle(11, 11.5, 9, 9.5), candle(9.5, 11, 9.001, 10.8),
        )
        self.assertEqual(result[:2], ("Tweezer Bottom", "BUY"))

    def test_tweezer_top(self):
        result = detect_reversal_setup(
            candle(8, 9, 7, 8), candle(10, 11, 9, 10),
            candle(11, 12, 10.5, 11.5), candle(11.6, 12.001, 10.8, 11.2),
        )
        self.assertEqual(result[:2], ("Tweezer Top", "SELL"))

    def test_engulfing_requires_prior_trend_and_body_engulf(self):
        no_trend = detect_reversal_setup(
            candle(8, 9, 7, 8), candle(10, 11, 9, 10),
            candle(9, 10, 8, 9), candle(9.5, 10, 7.5, 8),
        )
        self.assertIsNone(no_trend)
        not_engulfing = detect_reversal_setup(
            candle(8, 9, 7, 8), candle(10, 11, 9, 10),
            candle(10, 12, 9.5, 11.5), candle(11.6, 11.8, 10.5, 11),
        )
        self.assertIsNone(not_engulfing)

    def test_evening_star(self):
        result = detect_reversal_setup(
            candle(8, 9, 7, 8), candle(9, 13, 9, 12),
            candle(12.2, 12.4, 12.0, 12.3), candle(11.8, 11.9, 9, 9.5),
        )
        self.assertEqual(result[:2], ("Evening Star", "SELL"))
        self.assertEqual(result[2], 13.0)



class MCXPositionSizingTests(unittest.TestCase):
    def test_one_lot_fits_within_two_thousand(self):
        result = calculate_mcx_position_size(5500, 5490, 10)
        self.assertEqual(result["lots"], 20)
        self.assertEqual(result["risk_per_lot"], 100)
        self.assertEqual(result["planned_risk"], 2000)

    def test_one_lot_over_budget_reports_zero_lots_without_blocking_signal(self):
        result = calculate_mcx_position_size(5500, 5490, 250)
        self.assertEqual(result["lots"], 0)
        self.assertEqual(result["planned_risk"], 0)
        self.assertEqual(result["risk_per_lot"], 2500)

    def test_one_lot_over_budget_is_blocked(self):
        result = calculate_mcx_position_size(5500, 5490, 250)
        self.assertEqual(result["lots"], 0)
        self.assertEqual(result["planned_risk"], 0)
        self.assertEqual(result["risk_per_lot"], 2500)

    def test_fractional_lots_are_never_returned(self):
        result = calculate_mcx_position_size(100, 97, 100)
        self.assertEqual(result["lots"], 6)
        self.assertEqual(result["planned_risk"], 1800)

    def test_invalid_inputs_fail_closed(self):
        for entry, stop, multiplier in [(100, 100, 1), (100, 90, 0), (float("nan"), 90, 1)]:
            self.assertEqual(calculate_mcx_position_size(entry, stop, multiplier)["lots"], 0)

    def test_contract_multipliers_cover_all_scanned_mcx_instruments(self):
        self.assertEqual(set(MCX_RUPEES_PER_POINT_PER_LOT), {
            "Crude Oil", "Crude Oil Mini", "Gold", "Gold Mini", "Silver",
            "Silver Mini", "Silver Micro", "Natural Gas", "Natural Gas Mini",
        })


class PatternVolumeTests(unittest.TestCase):
    def test_two_candle_pattern_uses_reversal_candle_volume(self):
        self.assertTrue(confirm_pattern_volume({}, {"Volume": 100}, {"Volume": 150}, "Bullish Engulfing"))
        self.assertFalse(confirm_pattern_volume({}, {"Volume": 150}, {"Volume": 100}, "Hammer"))

    def test_star_uses_third_vs_middle_candle_volume(self):
        self.assertTrue(confirm_pattern_volume({}, {"Volume": 100}, {"Volume": 120}, "Morning Star"))
        self.assertFalse(confirm_pattern_volume({}, {"Volume": 120}, {"Volume": 100}, "Evening Star"))

    def test_missing_pattern_volume_fails_closed(self):
        self.assertFalse(confirm_pattern_volume({}, {"Volume": None}, {"Volume": 100}, "Tweezer Bottom"))


class BreakoutTests(unittest.TestCase):
    def test_buy_requires_strict_close_above_pattern_high(self):
        self.assertTrue(confirm_immediate_breakout("BUY", 101.01, 101, 95))
        self.assertFalse(confirm_immediate_breakout("BUY", 101, 101, 95))

    def test_sell_requires_strict_close_below_pattern_low(self):
        self.assertTrue(confirm_immediate_breakout("SELL", 94.99, 101, 95))
        self.assertFalse(confirm_immediate_breakout("SELL", 95, 101, 95))

    def test_unknown_direction_never_confirms(self):
        self.assertFalse(confirm_immediate_breakout("HOLD", 110, 100, 90))


class BreakoutVolumeTests(unittest.TestCase):
    def test_example_volume_ratio_passes(self):
        prior = [10000, 12000, 11000, 13000, 14000]
        passed, ratio = confirm_breakout_volume(prior, 25000)
        self.assertTrue(passed)
        self.assertAlmostEqual(ratio, 25000 / 12000, places=6)

    def test_exact_1_75_threshold_passes(self):
        self.assertEqual(breakout_volume_ratio([10000] * 5, 17500), 1.75)
        self.assertTrue(confirm_breakout_volume([10000] * 5, 17500)[0])

    def test_below_1_75_threshold_fails(self):
        self.assertFalse(confirm_breakout_volume([10000] * 5, 17499)[0])

    def test_missing_or_zero_baseline_fails_closed(self):
        self.assertFalse(confirm_breakout_volume([10000, 10000, None, 10000, 10000], 30000)[0])
        self.assertFalse(confirm_breakout_volume([0, 0, 0, 0, 0], 30000)[0])

    def test_non_finite_volume_fails_closed(self):
        self.assertFalse(confirm_breakout_volume([10000] * 4 + [float("inf")], 30000)[0])
        self.assertFalse(confirm_breakout_volume([10000] * 5, float("inf"))[0])


class ConstituentFailureTests(unittest.TestCase):
    def test_history_exception_is_isolated_as_missing_data(self):
        result = fetch_constituent_safely(
            ("Example", "EXAMPLE"), lambda symbol: 100.0,
            lambda symbol: (_ for _ in ()).throw(RuntimeError("provider down")),
            pd.DataFrame,
        )
        self.assertEqual(result[0], "EXAMPLE")
        self.assertEqual(result[1], 100.0)
        self.assertTrue(result[2].empty)

    def test_previous_close_exception_does_not_prevent_history_fetch(self):
        result = fetch_constituent_safely(
            ("Example", "EXAMPLE"),
            lambda symbol: (_ for _ in ()).throw(RuntimeError("provider down")),
            lambda symbol: pd.DataFrame({"Close": [101.0]}),
            pd.DataFrame,
        )
        self.assertIsNone(result[1])
        self.assertEqual(float(result[2]["Close"].iloc[0]), 101.0)


class ConstituentCsvTests(unittest.TestCase):
    def test_parse_official_style_csv(self):
        rows = ["Company Name,Industry,Symbol,Series"]
        rows.extend(f"Company {i},Sector,STOCK{i},EQ" for i in range(1, 51))
        parsed = parse_constituents_csv("\n".join(rows))
        self.assertEqual(len(parsed), 50)
        self.assertEqual(parsed[0], ("Company 1", "STOCK1"))

    def test_duplicate_symbols_are_deduplicated(self):
        parsed = parse_constituents_csv("Company Name,Symbol\nAlpha,ALPHA\nDuplicate,ALPHA")
        self.assertEqual(parsed, [("Alpha", "ALPHA")])

    def test_missing_columns_fails_closed(self):
        with self.assertRaises(ValueError):
            parse_constituents_csv("Name,Ticker\nAlpha,ALPHA")


class BreadthTimestampTests(unittest.TestCase):
    def test_uses_latest_timestamp_shared_by_every_constituent(self):
        t1 = pd.Timestamp("2026-12-28 10:00", tz="Asia/Kolkata")
        t2 = pd.Timestamp("2026-12-28 10:05", tz="Asia/Kolkata")
        t3 = pd.Timestamp("2026-12-28 10:10", tz="Asia/Kolkata")
        frames = [
            pd.DataFrame({"Close": [100, 101]}, index=[t1, t2]),
            pd.DataFrame({"Close": [200, 201]}, index=[t1, t3]),
            pd.DataFrame({"Close": [300, 301, 302]}, index=[t1, t2, t3]),
        ]
        self.assertEqual(latest_common_timestamp(frames), t1)

    def test_no_common_timestamp_returns_none(self):
        t1 = pd.Timestamp("2026-12-28 10:00", tz="Asia/Kolkata")
        t2 = pd.Timestamp("2026-12-28 10:05", tz="Asia/Kolkata")
        frames = [pd.DataFrame({"Close": [100]}, index=[t1]), pd.DataFrame({"Close": [200]}, index=[t2])]
        self.assertIsNone(latest_common_timestamp(frames))

    def test_empty_constituent_blocks_common_timestamp(self):
        t1 = pd.Timestamp("2026-12-28 10:00", tz="Asia/Kolkata")
        frames = [pd.DataFrame({"Close": [100]}, index=[t1]), pd.DataFrame()]
        self.assertIsNone(latest_common_timestamp(frames))



class OhlcvValidationTests(unittest.TestCase):
    def test_valid_ohlcv_passes(self):
        frame = pd.DataFrame({"Open":[10.0], "High":[12.0], "Low":[9.0], "Close":[11.0], "Volume":[100]})
        self.assertTrue(validate_ohlcv(frame))

    def test_invalid_ohlc_and_negative_volume_fail(self):
        bad = pd.DataFrame({"Open":[10.0], "High":[8.0], "Low":[9.0], "Close":[10.0], "Volume":[100]})
        negative = pd.DataFrame({"Open":[10.0], "High":[12.0], "Low":[9.0], "Close":[11.0], "Volume":[-1]})
        self.assertFalse(validate_ohlcv(bad))
        self.assertFalse(validate_ohlcv(negative))


class StopDirectionTests(unittest.TestCase):
    def test_long_stop_must_be_below_entry(self):
        self.assertTrue(valid_stop_for_direction("BUY", 100, 99))
        self.assertFalse(valid_stop_for_direction("BUY", 100, 100))
        self.assertFalse(valid_stop_for_direction("BUY", 100, 101))

    def test_short_stop_must_be_above_entry(self):
        self.assertTrue(valid_stop_for_direction("SELL", 100, 101))
        self.assertFalse(valid_stop_for_direction("SELL", 100, 100))
        self.assertFalse(valid_stop_for_direction("SELL", 100, 99))

    def test_unknown_direction_is_rejected(self):
        self.assertFalse(valid_stop_for_direction("HOLD", 100, 90))



class ScannerSafetyTests(unittest.TestCase):
    def test_consecutive_five_minute_bars_pass(self):
        idx = pd.date_range("2026-12-28 09:15", periods=6, freq="5min", tz="Asia/Kolkata")
        self.assertTrue(has_consecutive_bars(idx, 5))

    def test_missing_bar_fails_continuity(self):
        idx = pd.DatetimeIndex([
            pd.Timestamp("2026-12-28 09:15", tz="Asia/Kolkata"),
            pd.Timestamp("2026-12-28 09:20", tz="Asia/Kolkata"),
            pd.Timestamp("2026-12-28 09:30", tz="Asia/Kolkata"),
        ])
        self.assertFalse(has_consecutive_bars(idx, 5))

    def test_duplicate_timestamps_fail_continuity(self):
        ts = pd.Timestamp("2026-12-28 09:15", tz="Asia/Kolkata")
        self.assertFalse(has_consecutive_bars(pd.DatetimeIndex([ts, ts]), 5))

    def test_breadth_requires_minimum_directional_participation(self):
        direction, _ = classify_breadth(1, 0, 49)
        self.assertEqual(direction, "MIXED / SIDEWAYS")

    def test_breadth_requires_material_ratio(self):
        direction, _ = classify_breadth(18, 17, 15)
        self.assertEqual(direction, "MIXED / SIDEWAYS")

    def test_broad_bullish_and_bearish_breadth(self):
        self.assertEqual(classify_breadth(32, 10, 8)[0], "BULLISH")
        self.assertEqual(classify_breadth(10, 32, 8)[0], "BEARISH")


class IndexDirectionTests(unittest.TestCase):
    def test_bullish_requires_ltp_above_open_and_previous_close(self):
        from scanner_logic import classify_index_direction
        self.assertEqual(classify_index_direction(102, 100, 101), "BULLISH")

    def test_bearish_requires_ltp_below_open_and_previous_close(self):
        from scanner_logic import classify_index_direction
        self.assertEqual(classify_index_direction(98, 100, 99), "BEARISH")

    def test_mixed_when_comparisons_disagree_or_equal(self):
        from scanner_logic import classify_index_direction
        self.assertEqual(classify_index_direction(100, 99, 101), "MIXED")
        self.assertEqual(classify_index_direction(100, 100, 99), "MIXED")

    def test_missing_or_invalid_quote_is_unavailable(self):
        from scanner_logic import classify_index_direction
        self.assertEqual(classify_index_direction(None, 100, 99), "UNAVAILABLE")
        self.assertEqual(classify_index_direction(100, 0, 99), "UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()


class IndexOhlcValidationTests(unittest.TestCase):
    def test_valid_ohlc_without_volume(self):
        frame = pd.DataFrame(
            [{"Open": 100, "High": 103, "Low": 99, "Close": 102}],
            index=pd.DatetimeIndex(["2026-12-29 09:15:00+05:30"]),
        )
        from scanner_logic import validate_ohlc
        self.assertTrue(validate_ohlc(frame))

    def test_invalid_ohlc_without_volume(self):
        frame = pd.DataFrame(
            [{"Open": 100, "High": 98, "Low": 99, "Close": 102}],
            index=pd.DatetimeIndex(["2026-12-29 09:15:00+05:30"]),
        )
        from scanner_logic import validate_ohlc
        self.assertFalse(validate_ohlc(frame))
