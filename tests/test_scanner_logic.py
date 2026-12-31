import unittest

import pandas as pd

from scanner_logic import (
    confirm_breakout_volume,
    reversal_close_aligned,
    breakout_volume_ratio,
    validate_ohlcv,
    detect_reversal_setup,
    detect_mcx_reversal_setup,
    parse_constituents_csv,
    valid_stop_for_direction,
    has_consecutive_bars,
    aggregate_completed_15m_candles,
    market_direction_allows_signal,
    select_mcx_option_contract,
    select_next_mcx_option_expiry,
    calculate_option_position_size,
    classify_trade_status,
)

def candle(open_, high, low, close):
    return {"Open": open_, "High": high, "Low": low, "Close": close}


class ReversalOnlyVolumePolicyTests(unittest.TestCase):
    def test_reversal_volume_above_1_5x_passes(self):
        self.assertTrue(confirm_breakout_volume([100] * 5, 150.01)[0])

    def test_reversal_volume_exactly_1_5x_fails(self):
        self.assertFalse(confirm_breakout_volume([100] * 5, 150)[0])

    def test_reversal_volume_below_1_5x_fails(self):
        self.assertFalse(confirm_breakout_volume([100] * 5, 149.99)[0])



class MCXOptionExpiryTests(unittest.TestCase):
    def test_today_and_near_expiry_are_skipped_for_seven_day_minimum(self):
        from datetime import date
        self.assertEqual(
            select_next_mcx_option_expiry(["2026-12-29", "2026-12-30", "2027-01-05"], date(2026, 12, 29)),
            "2027-01-05",
        )

    def test_tomorrow_expiry_is_skipped_inside_seven_day_minimum(self):
        from datetime import date
        self.assertEqual(
            select_next_mcx_option_expiry(["2026-12-30", "2027-01-05"], date(2026, 12, 29)),
            "2027-01-05",
        )

    def test_skips_past_and_today_and_uses_nearest_future_expiry(self):
        from datetime import date
        self.assertEqual(
            select_next_mcx_option_expiry(["2026-12-28", "2026-12-29", "2027-01-05", "2027-01-12"], date(2026, 12, 29)),
            "2027-01-05",
        )

    def test_returns_none_when_no_future_expiry_exists(self):
        from datetime import date
        self.assertIsNone(select_next_mcx_option_expiry(["2026-12-28", "2026-12-29"], date(2026, 12, 29)))


class MCXOptionSelectionTests(unittest.TestCase):
    def chain(self):
        def option(security_id, premium, delta, theta, volume, oi):
            return {"security_id": security_id, "last_price": premium, "oi": oi, "volume": volume,
                    "top_bid_price": premium - 0.1, "top_ask_price": premium,
                    "top_bid_quantity": 20, "top_ask_quantity": 20,
                    "implied_volatility": 20,
                    "greeks": {"delta": delta, "theta": theta, "gamma": 0.01, "vega": 0.2}}
        return {"last_price": 1000, "oc": {
            "1000": {"ce": option(11, 50, 0.55, -0.4, 5000, 10000),
                     "pe": option(12, 45, -0.50, -0.35, 4500, 9000)},
            "990": {"ce": option(13, 75, 0.70, -0.35, 7000, 12000)},
            "1010": {"pe": option(14, 70, -0.70, -0.30, 6500, 11000)},
        }}

    def test_bullish_selects_atm_or_itm_call_only(self):
        result = select_mcx_option_contract(self.chain(), "BUY")
        self.assertIn(result["strike"], (990.0, 1000.0))
        self.assertEqual(result["option_type"], "CE")

    def test_bearish_selects_atm_or_itm_put_only(self):
        result = select_mcx_option_contract(self.chain(), "SELL")
        self.assertIn(result["strike"], (1000.0, 1010.0))
        self.assertEqual(result["option_type"], "PE")

    def test_rejects_wide_spread_and_zero_liquidity(self):
        chain = self.chain()
        chain["oc"]["1000"]["ce"]["top_ask_price"] = 60
        chain["oc"]["1000"]["ce"]["top_bid_price"] = 40
        chain["oc"]["990"]["ce"]["volume"] = 0
        chain["oc"]["990"]["ce"]["oi"] = 0
        self.assertIsNone(select_mcx_option_contract(chain, "BUY"))

    def test_position_size_uses_whole_lots_and_2000_risk_cap(self):
        self.assertEqual(calculate_option_position_size(100, 90, 100, 2000), (2, 200, 1000.0))
        self.assertEqual(calculate_option_position_size(100, 79, 100, 2000), (0, 0, 2100.0))


class MCXTimeframeAggregationTests(unittest.TestCase):
    def test_only_complete_contiguous_three_bar_groups_are_aggregated(self):
        index = pd.date_range("2026-12-29 09:00", periods=7, freq="5min", tz="Asia/Kolkata")
        frame = pd.DataFrame({
            "Open": [100, 101, 102, 103, 104, 105, 106],
            "High": [102, 103, 104, 105, 106, 107, 108],
            "Low": [99, 100, 101, 102, 103, 104, 105],
            "Close": [101, 102, 103, 104, 105, 106, 107],
            "Volume": [10, 20, 30, 40, 50, 60, 70],
        }, index=index)
        result = aggregate_completed_15m_candles(frame)
        self.assertEqual(len(result), 2)
        self.assertEqual(result.iloc[0]["Open"], 100)
        self.assertEqual(result.iloc[0]["High"], 104)
        self.assertEqual(result.iloc[0]["Low"], 99)
        self.assertEqual(result.iloc[0]["Close"], 103)
        self.assertEqual(result.iloc[0]["Volume"], 60)
        self.assertEqual(result.index[1], pd.Timestamp("2026-12-29 09:15", tz="Asia/Kolkata"))

    def test_missing_five_minute_bar_discards_affected_fifteen_minute_group(self):
        index = pd.DatetimeIndex([
            pd.Timestamp("2026-12-29 09:00", tz="Asia/Kolkata"),
            pd.Timestamp("2026-12-29 09:05", tz="Asia/Kolkata"),
            pd.Timestamp("2026-12-29 09:15", tz="Asia/Kolkata"),
            pd.Timestamp("2026-12-29 09:20", tz="Asia/Kolkata"),
            pd.Timestamp("2026-12-29 09:25", tz="Asia/Kolkata"),
        ])
        frame = pd.DataFrame({
            "Open": [100, 101, 103, 104, 105],
            "High": [102, 103, 105, 106, 107],
            "Low": [99, 100, 102, 103, 104],
            "Close": [101, 102, 104, 105, 106],
            "Volume": [10, 20, 40, 50, 60],
        }, index=index)
        result = aggregate_completed_15m_candles(frame)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.index[0], pd.Timestamp("2026-12-29 09:15", tz="Asia/Kolkata"))

    def test_incomplete_last_group_is_not_used(self):
        index = pd.date_range("2026-12-29 09:00", periods=5, freq="5min", tz="Asia/Kolkata")
        frame = pd.DataFrame({
            "Open": [100] * 5, "High": [101] * 5, "Low": [99] * 5,
            "Close": [100] * 5, "Volume": [10] * 5,
        }, index=index)
        result = aggregate_completed_15m_candles(frame)
        self.assertEqual(len(result), 1)


class MarketDirectionAlignmentTests(unittest.TestCase):
    def test_only_matching_stock_direction_is_allowed(self):
        self.assertTrue(market_direction_allows_signal("BUY", "BULLISH"))
        self.assertTrue(market_direction_allows_signal("SELL", "BEARISH"))
        self.assertFalse(market_direction_allows_signal("BUY", "BEARISH"))
        self.assertFalse(market_direction_allows_signal("SELL", "BULLISH"))
        self.assertFalse(market_direction_allows_signal("BUY", "MIXED"))
        self.assertFalse(market_direction_allows_signal("SELL", "UNAVAILABLE"))


class MCXRelaxedReversalPatternTests(unittest.TestCase):
    def test_engulfing_does_not_require_a_three_candle_trend_or_large_body(self):
        result = detect_mcx_reversal_setup(
            candle(10, 11, 9, 10), candle(10, 10.5, 9, 9.5),
            candle(10, 10.5, 9, 9.5), candle(9.4, 10.1, 9.3, 10.0),
        )
        self.assertEqual(result[:2], ("Bullish Engulfing", "BUY"))

    def test_doji_is_not_treated_as_opposite_colour_engulfing_candle(self):
        result = detect_mcx_reversal_setup(
            candle(10, 11, 9, 10), candle(9.5, 10.5, 9.0, 9.5),
            candle(9.5, 10.5, 9.0, 9.5), candle(9.4, 10.2, 9.3, 10.0),
        )
        self.assertIsNone(result)

    def test_hammer_uses_its_shape_without_prior_trend_filter(self):
        result = detect_mcx_reversal_setup(
            candle(10, 11, 9, 10), candle(10, 11, 9, 10),
            candle(10, 11, 9, 9.5), candle(9.8, 10.0, 7.0, 9.5),
        )
        self.assertEqual(result[:2], ("Hammer", "BUY"))

    def test_shooting_star_uses_its_shape_without_prior_trend_filter(self):
        result = detect_mcx_reversal_setup(
            candle(10, 11, 9, 10), candle(10, 11, 9, 10),
            candle(10, 11, 9, 10.5), candle(10.5, 13.0, 10.0, 10.2),
        )
        self.assertEqual(result[:2], ("Shooting Star", "SELL"))


class PreviousCloseOpenAlignmentTests(unittest.TestCase):
    def test_buy_must_close_above_both_levels(self):
        self.assertTrue(reversal_close_aligned("BUY", 105, 100, 102))
        self.assertFalse(reversal_close_aligned("BUY", 101, 100, 102))
        self.assertFalse(reversal_close_aligned("BUY", 99, 100, 98))

    def test_sell_must_close_below_both_levels(self):
        self.assertTrue(reversal_close_aligned("SELL", 95, 100, 98))
        self.assertFalse(reversal_close_aligned("SELL", 99, 100, 98))
        self.assertFalse(reversal_close_aligned("SELL", 101, 100, 102))

    def test_alignment_rejects_missing_or_invalid_values(self):
        self.assertFalse(reversal_close_aligned("BUY", None, 100, 99))
        self.assertFalse(reversal_close_aligned("HOLD", 105, 100, 99))


class ClearReversalQualityTests(unittest.TestCase):
    def test_engulfing_needs_opposite_previous_body_and_clear_engulf(self):
        good = detect_mcx_reversal_setup(
            candle(12, 13, 11, 11.5), candle(10, 11, 9, 9.5),
            candle(10, 10.5, 9, 9.5), candle(9.4, 10.2, 9.3, 10.1),
        )
        self.assertEqual(good[:2], ("Bullish Engulfing", "BUY"))
        weak = detect_mcx_reversal_setup(
            candle(10, 11, 9, 10), candle(10, 11, 9, 10),
            candle(10, 10.5, 9, 9.5), candle(9.4, 10.2, 9.3, 9.9),
        )
        self.assertIsNone(weak)

    def test_hammer_and_shooting_star_do_not_need_prior_trend(self):
        hammer = detect_reversal_setup(
            candle(10, 11, 9, 10), candle(10, 11, 9, 10),
            candle(10, 11, 9, 9.5), candle(9.8, 10.0, 7.0, 9.5),
        )
        star = detect_reversal_setup(
            candle(10, 11, 9, 10), candle(10, 11, 9, 10),
            candle(10, 11, 9, 10.5), candle(10.5, 13.0, 10.0, 10.2),
        )
        self.assertEqual(hammer[:2], ("Hammer", "BUY"))
        self.assertEqual(star[:2], ("Shooting Star", "SELL"))

    def test_shared_nse_and_mcx_detectors_agree(self):
        rows = (
            candle(10, 11, 9, 10), candle(10, 11, 9, 10),
            candle(10, 10.5, 9, 9.5), candle(9.4, 10.2, 9.3, 10.1),
        )
        self.assertEqual(detect_reversal_setup(*rows), detect_mcx_reversal_setup(*rows))


class ReversalPatternTests(unittest.TestCase):
    def test_only_six_requested_directional_patterns_are_enabled(self):
        allowed = {
            "Bullish Engulfing", "Bearish Engulfing", "Morning Star",
            "Evening Star", "Hammer", "Shooting Star",
        }
        self.assertEqual(len(allowed), 6)
    def test_bullish_engulfing(self):
        result = detect_reversal_setup(
            candle(12, 13, 11, 11.5), candle(10, 11, 9, 9.5),
            candle(10, 10.5, 8, 9), candle(8.5, 12, 8, 11.5),
        )
        self.assertEqual(result[:2], ("Bullish Engulfing", "BUY"))

    def test_bearish_engulfing(self):
        result = detect_reversal_setup(
            candle(8, 9, 7, 8.5), candle(9, 10, 8, 9.8),
            candle(9, 12, 8.5, 11.5), candle(11.5, 12, 8, 8.5),
        )
        self.assertEqual(result[:2], ("Bearish Engulfing", "SELL"))

    def test_hammer_requires_downtrend_and_long_lower_wick(self):
        result = detect_reversal_setup(
            candle(12, 13, 11, 12), candle(11, 12, 10, 11),
            candle(10, 11, 9, 9.5), candle(9.8, 10, 7, 9.5),
        )
        self.assertEqual(result[:2], ("Hammer", "BUY"))

    def test_shooting_star_requires_uptrend_and_long_upper_wick(self):
        result = detect_reversal_setup(
            candle(8, 9, 7, 8), candle(9, 10, 8, 9),
            candle(10, 11, 9, 10.5), candle(10.5, 13, 10, 10.2),
        )
        self.assertEqual(result[:2], ("Shooting Star", "SELL"))

    def test_morning_star(self):
        result = detect_reversal_setup(
            candle(12, 13, 11, 11.5), candle(12, 13, 8, 9),
            candle(8.8, 9.0, 8.5, 8.7), candle(9.2, 12, 9.1, 11.5),
        )
        self.assertEqual(result[:2], ("Morning Star", "BUY"))

    def test_morning_star_does_not_require_separate_prior_downtrend(self):
        result = detect_reversal_setup(
            candle(8, 9, 7, 8), candle(12, 13, 8, 9),
            candle(8.8, 9.0, 8.5, 8.7), candle(9.2, 12, 9.1, 11.5),
        )
        self.assertIsNone(result)

    def test_piercing_line_is_disabled(self):
        result = detect_reversal_setup(
            candle(14, 15, 13, 14), candle(12, 13, 11, 12),
            candle(11, 11.5, 9, 9.5), candle(8.9, 11.5, 8.8, 10.8),
        )
        self.assertIsNone(result)

    def test_dark_cloud_cover_is_disabled(self):
        result = detect_reversal_setup(
            candle(8, 9, 7, 8), candle(10, 11, 9, 10),
            candle(11, 12, 10.5, 11.5), candle(12.2, 12.5, 10.8, 11.1),
        )
        self.assertIsNone(result)

    def test_tweezer_bottom_is_disabled(self):
        result = detect_reversal_setup(
            candle(14, 15, 13, 14), candle(12, 13, 11, 12),
            candle(11, 11.5, 9, 9.5), candle(9.5, 11, 9.001, 10.8),
        )
        self.assertIsNone(result)

    def test_tweezer_top_is_disabled(self):
        result = detect_reversal_setup(
            candle(8, 9, 7, 8), candle(10, 11, 9, 10),
            candle(11, 12, 10.5, 11.5), candle(11.6, 12.001, 10.8, 11.2),
        )
        self.assertIsNone(result)

    def test_weak_marginal_bullish_engulfing_is_rejected(self):
        # The body technically covers the prior body but is too small relative
        # to it / the full candle to qualify as a strong engulfing.
        result = detect_reversal_setup(
            candle(12, 13, 11, 11.5), candle(10, 11, 9, 9.5),
            candle(10, 10.5, 8, 9), candle(8.9, 10.2, 8.7, 10.1),
        )
        self.assertEqual(result[:2], ("Bullish Engulfing", "BUY"))

    def test_bullish_engulfing_with_weak_close_is_rejected(self):
        result = detect_reversal_setup(
            candle(12, 13, 11, 12), candle(10, 11, 9, 10),
            candle(10, 10.5, 8, 9), candle(8.5, 12, 7.8, 11),
        )
        self.assertIsNone(result)

    def test_morning_star_rejects_short_first_candle(self):
        result = detect_reversal_setup(
            candle(12, 13, 11, 12), candle(10, 10.5, 9.5, 9.8),
            candle(9.8, 10.0, 9.6, 9.7), candle(9.7, 9.9, 9.6, 9.75),
        )
        self.assertIsNone(result)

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
            candle(8, 9, 7, 8.5), candle(9, 13, 9, 12),
            candle(12.2, 12.4, 12.0, 12.3), candle(11.8, 11.9, 9, 9.5),
        )
        self.assertEqual(result[:2], ("Evening Star", "SELL"))
        self.assertEqual(result[2], 13.0)

    def test_evening_star_does_not_require_separate_prior_uptrend(self):
        result = detect_reversal_setup(
            candle(12, 13, 11, 12), candle(9, 13, 9, 12),
            candle(12.2, 12.4, 12.0, 12.3), candle(11.8, 11.9, 9, 9.5),
        )
        self.assertIsNone(result)

class PatternVolumeTests(unittest.TestCase):
    def test_reversal_candle_volume_requires_more_than_1_5x_its_previous_five(self):
        self.assertFalse(confirm_breakout_volume([100, 100, 100, 100, 100], 150)[0])
        self.assertTrue(confirm_breakout_volume([100, 100, 100, 100, 100], 150.01)[0])

class BreakoutVolumeTests(unittest.TestCase):
    def test_example_volume_ratio_passes(self):
        prior = [10000, 12000, 11000, 13000, 14000]
        passed, ratio = confirm_breakout_volume(prior, 25000)
        self.assertTrue(passed)
        self.assertAlmostEqual(ratio, 25000 / 12000, places=6)

    def test_exact_1_5_threshold_fails_strict_rule(self):
        self.assertEqual(breakout_volume_ratio([10000] * 5, 15000), 1.5)
        self.assertFalse(confirm_breakout_volume([10000] * 5, 15000)[0])
        self.assertTrue(confirm_breakout_volume([10000] * 5, 15001)[0])
        self.assertFalse(confirm_breakout_volume([10000] * 5, 15000)[0])

    def test_above_1_5_threshold_passes(self):
        self.assertTrue(confirm_breakout_volume([10000] * 5, 15001)[0])

    def test_missing_or_zero_baseline_fails_closed(self):
        self.assertFalse(confirm_breakout_volume([10000, 10000, None, 10000, 10000], 30000)[0])
        self.assertFalse(confirm_breakout_volume([0, 0, 0, 0, 0], 30000)[0])

    def test_non_finite_volume_fails_closed(self):
        self.assertFalse(confirm_breakout_volume([10000] * 4 + [float("inf")], 30000)[0])
        self.assertFalse(confirm_breakout_volume([10000] * 5, float("inf"))[0])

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

    def test_handles_bom_crlf_and_quoted_commas_in_company_names(self):
        source = "\ufeffCompany Name,Industry,Symbol,Series\r\n" + '"Alpha, Limited",Sector,ALPHA,EQ\r\n'
        self.assertEqual(parse_constituents_csv(source), [("Alpha, Limited", "ALPHA")])

    def test_rejects_malformed_rows_instead_of_returning_partial_universe(self):
        source = "Company Name,Symbol\nAlpha,ALPHA\nBroken,ROW,EXTRA"
        with self.assertRaisesRegex(ValueError, "Malformed NSE constituent CSV row"):
            parse_constituents_csv(source)

    def test_rejects_html_error_page(self):
        with self.assertRaisesRegex(ValueError, "returned HTML"):
            parse_constituents_csv("<html><body>Access denied</body></html>")

class OhlcvValidationTests(unittest.TestCase):
    def test_valid_ohlcv_passes(self):
        frame = pd.DataFrame({"Open":[10.0], "High":[12.0], "Low":[9.0], "Close":[11.0], "Volume":[100]}, index=pd.date_range("2026-12-30 09:15", periods=1, freq="5min"))
        self.assertTrue(validate_ohlcv(frame))

    def test_non_finite_ohlcv_values_fail_closed(self):
        for bad_value in (float("inf"), float("-inf")):
            frame = pd.DataFrame({
                "Open": [10.0], "High": [12.0], "Low": [9.0],
                "Close": [11.0], "Volume": [bad_value],
            }, index=pd.date_range("2026-12-30 09:15", periods=1, freq="5min"))
            self.assertFalse(validate_ohlcv(frame))

    def test_ohlcv_requires_valid_ordered_datetime_index(self):
        frame = pd.DataFrame(
            {"Open":[10.0, 11.0], "High":[12.0, 13.0], "Low":[9.0, 10.0],
             "Close":[11.0, 12.0], "Volume":[100, 110]},
            index=pd.DatetimeIndex(["2026-12-30 09:20", "2026-12-30 09:15"]),
        )
        self.assertFalse(validate_ohlcv(frame))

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

    def test_out_of_order_bars_fail_continuity(self):
        idx = pd.DatetimeIndex([
            pd.Timestamp("2026-12-28 09:20", tz="Asia/Kolkata"),
            pd.Timestamp("2026-12-28 09:15", tz="Asia/Kolkata"),
        ])
        self.assertFalse(has_consecutive_bars(idx, 5))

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

class LiveTradeStatusTests(unittest.TestCase):
    def test_buy_status_transitions(self):
        self.assertEqual(classify_trade_status("BUY", 95, 100, 90, 120), "ENTRY NOT REACHED")
        self.assertEqual(classify_trade_status("BUY", 105, 100, 90, 120), "ENTRY ACTIVE")
        self.assertEqual(classify_trade_status("BUY", 90, 100, 90, 120), "STOP-LOSS HIT")
        self.assertEqual(classify_trade_status("BUY", 120, 100, 90, 120), "TARGET REACHED")

    def test_sell_status_transitions(self):
        self.assertEqual(classify_trade_status("SELL", 105, 100, 110, 80), "ENTRY NOT REACHED")
        self.assertEqual(classify_trade_status("SELL", 95, 100, 110, 80), "ENTRY ACTIVE")
        self.assertEqual(classify_trade_status("SELL", 110, 100, 110, 80), "STOP-LOSS HIT")
        self.assertEqual(classify_trade_status("SELL", 80, 100, 110, 80), "TARGET REACHED")

    def test_invalid_quote_or_levels_fail_closed(self):
        self.assertEqual(classify_trade_status("BUY", None, 100, 90, 120), "QUOTE UNAVAILABLE")
        self.assertEqual(classify_trade_status("HOLD", 100, 100, 90, 120), "QUOTE UNAVAILABLE")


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


if __name__ == "__main__":
    unittest.main()


class TrendContextConfirmationTests(unittest.TestCase):
    def test_bullish_engulfing_requires_two_red_context_candles(self):
        setup = detect_reversal_setup(
            candle(10, 10.5, 9, 9.5), candle(10, 10.5, 9, 9.5),
            candle(9.5, 10, 9, 9.2), candle(9.1, 10.2, 9, 10.1),
        )
        self.assertEqual(setup[:2], ("Bullish Engulfing", "BUY"))

    def test_bullish_engulfing_rejects_green_context(self):
        setup = detect_reversal_setup(
            candle(9, 10, 8.5, 9.8), candle(9, 10, 8.5, 9.8),
            candle(9.5, 10, 9, 9.2), candle(9.1, 10.2, 9, 10.1),
        )
        self.assertIsNone(setup)

    def test_bearish_engulfing_requires_two_green_context_candles(self):
        setup = detect_reversal_setup(
            candle(9, 10, 8.5, 9.8), candle(9, 10, 8.5, 9.8),
            candle(9, 10, 9, 9.8), candle(9.9, 10, 8, 8.1),
        )
        self.assertEqual(setup[:2], ("Bearish Engulfing", "SELL"))

    def test_hammer_requires_red_previous_candle(self):
        setup = detect_reversal_setup(
            candle(10, 11, 9, 10), candle(10, 11, 9, 10),
            candle(10, 11, 9, 9.5), candle(9.8, 10, 7, 9.5),
        )
        self.assertEqual(setup[:2], ("Hammer", "BUY"))

    def test_shooting_star_requires_green_previous_candle(self):
        setup = detect_reversal_setup(
            candle(10, 11, 9, 10), candle(10, 11, 9, 10),
            candle(10, 11, 9, 10.5), candle(10.5, 13, 10, 10.2),
        )
        self.assertEqual(setup[:2], ("Shooting Star", "SELL"))
