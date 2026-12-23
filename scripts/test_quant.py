#!/usr/bin/env python3
"""Unit tests for Stage 1 trendline scanner & Stage 2 sizing/charges/safety logic."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import trendline_scanner as ts
import update_signals as us


def _make_sample_df(start_price: float = 150.0, days: int = 400) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=days, freq="B")
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0008, 0.015, size=days)
    close = start_price * np.cumprod(1.0 + returns)
    high = close * (1.0 + rng.uniform(0.004, 0.02, size=days))
    low = close * (1.0 - rng.uniform(0.004, 0.02, size=days))
    open_ = close * (1.0 + rng.uniform(-0.008, 0.008, size=days))
    vol = rng.integers(300_000, 1_500_000, size=days)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=dates,
    )


class TestTrendlineScannerV2(unittest.TestCase):
    def test_nifty100_json_exists_and_valid(self) -> None:
        items = ts.load_nifty100_universe(ts.DEFAULT_NIFTY100_PATH)
        self.assertGreaterEqual(len(items), 95)
        self.assertTrue(all(x["ticker"].endswith(".NS") for x in items))

    def test_zerodha_vs_upstox_charges(self) -> None:
        buys = [(50, 100.0)]
        sells = [(50, 110.0)]
        z = ts.calculate_delivery_charges(buys, sells, "Zerodha", sell_days=1)
        u = ts.calculate_delivery_charges(buys, sells, "Upstox", sell_days=1)
        self.assertEqual(z["brokerage"], 0.0)
        self.assertEqual(z["dp_charge"], 15.34)
        self.assertEqual(u["brokerage"], 40.0)
        self.assertEqual(u["dp_charge"], 23.60)
        self.assertGreater(u["total_charges"], z["total_charges"])

    def test_position_sizing_never_exceeds_capital_or_risk(self) -> None:
        df = _make_sample_df(start_price=180.0)
        ind = ts.compute_indicators(df)
        tl = ts.detect_multitimeframe_trendlines(df)
        ev = ts.detect_setup_events(df, ind, tl)
        levels = ts.compute_trade_levels(ind, tl, ev)

        for broker in ("Zerodha", "Upstox"):
            sizing = ts.compute_position_sizing(levels, capital_inr=10000.0, max_net_risk_inr=500.0, broker=broker)
            for key in ("two_tranche", "single_shot_dip", "pure_breakout"):
                self.assertLessEqual(sizing[key]["capital_deployed"], 10000.0)
                self.assertLessEqual(sizing[key]["worst_case_net_loss"], 500.0)

    def test_gtt_trigger_limit_and_tick_alignment(self) -> None:
        levels = {
            "sl_1": 141.35,
            "sl_2": 146.50,
            "entry_1": 148.00,
            "entry_2": 154.25,
            "target_1": 162.80,
            "target_2": 170.45,
        }
        sizing = ts.compute_position_sizing(levels, capital_inr=10000.0, max_net_risk_inr=500.0, broker="Zerodha")
        gtt = ts.compute_gtt_orders(levels, sizing)
        self.assertGreater(gtt["entry_1"]["limit"], gtt["entry_1"]["trigger"])
        self.assertGreater(gtt["entry_2"]["limit"], gtt["entry_2"]["trigger"])
        self.assertLess(gtt["sl_1"]["limit"], gtt["sl_1"]["trigger"])
        self.assertLess(gtt["final_oco_sell"]["target_limit"], gtt["final_oco_sell"]["target_trigger"])
        self.assertLess(gtt["final_oco_sell"]["sl_limit"], gtt["final_oco_sell"]["sl_trigger"])

    def test_multitimeframe_trendlines_and_breakout_detection(self) -> None:
        # Construct deterministic 400-day uptrend with resistance ceiling at 200 and breakout on final day
        dates = pd.date_range("2025-01-01", periods=400, freq="B")
        base = np.linspace(140.0, 196.0, 400)
        # Create clear swing peaks touching 200 without exceeding it until final bar
        high = base + 2.0
        low = base - 2.5
        open_ = base - 0.5
        close = base + 0.3
        for idx in (100, 220, 340, 370):
            high[idx] = 200.0
            close[idx] = 198.5
            open_[idx] = 197.0
        vol = np.full(400, 500_000.0)
        # Breakout bar on day 399
        open_[-1] = 199.0
        close[-1] = 202.0
        high[-1] = 203.0
        low[-1] = 198.5
        vol[-1] = 900_000.0  # 1.8x 20D avg

        df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)
        ind = ts.compute_indicators(df)
        tl = ts.detect_multitimeframe_trendlines(df)
        events = ts.detect_setup_events(df, ind, tl)
        self.assertTrue(any(v is not None for v in tl.values()))
        self.assertTrue(any(e["setup_type"] == "BREAKOUT" for e in events))

    def test_yahoo_error_does_not_overwrite_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_path = tmp_dir / "config.json"
            n100_path = tmp_dir / "nifty100.json"
            out_path = tmp_dir / "swing_plan.json"
            charts_dir = tmp_dir / "charts"

            cfg_path.write_text(
                json.dumps({"capital_inr": 10000, "max_net_risk_inr": 500, "broker": "Zerodha"}),
                encoding="utf-8",
            )
            n100_path.write_text(
                json.dumps([{"ticker": "MOTHERSON.NS", "symbol": "MOTHERSON", "name": "Motherson", "industry": "Auto"}]),
                encoding="utf-8",
            )
            sentinel = '{"preserved": true}'
            out_path.write_text(sentinel, encoding="utf-8")

            with patch.object(ts, "fetch_bulk_ohlcv", side_effect=ts.YahooFinanceFetchError("Network down")):
                with self.assertRaises(ts.YahooFinanceFetchError):
                    us.run_pipeline(
                        config_path=cfg_path,
                        nifty100_path=n100_path,
                        output_path=out_path,
                        charts_dir=charts_dir,
                        skip_ai=True,
                    )

            self.assertEqual(out_path.read_text(encoding="utf-8"), sentinel)

    def test_history_snapshot_and_index_ordering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hist_dir = Path(tmp) / "history"
            base_payload = {
                "meta": {
                    "generated_at_ist": "11 Dec 2026, 04:15 PM IST",
                    "scan_summary": {
                        "summary_text": "Scanned 100 stocks → 6 Shortlisted → 2 READY NOW",
                        "ready_now_count": 2,
                        "shortlisted_count": 6,
                    },
                },
                "stocks": [
                    {"symbol": "INDIGO", "ai_analysis": {"verdict": "READY NOW"}},
                    {"symbol": "INFY", "ai_analysis": {"verdict": "WAIT FOR BREAKOUT"}},
                ],
            }
            us._write_history_snapshot(hist_dir, "2026-12-10", base_payload)
            us._write_history_snapshot(hist_dir, "2026-12-11", base_payload)
            # Re-writing same date must deduplicate
            us._write_history_snapshot(hist_dir, "2026-12-11", base_payload)

            self.assertTrue((hist_dir / "2026-12-10.json").is_file())
            self.assertTrue((hist_dir / "2026-12-11.json").is_file())
            idx = json.loads((hist_dir / "index.json").read_text(encoding="utf-8"))
            self.assertEqual([d["date"] for d in idx["dates"]], ["2026-12-11", "2026-12-10"])
            self.assertEqual(idx["dates"][0]["ready_symbols"], ["INDIGO"])

    def test_fallback_audit_includes_verdict_reason(self) -> None:
        df = _make_sample_df(start_price=150.0)
        ind = ts.compute_indicators(df)
        cand = {
            "symbol": "TEST",
            "indicators": ind,
            "levels": {"entry_1": 148.0, "entry_2": 154.0, "sl_1": 142.0, "target_2": 170.0},
            "primary_setup": "RETEST",
            "best_rr": 3.2,
        }
        audit = us._fallback_visual_audit(cand, "unit-test")
        self.assertTrue(audit["verdict_reason"])
        self.assertIn("READY NOW", audit["verdict_reason"])

    def test_no_right_edge_pivot_repainting(self) -> None:
        # Synthetic daily series with gentle wave peaks at bars 40 & 120, plus a sharp spike on final bar 199
        dates = pd.date_range("2025-06-01", periods=200, freq="B")
        base = 100.0 + 2.0 * np.sin(np.linspace(0, 8, 200))
        close = base.copy()
        high = base + 0.8
        low = base - 0.8
        open_ = base - 0.2
        for p_idx in (40, 120):
            high[p_idx] = 110.0
            close[p_idx] = 108.0
            open_[p_idx] = 106.0
        # Final bar spikes much higher, which naive argrelextrema would pick at right edge
        high[-1] = 118.0
        close[-1] = 114.0
        open_[-1] = 110.0
        df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": np.full(200, 500_000.0)}, index=dates)

        line = ts._fit_best_trendline(
            df,
            timeframe="Daily",
            kind="resistance",
            color="blue",
            order=5,
            grace_bars=15,
            today_ts=dates[-1],
            last_close=float(close[-1]),
            max_pivots=12,
        )
        self.assertIsNotNone(line)
        final_date_str = dates[-1].strftime("%Y-%m-%d")
        self.assertNotEqual(line["x2_date"], final_date_str)
        self.assertNotEqual(line["x1_date"], final_date_str)
        # Confirmed interior bars strictly before (len - 1 - 5) must be chosen
        self.assertLessEqual(line["x2_date"], dates[199 - 5].strftime("%Y-%m-%d"))

    def test_closed_bar_resampling_and_forward_projection(self) -> None:
        ist = ZoneInfo("Asia/Kolkata")
        # Build ~18 months ending on Tuesday 2026-12-15 (mid-week AND mid-month!)
        dates = pd.date_range("2025-07-01", "2026-12-15", freq="B")
        n = len(dates)
        base = np.linspace(100.0, 150.0, n)
        df = pd.DataFrame(
            {
                "Open": base - 0.5,
                "High": base + 1.5,
                "Low": base - 1.5,
                "Close": base,
                "Volume": np.full(n, 400_000.0),
            },
            index=dates,
        )

        # Mid-day before 15:35 IST -> daily drops 2026-12-15
        closed_midday = ts.drop_incomplete_daily_candle(df, now_ist=datetime(2026, 12, 15, 11, 30, tzinfo=ist), include_live=False)
        self.assertEqual(closed_midday.index[-1].strftime("%Y-%m-%d"), "2026-12-14")

        # Post-close 16:15 IST on Tuesday 2026-12-15 -> daily keeps 2026-12-15, Weekly drops 2026-12-18, Monthly drops 2026-12-31
        now_eod = datetime(2026, 12, 15, 16, 15, tzinfo=ist)
        df_w, df_m = ts.resample_timeframes(df, now_ist=now_eod, include_live=False)
        self.assertLessEqual(df_w.index[-1].strftime("%Y-%m-%d"), "2026-12-11")
        self.assertLessEqual(df_m.index[-1].strftime("%Y-%m-%d"), "2026-11-30")

        # Trendlines fit on dropped Monthly/Weekly still project y_today cleanly to eval_date (2026-12-15)
        tl = ts.detect_multitimeframe_trendlines(df, now_ist=now_eod, include_live=False)
        mr = tl["monthly_resistance"]
        if mr is not None:
            expected_proj = ts.project_line_at(mr, dates[-1])
            self.assertEqual(mr["y_today"], expected_proj)
            self.assertLessEqual(mr["x2_date"], "2026-11-30")

    def test_multiday_anchor_stability_and_dividend_adjustment_safety(self) -> None:
        ist = ZoneInfo("Asia/Kolkata")
        # Construct 600-day series ending Monday 2026-12-14 (T-1) and Tuesday 2026-12-15 (T)
        dates = pd.date_range("2024-08-01", "2026-12-15", freq="B")
        n = len(dates)
        rng = np.random.default_rng(7)
        base = np.linspace(800.0, 960.0, n) + np.sin(np.linspace(0, 12, n)) * 25.0
        high = base + 8.0
        low = base - 8.0
        open_ = base - 2.0
        close = base + rng.uniform(-3.0, 3.0, size=n)
        vol = np.full(n, 1_000_000.0)
        df_t = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)
        df_t_minus_1 = df_t.iloc[:-1].copy()

        now_t1 = datetime(2026, 12, 14, 16, 15, tzinfo=ist)
        now_t = datetime(2026, 12, 15, 16, 15, tzinfo=ist)

        locks_t1: dict = {}
        tl_t1 = ts.detect_multitimeframe_trendlines(df_t_minus_1, now_ist=now_t1, include_live=False, out_locks=locks_t1)
        locks_t: dict = {}
        tl_t = ts.detect_multitimeframe_trendlines(df_t, now_ist=now_t, include_live=False, symbol_locks=locks_t1, out_locks=locks_t)

        # Monthly & Weekly anchors stay locked across T-1 -> T
        for key in ("monthly_resistance", "monthly_support", "weekly_resistance", "weekly_support", "daily_resistance", "daily_support"):
            if tl_t1[key] is not None and tl_t[key] is not None:
                self.assertEqual((tl_t1[key]["x1_date"], tl_t1[key]["x2_date"]), (tl_t[key]["x1_date"], tl_t[key]["x2_date"]))

        # Persisted locks must NOT store raw anchor prices
        for lock_entry in locks_t.values():
            self.assertNotIn("y1", lock_entry)
            self.assertNotIn("y2", lock_entry)

        # Simulate a 5% retroactive dividend adjustment across history -> locked (x1_date, x2_date) reconstructs at exact 0.95x prices
        df_adj = df_t * 0.95
        df_adj["Volume"] = df_t["Volume"]
        tl_adj = ts.detect_multitimeframe_trendlines(df_adj, now_ist=now_t, include_live=False, symbol_locks=locks_t)
        for key in ("weekly_resistance", "daily_resistance"):
            if tl_t[key] is not None and tl_adj[key] is not None:
                self.assertEqual((tl_t[key]["x1_date"], tl_t[key]["x2_date"]), (tl_adj[key]["x1_date"], tl_adj[key]["x2_date"]))
                self.assertAlmostEqual(tl_adj[key]["y_today"], round(tl_t[key]["y_today"] * 0.95, 2), delta=0.05)

    def test_continuity_bonus_and_gemini_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "swing_plan.json"
            p.write_text(
                json.dumps(
                    {
                        "stocks": [
                            {"symbol": "TECHM", "ai_analysis": {"verdict": "READY NOW"}},
                            {"symbol": "INFY", "ai_analysis": {"verdict": "WAIT FOR BREAKOUT"}},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            prev_ready = ts._load_previous_ready_symbols(p)
            self.assertEqual(prev_ready, {"TECHM"})

        schema = us.ChartVisualAudit.model_json_schema()
        self.assertEqual(
            schema["properties"]["verdict"]["enum"],
            ["READY NOW", "WAIT FOR PULLBACK", "WAIT FOR BREAKOUT", "AVOID"],
        )
        self.assertIn("Head & Shoulders", schema["properties"]["chart_pattern"]["enum"])
        self.assertIn("Descending Triangle", schema["properties"]["chart_pattern"]["enum"])

    def test_slope_patterns_atr_floor_regime_and_60_40_sizing(self) -> None:
        # 1. Slope-based triangle & wedge classification
        base_close = 1000.0
        tag, delta = ts.classify_trendline_pattern(
            {"daily_resistance": {"slope_per_day": 0.05, "y_today": 1020.0}, "daily_support": {"slope_per_day": 1.20, "y_today": 980.0}},
            base_close,
        )
        self.assertEqual(tag, "ASCENDING_TRIANGLE")
        self.assertEqual(delta, 4.0)

        tag_fw, delta_fw = ts.classify_trendline_pattern(
            {"daily_resistance": {"slope_per_day": -1.50, "y_today": 1020.0}, "daily_support": {"slope_per_day": -0.70, "y_today": 970.0}},
            base_close,
        )
        self.assertEqual(tag_fw, "FALLING_WEDGE")
        self.assertEqual(delta_fw, 4.0)

        tag_dt, delta_dt = ts.classify_trendline_pattern(
            {"daily_resistance": {"slope_per_day": -1.20, "y_today": 1020.0}, "daily_support": {"slope_per_day": 0.02, "y_today": 980.0}},
            base_close,
        )
        self.assertEqual(tag_dt, "DESCENDING_TRIANGLE")
        self.assertEqual(delta_dt, -10.0)

        tag_rw, delta_rw = ts.classify_trendline_pattern(
            {"daily_resistance": {"slope_per_day": 0.80, "y_today": 1030.0}, "daily_support": {"slope_per_day": 1.60, "y_today": 990.0}},
            base_close,
        )
        self.assertEqual(tag_rw, "RISING_WEDGE")
        self.assertEqual(delta_rw, -6.0)

        # 2. Tiered Nifty 50 regime classification
        self.assertEqual(ts.classify_nifty_regime(24500.0, 24200.0, 23900.0, 3), ("BULLISH", 3))
        self.assertEqual(ts.classify_nifty_regime(24000.0, 24200.0, 23900.0, 3), ("PULLBACK", 2))
        self.assertEqual(ts.classify_nifty_regime(23500.0, 24000.0, 23900.0, 3), ("BEARISH", 0))

        # 3. Minimum 1.25x ATR(14) / 2.5% stop floor
        ind = {
            "last_close": 1000.0,
            "prev_close": 995.0,
            "is_green": True,
            "ema_20": 990.0,
            "ema_50": 970.0,
            "ema_50_rising": True,
            "sma_50": 970.0,
            "sma_200": 920.0,
            "rsi_14": 55.0,
            "atr_14": 30.0,  # 1.25 * 30 = 37.5 > 2.5% (25.0)
            "volume_vs_20d_avg": 1.4,
            "return_10d_pct": 4.2,
            "high_52w": 1060.0,
            "low_52w": 850.0,
            "swing_high_20d": 1030.0,
            "swing_low_20d": 975.0,
            "swing_high_60d": 1060.0,
            "swing_low_60d": 950.0,
        }
        levels = ts.compute_trade_levels(ind, {}, [])
        self.assertGreaterEqual(round(levels["entry_1"] - levels["sl_1"], 2), 37.5)

        # 4. 60% T1 / 40% T2 tranche split + RS bonus
        sizing = ts.compute_position_sizing(levels, capital_inr=13300, max_net_risk_inr=500, broker="Zerodha")
        two = sizing["two_tranche"]
        self.assertGreaterEqual(two["qty_1"], two["qty_2"])
        self.assertLessEqual(two["worst_case_net_loss"], 500.0)

        events = [{"setup_type": "RETEST", "timeframe": "Daily", "touches": 3}]
        sc_no_rs, _ = ts.score_candidate(ind, sizing, events, pattern_score_delta=0.0, rs_outperforms=False)
        sc_with_rs, _ = ts.score_candidate(ind, sizing, events, pattern_score_delta=0.0, rs_outperforms=True)
        self.assertAlmostEqual(sc_with_rs - sc_no_rs, 3.0, delta=0.01)

        # 5. RETEST requires rising 50 EMA and close > ema_50
        dates = pd.date_range("2026-01-01", periods=30, freq="B")
        closes_rt = [980.0] * 18 + [1010.0] * 10 + [1002.0, 1000.0]
        df_dummy = pd.DataFrame(
            {"Open": closes_rt, "High": [c + 5 for c in closes_rt], "Low": [c - 5 for c in closes_rt], "Close": closes_rt, "Volume": [1e6] * 30},
            index=dates,
        )
        tl_retest = {
            "monthly_resistance": None,
            "monthly_support": None,
            "weekly_resistance": None,
            "weekly_support": None,
            "daily_resistance": {
                "kind": "resistance",
                "timeframe": "Daily",
                "y_today": 1002.0,
                "slope_per_day": 0.0,
                "intercept": 1002.0,
                "origin_date": "2026-01-01",
                "touches": 2,
                "x1_date": "2026-01-02",
                "x2_date": dates[-1].strftime("%Y-%m-%d"),
                "y1": 1002.0,
                "y2": 1002.0,
            },
            "daily_support": None,
        }
        evs_ok = ts.detect_setup_events(df_dummy, ind, tl_retest)
        self.assertTrue(any(e["setup_type"] == "RETEST" for e in evs_ok))
        ind_falling_ema = dict(ind, ema_50_rising=False)
        evs_blocked = ts.detect_setup_events(df_dummy, ind_falling_ema, tl_retest)
        self.assertEqual([e for e in evs_blocked if e["setup_type"] == "RETEST"], [])


if __name__ == "__main__":
    unittest.main()
