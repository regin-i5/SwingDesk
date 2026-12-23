#!/usr/bin/env python3
"""Unit tests for Gemini primary/fallback quota routing & Pacific Time daily reset."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

from google.genai import errors as genai_errors

import update_signals as us

IST = ZoneInfo("Asia/Kolkata")
PT = ZoneInfo("America/Los_Angeles")


def _sample_valid_audit_json(verdict: str = "READY NOW") -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "verdict_reason": "Clean multi-touch breakout with strong volume confirmation.",
            "trendline_audit": "Monthly red and weekly purple resistance lines show 3 clean touches.",
            "rationale": [
                "Close broke above resistance on 1.6x 20-day average volume.",
                "RSI(14) at 59.4 leaves room before overbought territory.",
            ],
            "time_stop_rule": "Exit after 7 trading sessions if Entry 2 fails to follow through.",
            "execution_styles": {
                "two_tranche": {
                    "win_rate_band": "50%–58%",
                    "primary_failure_mode": "False breakout reversing below SL 1.",
                },
                "single_shot_dip": {
                    "win_rate_band": "46%–54%",
                    "primary_failure_mode": "Deep market pullback slicing SL 1.",
                },
                "pure_breakout": {
                    "win_rate_band": "52%–60%",
                    "primary_failure_mode": "Bull trap fading back inside prior range.",
                },
            },
        }
    )


def _sample_candidate(symbol: str = "MOTHERSON") -> dict:
    return {
        "symbol": symbol,
        "ticker": f"{symbol}.NS",
        "primary_setup": "BREAKOUT",
        "best_rr": 2.8,
        "indicators": {"last_close": 170.0, "rsi_14": 59.4, "volume_vs_20d_avg": 1.6},
        "levels": {"entry_1": 168.5, "entry_2": 172.0, "sl_1": 162.0, "target_2": 192.0},
    }


def _make_api_error(code: int, status: str, message: str, details_list: list | None = None) -> genai_errors.APIError:
    body = {
        "error": {
            "code": code,
            "status": status,
            "message": message,
            "details": details_list or [],
        }
    }
    return genai_errors.ClientError(code, body) if 400 <= code < 500 else genai_errors.ServerError(code, body)


class FakeInteractionsClient:
    """Scriptable stand-in for client.interactions.create(...) recording every request."""

    def __init__(self, outcomes_by_model: dict[str, list]) -> None:
        self.outcomes_by_model = {k: list(v) for k, v in outcomes_by_model.items()}
        self.calls: list[dict] = []
        self.interactions = self

    def create(self, **kwargs):
        model = kwargs["model"]
        self.calls.append(kwargs)
        queue = self.outcomes_by_model.get(model, [])
        if not queue:
            raise AssertionError(f"Unexpected call to {model} with empty scripted queue")
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return SimpleNamespace(output_text=item)


class TestGeminiFallback(unittest.TestCase):
    def test_1_normal_call_uses_hydrogen_only(self) -> None:
        client = FakeInteractionsClient(
            {
                us.PRIMARY_MODEL: [_sample_valid_audit_json("READY NOW")],
            }
        )
        tracker = us.GeminiQuotaTracker(persist_state=False)
        sleeps: list[float] = []

        data, used_model = us.call_gemini_with_daily_fallback(
            client=client,
            symbol="MOTHERSON",
            prompt="audit",
            chart_b64="ZmFrZQ==",
            system_instruction="sys",
            response_schema=us.ChartVisualAudit.model_json_schema(),
            tracker=tracker,
            candidate=_sample_candidate(),
            thinking_level="low",
            sleep_fn=sleeps.append,
        )

        self.assertEqual(used_model, "gemini-4-hydrogen")
        self.assertEqual(data["verdict"], "READY NOW")
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.calls[0]["generation_config"]["thinking_level"], "low")
        self.assertEqual(tracker.primary_calls, 1)
        self.assertEqual(tracker.fallback_calls, 0)
        self.assertFalse(tracker.hydrogen_daily_quota_exhausted)
        self.assertEqual(sleeps, [])

    def test_2_transient_rpm_429_retries_hydrogen_and_succeeds_without_fallback(self) -> None:
        rpm_err_with_delay = _make_api_error(
            429,
            "RESOURCE_EXHAUSTED",
            "Rate limit exceeded for requests per minute.",
            [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}],
                },
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "18s",
                },
            ],
        )
        rpm_err_no_delay = _make_api_error(
            429,
            "RESOURCE_EXHAUSTED",
            "Too many requests per minute.",
        )
        client = FakeInteractionsClient(
            {
                us.PRIMARY_MODEL: [
                    rpm_err_with_delay,
                    rpm_err_no_delay,
                    _sample_valid_audit_json("WAIT FOR BREAKOUT"),
                ],
            }
        )
        tracker = us.GeminiQuotaTracker(persist_state=False)
        sleeps: list[float] = []

        data, used_model = us.call_gemini_with_daily_fallback(
            client=client,
            symbol="TVSMOTOR",
            prompt="audit",
            chart_b64="ZmFrZQ==",
            system_instruction="sys",
            response_schema=us.ChartVisualAudit.model_json_schema(),
            tracker=tracker,
            candidate=_sample_candidate("TVSMOTOR"),
            sleep_fn=sleeps.append,
        )

        self.assertEqual(used_model, "gemini-4-hydrogen")
        self.assertEqual(data["verdict"], "WAIT FOR BREAKOUT")
        self.assertEqual([c["model"] for c in client.calls], ["gemini-4-hydrogen"] * 3)
        self.assertEqual(sleeps, [18.0, 35.0])  # Respects retryDelay first, then 2nd RPM backoff slot
        self.assertFalse(tracker.hydrogen_daily_quota_exhausted)
        self.assertEqual(tracker.primary_calls, 1)
        self.assertEqual(tracker.fallback_calls, 0)

    def test_2b_all_rpm_retries_exhausted_triggers_fallback(self) -> None:
        rpm_err = _make_api_error(429, "RESOURCE_EXHAUSTED", "Rate limit exceeded for requests per minute.")
        client = FakeInteractionsClient(
            {
                us.PRIMARY_MODEL: [rpm_err, rpm_err, rpm_err, rpm_err],  # 1 initial + 3 retries
                us.FALLBACK_MODEL: [_sample_valid_audit_json("READY NOW")],
            }
        )
        tracker = us.GeminiQuotaTracker(persist_state=False)
        sleeps: list[float] = []

        data, used_model = us.call_gemini_with_daily_fallback(
            client=client,
            symbol="EICHERMOT",
            prompt="audit",
            chart_b64="ZmFrZQ==",
            system_instruction="sys",
            response_schema=us.ChartVisualAudit.model_json_schema(),
            tracker=tracker,
            candidate=_sample_candidate("EICHERMOT"),
            sleep_fn=sleeps.append,
        )

        self.assertEqual(used_model, "gemini-3.5-flash-lite")
        self.assertEqual(data["verdict"], "READY NOW")
        self.assertEqual(sleeps, [15.0, 35.0, 65.0])
        self.assertTrue(tracker.hydrogen_daily_quota_exhausted)
        self.assertEqual(tracker.fallback_calls, 1)

    def test_3_daily_rpd_429_switches_immediately_and_routes_rest_of_pt_day(self) -> None:
        rpd_err = _make_api_error(
            429,
            "RESOURCE_EXHAUSTED",
            "Quota exceeded for quota metric 'Generate requests per day'.",
            [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                            "quotaMetric": "generativelanguage.googleapis.com/generate_requests_per_day",
                        }
                    ],
                }
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "gemini_quota_state.json"
            fixed_now = datetime(2026, 12, 15, 16, 15, tzinfo=IST)  # 2026-12-15 02:45 AM PT
            tracker = us.GeminiQuotaTracker(
                quota_state_path=state_path,
                persist_state=True,
                now_fn=lambda: fixed_now,
            )
            client = FakeInteractionsClient(
                {
                    us.PRIMARY_MODEL: [rpd_err],  # Must NOT be retried or called a second time
                    us.FALLBACK_MODEL: [
                        _sample_valid_audit_json("READY NOW"),
                        _sample_valid_audit_json("WAIT FOR PULLBACK"),
                    ],
                }
            )
            sleeps: list[float] = []

            # First stock triggers immediate RPD fallback -> 3.5-flash-lite
            d1, m1 = us.call_gemini_with_daily_fallback(
                client=client,
                symbol="INDIGO",
                prompt="audit1",
                chart_b64="ZmFrZQ==",
                system_instruction="sys",
                response_schema=us.ChartVisualAudit.model_json_schema(),
                tracker=tracker,
                candidate=_sample_candidate("INDIGO"),
                sleep_fn=sleeps.append,
            )
            # Second stock goes straight to 3.5-flash-lite without hitting hydrogen
            d2, m2 = us.call_gemini_with_daily_fallback(
                client=client,
                symbol="PIDILITIND",
                prompt="audit2",
                chart_b64="ZmFrZQ==",
                system_instruction="sys",
                response_schema=us.ChartVisualAudit.model_json_schema(),
                tracker=tracker,
                candidate=_sample_candidate("PIDILITIND"),
                sleep_fn=sleeps.append,
            )

            self.assertEqual(m1, "gemini-3.5-flash-lite")
            self.assertEqual(m2, "gemini-3.5-flash-lite")
            self.assertEqual(d1["verdict"], "READY NOW")
            self.assertEqual(d2["verdict"], "WAIT FOR PULLBACK")
            self.assertEqual([c["model"] for c in client.calls], ["gemini-4-hydrogen", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"])
            # Fallback call must NOT pass thinking_level="minimal" cleanly or break schema
            self.assertNotIn("thinking_level", client.calls[1]["generation_config"])
            self.assertEqual(sleeps, [])
            self.assertTrue(tracker.hydrogen_daily_quota_exhausted)
            self.assertEqual(tracker.primary_calls, 0)
            self.assertEqual(tracker.fallback_calls, 2)

            saved = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["hydrogen_exhausted_pt_date"], "2026-12-15")

            # New run on the SAME Pacific Time date skips hydrogen at startup
            same_day_tracker = us.GeminiQuotaTracker(
                quota_state_path=state_path,
                persist_state=True,
                now_fn=lambda: datetime(2026, 12, 16, 10, 0, tzinfo=IST),  # 2026-12-15 08:30 PM PT (still Dec 15 PT!)
            )
            self.assertTrue(same_day_tracker.hydrogen_daily_quota_exhausted)
            self.assertEqual(same_day_tracker.active_model, "gemini-3.5-flash-lite")

    def test_4_next_pacific_time_date_resets_to_hydrogen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "gemini_quota_state.json"
            state_path.write_text(
                json.dumps(
                    {
                        "hydrogen_exhausted_pt_date": "2026-12-15",
                        "exhausted_at_ist": "2026-12-15T16:20:00+05:30",
                        "reason": "Daily limit hit",
                    }
                ),
                encoding="utf-8",
            )
            # 2026-12-16 00:05 PT == 2026-12-16 13:35 IST -> PT date rolled over!
            next_pt_day = datetime(2026, 12, 16, 0, 5, tzinfo=PT)
            tracker = us.GeminiQuotaTracker(
                quota_state_path=state_path,
                persist_state=True,
                now_fn=lambda: next_pt_day,
            )
            self.assertFalse(tracker.hydrogen_daily_quota_exhausted)
            self.assertEqual(tracker.active_model, "gemini-4-hydrogen")
            self.assertFalse(tracker.fallback_triggered)

            client = FakeInteractionsClient({us.PRIMARY_MODEL: [_sample_valid_audit_json("READY NOW")]})
            _, used_model = us.call_gemini_with_daily_fallback(
                client=client,
                symbol="EICHERMOT",
                prompt="audit",
                chart_b64="ZmFrZQ==",
                system_instruction="sys",
                response_schema=us.ChartVisualAudit.model_json_schema(),
                tracker=tracker,
                candidate=_sample_candidate("EICHERMOT"),
            )
            self.assertEqual(used_model, "gemini-4-hydrogen")
            self.assertEqual(tracker.primary_calls, 1)

    def test_5_server_503_does_not_trip_daily_fallback_and_both_exhausted_graceful(self) -> None:
        err_503 = _make_api_error(503, "UNAVAILABLE", "Service temporarily unavailable.")
        client_503 = FakeInteractionsClient(
            {
                us.PRIMARY_MODEL: [err_503, _sample_valid_audit_json("READY NOW")],
            }
        )
        tracker = us.GeminiQuotaTracker(persist_state=False)
        sleeps: list[float] = []
        _, used_model = us.call_gemini_with_daily_fallback(
            client=client_503,
            symbol="BAJAJ-AUTO",
            prompt="audit",
            chart_b64="ZmFrZQ==",
            system_instruction="sys",
            response_schema=us.ChartVisualAudit.model_json_schema(),
            tracker=tracker,
            candidate=_sample_candidate("BAJAJ-AUTO"),
            sleep_fn=sleeps.append,
        )
        self.assertEqual(used_model, "gemini-4-hydrogen")
        self.assertFalse(tracker.hydrogen_daily_quota_exhausted)
        self.assertEqual(sleeps, [4.0])

        # Case D: Both models exhausted RPD -> graceful deterministic skip without crashing
        rpd_err = _make_api_error(429, "RESOURCE_EXHAUSTED", "GenerateRequestsPerDay exhausted")
        client_both = FakeInteractionsClient(
            {
                us.PRIMARY_MODEL: [rpd_err],
                us.FALLBACK_MODEL: [rpd_err],
            }
        )
        tracker2 = us.GeminiQuotaTracker(persist_state=False)
        with tempfile.TemporaryDirectory() as tmp:
            summary_p = Path(tmp) / "gh_summary.md"
            with patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary_p)}):
                audit, m_used = us.call_gemini_with_daily_fallback(
                    client=client_both,
                    symbol="BOTH_EXHAUSTED",
                    prompt="audit",
                    chart_b64="ZmFrZQ==",
                    system_instruction="sys",
                    response_schema=us.ChartVisualAudit.model_json_schema(),
                    tracker=tracker2,
                    candidate=_sample_candidate("BOTH_EXHAUSTED"),
                )
                tracker2.print_and_write_step_summary()

            self.assertEqual(m_used, "deterministic-fallback")
            self.assertIn("verdict", audit)
            self.assertEqual(tracker2.fallback_failures, 1)
            summary_txt = summary_p.read_text(encoding="utf-8")
            self.assertIn("gemini-4-hydrogen", summary_txt)
            self.assertIn("gemini-3.5-flash-lite", summary_txt)
            self.assertIn("Daily Quota Fallback Triggered:** Yes", summary_txt)

    def test_6_config_validates_thinking_level_never_minimal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_text(
                json.dumps(
                    {
                        "gemini": {
                            "primary_model": "gemini-2.5-flash",
                            "fallback_model": "gemini-3.5",
                            "thinking_level": "minimal",
                        }
                    }
                ),
                encoding="utf-8",
            )
            resolved = us.resolve_gemini_settings(cfg)
            self.assertEqual(resolved["primary_model"], "gemini-4-hydrogen")
            self.assertEqual(resolved["fallback_model"], "gemini-3.5-flash-lite")
            self.assertEqual(resolved["thinking_level"], "low")

    def test_7_503_high_demand_falls_back_per_stock_and_bearish_veto_blocks_ready_now(self) -> None:
        # Case A: 503 high demand on gemini-4-hydrogen retries briefly then falls back to gemini-3.5-flash-lite
        # without marking RPD daily exhaustion or sending thinking_level/thinking_config to flash-lite.
        err_503 = _make_api_error(503, "UNAVAILABLE", "This model is currently experiencing high demand.")
        client = FakeInteractionsClient(
            {
                us.PRIMARY_MODEL: [err_503, err_503, err_503],
                us.FALLBACK_MODEL: [_sample_valid_audit_json("READY NOW")],
            }
        )
        tracker = us.GeminiQuotaTracker(persist_state=False)
        sleeps: list[float] = []
        audit, used_model = us.call_gemini_with_daily_fallback(
            client=client,
            symbol="AXISBANK",
            prompt="audit",
            chart_b64="ZmFrZQ==",
            system_instruction="sys",
            response_schema=us.ChartVisualAudit.model_json_schema(),
            tracker=tracker,
            candidate=_sample_candidate("AXISBANK"),
            sleep_fn=sleeps.append,
        )
        self.assertEqual(used_model, "gemini-3.5-flash-lite")
        self.assertEqual(tracker.fallback_calls, 1)
        self.assertEqual(tracker.fallback_failures, 0)
        self.assertFalse(tracker.hydrogen_daily_quota_exhausted)
        # Verify fallback call never received thinking_level or thinking_config
        fb_calls = [c for c in client.calls if c["model"] == us.FALLBACK_MODEL]
        self.assertEqual(len(fb_calls), 1)
        self.assertNotIn("thinking_level", fb_calls[0]["generation_config"])
        self.assertNotIn("thinking_config", fb_calls[0]["generation_config"])

        # Case B: Bearish chart pattern vetoes READY NOW -> AVOID
        hs_payload = json.loads(_sample_valid_audit_json("READY NOW"))
        hs_payload["chart_pattern"] = "Head & Shoulders"
        vetoed = us._apply_bearish_pattern_veto(dict(hs_payload))
        self.assertEqual(vetoed["verdict"], "AVOID")
        self.assertIn("Bearish pattern veto", vetoed["verdict_reason"])

        dt_payload = json.loads(_sample_valid_audit_json("READY NOW"))
        dt_payload["chart_pattern"] = "Descending Triangle"
        vetoed_dt = us._apply_bearish_pattern_veto(dict(dt_payload))
        self.assertEqual(vetoed_dt["verdict"], "AVOID")


if __name__ == "__main__":
    unittest.main()
