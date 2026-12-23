#!/usr/bin/env python3
"""Stage 2: Chart Generation + Gemini 4 Hydrogen Multimodal Visual Audit.

Takes Stage 1 shortlisted Nifty 100 candidates, renders dark-theme (#0F172A) 180-bar
candlestick charts with Monthly (Red), Weekly (Purple), and Daily (Blue) trendlines
using mplfinance, passes each PNG + deterministic quant JSON to gemini-4-hydrogen
for visual trendline audit & structured qualitative output, sorts READY NOW setups
first, and saves docs/data/swing_plan.json + docs/charts/{SYMBOL}.png.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import mplfinance as mpf
import pandas as pd
from pydantic import BaseModel, Field

try:
    from scripts.trendline_scanner import (
        BROKER_FEE_CONFIG,
        DEFAULT_CONFIG_PATH,
        DEFAULT_NIFTY100_PATH,
        DEFAULT_TRENDLINES_STATE_PATH,
        YahooFinanceFetchError,
        project_line_at,
        run_stage1_scan,
    )
except ImportError:
    from trendline_scanner import (
        BROKER_FEE_CONFIG,
        DEFAULT_CONFIG_PATH,
        DEFAULT_NIFTY100_PATH,
        DEFAULT_TRENDLINES_STATE_PATH,
        YahooFinanceFetchError,
        project_line_at,
        run_stage1_scan,
    )

IST = ZoneInfo("Asia/Kolkata")
PT = ZoneInfo("America/Los_Angeles")
ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = ROOT_DIR / "docs" / "data" / "swing_plan.json"
DEFAULT_CHARTS_DIR = ROOT_DIR / "docs" / "charts"
DEFAULT_QUOTA_STATE_PATH = ROOT_DIR / "docs" / "data" / "gemini_quota_state.json"

PRIMARY_MODEL = "gemini-4-hydrogen"
FALLBACK_MODEL = "gemini-3.5-flash-lite"
GEMINI_MODEL = PRIMARY_MODEL
GEMINI_FALLBACK_MODELS = (FALLBACK_MODEL,)
SUPPORTED_GEMINI4_THINKING_LEVELS = ("low", "medium", "high")
DAILY_QUOTA_MARKERS = ("perday", "requestsperday", "generaterequestsperday", "daily", "per day")
INTER_CALL_SLEEP_SECONDS = 4.0

CHART_PATTERN_ENUM = [
    "Ascending Triangle",
    "Falling Wedge",
    "Symmetrical Triangle",
    "Bull Flag / Channel",
    "Inverse H&S",
    "Cup & Handle",
    "Double Bottom",
    "Head & Shoulders",
    "Double Top",
    "Descending Triangle",
    "Rising Wedge",
    "None",
]
BEARISH_VETO_PATTERNS = {"Head & Shoulders", "Double Top", "Descending Triangle", "Rising Wedge"}
PATTERN_TAG_TO_LABEL = {
    "ASCENDING_TRIANGLE": "Ascending Triangle",
    "FALLING_WEDGE": "Falling Wedge",
    "SYMMETRICAL_TRIANGLE": "Symmetrical Triangle",
    "BULL_CHANNEL": "Bull Flag / Channel",
    "DESCENDING_TRIANGLE": "Descending Triangle",
    "RISING_WEDGE": "Rising Wedge",
}


class ExecutionStyleAudit(BaseModel):
    win_rate_band: str = Field(description="Realistic estimated win-rate band, e.g. '48%–56%'.")
    primary_failure_mode: str = Field(description="Concise 1-sentence primary failure mode.")


class ExecutionStylesMap(BaseModel):
    two_tranche: ExecutionStyleAudit
    single_shot_dip: ExecutionStyleAudit
    pure_breakout: ExecutionStyleAudit


class ChartVisualAudit(BaseModel):
    verdict: Literal["READY NOW", "WAIT FOR PULLBACK", "WAIT FOR BREAKOUT", "AVOID"] = Field(
        description="Actionable readiness verdict after inspecting both the chart and quant metrics."
    )
    chart_pattern: Literal[
        "Ascending Triangle",
        "Falling Wedge",
        "Symmetrical Triangle",
        "Bull Flag / Channel",
        "Inverse H&S",
        "Cup & Handle",
        "Double Bottom",
        "Head & Shoulders",
        "Double Top",
        "Descending Triangle",
        "Rising Wedge",
        "None",
    ] = Field(
        default="None",
        description="Dominant classical chart pattern visible on the 180-day candlestick chart.",
    )
    verdict_reason: str = Field(
        description="1 clear sentence explaining specifically why this stock received its verdict, citing the trigger condition, trendline touch/breakout, pattern quality, and volume."
    )
    trendline_audit: str = Field(
        description="1-2 line visual assessment of the plotted Red (Monthly), Purple (Weekly), and Blue (Daily) trendlines, wick rejections, or false-breakout signs."
    )
    rationale: list[str] = Field(
        description="Exactly 2 concise technical rationale bullets.",
        min_length=2,
        max_length=2,
    )
    time_stop_rule: str = Field(
        description="Holding duration cap (trading days) and early invalidation/exit rule."
    )
    execution_styles: ExecutionStylesMap


def load_dotenv_if_present(env_path: Path = ROOT_DIR / ".env") -> None:
    """Load key=value pairs from .env if present without overriding existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def render_trendline_chart(candidate: dict[str, Any], charts_dir: Path) -> Path:
    """Render 180-bar dark-mode candlestick chart with Red/Purple/Blue trendlines."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    symbol = candidate["symbol"]
    df_full: pd.DataFrame = candidate["df_daily"].copy()
    df_180 = df_full.tail(180).copy()

    # Compute 20 EMA & 50 SMA on full history before slicing to avoid edge warm-up artifacts
    ema20_series = df_full["Close"].ewm(span=20, adjust=False).mean().reindex(df_180.index)
    sma50_series = df_full["Close"].rolling(window=50).mean().reindex(df_180.index)

    addplots = [
        mpf.make_addplot(ema20_series, color="#F59E0B", width=1.15, panel=0),
        mpf.make_addplot(sma50_series, color="#CBD5E1", width=1.1, linestyle="--", panel=0),
    ]

    # Build alines for Red (Monthly), Purple (Weekly), Blue (Daily)
    alines_seq: list[list[tuple[str, float]]] = []
    alines_colors: list[str] = []
    alines_widths: list[float] = []
    color_map = {"red": "#EF4444", "purple": "#A855F7", "blue": "#38BDF8"}

    first_date = df_180.index[0]
    last_date = df_180.index[-1]
    last_date_str = last_date.strftime("%Y-%m-%d")

    for line in candidate["trendlines"].values():
        if line is None:
            continue
        anchor_ts = pd.Timestamp(line["x1_date"])
        matched = df_180.index[df_180.index >= anchor_ts]
        start_ts = matched[0] if len(matched) > 0 else first_date
        if start_ts >= last_date:
            continue
        y_start = project_line_at(line, start_ts)
        y_end = project_line_at(line, last_date)
        alines_seq.append([
            (start_ts.strftime("%Y-%m-%d"), y_start),
            (last_date_str, y_end),
        ])
        alines_colors.append(color_map.get(line["color"], "#38BDF8"))
        alines_widths.append(1.7 if line["timeframe"] == "Monthly" else (1.4 if line["timeframe"] == "Weekly" else 1.2))

    mc = mpf.make_marketcolors(
        up="#10B981",
        down="#F43F5E",
        edge="inherit",
        wick="inherit",
        volume={"up": "#10B981", "down": "#F43F5E"},
    )
    style = mpf.make_mpf_style(
        base_mpf_style="nightclouds",
        marketcolors=mc,
        facecolor="#0F172A",
        figcolor="#0F172A",
        gridcolor="#1E293B",
        gridstyle="-",
        y_on_right=True,
        rc={
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#94A3B8",
            "xtick.color": "#94A3B8",
            "ytick.color": "#94A3B8",
            "font.size": 8.5,
        },
    )

    plot_kwargs: dict[str, Any] = {
        "type": "candle",
        "style": style,
        "volume": True,
        "addplot": addplots,
        "figsize": (11, 6.2),
        "panel_ratios": (3.4, 1.0),
        "tight_layout": True,
        "returnfig": True,
        "warn_too_much_data": 500,
    }
    if alines_seq:
        plot_kwargs["alines"] = {
            "alines": alines_seq,
            "colors": alines_colors,
            "linewidths": alines_widths,
            "alpha": 0.92,
        }

    fig, axes = mpf.plot(df_180, **plot_kwargs)

    ind = candidate["indicators"]
    title_str = (
        f"{symbol}  •  ₹{ind['last_close']:,.2f} ({ind['day_change_pct']:+.2f}%)  •  "
        f"{candidate['primary_setup']}  •  Score {candidate['swing_score']:.0f}/100"
    )
    axes[0].set_title(title_str, color="#F8FAFC", fontsize=11, fontweight="bold", loc="left", pad=10)

    legend_handles = [
        mlines.Line2D([], [], color="#EF4444", linewidth=1.8, label="Monthly S/R"),
        mlines.Line2D([], [], color="#A855F7", linewidth=1.6, label="Weekly S/R"),
        mlines.Line2D([], [], color="#38BDF8", linewidth=1.4, label="Daily S/R"),
        mlines.Line2D([], [], color="#F59E0B", linewidth=1.3, label="20 EMA"),
        mlines.Line2D([], [], color="#CBD5E1", linewidth=1.2, linestyle="--", label="50 SMA"),
    ]
    axes[0].legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        facecolor="#0F172A",
        edgecolor="#334155",
        labelcolor="#E2E8F0",
        fontsize=7.5,
        ncol=5,
    )

    out_path = charts_dir / f"{symbol}.png"
    fig.savefig(out_path, dpi=130, facecolor="#0F172A", bbox_inches="tight")
    matplotlib.pyplot.close(fig)
    return out_path


def _apply_bearish_pattern_veto(data: dict[str, Any]) -> dict[str, Any]:
    """Ensure bearish chart patterns never pass through as READY NOW."""
    pattern = str(data.get("chart_pattern") or "None").strip()
    if pattern not in CHART_PATTERN_ENUM:
        pattern = "None"
    data["chart_pattern"] = pattern

    verdict = str(data.get("verdict") or "AVOID").strip().upper()
    if verdict == "SKIP":
        verdict = "AVOID"
    if verdict == "READY NOW" and pattern in BEARISH_VETO_PATTERNS:
        verdict = "AVOID"
        reason = str(data.get("verdict_reason") or "").strip()
        prefix = f"Bearish pattern veto ({pattern}):"
        if not reason.startswith("Bearish pattern veto"):
            data["verdict_reason"] = f"{prefix} {reason}".strip()
    data["verdict"] = verdict
    return data


def _fallback_visual_audit(candidate: dict[str, Any], reason: str) -> dict[str, Any]:
    ind = candidate["indicators"]
    lvl = candidate["levels"]
    setup = candidate["primary_setup"]
    vol = ind["volume_vs_20d_avg"]
    pattern_tag = str(candidate.get("pattern_tag") or "")
    chart_pattern = PATTERN_TAG_TO_LABEL.get(pattern_tag, "None")

    if chart_pattern in BEARISH_VETO_PATTERNS:
        verdict = "AVOID"
        verdict_reason = (
            f"Bearish pattern veto ({chart_pattern}): downgraded setup near ₹{ind['last_close']:,.2f} to AVOID."
        )
    elif setup == "BREAKOUT" and vol >= 1.25:
        verdict = "READY NOW"
        verdict_reason = (
            f"Classified READY NOW because price broke above resistance near ₹{ind['last_close']:,.2f} "
            f"with strong {vol:.2f}x volume expansion and {candidate['best_rr']:.2f}x net R:R."
        )
    elif setup in ("RETEST", "SUPPORT_BOUNCE"):
        verdict = "READY NOW"
        verdict_reason = (
            f"Classified READY NOW because {setup.replace('_', ' ').lower()} setup holds near ₹{ind['last_close']:,.2f} "
            f"with RSI(14) at {ind['rsi_14']:.1f} and {candidate['best_rr']:.2f}x net R:R."
        )
    else:
        verdict = "WAIT FOR PULLBACK"
        verdict_reason = (
            f"Classified WAIT FOR PULLBACK because price needs a cleaner pullback toward Entry 1 (₹{lvl['entry_1']:,.2f})."
        )

    return {
        "verdict": verdict,
        "chart_pattern": chart_pattern,
        "verdict_reason": verdict_reason,
        "trendline_audit": f"Algorithmic non-body-cutting Red/Purple/Blue lines rendered cleanly ({reason}).",
        "rationale": [
            f"{setup} detected near ₹{ind['last_close']:,.2f} with RSI(14) at {ind['rsi_14']:.1f} and {vol:.2f}x 20D volume.",
            f"Two-Tranche Entry 1 at ₹{lvl['entry_1']:,.2f} / Entry 2 at ₹{lvl['entry_2']:,.2f} targets ₹{lvl['target_2']:,.2f} (R:R {candidate['best_rr']:.2f}x).",
        ],
        "time_stop_rule": f"Evaluate EOD time-stop after 10–12 trading sessions if Entry 2 has not triggered or close falls below SL 1 (₹{lvl['sl_1']:,.2f}).",
        "execution_styles": {
            "two_tranche": {
                "win_rate_band": "48%–56%",
                "primary_failure_mode": "Sharp gap-down through Entry 1 / SL 1 before breakout tranche triggers.",
            },
            "single_shot_dip": {
                "win_rate_band": "45%–53%",
                "primary_failure_mode": "Support fails under broad market selling, stopping full size at SL 1.",
            },
            "pure_breakout": {
                "win_rate_band": "42%–50%",
                "primary_failure_mode": "Low-volume bull trap above Entry 2 fading back below SL 2.",
            },
        },
    }


def resolve_gemini_settings(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, str]:
    """Load and validate Gemini model settings, keeping supported primary/fallback IDs."""
    gemini_cfg: dict[str, Any] = {}
    if config_path.is_file():
        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("gemini"), dict):
                gemini_cfg = raw["gemini"]
        except Exception:
            gemini_cfg = {}

    cfg_primary = str(gemini_cfg.get("primary_model", "")).strip()
    cfg_fallback = str(gemini_cfg.get("fallback_model", "")).strip()
    cfg_thinking = str(gemini_cfg.get("thinking_level", "low")).strip().lower()

    primary_model = PRIMARY_MODEL if cfg_primary != PRIMARY_MODEL else cfg_primary
    fallback_model = FALLBACK_MODEL if cfg_fallback != FALLBACK_MODEL else cfg_fallback
    thinking_level = cfg_thinking if cfg_thinking in SUPPORTED_GEMINI4_THINKING_LEVELS else "low"
    return {
        "primary_model": primary_model,
        "fallback_model": fallback_model,
        "thinking_level": thinking_level,
    }


class GeminiQuotaTracker:
    """Tracks per-run Gemini model usage and Pacific-day RPD quota exhaustion state."""

    def __init__(
        self,
        primary_model: str = PRIMARY_MODEL,
        fallback_model: str = FALLBACK_MODEL,
        quota_state_path: Path = DEFAULT_QUOTA_STATE_PATH,
        persist_state: bool = True,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.quota_state_path = quota_state_path
        self.persist_state = persist_state
        self._now_fn = now_fn or (lambda: datetime.now(IST))

        self.hydrogen_daily_quota_exhausted = False
        self.active_model = self.primary_model
        self.primary_calls = 0
        self.fallback_calls = 0
        self.fallback_failures = 0
        self.fallback_triggered = False
        self.fallback_reason: str | None = None
        self.load_daily_state()

    def current_pt_date(self) -> str:
        """Return today's YYYY-MM-DD date in America/Los_Angeles (Pacific Time)."""
        return self._now_fn().astimezone(PT).strftime("%Y-%m-%d")

    def load_daily_state(self) -> None:
        """Resume primary model automatically when Pacific Time rolls over to a new day."""
        today_pt = self.current_pt_date()
        self.hydrogen_daily_quota_exhausted = False
        self.active_model = self.primary_model
        self.fallback_triggered = False
        self.fallback_reason = None

        if not self.quota_state_path.is_file():
            return
        try:
            data = json.loads(self.quota_state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return

        if data.get("hydrogen_exhausted_pt_date") == today_pt:
            self.hydrogen_daily_quota_exhausted = True
            self.active_model = self.fallback_model
            self.fallback_triggered = True
            self.fallback_reason = str(
                data.get("reason") or f"Persisted RPD quota exhausted for PT date {today_pt}"
            )

    def mark_hydrogen_exhausted(self, reason: str) -> None:
        """Trip the daily circuit breaker to route remaining same-day calls to fallback model."""
        self.hydrogen_daily_quota_exhausted = True
        self.active_model = self.fallback_model
        self.fallback_triggered = True
        self.fallback_reason = reason

        if not self.persist_state:
            return
        now_dt = self._now_fn()
        payload = {
            "hydrogen_exhausted_pt_date": self.current_pt_date(),
            "exhausted_at_ist": now_dt.astimezone(IST).isoformat(timespec="seconds"),
            "primary_model": self.primary_model,
            "fallback_model": self.fallback_model,
            "reason": reason[:400],
        }
        self.quota_state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.quota_state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.quota_state_path)

    def record_success(self, model_name: str) -> None:
        if model_name == self.primary_model:
            self.primary_calls += 1
        elif model_name == self.fallback_model:
            self.fallback_calls += 1

    def summary_dict(self) -> dict[str, Any]:
        return {
            "primary_model": self.primary_model,
            "fallback_model": self.fallback_model,
            "pt_date": self.current_pt_date(),
            "primary_calls": self.primary_calls,
            "fallback_calls": self.fallback_calls,
            "fallback_failures": self.fallback_failures,
            "fallback_triggered": self.fallback_triggered,
            "fallback_reason": self.fallback_reason,
        }

    def print_and_write_step_summary(self) -> None:
        """Print concise Gemini model usage summary and append to $GITHUB_STEP_SUMMARY if set."""
        s = self.summary_dict()
        print(
            f"[Gemini Summary] {s['primary_model']}: {s['primary_calls']} call(s) | "
            f"{s['fallback_model']}: {s['fallback_calls']} call(s) | "
            f"Daily Fallback Triggered: {'YES' if s['fallback_triggered'] else 'NO'}"
            + (f" ({s['fallback_reason']})" if s["fallback_reason"] else ""),
            flush=True,
        )
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
        if not summary_path:
            return
        lines = [
            "",
            "### Gemini Visual Audit Model Summary",
            f"- **PT Quota Date:** `{s['pt_date']}`",
            f"- **`{s['primary_model']}` calls:** {s['primary_calls']}",
            f"- **`{s['fallback_model']}` calls:** {s['fallback_calls']}",
            f"- **Skipped / Both exhausted:** {s['fallback_failures']}",
            f"- **Daily Quota Fallback Triggered:** {'Yes' if s['fallback_triggered'] else 'No'}",
        ]
        if s["fallback_reason"]:
            lines.append(f"- **429 Reason:** `{s['fallback_reason']}`")
        lines.append("")
        try:
            with Path(summary_path).open("a", encoding="utf-8") as fh:
                fh.write("\n".join(lines))
        except Exception:
            pass


def _extract_retry_delay_seconds(exc: Exception, full_text: str) -> float | None:
    """Parse API-provided retryDelay seconds from error details or message."""
    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        err_details = details.get("error", {}).get("details", []) if isinstance(details.get("error"), dict) else []
        if not err_details and isinstance(details.get("details"), list):
            err_details = details.get("details", [])
        for item in err_details if isinstance(err_details, list) else []:
            if isinstance(item, dict) and "retryDelay" in item:
                match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*s", str(item["retryDelay"]), re.IGNORECASE)
                if match:
                    return max(1.0, min(float(match.group(1)), 120.0))

    match = re.search(r"(?:retryDelay['\":\s]+|retry in\s+)([0-9]+(?:\.[0-9]+)?)\s*s", full_text, re.IGNORECASE)
    if match:
        return max(1.0, min(float(match.group(1)), 120.0))
    return None


def _classify_gemini_error(exc: Exception) -> dict[str, Any]:
    """Classify Gemini APIError / exception into daily RPD 429, transient RPM 429, or server/network error."""
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "")
    message = str(getattr(exc, "message", "") or "")
    details = getattr(exc, "details", None)
    try:
        details_text = json.dumps(details) if isinstance(details, (dict, list)) else str(details or "")
    except Exception:
        details_text = str(details or "")

    full_text = " | ".join(part for part in (str(code or ""), status, message, details_text, str(exc)) if part)
    full_lower = full_text.lower()

    # Collect quota violation strings specifically so "day" checks target quota metadata cleanly
    quota_blobs: list[str] = []
    if isinstance(details, dict):
        err_obj = details.get("error") if isinstance(details.get("error"), dict) else details
        err_details = err_obj.get("details") if isinstance(err_obj, dict) else None
        if isinstance(err_details, list):
            for entry in err_details:
                if not isinstance(entry, dict):
                    continue
                violations = entry.get("violations")
                if isinstance(violations, list):
                    for v in violations:
                        if isinstance(v, dict):
                            quota_blobs.append(json.dumps(v))

    quota_text_lower = (" ".join(quota_blobs) + " " + full_lower).lower()
    is_429 = (code == 429) or ("429" in full_text) or ("resource_exhausted" in full_lower)
    is_daily_quota = is_429 and (
        any(marker in quota_text_lower for marker in DAILY_QUOTA_MARKERS)
        or (bool(quota_blobs) and bool(re.search(r"\bday\b", " ".join(quota_blobs), re.IGNORECASE)))
        or bool(re.search(r"\bday\b", message or "", re.IGNORECASE))
    )
    retry_delay = _extract_retry_delay_seconds(exc, full_text)
    raw_error = f"{type(exc).__name__}: {exc}".strip().replace("\n", " ")
    summary = (message or str(exc)).strip().replace("\n", " ")[:240]

    return {
        "code": code,
        "status": status,
        "is_429": is_429,
        "is_daily_quota": is_daily_quota,
        "retry_delay": retry_delay,
        "summary": summary,
        "raw_error": raw_error[:500],
    }


def call_gemini_with_daily_fallback(
    client: Any,
    symbol: str,
    prompt: str,
    chart_b64: str,
    system_instruction: str,
    response_schema: dict[str, Any],
    tracker: GeminiQuotaTracker | None = None,
    candidate: dict[str, Any] | None = None,
    thinking_level: str = "low",
    sleep_fn: Callable[[float], None] = time.sleep,
    rpm_backoffs: tuple[float, ...] = (15.0, 35.0, 65.0),
    server_backoffs: tuple[float, ...] = (4.0, 12.0),
) -> tuple[dict[str, Any], str]:
    """Call gemini-4-hydrogen with smart RPM retry and daily-RPD fallback to gemini-3.5-flash-lite."""
    active_tracker = tracker or GeminiQuotaTracker(persist_state=False)
    safe_thinking = thinking_level if thinking_level in SUPPORTED_GEMINI4_THINKING_LEVELS else "low"

    def _invoke_model(model_name: str) -> dict[str, Any]:
        # Keep temperature omitted on both models; only send thinking_level to gemini-4-hydrogen (never to gemini-3.5-flash-lite).
        gen_cfg: dict[str, Any] = {}
        if model_name == active_tracker.primary_model:
            gen_cfg["thinking_level"] = safe_thinking
        interaction = client.interactions.create(
            model=model_name,
            input=[
                {"type": "text", "text": prompt},
                {
                    "type": "image",
                    "data": chart_b64,
                    "mime_type": "image/png",
                },
            ],
            system_instruction=system_instruction,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": response_schema,
            },
            generation_config=gen_cfg,
            store=False,
            timeout=45.0,
        )
        parsed = ChartVisualAudit.model_validate_json(interaction.output_text)
        data = parsed.model_dump()
        data["rationale"] = list(data["rationale"])[:2]
        return _apply_bearish_pattern_veto(data)

    def _graceful_skip(reason: str) -> tuple[dict[str, Any], str]:
        if candidate is not None:
            return _fallback_visual_audit(candidate, reason), "deterministic-fallback"
        raise RuntimeError(f"Gemini visual audit skipped for {symbol}: {reason}")

    # Phase 1: Try strict primary model unless RPD circuit breaker is already open for today (PT)
    if not active_tracker.hydrogen_daily_quota_exhausted:
        rpm_retries = 0
        server_retries = 0
        while True:
            try:
                data = _invoke_model(active_tracker.primary_model)
                active_tracker.record_success(active_tracker.primary_model)
                return data, active_tracker.primary_model
            except Exception as exc:
                info = _classify_gemini_error(exc)
                print(
                    f"  [{symbol} / {active_tracker.primary_model}] {info['raw_error']}",
                    flush=True,
                )
                if info["is_daily_quota"]:
                    print(
                        f"  [RPD EXHAUSTED] {active_tracker.primary_model} hit daily limit; "
                        f"switching to {active_tracker.fallback_model} for remainder of PT day.",
                        flush=True,
                    )
                    active_tracker.mark_hydrogen_exhausted(info["summary"])
                    break

                if info["is_429"]:
                    if rpm_retries < len(rpm_backoffs):
                        delay = info["retry_delay"] if info["retry_delay"] is not None else rpm_backoffs[rpm_retries]
                        rpm_retries += 1
                        print(
                            f"  [RPM 429] Retrying {active_tracker.primary_model} in {delay:.1f}s "
                            f"(retry {rpm_retries}/{len(rpm_backoffs)})...",
                            flush=True,
                        )
                        sleep_fn(delay)
                        continue
                    warn_msg = (
                        f"All {len(rpm_backoffs)} RPM retries exhausted on {active_tracker.primary_model} "
                        f"with 429: {info['summary']}"
                    )
                    print(f"  [WARN] {warn_msg}", flush=True)
                    active_tracker.mark_hydrogen_exhausted(warn_msg)
                    break

                # Case C: Non-quota errors (500/503/network/parse) retry briefly on primary model;
                # if retries fail, try fallback model for THIS stock without tripping the daily RPD breaker.
                if server_retries < len(server_backoffs):
                    delay = server_backoffs[server_retries]
                    server_retries += 1
                    sleep_fn(delay)
                    continue

                print(
                    f"  [WARN] {active_tracker.primary_model} failed with non-quota error for {symbol} "
                    f"({info['raw_error']}); falling back to {active_tracker.fallback_model} for this stock "
                    f"without tripping daily fallback.",
                    flush=True,
                )
                break

    # Phase 2: Fallback model (gemini-3.5-flash-lite)
    fb_rpm_retries = 0
    fb_server_retries = 0
    last_fb_summary = active_tracker.fallback_reason or "fallback failed"
    while True:
        try:
            data = _invoke_model(active_tracker.fallback_model)
            active_tracker.record_success(active_tracker.fallback_model)
            return data, active_tracker.fallback_model
        except Exception as exc:
            info = _classify_gemini_error(exc)
            last_fb_summary = info["raw_error"]
            print(
                f"  [{symbol} / {active_tracker.fallback_model}] {info['raw_error']}",
                flush=True,
            )
            if info["is_daily_quota"]:
                break
            if info["is_429"]:
                if fb_rpm_retries < len(rpm_backoffs):
                    delay = info["retry_delay"] if info["retry_delay"] is not None else rpm_backoffs[fb_rpm_retries]
                    fb_rpm_retries += 1
                    sleep_fn(delay)
                    continue
                break
            if fb_server_retries < len(server_backoffs):
                delay = server_backoffs[fb_server_retries]
                fb_server_retries += 1
                sleep_fn(delay)
                continue
            break

    active_tracker.fallback_failures += 1
    print(
        f"  [WARN] Both {active_tracker.primary_model} and {active_tracker.fallback_model} failed for {symbol}: "
        f"{last_fb_summary[:180]}. Skipping visual audit gracefully.",
        flush=True,
    )
    return _graceful_skip(f"Both models exhausted/failed: {last_fb_summary[:120]}")


def run_gemini_visual_audit(
    candidate: dict[str, Any],
    chart_path: Path,
    broker: str,
    max_net_risk_inr: float,
    skip_ai: bool = False,
    tracker: GeminiQuotaTracker | None = None,
    thinking_level: str = "low",
) -> tuple[dict[str, Any], str]:
    """Send chart PNG + quant JSON to gemini-4-hydrogen (with daily RPD fallback) for multimodal visual audit."""
    if skip_ai:
        return _fallback_visual_audit(candidate, "AI skipped via --skip-ai"), "deterministic-skip-ai"

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Export GEMINI_API_KEY, add it to .env, or pass --skip-ai for offline testing."
        )

    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=45_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    chart_b64 = base64.b64encode(chart_path.read_bytes()).decode("utf-8")

    # Compact JSON metrics for multimodal prompt (exclude df_daily)
    tl_summary = {
        k: {
            "timeframe": v["timeframe"],
            "kind": v["kind"],
            "color": v["color"],
            "y_today": v["y_today"],
            "touches": v["touches"],
            "distance_pct": v["distance_pct"],
        }
        for k, v in candidate["trendlines"].items()
        if v is not None
    }
    quant_payload = {
        "ticker": candidate["ticker"],
        "name": candidate["name"],
        "industry": candidate["industry"],
        "primary_setup": candidate["primary_setup"],
        "pattern_tag": candidate.get("pattern_tag", "NONE"),
        "swing_score": candidate["swing_score"],
        "setup_events": candidate["setup_events"],
        "trendlines": tl_summary,
        "indicators": candidate["indicators"],
        "levels": candidate["levels"],
        "sizing_summary": {
            "broker": broker,
            "max_net_risk_inr": max_net_risk_inr,
            "two_tranche_qty": [
                candidate["sizing"]["two_tranche"]["qty_1"],
                candidate["sizing"]["two_tranche"]["qty_2"],
            ],
            "two_tranche_rr": candidate["sizing"]["two_tranche"]["net_rr_ratio"],
            "single_shot_dip_qty": candidate["sizing"]["single_shot_dip"]["qty"],
            "pure_breakout_qty": candidate["sizing"]["pure_breakout"]["qty"],
        },
    }

    system_instruction = (
        "You are a senior NSE swing-trading chart auditor. "
        "Inspect the attached 180-day candlestick chart (Red=Monthly S/R, Purple=Weekly S/R, Blue=Daily S/R, Amber=20 EMA, White=50 SMA) "
        "alongside the deterministic Python quant JSON. "
        "Do NOT recalculate or alter any prices, quantities, or charges.\n\n"
        "First classify `chart_pattern` into exactly one enum value from:\n"
        "['Ascending Triangle', 'Falling Wedge', 'Symmetrical Triangle', 'Bull Flag / Channel', "
        "'Inverse H&S', 'Cup & Handle', 'Double Bottom', 'Head & Shoulders', 'Double Top', "
        "'Descending Triangle', 'Rising Wedge', 'None'].\n\n"
        "BEARISH PATTERN VETO RULE (CRITICAL):\n"
        "- If the chart clearly displays a bearish pattern (`Head & Shoulders`, `Double Top`, "
        "`Descending Triangle`, or `Rising Wedge`) near resistance or pressing against horizontal support, "
        "VETO `READY NOW` and downgrade `verdict` to `AVOID` (skip) — or `WAIT FOR BREAKOUT` ONLY "
        "for an unbroken `Descending Triangle` or `Rising Wedge` awaiting a decisive upside breakout.\n\n"
        "Apply this strict 4-gate evaluation checklist before assigning `verdict`:\n"
        "1. Structure Gate: Are at least 2 multi-timeframe trendline anchors genuinely respected without repeated candle-body slicing?\n"
        "2. Supply/Pattern Gate: Is there NO bearish reversal/continuation pattern (`Head & Shoulders`, `Double Top`, `Descending Triangle`, `Rising Wedge`) AND NO heavy upper-wick supply rejection blocking upside?\n"
        "3. Actionability Gate: Does price match the trigger right now (BREAKOUT 0..+3% with >=1.25x volume, RETEST within ±1.8%, or SUPPORT_BOUNCE green candle with RSI 42–66)?\n"
        "4. Risk-Reward Gate: Is visual & computed R:R cleanly >= 1.8?\n\n"
        "Decision mapping (choose one exact enum value):\n"
        "- READY NOW: Passes ALL 4 gates cleanly right now (never choose READY NOW if a bearish pattern is present).\n"
        "- WAIT FOR BREAKOUT: Passes Gate 1 & 4, coiled just below resistance (or unbroken Descending Triangle / Rising Wedge) awaiting breakout close + volume.\n"
        "- WAIT FOR PULLBACK: Passes Gate 1 & 4, but extended above support or showing mild profit-taking needing a dip.\n"
        "- AVOID: Fails Gate 1, 2 (bearish pattern / supply rejection), or 4 (skip this setup)."
    )

    prompt = (
        "Audit the attached chart for classical chart patterns and the 4-gate checklist, then return strict JSON.\n\n"
        f"Quant Metrics:\n{json.dumps(quant_payload, indent=2)}\n\n"
        "Always populate `chart_pattern`, `verdict` in ['READY NOW', 'WAIT FOR BREAKOUT', 'WAIT FOR PULLBACK', 'AVOID'], "
        "and `verdict_reason` with a concrete 1-sentence justification citing the pattern and which checklist gates passed or failed."
    )

    audit_schema = ChartVisualAudit.model_json_schema()
    if isinstance(audit_schema.get("properties"), dict):
        if "verdict" in audit_schema["properties"]:
            audit_schema["properties"]["verdict"] = {
                "type": "string",
                "enum": ["READY NOW", "WAIT FOR BREAKOUT", "WAIT FOR PULLBACK", "AVOID"],
                "description": "Strict readiness verdict enum from the 4-gate visual checklist.",
            }
        if "chart_pattern" in audit_schema["properties"]:
            audit_schema["properties"]["chart_pattern"] = {
                "type": "string",
                "enum": CHART_PATTERN_ENUM,
                "description": "Dominant classical chart pattern visible on the 180-day chart.",
            }

    return call_gemini_with_daily_fallback(
        client=client,
        symbol=candidate["symbol"],
        prompt=prompt,
        chart_b64=chart_b64,
        system_instruction=system_instruction,
        response_schema=audit_schema,
        tracker=tracker,
        candidate=candidate,
        thinking_level=thinking_level,
    )


def _cleanup_stale_charts(charts_dir: Path, keep_filenames: set[str] | None = None) -> None:
    """Delete stale chart PNGs from previous runs so repo stays lightweight."""
    if not charts_dir.exists():
        return
    keep = keep_filenames or set()
    for png in charts_dir.glob("*.png"):
        if png.name not in keep:
            png.unlink(missing_ok=True)


def run_pipeline(
    config_path: Path = DEFAULT_CONFIG_PATH,
    nifty100_path: Path = DEFAULT_NIFTY100_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
    skip_ai: bool = False,
    quota_state_path: Path | None = None,
    trendlines_state_path: Path | None = None,
    now_ist: datetime | None = None,
    include_live: bool = False,
) -> dict[str, Any]:
    """Run Stage 1 scanner -> Stage 2 mplfinance charts + Gemini visual audit -> swing_plan.json."""
    resolved_quota_path = quota_state_path or (output_path.parent / "gemini_quota_state.json")
    resolved_tl_path = trendlines_state_path or (output_path.parent / "trendlines_state.json")
    stage1 = run_stage1_scan(
        config_path=config_path,
        nifty100_path=nifty100_path,
        trendlines_state_path=resolved_tl_path,
        previous_swing_plan_path=output_path,
        now_ist=now_ist,
        include_live=include_live,
    )
    cfg = stage1["config"]
    shortlist = stage1["shortlist"]
    gemini_settings = resolve_gemini_settings(config_path)
    tracker = GeminiQuotaTracker(
        primary_model=gemini_settings["primary_model"],
        fallback_model=gemini_settings["fallback_model"],
        quota_state_path=resolved_quota_path,
        persist_state=not skip_ai,
    )

    # Clean stale PNGs only after Stage 1 succeeded (so Yahoo errors leave prior charts intact)
    _cleanup_stale_charts(charts_dir, keep_filenames=set())

    stocks_out: list[dict[str, Any]] = []
    models_used: set[str] = set()

    for idx, cand in enumerate(shortlist):
        symbol = cand["symbol"]
        print(f"[Stage 2] ({idx + 1}/{len(shortlist)}) Rendering chart for {symbol}...", flush=True)
        chart_path = render_trendline_chart(cand, charts_dir)

        if not skip_ai and idx > 0:
            print(f"[Stage 2] Sleeping {INTER_CALL_SLEEP_SECONDS:.0f}s for Gemini Free Tier pacing...", flush=True)
            time.sleep(INTER_CALL_SLEEP_SECONDS)

        print(f"[Stage 2] Running visual audit for {symbol} (active: {tracker.active_model})...", flush=True)
        audit, model_used = run_gemini_visual_audit(
            candidate=cand,
            chart_path=chart_path,
            broker=cfg["broker"],
            max_net_risk_inr=cfg["max_net_risk_inr"],
            skip_ai=skip_ai,
            tracker=tracker,
            thinking_level=gemini_settings["thinking_level"],
        )
        models_used.add(model_used)

        # Serialize compact 90-day OHLC tail for reproducible historical SVG chart rendering
        df_tail = cand["df_daily"].tail(90)
        compact_candles = [
            [
                ts.strftime("%Y-%m-%d"),
                round(float(row["Open"]), 2),
                round(float(row["High"]), 2),
                round(float(row["Low"]), 2),
                round(float(row["Close"]), 2),
            ]
            for ts, row in df_tail.iterrows()
        ]

        # Strip raw DataFrame before serializing JSON
        cand_clean = {k: v for k, v in cand.items() if k != "df_daily"}
        cand_clean["chart_path"] = f"./charts/{symbol}.png"
        cand_clean["candles"] = compact_candles
        cand_clean["audit_model"] = model_used
        cand_clean["ai_analysis"] = audit
        stocks_out.append(cand_clean)

    # Sort READY NOW first, then WAIT FOR BREAKOUT, WAIT FOR PULLBACK, AVOID (preserving score desc within tier)
    verdict_rank = {
        "READY NOW": 0,
        "WAIT FOR BREAKOUT": 1,
        "WAIT FOR PULLBACK": 2,
        "AVOID": 3,
    }
    stocks_out.sort(
        key=lambda s: (
            verdict_rank.get(s["ai_analysis"]["verdict"], 9),
            -s["swing_score"],
            -s["best_rr"],
        )
    )

    ready_now_count = sum(1 for s in stocks_out if s["ai_analysis"]["verdict"] == "READY NOW")
    wait_count = sum(
        1 for s in stocks_out if s["ai_analysis"]["verdict"] in ("WAIT FOR BREAKOUT", "WAIT FOR PULLBACK")
    )
    avoid_count = sum(1 for s in stocks_out if s["ai_analysis"]["verdict"] == "AVOID")

    summary_text = (
        f"Scanned {stage1['total_scanned']} stocks → "
        f"{len(stocks_out)} Shortlisted → "
        f"{ready_now_count} READY NOW"
    )

    now_ist = datetime.now(IST)
    signal_date = (
        max(s["indicators"]["candle_date"] for s in stocks_out)
        if stocks_out
        else now_ist.strftime("%Y-%m-%d")
    )
    payload = {
        "meta": {
            "signal_date": signal_date,
            "generated_at_ist": now_ist.strftime("%d %b %Y, %I:%M %p IST"),
            "generated_at_iso": now_ist.isoformat(timespec="seconds"),
            "model": ", ".join(sorted(models_used)) if models_used else PRIMARY_MODEL,
            "gemini_summary": tracker.summary_dict(),
            "market_regime": stage1.get("market_regime"),
            "capital_inr": cfg["capital_inr"],
            "max_net_risk_inr": cfg["max_net_risk_inr"],
            "broker": cfg["broker"],
            "broker_fees": BROKER_FEE_CONFIG,
            "max_ai_candidates": cfg["max_ai_candidates"],
            "pinned_watchlist": cfg["pinned_watchlist"],
            "scan_summary": {
                "summary_text": summary_text,
                "total_scanned": stage1["total_scanned"],
                "ohlcv_fetched": stage1["ohlcv_fetched"],
                "qualifying_count": stage1["qualifying_count"],
                "shortlisted_count": len(stocks_out),
                "ready_now_count": ready_now_count,
                "wait_count": wait_count,
                "avoid_count": avoid_count,
                "setup_counts": stage1["setup_counts"],
            },
        },
        "market_regime": stage1.get("market_regime"),
        "stocks": stocks_out,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    tmp_path.replace(output_path)

    # Save date-wise snapshot & update history/index.json for paper-trade traceback
    _write_history_snapshot(output_path.parent / "history", signal_date, payload)

    if not skip_ai:
        tracker.print_and_write_step_summary()

    return payload


def _write_history_snapshot(history_dir: Path, signal_date: str, payload: dict[str, Any]) -> None:
    """Persist date-wise signal snapshot and update reverse-chronological history index."""
    history_dir.mkdir(parents=True, exist_ok=True)
    snap_path = history_dir / f"{signal_date}.json"
    tmp_snap = snap_path.with_suffix(".json.tmp")
    with tmp_snap.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    tmp_snap.replace(snap_path)

    index_path = history_dir / "index.json"
    existing_entries: list[dict[str, Any]] = []
    if index_path.is_file():
        try:
            idx_data = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(idx_data.get("dates"), list):
                existing_entries = [e for e in idx_data["dates"] if isinstance(e, dict) and e.get("date") != signal_date]
        except Exception:
            existing_entries = []

    scan_sum = payload["meta"]["scan_summary"]
    ready_syms = [
        s["symbol"] for s in payload["stocks"] if s["ai_analysis"]["verdict"] == "READY NOW"
    ]
    all_syms = [s["symbol"] for s in payload["stocks"]]

    new_entry = {
        "date": signal_date,
        "generated_at_ist": payload["meta"]["generated_at_ist"],
        "summary_text": scan_sum["summary_text"],
        "ready_now_count": scan_sum["ready_now_count"],
        "shortlisted_count": scan_sum["shortlisted_count"],
        "ready_symbols": ready_syms,
        "all_symbols": all_syms,
    }
    merged = sorted([new_entry, *existing_entries], key=lambda e: str(e.get("date", "")), reverse=True)

    tmp_idx = index_path.with_suffix(".json.tmp")
    with tmp_idx.open("w", encoding="utf-8") as fh:
        json.dump({"dates": merged}, fh, indent=2, ensure_ascii=False)
    tmp_idx.replace(index_path)


def main() -> int:
    load_dotenv_if_present()
    parser = argparse.ArgumentParser(description="Run 2-Stage Nifty 100 Trendline Scanner + Visual Audit.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.json")
    parser.add_argument("--nifty100", type=Path, default=DEFAULT_NIFTY100_PATH, help="Path to nifty100.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Path to swing_plan.json")
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR, help="Directory for chart PNGs")
    parser.add_argument("--skip-ai", action="store_true", help="Skip Gemini API calls (offline test mode).")
    parser.add_argument("--include-live", action="store_true", help="Include unclosed intraday/week/month bars (testing only).")
    args = parser.parse_args()

    try:
        payload = run_pipeline(
            config_path=args.config,
            nifty100_path=args.nifty100,
            output_path=args.output,
            charts_dir=args.charts_dir,
            skip_ai=args.skip_ai,
            include_live=args.include_live,
        )
        print(
            f"[OK] {payload['meta']['scan_summary']['summary_text']} "
            f"at {payload['meta']['generated_at_ist']}"
        )
        return 0
    except YahooFinanceFetchError as exc:
        print(f"[ERROR] Yahoo Finance error — skipped overwriting {args.output}: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] Pipeline failed — skipped overwriting {args.output}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
