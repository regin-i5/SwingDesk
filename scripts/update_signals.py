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
import sys
import time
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
        YahooFinanceFetchError,
        project_line_at,
        run_stage1_scan,
    )
except ImportError:
    from trendline_scanner import (
        BROKER_FEE_CONFIG,
        DEFAULT_CONFIG_PATH,
        DEFAULT_NIFTY100_PATH,
        YahooFinanceFetchError,
        project_line_at,
        run_stage1_scan,
    )

IST = ZoneInfo("Asia/Kolkata")
ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = ROOT_DIR / "docs" / "data" / "swing_plan.json"
DEFAULT_CHARTS_DIR = ROOT_DIR / "docs" / "charts"

GEMINI_MODEL = "gemini-4-hydrogen"
GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash-lite",)
INTER_CALL_SLEEP_SECONDS = 8.0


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
    verdict_reason: str = Field(
        description="1 clear sentence explaining specifically why this stock received its verdict, citing the trigger condition, trendline touch/breakout, and volume or chart quality."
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


def _fallback_visual_audit(candidate: dict[str, Any], reason: str) -> dict[str, Any]:
    ind = candidate["indicators"]
    lvl = candidate["levels"]
    setup = candidate["primary_setup"]
    vol = ind["volume_vs_20d_avg"]

    if setup == "BREAKOUT" and vol >= 1.25:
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
        "verdict_reason": verdict_reason,
        "trendline_audit": f"Algorithmic non-body-cutting Red/Purple/Blue lines rendered cleanly ({reason}).",
        "rationale": [
            f"{setup} detected near ₹{ind['last_close']:,.2f} with RSI(14) at {ind['rsi_14']:.1f} and {vol:.2f}x 20D volume.",
            f"Two-Tranche Entry 1 at ₹{lvl['entry_1']:,.2f} / Entry 2 at ₹{lvl['entry_2']:,.2f} targets ₹{lvl['target_2']:,.2f} (R:R {candidate['best_rr']:.2f}x).",
        ],
        "time_stop_rule": f"Exit if trade fails to progress toward Target 1 within 10 trading days or closes below SL 1 (₹{lvl['sl_1']:,.2f}).",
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


def run_gemini_visual_audit(
    candidate: dict[str, Any],
    chart_path: Path,
    broker: str,
    max_net_risk_inr: float,
    skip_ai: bool = False,
) -> tuple[dict[str, Any], str]:
    """Send chart PNG + quant JSON to gemini-4-hydrogen for multimodal visual audit."""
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
        "Do NOT recalculate or alter any prices, quantities, or charges. "
        "Critically evaluate visual chart quality: clean multi-touch trendlines vs sloppy/forced lines, "
        "upper-wick rejection signs near resistance, and false-breakout risk."
    )

    prompt = (
        "Audit the attached chart and deterministic setup metrics, then return the structured JSON verdict.\n\n"
        f"Quant Metrics:\n{json.dumps(quant_payload, indent=2)}\n\n"
        "Verdict guidance:\n"
        "- READY NOW: Clean trendline structure on the chart + actionable entry right now (valid breakout with volume, clean retest, or strong support bounce).\n"
        "- WAIT FOR BREAKOUT: Good chart structure coiled below resistance needing a trigger break.\n"
        "- WAIT FOR PULLBACK: Extended from support or showing upper-wick supply needing a pullback.\n"
        "- AVOID: Sloppy trendlines, heavy upper-wick rejection, weak structure, or poor visual R:R.\n"
        "Always populate `verdict_reason` with a concrete 1-sentence justification of why you chose that exact verdict."
    )

    models_to_try = [GEMINI_MODEL, *GEMINI_FALLBACK_MODELS]
    last_err: Exception | None = None

    for model_name in models_to_try:
        gen_cfg: dict[str, Any] = {"temperature": 0.2}
        if model_name.startswith("gemini-4"):
            gen_cfg["thinking_level"] = "low"

        # Exponential backoff for Free Tier RPM spikes; fast fallback if daily quota (20 RPD) is exhausted
        for attempt, backoff in enumerate((4.0, 12.0, 24.0), start=1):
            try:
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
                        "schema": ChartVisualAudit.model_json_schema(),
                    },
                    generation_config=gen_cfg,
                    store=False,
                    timeout=45.0,
                )
                parsed = ChartVisualAudit.model_validate_json(interaction.output_text)
                data = parsed.model_dump()
                data["rationale"] = list(data["rationale"])[:2]
                return data, model_name
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                print(f"  [{candidate['symbol']} / {model_name} attempt {attempt}] {err_str[:200]}", flush=True)
                is_daily_quota = "per day" in err_str.lower() or "14h" in err_str.lower()
                is_transient = "429" in err_str or "503" in err_str or "resource_exhausted" in err_str.lower()
                if is_daily_quota or "503" in err_str:
                    break
                if is_transient and attempt < 3:
                    time.sleep(backoff)
                    continue
                if attempt < 3:
                    time.sleep(backoff)

    raise RuntimeError(f"Gemini visual audit failed for {candidate['symbol']}: {last_err}")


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
) -> dict[str, Any]:
    """Run Stage 1 scanner -> Stage 2 mplfinance charts + Gemini visual audit -> swing_plan.json."""
    stage1 = run_stage1_scan(config_path=config_path, nifty100_path=nifty100_path)
    cfg = stage1["config"]
    shortlist = stage1["shortlist"]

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

        print(f"[Stage 2] Running visual audit for {symbol}...", flush=True)
        audit, model_used = run_gemini_visual_audit(
            candidate=cand,
            chart_path=chart_path,
            broker=cfg["broker"],
            max_net_risk_inr=cfg["max_net_risk_inr"],
            skip_ai=skip_ai,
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
            "model": ", ".join(sorted(models_used)) if models_used else GEMINI_MODEL,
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
        "stocks": stocks_out,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    tmp_path.replace(output_path)

    # Save date-wise snapshot & update history/index.json for paper-trade traceback
    _write_history_snapshot(output_path.parent / "history", signal_date, payload)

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
    args = parser.parse_args()

    try:
        payload = run_pipeline(
            config_path=args.config,
            nifty100_path=args.nifty100,
            output_path=args.output,
            charts_dir=args.charts_dir,
            skip_ai=args.skip_ai,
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
