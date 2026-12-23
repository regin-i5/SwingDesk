#!/usr/bin/env python3
"""Pluggable Market Data Provider Layer for NSE Intraday 5-Minute OHLCV Candles."""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")


class MarketDataError(RuntimeError):
    """Raised when an intraday market data provider fails or returns invalid data."""


class MarketDataProvider(ABC):
    """Abstract base class for intraday 5-minute OHLCV candle providers."""

    @abstractmethod
    def get_intraday_5m(self, symbol: str, lookback_days: int = 5) -> pd.DataFrame:
        """Fetch IST-timezone-aware 5-minute OHLCV candles for an NSE symbol.

        Returns a DataFrame indexed by tz-aware Asia/Kolkata DatetimeIndex with columns:
        ['Open', 'High', 'Low', 'Close', 'Volume'].
        """

    def get_daily_ohlcv(self, symbol: str, period: str = "1y") -> pd.DataFrame | None:
        """Optional daily OHLCV hook used to refresh index (^NSEI) regime."""
        return None


class YFinanceProvider(MarketDataProvider):
    """Yahoo Finance 5-minute intraday provider (default zero-cost feed)."""

    def __init__(self, max_retries: int = 3) -> None:
        self.max_retries = max(1, max_retries)

    @staticmethod
    def _ensure_ns_ticker(symbol: str) -> str:
        clean = symbol.strip().upper()
        return clean if clean.endswith(".NS") or clean.endswith(".BO") else f"{clean}.NS"

    def get_intraday_5m(self, symbol: str, lookback_days: int = 5) -> pd.DataFrame:
        ticker = self._ensure_ns_ticker(symbol)
        period = f"{max(1, min(60, int(lookback_days)))}d"
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                df = yf.Ticker(ticker).history(
                    period=period,
                    interval="5m",
                    auto_adjust=True,
                    prepost=False,
                )
                if df is None or df.empty:
                    raise MarketDataError(f"Empty 5m OHLCV response from Yahoo Finance for {ticker}.")

                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)

                required = ["Open", "High", "Low", "Close", "Volume"]
                missing = [col for col in required if col not in df.columns]
                if missing:
                    raise MarketDataError(f"Missing columns {missing} for {ticker}.")

                out = df[required].dropna(subset=["Open", "High", "Low", "Close"]).copy()
                if out.empty:
                    raise MarketDataError(f"All 5m candles had NaN prices for {ticker}.")

                idx = pd.to_datetime(out.index)
                if idx.tz is None:
                    idx = idx.tz_localize(IST)
                else:
                    idx = idx.tz_convert(IST)
                out.index = idx
                out = out.sort_index()
                return out
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(1.5 * attempt)

        raise MarketDataError(f"YFinanceProvider failed for {ticker}: {last_err}")

    def get_daily_ohlcv(self, symbol: str, period: str = "1y") -> pd.DataFrame | None:
        """Fetch daily OHLCV for an index (e.g. ^NSEI) or NSE symbol via Yahoo Finance."""
        clean = symbol.strip().upper()
        ticker = clean if (clean.startswith("^") or clean.endswith(".NS") or clean.endswith(".BO")) else f"{clean}.NS"
        for attempt in range(1, self.max_retries + 1):
            try:
                df = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
                if df is None or df.empty:
                    return None
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                idx = pd.to_datetime(df.index)
                if idx.tz is None:
                    idx = idx.tz_localize(IST)
                else:
                    idx = idx.tz_convert(IST)
                out = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).copy()
                out.index = idx
                return out.sort_index()
            except Exception:
                if attempt < self.max_retries:
                    time.sleep(1.0 * attempt)
        return None


class UpstoxProvider(MarketDataProvider):
    """Upstox v2 Intraday 5-minute OHLCV scaffold (requires UPSTOX_ANALYTICS_TOKEN).

    To migrate from Yahoo Finance to Upstox:
      1. Set UPSTOX_ANALYTICS_TOKEN in GitHub Actions Secrets / environment.
      2. Map NSE symbol -> instrument_key (e.g., NSE_EQ|INE...).
      3. Set "data_provider": "upstox" in data/paper_funds.json.
    """

    def __init__(self, token: str | None = None) -> None:
        self.token = (token or os.environ.get("UPSTOX_ANALYTICS_TOKEN", "")).strip()

    def get_intraday_5m(self, symbol: str, lookback_days: int = 5) -> pd.DataFrame:
        if not self.token:
            raise MarketDataError(
                "UPSTOX_ANALYTICS_TOKEN is not set. Set it in env or switch data_provider to 'yfinance'."
            )
        # Example Upstox v2 API scaffold:
        #   GET https://api.upstox.com/v2/historical-candle/intraday/{instrument_key}/5minute
        #   Headers: {"Authorization": f"Bearer {self.token}", "Accept": "application/json"}
        #   Parse data.candles -> [timestamp, open, high, low, close, volume, oi]
        #   Convert timestamps to ZoneInfo("Asia/Kolkata") and return DataFrame['Open','High','Low','Close','Volume'].
        raise NotImplementedError(
            f"UpstoxProvider scaffold is ready for {symbol} (lookback={lookback_days}d); "
            "implement instrument_key lookup and HTTP candle parsing when activating Upstox feed."
        )


def get_market_data_provider(provider_name: str = "yfinance") -> MarketDataProvider:
    """Factory returning the configured MarketDataProvider implementation."""
    cleaned = provider_name.strip().lower()
    if cleaned == "yfinance":
        return YFinanceProvider()
    if cleaned == "upstox":
        return UpstoxProvider()
    raise ValueError(f"Unsupported data_provider '{provider_name}'. Expected 'yfinance' or 'upstox'.")
