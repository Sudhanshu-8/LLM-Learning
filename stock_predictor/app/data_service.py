"""Yahoo Finance data acquisition for NSE symbols."""

from __future__ import annotations

import logging
import math
import threading
import time as time_module
from datetime import datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from app.config import (
    MARKET_CONTEXT_SYMBOLS,
    SECTOR_INDEX_BY_STOCK,
    SETTINGS,
)
from app.database import DatabaseManager
from app.models import QuoteResponse
from app.utils import DataDownloadError, normalize_symbol, utc_now_iso


LOGGER = logging.getLogger(__name__)
EXPECTED_COLUMNS = ("open", "high", "low", "close", "volume")


class MarketDataService:
    """Download, normalize, validate, and persist 15-minute NSE candles."""

    def __init__(self, database: DatabaseManager) -> None:
        self.database = database
        self._quote_cache: dict[str, tuple[float, QuoteResponse]] = {}
        self._quote_lock = threading.RLock()
        self._news_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._news_lock = threading.RLock()
        self._context_cache: dict[
            tuple[str, str, str],
            tuple[float, pd.DataFrame],
        ] = {}
        self._context_lock = threading.RLock()

    def download(
        self,
        symbol: str,
        period: str = SETTINGS.default_period,
        interval: str = SETTINGS.default_interval,
        completed_only: bool = True,
    ) -> pd.DataFrame:
        """Download adjusted intraday candles from Yahoo Finance."""
        normalized_symbol = normalize_symbol(symbol)
        try:
            frame = yf.download(
                normalized_symbol,
                period=period,
                interval=interval,
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=20,
                multi_level_index=False,
            )
        except Exception as exc:
            LOGGER.exception("Download failed for %s", normalized_symbol)
            raise DataDownloadError(
                f"Could not download data for {normalized_symbol}."
            ) from exc

        frame = self._normalize_frame(frame)
        if completed_only:
            frame = self._drop_incomplete_candle(frame, interval)
        if frame.empty:
            raise DataDownloadError(
                f"Yahoo Finance returned no usable data for {normalized_symbol}."
            )

        self.database.upsert_stocks(normalized_symbol, frame)
        return frame

    def market_context(
        self,
        symbol: str,
        period: str = SETTINGS.default_period,
        interval: str = SETTINGS.default_interval,
    ) -> pd.DataFrame:
        """Download NIFTY, India VIX, and the stock's sector index."""
        normalized_symbol = normalize_symbol(symbol)
        sector_symbol = SECTOR_INDEX_BY_STOCK.get(
            normalized_symbol,
            MARKET_CONTEXT_SYMBOLS["nifty"],
        )
        cache_key = (sector_symbol, period, interval)
        with self._context_lock:
            cached = self._context_cache.get(cache_key)
            if (
                cached is not None
                and time_module.monotonic() - cached[0] < 60
            ):
                return cached[1].copy()

        symbols = [
            MARKET_CONTEXT_SYMBOLS["nifty"],
            MARKET_CONTEXT_SYMBOLS["vix"],
            sector_symbol,
        ]
        try:
            frame = yf.download(
                list(dict.fromkeys(symbols)),
                period=period,
                interval=interval,
                auto_adjust=True,
                progress=False,
                threads=True,
                timeout=30,
            )
        except Exception as exc:
            LOGGER.exception(
                "Market context download failed for %s",
                normalized_symbol,
            )
            raise DataDownloadError(
                f"Could not download market context for {normalized_symbol}."
            ) from exc

        context = self._normalize_context_frame(frame, sector_symbol)
        context = self._drop_incomplete_candle(context, interval)
        if context.empty:
            raise DataDownloadError(
                f"Yahoo Finance returned no market context for "
                f"{normalized_symbol}."
            )
        with self._context_lock:
            self._context_cache[cache_key] = (
                time_module.monotonic(),
                context.copy(),
            )
        return context

    def latest_quote(self, symbol: str) -> QuoteResponse:
        """Return the latest available quote with a short in-memory cache."""
        normalized_symbol = normalize_symbol(symbol)
        now = time_module.monotonic()
        with self._quote_lock:
            cached = self._quote_cache.get(normalized_symbol)
            if cached and now - cached[0] < SETTINGS.quote_cache_seconds:
                return cached[1]

        try:
            ticker = yf.Ticker(normalized_symbol)
            intraday = ticker.history(
                period="1d",
                interval="1m",
                auto_adjust=False,
                prepost=False,
                timeout=10,
            )
            fast_info = ticker.fast_info
        except Exception as exc:
            LOGGER.exception("Quote download failed for %s", normalized_symbol)
            raise DataDownloadError(
                f"Could not download a quote for {normalized_symbol}."
            ) from exc

        intraday_price, last_trade_time = self._intraday_quote(intraday)
        fast_price = self._finite_float(
            self._fast_info_value(fast_info, "last_price")
        )
        price = fast_price if fast_price is not None else intraday_price
        if price is None:
            raise DataDownloadError(
                f"Yahoo Finance returned no usable quote for "
                f"{normalized_symbol}."
            )

        previous_close = self._finite_float(
            self._fast_info_value(fast_info, "previous_close")
        )
        change = None
        change_percent = None
        if previous_close not in (None, 0):
            change = price - previous_close
            change_percent = (change / previous_close) * 100

        response = QuoteResponse(
            symbol=normalized_symbol,
            price=round(price, 2),
            previous_close=(
                round(previous_close, 2)
                if previous_close is not None
                else None
            ),
            change=round(change, 2) if change is not None else None,
            change_percent=(
                round(change_percent, 2)
                if change_percent is not None
                else None
            ),
            currency=str(
                self._fast_info_value(fast_info, "currency") or "INR"
            ),
            exchange=str(
                self._fast_info_value(fast_info, "exchange") or "NSE"
            ),
            market_state=self._nse_market_state(),
            last_trade_time=last_trade_time,
            retrieved_at=utc_now_iso(),
            source="Yahoo Finance via yfinance",
            is_delayed=True,
            disclaimer=(
                "Public Yahoo Finance quotes may be delayed or stale. "
                "Do not use this feed for trade execution."
            ),
        )
        with self._quote_lock:
            self._quote_cache[normalized_symbol] = (
                time_module.monotonic(),
                response,
            )
        return response

    def news_sentiment(self, symbol: str) -> dict[str, Any]:
        """Return a lightweight Yahoo Finance news sentiment summary."""
        normalized_symbol = normalize_symbol(symbol)
        now = time_module.monotonic()
        with self._news_lock:
            cached = self._news_cache.get(normalized_symbol)
            if cached and now - cached[0] < SETTINGS.news_cache_seconds:
                return dict(cached[1])

        sentiment = {
            "score": 0.0,
            "headline_count": 0,
            "label": "Neutral",
            "source": "Yahoo Finance via yfinance",
        }
        try:
            news_items = list(yf.Ticker(normalized_symbol).news or [])[:10]
        except Exception:
            LOGGER.exception("News download failed for %s", normalized_symbol)
            news_items = []

        if news_items:
            sentiment.update(self._score_news_items(news_items))

        with self._news_lock:
            self._news_cache[normalized_symbol] = (
                now,
                dict(sentiment),
            )
        return sentiment

    @staticmethod
    def _normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
        """Normalize yfinance columns and index across library versions."""
        if frame is None or frame.empty:
            return pd.DataFrame(columns=EXPECTED_COLUMNS)

        normalized = frame.copy()
        if isinstance(normalized.columns, pd.MultiIndex):
            normalized.columns = normalized.columns.get_level_values(0)
        normalized.columns = [
            str(column).strip().lower().replace(" ", "_")
            for column in normalized.columns
        ]

        missing = set(EXPECTED_COLUMNS) - set(normalized.columns)
        if missing:
            raise DataDownloadError(
                "Downloaded data is missing columns: "
                + ", ".join(sorted(missing))
            )

        normalized = normalized.loc[:, EXPECTED_COLUMNS]
        normalized.index = pd.to_datetime(normalized.index)
        if normalized.index.tz is not None:
            normalized.index = (
                normalized.index
                .tz_convert("Asia/Kolkata")
                .tz_localize(None)
            )
        normalized.index.name = "date"
        normalized = normalized.apply(pd.to_numeric, errors="coerce")
        normalized = normalized.replace([float("inf"), float("-inf")], pd.NA)
        normalized = normalized.dropna(subset=list(EXPECTED_COLUMNS))
        normalized = normalized[~normalized.index.duplicated(keep="last")]
        return normalized.sort_index()

    @staticmethod
    def _drop_incomplete_candle(
        frame: pd.DataFrame,
        interval: str,
    ) -> pd.DataFrame:
        """Exclude the currently forming candle."""
        if frame.empty:
            return frame

        now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
        last_start = pd.Timestamp(frame.index[-1]).to_pydatetime()
        if interval.endswith("m"):
            duration = timedelta(minutes=int(interval[:-1]))
        elif interval.endswith("h"):
            duration = timedelta(hours=int(interval[:-1]))
        else:
            duration = timedelta(days=1)
        if last_start + duration > now_ist.replace(tzinfo=None):
            return frame.iloc[:-1]
        return frame

    @staticmethod
    def _normalize_context_frame(
        frame: pd.DataFrame,
        sector_symbol: str,
    ) -> pd.DataFrame:
        """Normalize close values for market and sector context."""
        if frame is None or frame.empty:
            return pd.DataFrame(
                columns=["nifty_close", "vix_close", "sector_close"]
            )
        if isinstance(frame.columns, pd.MultiIndex):
            close = frame["Close"].copy()
        elif "Close" in frame.columns:
            close = frame[["Close"]].copy()
            close.columns = [MARKET_CONTEXT_SYMBOLS["nifty"]]
        else:
            raise DataDownloadError(
                "Market context data is missing Close values."
            )

        required = {
            "nifty_close": MARKET_CONTEXT_SYMBOLS["nifty"],
            "vix_close": MARKET_CONTEXT_SYMBOLS["vix"],
            "sector_close": sector_symbol,
        }
        normalized = pd.DataFrame(index=pd.to_datetime(close.index))
        for output_name, source_symbol in required.items():
            if source_symbol not in close.columns:
                raise DataDownloadError(
                    f"Market context is missing {source_symbol}."
                )
            normalized[output_name] = pd.to_numeric(
                close[source_symbol],
                errors="coerce",
            )
        if normalized.index.tz is not None:
            normalized.index = (
                normalized.index
                .tz_convert("Asia/Kolkata")
                .tz_localize(None)
            )
        normalized.index.name = "date"
        return normalized.dropna().sort_index()

    @staticmethod
    def _fast_info_value(fast_info: Any, key: str) -> Any:
        """Read a yfinance FastInfo value without assuming dict methods."""
        try:
            return fast_info[key]
        except (KeyError, TypeError, AttributeError):
            return None

    @staticmethod
    def _finite_float(value: Any) -> float | None:
        """Return a finite float or None."""
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    @staticmethod
    def _score_news_items(items: list[dict[str, Any]]) -> dict[str, Any]:
        """Score recent headlines with a compact sentiment lexicon."""
        positive = {
            "beat",
            "beats",
            "booming",
            "buyback",
            "bullish",
            "deal",
            "growth",
            "improves",
            "improving",
            "gain",
            "gains",
            "good",
            "great",
            "impress",
            "impressive",
            "optimistic",
            "outperform",
            "profit",
            "profits",
            "record",
            "recover",
            "recovery",
            "strong",
            "surge",
            "surges",
            "upgrade",
            "upgrades",
            "win",
            "wins",
        }
        negative = {
            "bearish",
            "cuts",
            "cut",
            "decline",
            "declines",
            "delay",
            "delays",
            "downgrade",
            "downgrades",
            "drop",
            "drops",
            "fall",
            "falls",
            "fraud",
            "headwind",
            "headwinds",
            "lawsuit",
            "loss",
            "losses",
            "miss",
            "misses",
            "negative",
            "probe",
            "risk",
            "slump",
            "slowdown",
            "weak",
            "warning",
        }
        total_score = 0.0
        matched_terms = 0
        headline_count = 0
        for item in items:
            text_parts = [str(item.get("title") or "")]
            summary = item.get("summary") or item.get("content")
            if isinstance(summary, str):
                text_parts.append(summary)
            text = " ".join(text_parts).lower()
            headline_count += 1
            for word in positive:
                matches = text.count(word)
                if matches:
                    total_score += matches
                    matched_terms += matches
            for word in negative:
                matches = text.count(word)
                if matches:
                    total_score -= matches
                    matched_terms += matches

        if matched_terms == 0:
            score = 0.0
        else:
            score = max(-1.0, min(1.0, total_score / matched_terms))
        percentage = round(score * 100, 2)
        if percentage >= 25:
            label = "Bullish"
        elif percentage <= -25:
            label = "Bearish"
        else:
            label = "Neutral"
        return {
            "score": percentage,
            "headline_count": headline_count,
            "label": label,
            "source": "Yahoo Finance via yfinance",
        }

    @classmethod
    def _intraday_quote(
        cls,
        frame: pd.DataFrame,
    ) -> tuple[float | None, str | None]:
        """Extract the newest close and timestamp from intraday history."""
        if frame is None or frame.empty or "Close" not in frame.columns:
            return None, None
        close_series = pd.to_numeric(frame["Close"], errors="coerce").dropna()
        if close_series.empty:
            return None, None
        timestamp = pd.Timestamp(close_series.index[-1])
        return cls._finite_float(close_series.iloc[-1]), timestamp.isoformat()

    @staticmethod
    def _nse_market_state() -> str:
        """Infer the regular NSE session state from India time."""
        now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
        if now_ist.weekday() >= 5:
            return "CLOSED"
        if now_ist.time() < time(9, 15):
            return "PRE_MARKET"
        if now_ist.time() <= time(15, 30):
            return "OPEN"
        return "CLOSED"
