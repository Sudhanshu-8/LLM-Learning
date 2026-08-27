"""Technical indicator and supervised feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD, SMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands

from app.config import FEATURE_COLUMNS, SETTINGS
from app.utils import InsufficientDataError


class IndicatorEngine:
    """Calculate technical indicators without using future candle values."""

    minimum_raw_rows = 220

    def calculate(
        self,
        candles: pd.DataFrame,
        context: pd.DataFrame,
    ) -> pd.DataFrame:
        """Add all configured indicators and stationary helper features."""
        if len(candles) < self.minimum_raw_rows:
            raise InsufficientDataError(
                f"At least {self.minimum_raw_rows} candles are needed to "
                "calculate indicators."
            )

        frame = candles.copy()
        open_ = frame["open"]
        close = frame["close"]
        high = frame["high"]
        low = frame["low"]
        volume = frame["volume"]

        frame["return_1"] = close.pct_change()
        frame["return_2"] = close.pct_change(2)
        frame["return_3"] = close.pct_change(3)
        frame["return_5"] = close.pct_change(5)

        frame["rsi_7"] = RSIIndicator(close, window=7).rsi()
        frame["rsi_14"] = RSIIndicator(close, window=14).rsi()

        macd = MACD(
            close,
            window_slow=26,
            window_fast=12,
            window_sign=9,
        )
        frame["macd"] = macd.macd()
        frame["macd_signal"] = macd.macd_signal()
        frame["macd_diff"] = macd.macd_diff()

        frame["ema_20"] = EMAIndicator(close, window=20).ema_indicator()
        frame["ema_50"] = EMAIndicator(close, window=50).ema_indicator()
        frame["ema_100"] = EMAIndicator(close, window=100).ema_indicator()
        frame["ema_200"] = EMAIndicator(close, window=200).ema_indicator()
        frame["sma_20"] = SMAIndicator(close, window=20).sma_indicator()
        frame["sma_50"] = SMAIndicator(close, window=50).sma_indicator()
        frame["ema20_ema50_gap"] = (
            frame["ema_20"] - frame["ema_50"]
        ) / frame["ema_50"].replace(0, np.nan)
        frame["ema50_ema200_gap"] = (
            frame["ema_50"] - frame["ema_200"]
        ) / frame["ema_200"].replace(0, np.nan)

        bollinger = BollingerBands(close, window=20, window_dev=2)
        frame["bb_high"] = bollinger.bollinger_hband()
        frame["bb_mid"] = bollinger.bollinger_mavg()
        frame["bb_low"] = bollinger.bollinger_lband()
        frame["bb_width"] = bollinger.bollinger_wband()

        frame["atr_14"] = AverageTrueRange(
            high,
            low,
            close,
            window=14,
        ).average_true_range()

        candle_range = (high - low).replace(0, np.nan)
        body = (close - open_).abs()
        upper_wick = high - pd.concat([open_, close], axis=1).max(axis=1)
        lower_wick = pd.concat([open_, close], axis=1).min(axis=1) - low
        frame["candle_range"] = candle_range / close.replace(0, np.nan)
        frame["body_size"] = body / close.replace(0, np.nan)
        frame["upper_wick_percent"] = upper_wick / candle_range
        frame["lower_wick_percent"] = lower_wick / candle_range
        frame["body_percent"] = body / candle_range
        frame["bullish_candle"] = (close > open_).astype(int)
        frame["bearish_candle"] = (close < open_).astype(int)
        frame["hammer"] = (
            (frame["lower_wick_percent"] > 0.55)
            & (frame["body_percent"] < 0.35)
            & (frame["upper_wick_percent"] < 0.25)
        ).astype(int)
        frame["doji"] = (frame["body_percent"] < 0.1).astype(int)
        previous_open = open_.shift(1)
        previous_close = close.shift(1)
        previous_bearish = previous_close < previous_open
        previous_bullish = previous_close > previous_open
        frame["bullish_engulfing"] = (
            (close > open_)
            & previous_bearish
            & (close >= previous_open)
            & (open_ <= previous_close)
        ).astype(int)
        frame["bearish_engulfing"] = (
            (close < open_)
            & previous_bullish
            & (open_ >= previous_close)
            & (close <= previous_open)
        ).astype(int)

        frame["volume_change"] = volume.pct_change()
        frame["average_volume_20"] = volume.rolling(20).mean()
        frame["volume_ratio_20"] = (
            volume / frame["average_volume_20"].replace(0, np.nan)
        )
        frame["volume_spike"] = (frame["volume_ratio_20"] > 1.5).astype(int)
        typical_price = (high + low + close) / 3
        session_key = frame.index.normalize()
        cumulative_price_volume = (
            (typical_price * volume)
            .groupby(session_key)
            .cumsum()
        )
        cumulative_volume = volume.groupby(session_key).cumsum()
        frame["vwap"] = (
            cumulative_price_volume / cumulative_volume.replace(0, np.nan)
        )
        frame["vwap_distance"] = (
            close - frame["vwap"]
        ) / frame["vwap"].replace(0, np.nan)
        frame["price_change_pct"] = frame["return_1"]
        frame["high_low_range"] = (high - low) / close.replace(0, np.nan)
        frame["open_close_diff"] = (
            close - open_
        ) / open_.replace(0, np.nan)
        frame["close_to_ema20"] = (
            close - frame["ema_20"]
        ) / frame["ema_20"]
        frame["close_to_ema50"] = (
            close - frame["ema_50"]
        ) / frame["ema_50"]
        frame["ema_spread_pct"] = (
            frame["ema_20"] - frame["ema_50"]
        ) / frame["ema_50"]
        frame["rsi_14_lag1"] = frame["rsi_14"].shift(1)
        frame["rsi_14_lag2"] = frame["rsi_14"].shift(2)
        frame["rsi_14_lag3"] = frame["rsi_14"].shift(3)
        frame["volume_ratio_20_lag1"] = frame["volume_ratio_20"].shift(1)
        for lag in range(1, 6):
            frame[f"return_1_lag{lag}"] = frame["return_1"].shift(lag)

        aligned_context = context.reindex(frame.index).ffill()
        nifty = aligned_context["nifty_close"]
        vix = aligned_context["vix_close"]
        sector = aligned_context["sector_close"]
        frame["nifty_return_1bar"] = nifty.pct_change()
        frame["nifty_return_5bar"] = nifty.pct_change(5)
        frame["nifty_above_ema20"] = (
            nifty / nifty.ewm(span=20, adjust=False).mean() - 1
        )
        frame["nifty_volatility_20bar"] = (
            nifty.pct_change().rolling(20).std()
        )
        frame["vix_close"] = vix
        frame["vix_change_1bar"] = vix.pct_change()
        frame["sector_return_1bar"] = sector.pct_change()
        frame["sector_return_5bar"] = sector.pct_change(5)
        frame["sector_above_ema20"] = (
            sector / sector.ewm(span=20, adjust=False).mean() - 1
        )
        frame["relative_strength_5bar"] = (
            close.pct_change(5) - frame["sector_return_5bar"]
        )

        frame = frame.replace([np.inf, -np.inf], np.nan)
        return frame

    def training_frame(
        self,
        candles: pd.DataFrame,
        context: pd.DataFrame,
    ) -> pd.DataFrame:
        """Create features and a 4-candle BUY/SELL/NO TRADE target."""
        frame = self.calculate(candles, context)
        horizon = SETTINGS.prediction_horizon_candles
        future_close = frame["close"].shift(-horizon)
        future_return = future_close / frame["close"] - 1
        threshold = SETTINGS.neutral_return_threshold
        frame["future_close"] = future_close
        frame["future_return"] = future_return
        frame["target"] = np.where(
            future_return.isna(),
            np.nan,
            np.where(
                future_return > threshold,
                2,
                np.where(future_return < -threshold, 0, 1),
            ),
        )
        required = [*FEATURE_COLUMNS, "target"]
        return frame.dropna(subset=required).copy()

    def latest_feature_row(
        self,
        candles: pd.DataFrame,
        context: pd.DataFrame,
    ) -> pd.DataFrame:
        """Return the newest complete feature row for live inference."""
        frame = self.calculate(candles, context)
        clean = frame.dropna(subset=list(FEATURE_COLUMNS))
        if clean.empty:
            raise InsufficientDataError(
                "No complete indicator row is available for prediction."
            )
        return clean.iloc[[-1]].copy()
