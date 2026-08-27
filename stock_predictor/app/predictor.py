"""Training, calibrated inference, scanning, and paper-trade services."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd

from app.backtest import BacktestEngine
from app.config import (
    CLASS_LABELS,
    FEATURE_COLUMNS,
    SCANNER_UNIVERSES,
    SETTINGS,
)
from app.data_service import MarketDataService
from app.database import DatabaseManager
from app.indicators import IndicatorEngine
from app.models import (
    BacktestResponse,
    ContinuationResponse,
    IndicatorSnapshot,
    MarketDataResponse,
    MarketScanResponse,
    ModelQualityResponse,
    PaperTradingSummary,
    PredictionHistoryItem,
    PredictionResponse,
    QuoteResponse,
    ScanResult,
    TrainingResponse,
)
from app.trainer import DISCLAIMER, ModelQuality, ModelTrainer
from app.utils import normalize_symbol, utc_now_iso


LOGGER = logging.getLogger(__name__)


class StockPredictionService:
    """Coordinate data, features, calibrated models, and persistence."""

    def __init__(
        self,
        database: DatabaseManager,
        data_service: MarketDataService,
        indicators: IndicatorEngine,
        trainer: ModelTrainer,
        backtester: BacktestEngine,
    ) -> None:
        self.database = database
        self.data_service = data_service
        self.indicators = indicators
        self.trainer = trainer
        self.backtester = backtester

    def train(self, symbol: str) -> TrainingResponse:
        """Download stock and market context, then train calibrated models."""
        normalized = normalize_symbol(symbol)
        candles = self.data_service.download(normalized)
        context = self.data_service.market_context(normalized)
        frame = self.indicators.training_frame(candles, context)
        return self.trainer.train(normalized, frame)

    def continue_training(
        self,
        symbol: str,
        additional_estimators: int = SETTINGS.incremental_estimators,
        force: bool = False,
    ) -> ContinuationResponse:
        """Continue a v5 base model and recalibrate it."""
        normalized = normalize_symbol(symbol)
        candles = self.data_service.download(normalized)
        context = self.data_service.market_context(normalized)
        frame = self.indicators.training_frame(candles, context)
        return self.trainer.continue_training(
            normalized,
            frame,
            additional_estimators=additional_estimators,
            force=force,
        )

    def quote(self, symbol: str) -> QuoteResponse:
        """Return the latest available delayed quote."""
        return self.data_service.latest_quote(normalize_symbol(symbol))

    def predict_live(self, symbol: str) -> PredictionResponse:
        """Predict the 1-hour signal or return NO SIGNAL."""
        return self._predict(symbol, persist=True)

    def scan_market(
        self,
        limit: int = 5,
        threshold: float = 90.0,
        universe: str = "nifty50",
    ) -> MarketScanResponse:
        """Rank only quality, confidence, and evidence-qualified signals."""
        normalized_universe = universe.strip().lower()
        if normalized_universe not in SCANNER_UNIVERSES:
            raise ValueError(
                "Unsupported scanner universe. NIFTY 50 is currently enabled."
            )
        universe_symbols = set(SCANNER_UNIVERSES[normalized_universe])
        trained_symbols = set(self.trainer.trained_symbols())
        scan_symbols = sorted(universe_symbols.intersection(trained_symbols))
        quality_by_symbol = {
            symbol: self.trainer.model_quality(symbol)
            for symbol in scan_symbols
        }
        quality_symbols = [
            symbol
            for symbol in scan_symbols
            if quality_by_symbol[symbol].passes
        ]
        predictions: list[PredictionResponse] = []
        failed_symbols: list[str] = []

        worker_count = min(
            max(1, SETTINGS.scanner_workers),
            max(1, len(quality_symbols)),
        )
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(
                    self._predict,
                    symbol,
                    True,
                    SETTINGS.default_period,
                ): symbol
                for symbol in quality_symbols
            }
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    predictions.append(future.result())
                except Exception:
                    failed_symbols.append(symbol)
                    LOGGER.exception("Market scan failed for %s", symbol)

        no_signal_models = sum(
            not prediction.actionable for prediction in predictions
        )
        evidence_filtered = 0
        eligible_predictions: list[PredictionResponse] = []
        for prediction in predictions:
            if not prediction.actionable:
                continue
            quality = quality_by_symbol[prediction.symbol]
            paper = self.database.paper_trading_summary(prediction.symbol)
            evidence_passes = (
                paper.settled >= SETTINGS.minimum_paper_trades
                and paper.win_rate is not None
                and paper.win_rate > quality.majority_baseline_accuracy
            )
            if evidence_passes:
                eligible_predictions.append(prediction)
            else:
                evidence_filtered += 1

        buy_predictions = sorted(
            (
                item
                for item in eligible_predictions
                if item.prediction == "BUY"
            ),
            key=lambda item: item.confidence,
            reverse=True,
        )[:limit]
        sell_predictions = sorted(
            (
                item
                for item in eligible_predictions
                if item.prediction == "SELL"
            ),
            key=lambda item: item.confidence,
            reverse=True,
        )[:limit]

        return MarketScanResponse(
            generated_at=utc_now_iso(),
            universe=normalized_universe,
            universe_label="NIFTY 50",
            universe_size=len(universe_symbols),
            threshold=threshold,
            requested_limit=limit,
            trained_models=len(scan_symbols),
            quality_eligible_models=len(quality_symbols),
            quality_filtered_models=len(scan_symbols) - len(quality_symbols),
            no_signal_models=no_signal_models,
            evidence_filtered_models=evidence_filtered,
            scanned_models=len(predictions),
            skipped_untrained=len(universe_symbols - trained_symbols),
            failed_symbols=sorted(failed_symbols),
            top_buy=self._rank_scan_results(
                buy_predictions,
                threshold,
                quality_by_symbol,
            ),
            top_sell=self._rank_scan_results(
                sell_predictions,
                threshold,
                quality_by_symbol,
            ),
            note=(
                "Ranking requires calibrated confidence, minimum quality "
                "edge, a BUY or SELL signal, and at least "
                f"{SETTINGS.minimum_paper_trades} settled paper signals with "
                "forward win rate above baseline."
            ),
            disclaimer=DISCLAIMER,
        )

    def _predict(
        self,
        symbol: str,
        persist: bool,
        period: str = SETTINGS.default_period,
        observe: bool = False,
        candles: pd.DataFrame | None = None,
        context: pd.DataFrame | None = None,
    ) -> PredictionResponse:
        """Build one calibrated BUY/SELL/NO TRADE prediction."""
        normalized = normalize_symbol(symbol)
        artifact = self.trainer.load_artifact(normalized)
        model = artifact["model"]
        metadata = artifact["metadata"]
        if candles is None:
            candles = self.data_service.download(normalized, period=period)
        if context is None:
            context = self.data_service.market_context(
                normalized,
                period=period,
            )
        self._settle_paper_trades(normalized, candles)
        self._settle_self_training_predictions(normalized, candles)
        latest = self.indicators.latest_feature_row(candles, context)
        feature_columns = metadata.get(
            "feature_columns",
            list(FEATURE_COLUMNS),
        )
        probabilities = self.trainer.aligned_probabilities(
            model,
            latest[feature_columns].astype(float),
        )[0]
        predicted_class = int(np.argmax(probabilities))
        model_prediction = CLASS_LABELS[predicted_class]
        confidence = float(np.max(probabilities) * 100)
        news = self.data_service.news_sentiment(normalized)
        quality = self.trainer.model_quality(normalized)
        signal_reasons = self._signal_reasons(
            model_prediction,
            confidence,
            quality,
            news_sentiment=float(news.get("score", 0.0)),
            news_headline_count=int(news.get("headline_count", 0)),
        )
        actionable = not signal_reasons
        prediction = model_prediction if actionable else "NO SIGNAL"
        row = latest.iloc[0]

        response = PredictionResponse(
            symbol=normalized,
            prediction=prediction,
            model_prediction=model_prediction,
            actionable=actionable,
            signal_reasons=signal_reasons,
            confidence=round(confidence, 2),
            buy_probability=round(float(probabilities[2]) * 100, 2),
            no_trade_probability=round(float(probabilities[1]) * 100, 2),
            sell_probability=round(float(probabilities[0]) * 100, 2),
            quality_edge=quality.edge,
            candle_date=latest.index[0].isoformat(),
            model_name=str(metadata["selected_model"]),
            news_sentiment=float(news.get("score", 0.0)),
            news_headline_count=int(news.get("headline_count", 0)),
            indicators=self._indicator_snapshot(row),
            timestamp=utc_now_iso(),
            disclaimer=DISCLAIMER,
        )
        if persist and actionable:
            self.database.add_prediction(
                normalized,
                response.prediction,
                response.confidence,
                response.candle_date,
                float(row["close"]),
                response.model_name,
                str(
                    metadata.get(
                        "model_revision",
                        metadata["trained_at"],
                    )
                ),
                float(metadata["neutral_return_threshold"]),
            )
        if observe:
            self.database.add_self_training_prediction(
                normalized,
                response.model_prediction,
                response.prediction,
                response.actionable,
                response.confidence,
                response.candle_date,
                float(row["close"]),
                response.model_name,
                str(
                    metadata.get(
                        "model_revision",
                        metadata["trained_at"],
                    )
                ),
                float(metadata["neutral_return_threshold"]),
            )
        return response

    def self_training_cycle(
        self,
        symbol: str,
        force: bool = False,
    ) -> dict[str, Any]:
        """Run one true-label retraining and observation cycle."""
        normalized = normalize_symbol(symbol)
        started_at = utc_now_iso()
        candles = self.data_service.download(normalized)
        context = self.data_service.market_context(normalized)
        latest_candle = candles.index[-1].isoformat()
        watchlist_row = next(
            (
                row
                for row in self.database.self_training_watchlist()
                if row["symbol"] == normalized
            ),
            None,
        )
        if (
            not force
            and watchlist_row is not None
            and watchlist_row.get("last_candle_date") == latest_candle
        ):
            self.database.update_self_training_watchlist(
                normalized,
                latest_candle,
                "NO_NEW_CANDLE",
            )
            return {
                "symbol": normalized,
                "status": "SKIPPED",
                "action": "NO_NEW_CANDLE",
                "message": "No new completed 15-minute candle is available.",
            }

        settled_paper = self._settle_paper_trades(normalized, candles)
        settled_raw = self._settle_self_training_predictions(
            normalized,
            candles,
        )
        frame = self.indicators.training_frame(candles, context)
        new_rows = 0
        action = "OBSERVED"

        if not self.trainer.is_artifact_current(normalized):
            self.trainer.train(normalized, frame)
            action = "INITIAL_TRAIN"
        else:
            new_rows = self.trainer.new_labeled_rows(normalized, frame)
            if (
                force
                or new_rows >= SETTINGS.self_training_min_new_rows
            ):
                self.trainer.train(normalized, frame)
                action = "RETRAINED"

        prediction = self._predict(
            normalized,
            persist=True,
            observe=True,
            candles=candles,
            context=context,
        )
        artifact = self.trainer.load_artifact(normalized)
        metadata = artifact["metadata"]
        model_version = str(
            metadata.get("model_revision", metadata["trained_at"])
        )
        newly_settled = settled_paper + settled_raw
        message = (
            f"{action.replace('_', ' ').title()}; "
            f"{new_rows} new true label(s), "
            f"{settled_raw} raw forecast(s) settled, "
            f"next model class {prediction.model_prediction}."
        )
        cycle_id = self.database.add_self_training_cycle(
            normalized,
            started_at,
            "COMPLETED",
            action,
            new_rows,
            newly_settled,
            prediction.model_prediction,
            prediction.confidence,
            model_version,
            message,
        )
        self.database.update_self_training_watchlist(
            normalized,
            latest_candle,
            "COMPLETED",
        )
        return {
            "id": cycle_id,
            "symbol": normalized,
            "status": "COMPLETED",
            "action": action,
            "new_labeled_rows": new_rows,
            "newly_settled": newly_settled,
            "prediction": prediction.model_prediction,
            "confidence": prediction.confidence,
            "model_version": model_version,
            "message": message,
        }

    def backtest(self, symbol: str) -> BacktestResponse:
        """Run a fresh calibrated walk-forward backtest."""
        normalized = normalize_symbol(symbol)
        candles = self.data_service.download(normalized)
        context = self.data_service.market_context(normalized)
        frame = self.indicators.training_frame(candles, context)
        return self.backtester.run(normalized, frame)

    def history(
        self,
        symbol: str,
        limit: int = 100,
    ) -> list[PredictionHistoryItem]:
        """Return persisted prediction history."""
        return self.database.prediction_history(
            normalize_symbol(symbol),
            min(max(limit, 1), 500),
        )

    def paper_trading(
        self,
        symbol: str,
        refresh: bool = True,
    ) -> PaperTradingSummary:
        """Settle available paper signals and return performance."""
        normalized = normalize_symbol(symbol)
        if refresh:
            candles = self.data_service.download(normalized)
            self._settle_paper_trades(normalized, candles)
        summary = self.database.paper_trading_summary(normalized)
        if self.trainer.is_artifact_current(normalized):
            baseline = self.trainer.model_quality(
                normalized
            ).majority_baseline_accuracy
            return summary.model_copy(
                update={"baseline_accuracy": baseline}
            )
        return summary

    def model_quality(self, symbol: str) -> ModelQualityResponse:
        """Return calibration, quality gates, and paper evidence."""
        normalized = normalize_symbol(symbol)
        paper = self.paper_trading(normalized, refresh=False)
        return self.trainer.quality_response(normalized, paper)

    def market_data(
        self,
        symbol: str,
        limit: int = 180,
    ) -> MarketDataResponse:
        """Return recent candles and indicators for Plotly."""
        normalized = normalize_symbol(symbol)
        candles = self.data_service.download(normalized)
        context = self.data_service.market_context(normalized)
        self._settle_paper_trades(normalized, candles)
        frame = self.indicators.calculate(candles, context).tail(
            min(max(limit, 30), 500)
        )
        chart_rows: list[dict[str, Any]] = []
        for index, row in frame.iterrows():
            chart_rows.append(
                {
                    "date": index.isoformat(),
                    "open": round(float(row["open"]), 2),
                    "high": round(float(row["high"]), 2),
                    "low": round(float(row["low"]), 2),
                    "close": round(float(row["close"]), 2),
                    "volume": round(float(row["volume"]), 2),
                    "ema20": self._optional_float(row["ema_20"]),
                    "ema50": self._optional_float(row["ema_50"]),
                    "rsi": self._optional_float(row["rsi_14"]),
                }
            )
        return MarketDataResponse(symbol=normalized, candles=chart_rows)

    @staticmethod
    def _signal_reasons(
        model_prediction: str,
        confidence: float,
        quality: ModelQuality,
        news_sentiment: float | None = None,
        news_headline_count: int | None = None,
    ) -> list[str]:
        reasons: list[str] = []
        if model_prediction == "NO TRADE":
            reasons.append("Expected 1-hour move is inside the no-trade range.")
        if confidence < SETTINGS.minimum_signal_confidence:
            reasons.append(
                "Calibrated confidence is below "
                f"{SETTINGS.minimum_signal_confidence:.0f}%."
            )
        if quality.edge < SETTINGS.minimum_quality_edge:
            reasons.append(
                "Walk-forward edge is below "
                f"{SETTINGS.minimum_quality_edge:.1f} percentage point."
            )
        if (
            news_sentiment is not None
            and news_headline_count
            and model_prediction == "BUY"
            and news_sentiment <= -25.0
        ):
            reasons.append("Recent news sentiment is bearish.")
        if (
            news_sentiment is not None
            and news_headline_count
            and model_prediction == "SELL"
            and news_sentiment >= 25.0
        ):
            reasons.append("Recent news sentiment is bullish.")
        return reasons

    @staticmethod
    def _optional_float(value: Any) -> float | None:
        numeric = float(value)
        return round(numeric, 4) if np.isfinite(numeric) else None

    def _indicator_snapshot(self, row: Any) -> IndicatorSnapshot:
        """Build human-readable technical and market-context status."""
        ema20 = self._optional_float(row["ema_20"])
        ema50 = self._optional_float(row["ema_50"])
        macd = self._optional_float(row["macd"])
        signal = self._optional_float(row["macd_signal"])
        nifty_5bar = self._optional_float(row["nifty_return_5bar"])
        sector_5bar = self._optional_float(row["sector_return_5bar"])
        return IndicatorSnapshot(
            rsi=self._optional_float(row["rsi_14"]),
            macd=macd,
            macd_signal=signal,
            macd_trend=(
                "Bullish"
                if macd is not None
                and signal is not None
                and macd > signal
                else "Bearish"
            ),
            ema20=ema20,
            ema50=ema50,
            ema_trend=(
                "EMA20 > EMA50"
                if ema20 is not None
                and ema50 is not None
                and ema20 > ema50
                else "EMA20 <= EMA50"
            ),
            close=self._optional_float(row["close"]),
            atr=self._optional_float(row["atr_14"]),
            nifty_trend=(
                "Bullish"
                if float(row["nifty_above_ema20"]) > 0
                else "Bearish"
            ),
            nifty_return_5bar=(
                round(nifty_5bar * 100, 2)
                if nifty_5bar is not None
                else None
            ),
            india_vix=self._optional_float(row["vix_close"]),
            sector_trend=(
                "Bullish"
                if float(row["sector_above_ema20"]) > 0
                else "Bearish"
            ),
            sector_return_5bar=(
                round(sector_5bar * 100, 2)
                if sector_5bar is not None
                else None
            ),
        )

    @staticmethod
    def _rank_scan_results(
        predictions: list[PredictionResponse],
        threshold: float,
        quality_by_symbol: dict[str, ModelQuality],
    ) -> list[ScanResult]:
        return [
            ScanResult(
                rank=rank,
                symbol=item.symbol,
                prediction=item.prediction,
                confidence=item.confidence,
                buy_probability=item.buy_probability,
                sell_probability=item.sell_probability,
                close=item.indicators.close,
                rsi=item.indicators.rsi,
                model_name=item.model_name,
                candle_date=item.candle_date,
                meets_threshold=item.confidence >= threshold,
                walk_forward_accuracy=(
                    quality_by_symbol[item.symbol].walk_forward_accuracy
                ),
                majority_baseline_accuracy=(
                    quality_by_symbol[item.symbol].majority_baseline_accuracy
                ),
                quality_edge=quality_by_symbol[item.symbol].edge,
            )
            for rank, item in enumerate(predictions, start=1)
        ]

    def _settle_paper_trades(
        self,
        symbol: str,
        candles: pd.DataFrame,
    ) -> int:
        """Score pending predictions after the configured 4-candle horizon."""
        settled = 0
        for pending in self.database.pending_predictions(symbol):
            if pending.candle_date is None or pending.reference_close is None:
                continue
            later = candles.loc[
                candles.index > pd.Timestamp(pending.candle_date)
            ]
            horizon = SETTINGS.prediction_horizon_candles
            if len(later) < horizon:
                continue
            actual_close = float(later.iloc[horizon - 1]["close"])
            actual_return = actual_close / pending.reference_close - 1
            threshold = float(pending.neutral_threshold or 0.0)
            if actual_return > threshold:
                actual_direction = "BUY"
            elif actual_return < -threshold:
                actual_direction = "SELL"
            else:
                actual_direction = "NO TRADE"
            self.database.settle_prediction(
                pending.id,
                actual_direction,
                actual_close,
                actual_direction == pending.prediction,
            )
            settled += 1
        if settled:
            LOGGER.info("Settled %s paper signal(s) for %s", settled, symbol)
        return settled

    def _settle_self_training_predictions(
        self,
        symbol: str,
        candles: pd.DataFrame,
    ) -> int:
        """Score every raw model class after the configured horizon."""
        settled = 0
        for pending in self.database.pending_self_training_predictions(symbol):
            later = candles.loc[
                candles.index > pd.Timestamp(pending.candle_date)
            ]
            horizon = SETTINGS.prediction_horizon_candles
            if len(later) < horizon:
                continue
            actual_close = float(later.iloc[horizon - 1]["close"])
            actual_return = actual_close / pending.reference_close - 1
            if actual_return > pending.neutral_threshold:
                actual_direction = "BUY"
            elif actual_return < -pending.neutral_threshold:
                actual_direction = "SELL"
            else:
                actual_direction = "NO TRADE"
            self.database.settle_self_training_prediction(
                pending.id,
                actual_direction,
                actual_close,
                actual_direction == pending.model_prediction,
            )
            settled += 1
        if settled:
            LOGGER.info(
                "Settled %s raw self-training forecast(s) for %s",
                settled,
                symbol,
            )
        return settled
