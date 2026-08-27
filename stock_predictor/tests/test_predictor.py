"""Tests for ranked multi-stock market scanning."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from app.database import StoredPrediction, StoredSelfTrainingPrediction
from app.models import (
    IndicatorSnapshot,
    PaperTradingSummary,
    PredictionResponse,
)
from app.predictor import StockPredictionService
from app.trainer import ModelQuality


def prediction(
    symbol: str,
    direction: str,
    confidence: float,
) -> PredictionResponse:
    """Create a compact prediction fixture."""
    buy_probability = confidence if direction == "BUY" else 100 - confidence
    sell_probability = confidence if direction == "SELL" else 100 - confidence
    return PredictionResponse(
        symbol=symbol,
        prediction=direction,
        model_prediction=direction,
        actionable=True,
        signal_reasons=[],
        confidence=confidence,
        buy_probability=buy_probability,
        no_trade_probability=0.0,
        sell_probability=sell_probability,
        quality_edge=4.0,
        candle_date="2026-06-12T00:00:00",
        model_name="Random Forest",
        indicators=IndicatorSnapshot(
            rsi=55.0,
            macd=1.0,
            macd_signal=0.5,
            macd_trend="Bullish",
            ema20=100.0,
            ema50=95.0,
            ema_trend="EMA20 > EMA50",
            close=105.0,
            atr=2.0,
            nifty_trend="Bullish",
            nifty_return_5bar=1.5,
            india_vix=14.2,
            sector_trend="Bullish",
            sector_return_5bar=1.0,
        ),
        timestamp="2026-06-15T00:00:00+00:00",
        disclaimer="Research only.",
    )


def paper_summary(
    symbol: str,
    settled: int = 25,
    win_rate: float = 60.0,
) -> PaperTradingSummary:
    """Create scanner evidence that beats a 51% baseline."""
    correct = round(settled * win_rate / 100)
    return PaperTradingSummary(
        symbol=symbol,
        total_records=settled,
        pending=0,
        settled=settled,
        correct=correct,
        incorrect=settled - correct,
        win_rate=win_rate,
        average_confidence=70.0,
        recent=[],
        disclaimer="Research only.",
    )


class MarketScannerTests(unittest.TestCase):
    """Verify scanner ordering and threshold marking."""

    def test_scanner_ranks_up_and_down_separately(self) -> None:
        trainer = MagicMock()
        trainer.trained_symbols.return_value = [
            "HDFCBANK.NS",
            "INFY.NS",
            "RELIANCE.NS",
            "TCS.NS",
        ]
        trainer.model_quality.return_value = ModelQuality(
            walk_forward_accuracy=55.0,
            majority_baseline_accuracy=51.0,
            edge=4.0,
            passes=True,
        )
        database = MagicMock()
        database.paper_trading_summary.side_effect = paper_summary
        service = StockPredictionService(
            database=database,
            data_service=MagicMock(),
            indicators=MagicMock(),
            trainer=trainer,
            backtester=MagicMock(),
        )
        results = {
            "HDFCBANK.NS": prediction("HDFCBANK.NS", "SELL", 91.0),
            "INFY.NS": prediction("INFY.NS", "BUY", 75.0),
            "RELIANCE.NS": prediction("RELIANCE.NS", "BUY", 93.0),
            "TCS.NS": prediction("TCS.NS", "SELL", 62.0),
        }

        with patch.object(
            service,
            "_predict",
            side_effect=lambda symbol, persist, period: results[symbol],
        ) as predict_mock:
            response = service.scan_market(limit=2, threshold=90.0)

        self.assertEqual("RELIANCE.NS", response.top_buy[0].symbol)
        self.assertEqual("HDFCBANK.NS", response.top_sell[0].symbol)
        self.assertEqual("nifty50", response.universe)
        self.assertEqual(50, response.universe_size)
        self.assertTrue(response.top_buy[0].meets_threshold)
        self.assertFalse(response.top_buy[1].meets_threshold)
        self.assertEqual(4, response.scanned_models)
        self.assertEqual(4, response.quality_eligible_models)
        self.assertEqual(0, response.quality_filtered_models)
        self.assertEqual(4.0, response.top_buy[0].quality_edge)
        self.assertEqual(4, predict_mock.call_count)
        self.assertTrue(
            all(call.args[1] is True for call in predict_mock.call_args_list)
        )

    def test_scanner_filters_models_that_do_not_beat_baseline(self) -> None:
        trainer = MagicMock()
        trainer.trained_symbols.return_value = ["INFY.NS", "RELIANCE.NS"]
        trainer.model_quality.side_effect = lambda symbol: ModelQuality(
            walk_forward_accuracy=55.0 if symbol == "RELIANCE.NS" else 49.0,
            majority_baseline_accuracy=51.0,
            edge=4.0 if symbol == "RELIANCE.NS" else -2.0,
            passes=symbol == "RELIANCE.NS",
        )
        database = MagicMock()
        database.paper_trading_summary.side_effect = paper_summary
        service = StockPredictionService(
            database=database,
            data_service=MagicMock(),
            indicators=MagicMock(),
            trainer=trainer,
            backtester=MagicMock(),
        )
        with patch.object(
            service,
            "_predict",
            return_value=prediction("RELIANCE.NS", "BUY", 70.0),
        ) as predict_mock:
            response = service.scan_market()

        self.assertEqual(1, response.quality_eligible_models)
        self.assertEqual(1, response.quality_filtered_models)
        predict_mock.assert_called_once()

    def test_scanner_requires_forward_paper_evidence(self) -> None:
        trainer = MagicMock()
        trainer.trained_symbols.return_value = ["RELIANCE.NS"]
        trainer.model_quality.return_value = ModelQuality(
            walk_forward_accuracy=55.0,
            majority_baseline_accuracy=51.0,
            edge=4.0,
            passes=True,
        )
        database = MagicMock()
        database.paper_trading_summary.return_value = paper_summary(
            "RELIANCE.NS",
            settled=10,
            win_rate=70.0,
        )
        service = StockPredictionService(
            database=database,
            data_service=MagicMock(),
            indicators=MagicMock(),
            trainer=trainer,
            backtester=MagicMock(),
        )
        with patch.object(
            service,
            "_predict",
            return_value=prediction("RELIANCE.NS", "BUY", 80.0),
        ):
            response = service.scan_market()

        self.assertEqual([], response.top_buy)
        self.assertEqual(1, response.evidence_filtered_models)

    def test_neutral_or_weak_predictions_are_no_signal(self) -> None:
        weak = StockPredictionService._signal_reasons(
            "BUY",
            55.0,
            ModelQuality(55.0, 51.0, 4.0, True),
        )
        neutral = StockPredictionService._signal_reasons(
            "NO TRADE",
            80.0,
            ModelQuality(55.0, 51.0, 4.0, True),
        )
        self.assertTrue(any("confidence" in reason for reason in weak))
        self.assertTrue(any("no-trade" in reason for reason in neutral))

    def test_bearish_news_blocks_buy_signal(self) -> None:
        reasons = StockPredictionService._signal_reasons(
            "BUY",
            80.0,
            ModelQuality(55.0, 51.0, 4.0, True),
            news_sentiment=-40.0,
            news_headline_count=5,
        )
        self.assertTrue(any("news sentiment" in reason for reason in reasons))

    def test_unsupported_scanner_universe_is_rejected(self) -> None:
        service = StockPredictionService(
            database=MagicMock(),
            data_service=MagicMock(),
            indicators=MagicMock(),
            trainer=MagicMock(),
            backtester=MagicMock(),
        )
        with self.assertRaises(ValueError):
            service.scan_market(universe="nifty100")

    def test_pending_trade_uses_fourth_later_candle_for_settlement(self) -> None:
        database = MagicMock()
        database.pending_predictions.return_value = [
            StoredPrediction(
                id=7,
                symbol="RELIANCE.NS",
                prediction="BUY",
                confidence=70.0,
                timestamp="2026-06-12T12:00:00+00:00",
                candle_date="2026-06-12T09:15:00",
                reference_close=100.0,
                model_name="Random Forest",
                model_version="2026-06-12T00:00:00+00:00",
                neutral_threshold=0.005,
                candle_interval="15m",
                status="PENDING",
            )
        ]
        candles = pd.DataFrame(
            {"close": [100.0, 103.0, 95.0, 101.0, 104.0]},
            index=pd.to_datetime(
                [
                    "2026-06-12 09:15:00",
                    "2026-06-12 09:30:00",
                    "2026-06-12 09:45:00",
                    "2026-06-12 10:00:00",
                    "2026-06-12 10:15:00",
                ]
            ),
        )
        service = StockPredictionService(
            database=database,
            data_service=MagicMock(),
            indicators=MagicMock(),
            trainer=MagicMock(),
            backtester=MagicMock(),
        )

        settled = service._settle_paper_trades("RELIANCE.NS", candles)

        self.assertEqual(1, settled)
        database.settle_prediction.assert_called_once_with(
            7,
            "BUY",
            104.0,
            True,
        )

    def test_raw_no_trade_forecast_is_settled_honestly(self) -> None:
        database = MagicMock()
        database.pending_self_training_predictions.return_value = [
            StoredSelfTrainingPrediction(
                id=9,
                symbol="RELIANCE.NS",
                model_prediction="NO TRADE",
                displayed_signal="NO SIGNAL",
                actionable=False,
                confidence=56.0,
                candle_date="2026-06-12T09:15:00",
                reference_close=100.0,
                model_name="Random Forest",
                model_version="revision-1",
                neutral_threshold=0.005,
                candle_interval="15m",
                status="PENDING",
            )
        ]
        candles = pd.DataFrame(
            {"close": [100.0, 100.1, 100.2, 100.25, 100.3]},
            index=pd.to_datetime(
                [
                    "2026-06-12 09:15:00",
                    "2026-06-12 09:30:00",
                    "2026-06-12 09:45:00",
                    "2026-06-12 10:00:00",
                    "2026-06-12 10:15:00",
                ]
            ),
        )
        service = StockPredictionService(
            database=database,
            data_service=MagicMock(),
            indicators=MagicMock(),
            trainer=MagicMock(),
            backtester=MagicMock(),
        )

        settled = service._settle_self_training_predictions(
            "RELIANCE.NS",
            candles,
        )

        self.assertEqual(1, settled)
        database.settle_self_training_prediction.assert_called_once_with(
            9,
            "NO TRADE",
            100.3,
            True,
        )


if __name__ == "__main__":
    unittest.main()
