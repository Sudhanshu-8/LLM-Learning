"""Expanding-window directional backtesting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from app.config import CLASS_LABELS, FEATURE_COLUMNS, SETTINGS
from app.models import BacktestResponse
from app.trainer import DISCLAIMER, ModelTrainer, calculate_metrics
from app.utils import InsufficientDataError, normalize_symbol


class BacktestEngine:
    """Backtest the selected classifier on unseen chronological folds."""

    def __init__(self, trainer: ModelTrainer) -> None:
        self.trainer = trainer

    def run(
        self,
        symbol: str,
        training_frame: pd.DataFrame,
    ) -> BacktestResponse:
        """Run walk-forward predictions and simulate filtered trades."""
        normalized_symbol = normalize_symbol(symbol)
        artifact = self.trainer.load_artifact(normalized_symbol)
        metadata = artifact["metadata"]
        selected_name = str(metadata["selected_model"])
        candidates = self.trainer.model_candidates()
        if selected_name not in candidates:
            raise ValueError(
                f"Saved model type '{selected_name}' is not supported."
            )

        features = training_frame[list(FEATURE_COLUMNS)].astype(float)
        target = training_frame["target"].astype(int)
        if len(features) < SETTINGS.minimum_training_rows:
            raise InsufficientDataError(
                "Not enough labeled rows for walk-forward backtesting."
            )

        splitter = TimeSeriesSplit(n_splits=SETTINGS.walk_forward_splits)
        prediction_rows: list[dict[str, Any]] = []
        profit_curve: list[dict[str, Any]] = []
        all_actual: list[int] = []
        all_predictions: list[int] = []
        trade_returns: list[float] = []
        capital = 100000.0

        for fold, (train_indices, test_indices) in enumerate(
            splitter.split(features),
            start=1,
        ):
            fold_target = target.iloc[train_indices]
            if fold_target.nunique() < 2:
                continue
            try:
                fit_x, fit_y, cal_x, cal_y = (
                    self.trainer._fit_calibration_split(
                        features.iloc[train_indices],
                        fold_target,
                    )
                )
                _, model = self.trainer.fit_calibrated(
                    candidates[selected_name],
                    fit_x,
                    fit_y,
                    cal_x,
                    cal_y,
                )
            except InsufficientDataError:
                continue
            fold_features = features.iloc[test_indices]
            probabilities = self.trainer.aligned_probabilities(
                model,
                fold_features,
            )
            predictions = np.argmax(probabilities, axis=1)
            actual = target.iloc[test_indices].to_numpy(dtype=int)

            all_actual.extend(actual.tolist())
            all_predictions.extend(predictions.tolist())
            for row_index, predicted, actual_value, probability in zip(
                fold_features.index,
                predictions,
                actual,
                probabilities,
                strict=True,
            ):
                confidence = float(np.max(probability) * 100)
                future_return = float(
                    training_frame.loc[row_index, "future_return"]
                )
                label = CLASS_LABELS[int(predicted)]
                trade_return: float | None = None
                if (
                    label == "BUY"
                    and confidence >= SETTINGS.minimum_signal_confidence
                ):
                    trade_return = future_return
                elif (
                    label == "SELL"
                    and confidence >= SETTINGS.minimum_signal_confidence
                ):
                    trade_return = -future_return
                if trade_return is not None:
                    capital *= 1 + trade_return
                    trade_returns.append(trade_return)
                    profit_curve.append(
                        {
                            "date": row_index.isoformat(),
                            "capital": round(capital, 2),
                            "return": round(trade_return * 100, 4),
                            "signal": label,
                        }
                    )
                prediction_rows.append(
                    {
                        "date": row_index.isoformat(),
                        "fold": fold,
                        "prediction": label,
                        "actual": CLASS_LABELS[int(actual_value)],
                        "confidence": round(confidence, 2),
                        "correct": bool(predicted == actual_value),
                        "future_return": round(future_return * 100, 4),
                        "trade_return": (
                            round(trade_return * 100, 4)
                            if trade_return is not None
                            else None
                        ),
                    }
                )

        if not all_actual:
            raise InsufficientDataError(
                "Backtesting produced no out-of-sample predictions."
            )

        correct = int(
            np.sum(np.asarray(all_actual) == np.asarray(all_predictions))
        )
        total = len(all_actual)
        win_rate = correct / total * 100
        counts = pd.Series(all_actual).value_counts(normalize=True)
        majority_baseline = float(counts.max() * 100)
        trade_array = np.asarray(trade_returns, dtype=float)
        winning = trade_array[trade_array > 0]
        losing = trade_array[trade_array < 0]
        trade_count = len(trade_returns)
        strategy_win_rate = (
            float((trade_array > 0).mean() * 100)
            if trade_count
            else 0.0
        )
        equity = np.asarray(
            [100000.0, *[row["capital"] for row in profit_curve]],
            dtype=float,
        )
        running_max = np.maximum.accumulate(equity)
        drawdowns = (equity - running_max) / running_max
        max_drawdown = float(drawdowns.min() * 100) if len(equity) else 0.0
        sharpe = None
        if trade_count > 1 and float(trade_array.std(ddof=1)) > 0:
            sharpe = float(
                trade_array.mean() / trade_array.std(ddof=1)
                * np.sqrt(trade_count)
            )
        gross_profit = float(winning.sum()) if len(winning) else 0.0
        gross_loss = abs(float(losing.sum())) if len(losing) else 0.0
        profit_factor = None
        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss
        return BacktestResponse(
            symbol=normalized_symbol,
            model_name=selected_name,
            win_rate=round(strategy_win_rate, 2),
            majority_baseline_accuracy=round(majority_baseline, 2),
            edge_over_baseline=round(win_rate - majority_baseline, 2),
            total_predictions=total,
            correct_predictions=correct,
            incorrect_predictions=total - correct,
            starting_capital=100000.0,
            ending_capital=round(capital, 2),
            total_return=round((capital / 100000.0 - 1) * 100, 2),
            trade_count=trade_count,
            average_win=(
                round(float(winning.mean() * 100), 4)
                if len(winning)
                else None
            ),
            average_loss=(
                round(float(losing.mean() * 100), 4)
                if len(losing)
                else None
            ),
            profit_factor=(
                round(profit_factor, 3)
                if profit_factor is not None
                else None
            ),
            max_drawdown=round(max_drawdown, 2),
            sharpe_ratio=round(sharpe, 3) if sharpe is not None else None,
            profit_curve=profit_curve[-300:],
            metrics=calculate_metrics(
                np.asarray(all_actual),
                np.asarray(all_predictions),
            ),
            recent_results=prediction_rows[-50:][::-1],
            disclaimer=DISCLAIMER,
        )
