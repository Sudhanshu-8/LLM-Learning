"""On-demand one-month 15-minute sequential learning replay."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from app.config import CLASS_LABELS, FEATURE_COLUMNS, SETTINGS
from app.database import DatabaseManager
from app.models import AdaptiveLearningRun, AdaptiveLearningStatus
from app.predictor import StockPredictionService
from app.utils import (
    InsufficientDataError,
    adaptive_artifact_path,
    normalize_symbol,
    utc_now_iso,
)


LOGGER = logging.getLogger(__name__)
CLASS_IDS = np.asarray(tuple(CLASS_LABELS), dtype=int)


@dataclass(slots=True)
class AdaptiveState:
    """Thread-safe progress state for one active replay."""

    status: str = "idle"
    run_id: int | None = None
    symbol: str | None = None
    processed: int = 0
    total: int = 0
    started_at: str | None = None
    finished_at: str | None = None
    message: str = "Adaptive learning is idle."
    error: str | None = None


class AdaptiveLearningManager:
    """Run one selected stock through chronological online learning."""

    def __init__(
        self,
        service: StockPredictionService,
        database: DatabaseManager,
    ) -> None:
        self.service = service
        self.database = database
        self._lock = threading.RLock()
        self._state = AdaptiveState()
        self._thread: threading.Thread | None = None

    def start(self, symbol: str) -> AdaptiveLearningStatus:
        """Start a one-month replay for the current stock."""
        normalized = normalize_symbol(symbol)
        with self._lock:
            if self._state.status == "running":
                return self._snapshot()
            run_id = self.database.create_adaptive_learning_run(
                normalized,
                SETTINGS.adaptive_evaluation_days,
            )
            self._state = AdaptiveState(
                status="running",
                run_id=run_id,
                symbol=normalized,
                started_at=utc_now_iso(),
                message=f"Downloading {normalized} 15-minute candles.",
            )
            self._thread = threading.Thread(
                target=self._run,
                args=(run_id, normalized),
                name=f"adaptive-learning-{normalized}",
                daemon=True,
            )
            self._thread.start()
            return self._snapshot()

    def status(self) -> AdaptiveLearningStatus:
        """Return current replay progress."""
        with self._lock:
            return self._snapshot()

    def latest(self, symbol: str) -> AdaptiveLearningRun | None:
        """Return the latest persisted replay for a stock."""
        return self.database.latest_adaptive_learning_run(
            normalize_symbol(symbol)
        )

    def _run(self, run_id: int, symbol: str) -> None:
        try:
            candles = self.service.data_service.download(symbol)
            context = self.service.data_service.market_context(symbol)
            frame = self.service.indicators.training_frame(
                candles,
                context,
            )
            result = self._learn_frame(frame)
            destination = adaptive_artifact_path(symbol)
            joblib.dump(
                {
                    "scaler": result["scaler"],
                    "model": result["model"],
                    "metadata": {
                        "symbol": symbol,
                        "candle_interval": SETTINGS.default_interval,
                        "trained_at": utc_now_iso(),
                        "feature_columns": list(FEATURE_COLUMNS),
                        "neutral_return_threshold": (
                            SETTINGS.neutral_return_threshold
                        ),
                        "evaluation_days": SETTINGS.adaptive_evaluation_days,
                        "initial_training_rows": result[
                            "initial_training_rows"
                        ],
                        "total_predictions": result["total_predictions"],
                        "scored_predictions": result["scored_predictions"],
                        "skipped_predictions": result["skipped_predictions"],
                        "accuracy": result["accuracy"],
                        "majority_baseline_accuracy": result["baseline"],
                        "edge_over_baseline": result["edge"],
                    },
                },
                destination,
            )
            accuracy_text = (
                f"{result['accuracy']:.2f}% actionable accuracy"
                if result["accuracy"] is not None
                else "no actionable BUY/SELL predictions"
            )
            edge_text = (
                f" ({result['edge']:+.2f}% vs baseline)"
                if result["edge"] is not None
                else ""
            )
            message = (
                f"Replayed {result['total_predictions']} recent candles; "
                f"scored {result['scored_predictions']} BUY/SELL attempts "
                f"with {accuracy_text}{edge_text}; skipped "
                f"{result['skipped_predictions']} NO TRADE rows."
            )
            self.database.complete_adaptive_learning_run(
                run_id=run_id,
                initial_training_rows=result["initial_training_rows"],
                total_predictions=result["scored_predictions"],
                correct_predictions=result["correct_predictions"],
                accuracy=result["accuracy"],
                majority_baseline_accuracy=result["baseline"],
                edge_over_baseline=result["edge"],
                model_path=str(destination),
                message=message,
                predictions=result["predictions"],
            )
            with self._lock:
                self._state.status = "completed"
                self._state.processed = result["total_predictions"]
                self._state.total = result["total_predictions"]
                self._state.finished_at = utc_now_iso()
                self._state.message = message
        except Exception as exc:
            LOGGER.exception("Adaptive learning failed for %s", symbol)
            message = str(exc)
            self.database.fail_adaptive_learning_run(run_id, message)
            with self._lock:
                self._state.status = "failed"
                self._state.finished_at = utc_now_iso()
                self._state.message = "Adaptive learning failed."
                self._state.error = message

    def _learn_frame(self, frame: pd.DataFrame) -> dict[str, object]:
        """Predict, reveal truth, and update once per evaluation candle."""
        if len(frame) < SETTINGS.minimum_training_rows + 50:
            raise InsufficientDataError(
                "Not enough 15-minute rows for one-month adaptive learning."
            )
        cutoff = frame.index.max() - pd.Timedelta(
            days=SETTINGS.adaptive_evaluation_days
        )
        initial = frame.loc[frame.index < cutoff]
        evaluation = frame.loc[frame.index >= cutoff]
        if len(initial) < SETTINGS.minimum_training_rows:
            raise InsufficientDataError(
                "The pre-month training window has too few candles."
            )
        if len(evaluation) < 50:
            raise InsufficientDataError(
                "The recent month has too few completed candles."
            )

        initial_x = initial[list(FEATURE_COLUMNS)].astype(float)
        initial_y = initial["target"].astype(int)
        if set(initial_y.unique()) != set(CLASS_IDS):
            raise InsufficientDataError(
                "The initial intraday window does not contain all classes."
            )

        scaler = StandardScaler()
        scaled_initial = scaler.fit_transform(initial_x.to_numpy())
        class_weights = self._class_weight_dict(initial_y)
        model = SGDClassifier(
            loss="log_loss",
            alpha=0.01,
            learning_rate="constant",
            eta0=0.0002,
            average=True,
            class_weight=class_weights,
            random_state=SETTINGS.random_state,
        )
        model.partial_fit(
            scaled_initial,
            initial_y.to_numpy(),
            classes=CLASS_IDS,
        )

        predictions: list[dict[str, object]] = []
        actual_values: list[int] = []
        correct = 0
        scored = 0
        skipped = 0
        total = len(evaluation)
        with self._lock:
            self._state.total = total
            self._state.message = (
                f"Sequentially learning from {total} recent candles."
            )

        for position, (index, row) in enumerate(
            evaluation.iterrows(),
            start=1,
        ):
            features = row[list(FEATURE_COLUMNS)].to_numpy(
                dtype=float
            ).reshape(1, -1)
            scaled = scaler.transform(features)
            probabilities = model.predict_proba(scaled)[0]
            predicted = int(model.classes_[int(np.argmax(probabilities))])
            actual = int(row["target"])
            prediction_label = CLASS_LABELS[predicted]
            actual_label = CLASS_LABELS[actual]
            if prediction_label == "NO TRADE":
                is_correct: bool | None = None
                skipped += 1
            else:
                is_correct = predicted == actual
                correct += int(is_correct)
                scored += 1
                actual_values.append(actual)
            predictions.append(
                {
                    "candle_date": index.isoformat(),
                    "prediction": prediction_label,
                    "actual": actual_label,
                    "confidence": round(
                        float(np.max(probabilities) * 100),
                        2,
                    ),
                    "correct": is_correct,
                }
            )

            model.partial_fit(scaled, np.asarray([actual], dtype=int))
            if position % 10 == 0 or position == total:
                with self._lock:
                    self._state.processed = position
                    self._state.message = (
                        f"Processed {position} of {total} candles."
                    )

        accuracy = correct / scored * 100 if scored else None
        baseline = None
        if actual_values:
            baseline = (
                pd.Series(actual_values).value_counts(normalize=True).max()
                * 100
            )
        edge = (
            accuracy - baseline
            if accuracy is not None and baseline is not None
            else None
        )
        return {
            "scaler": scaler,
            "model": model,
            "initial_training_rows": len(initial),
            "total_predictions": total,
            "scored_predictions": scored,
            "skipped_predictions": skipped,
            "correct_predictions": correct,
            "accuracy": (
                round(float(accuracy), 2)
                if accuracy is not None
                else None
            ),
            "baseline": (
                round(float(baseline), 2)
                if baseline is not None
                else None
            ),
            "edge": (
                round(float(edge), 2)
                if edge is not None
                else None
            ),
            "predictions": predictions,
        }

    @staticmethod
    def _class_weight_dict(target: pd.Series) -> dict[int, float]:
        """Return inverse-frequency class weights for online learning."""
        counts = target.astype(int).value_counts()
        total = len(target)
        class_count = len(CLASS_IDS)
        return {
            int(class_id): total / (
                class_count * int(counts.get(int(class_id), 1))
            )
            for class_id in CLASS_IDS
        }

    def _snapshot(self) -> AdaptiveLearningStatus:
        """Convert internal state into an API response."""
        state = self._state
        progress = (
            round(state.processed / state.total * 100, 2)
            if state.total
            else 0.0
        )
        return AdaptiveLearningStatus(
            status=state.status,
            run_id=state.run_id,
            symbol=state.symbol,
            processed=state.processed,
            total=state.total,
            progress=progress,
            started_at=state.started_at,
            finished_at=state.finished_at,
            message=state.message,
            error=state.error,
        )
