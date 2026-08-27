"""Tests for metrics and walk-forward validation."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from app.config import FEATURE_COLUMNS, SETTINGS
from app.trainer import (
    EvaluationBundle,
    ModelTrainer,
    calculate_calibration,
    calculate_metrics,
)
from app.utils import InsufficientDataError


class TrainerTests(unittest.TestCase):
    """Verify evaluation behavior without network access."""

    def test_classification_metrics(self) -> None:
        metrics = calculate_metrics(
            np.asarray([0, 0, 1, 1]),
            np.asarray([0, 1, 1, 1]),
        )
        self.assertEqual(0.75, metrics.accuracy)
        self.assertEqual(
            [[1, 1, 0], [0, 2, 0], [0, 0, 0]],
            metrics.confusion_matrix,
        )

    def test_calibration_reports_reliability_bins(self) -> None:
        actual = np.asarray([0, 1, 2, 0, 1, 2])
        probabilities = np.asarray(
            [
                [0.8, 0.1, 0.1],
                [0.1, 0.7, 0.2],
                [0.1, 0.2, 0.7],
                [0.6, 0.2, 0.2],
                [0.2, 0.6, 0.2],
                [0.2, 0.2, 0.6],
            ]
        )
        calibration = calculate_calibration(actual, probabilities)
        self.assertGreater(len(calibration.bins), 0)
        self.assertLess(calibration.expected_calibration_error, 40.0)

    def test_walk_forward_validation_returns_predictions(self) -> None:
        rows = 360
        feature = np.sin(np.arange(rows) / 5)
        features = pd.DataFrame(
            {
                "feature": feature,
            }
        )
        target = pd.Series(
            np.where(feature > 0.35, 2, np.where(feature < -0.35, 0, 1))
        )
        trainer = ModelTrainer()
        metrics = trainer.walk_forward_metrics(
            RandomForestClassifier(
                n_estimators=20,
                random_state=42,
            ),
            features,
            target,
        )
        self.assertGreaterEqual(metrics.accuracy, 0.7)

    def test_random_forest_training_can_continue(self) -> None:
        rows = 260
        index = pd.date_range("2025-01-01", periods=rows, freq="D")
        values = np.sin(np.arange(rows) / 7)
        frame = pd.DataFrame(
            {
                column: values + position * 0.01
                for position, column in enumerate(FEATURE_COLUMNS)
            },
            index=index,
        )
        frame["target"] = np.where(
            values > 0.35,
            2,
            np.where(values < -0.35, 0, 1),
        )
        features = frame[list(FEATURE_COLUMNS)]
        trainer = ModelTrainer()
        fit_x, fit_y, cal_x, cal_y = trainer._fit_calibration_split(
            features,
            frame["target"],
        )
        base_model, calibrated = trainer.fit_calibrated(
            RandomForestClassifier(
                n_estimators=10,
                random_state=42,
            ),
            fit_x,
            fit_y,
            cal_x,
            cal_y,
        )

        with TemporaryDirectory() as directory:
            destination = Path(directory) / "TEST_NS.joblib"
            joblib.dump(
                {
                    "model": calibrated,
                    "base_model": base_model,
                    "metadata": {
                        "artifact_version": SETTINGS.model_schema_version,
                        "symbol": "TEST.NS",
                        "selected_model": "Random Forest",
                        "trained_at": "2026-01-01T00:00:00+00:00",
                        "feature_columns": list(FEATURE_COLUMNS),
                        "neutral_return_threshold": 0.005,
                        "last_training_date": index[-3].isoformat(),
                        "continuations": [],
                    },
                },
                destination,
            )
            with patch(
                "app.trainer.artifact_path",
                return_value=destination,
            ):
                result = trainer.continue_training(
                    "TEST.NS",
                    frame,
                    additional_estimators=5,
                )
                saved = joblib.load(destination)

                self.assertEqual(2, result.new_labeled_rows)
                self.assertEqual(15, result.total_estimators)
                self.assertEqual(15, saved["base_model"].n_estimators)
                with self.assertRaises(InsufficientDataError):
                    trainer.continue_training(
                        "TEST.NS",
                        frame,
                        additional_estimators=5,
                    )

    def test_model_quality_supports_existing_fraction_metadata(self) -> None:
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "TEST_NS.joblib"
            joblib.dump(
                {
                    "model": object(),
                    "metadata": {
                        "artifact_version": SETTINGS.model_schema_version,
                        "symbol": "TEST.NS",
                        "selected_model": "Random Forest",
                        "majority_baseline_accuracy": 51.0,
                        "models": [
                            {
                                "model_name": "Random Forest",
                                "walk_forward": {"accuracy": 0.55},
                            }
                        ],
                    },
                },
                destination,
            )
            with patch(
                "app.trainer.artifact_path",
                return_value=destination,
            ):
                quality = ModelTrainer().model_quality("TEST.NS")

        self.assertEqual(55.0, quality.walk_forward_accuracy)
        self.assertEqual(4.0, quality.edge)
        self.assertTrue(quality.passes)

    def test_new_model_must_beat_current_artifact(self) -> None:
        trainer = ModelTrainer()
        evaluation = EvaluationBundle(
            name="Extra Trees",
            estimator=object(),
            holdout=SimpleNamespace(accuracy=0.50),
            walk_forward=SimpleNamespace(accuracy=0.52),
            calibration=SimpleNamespace(),
            holdout_trade_count=8,
            holdout_total_return=1.5,
            walk_forward_trade_count=10,
            walk_forward_total_return=2.0,
        )
        current_metadata = {
            "selected_model": "Random Forest",
            "models": [
                {
                    "model_name": "Random Forest",
                    "holdout": {"accuracy": 0.55},
                    "walk_forward": {"accuracy": 0.56},
                    "holdout_trade_count": 12,
                    "holdout_total_return": 3.0,
                    "walk_forward_trade_count": 14,
                    "walk_forward_total_return": 4.0,
                }
            ],
        }

        self.assertFalse(trainer._should_promote(evaluation, current_metadata))


if __name__ == "__main__":
    unittest.main()
