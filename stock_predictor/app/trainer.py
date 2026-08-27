"""Multiclass training, calibration, validation, and artifact persistence."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

from app.config import CLASS_LABELS, FEATURE_COLUMNS, SETTINGS
from app.models import (
    CalibrationBin,
    CalibrationMetrics,
    ClassificationMetrics,
    ContinuationResponse,
    ModelEvaluation,
    ModelQualityResponse,
    PaperTradingSummary,
    TrainingResponse,
)
from app.utils import (
    InsufficientDataError,
    ModelNotTrainedError,
    artifact_path,
    json_safe,
    normalize_symbol,
    utc_now_iso,
)


LOGGER = logging.getLogger(__name__)
DISCLAIMER = (
    "Educational and research use only. This is not investment advice, "
    "and calibrated confidence is not a guarantee of market movement."
)
CLASS_IDS = tuple(CLASS_LABELS)


@dataclass(slots=True)
class EvaluationBundle:
    """Evaluation data used for model selection and API output."""

    name: str
    estimator: ClassifierMixin
    holdout: ClassificationMetrics
    walk_forward: ClassificationMetrics
    calibration: CalibrationMetrics
    holdout_trade_count: int
    holdout_total_return: float
    walk_forward_trade_count: int
    walk_forward_total_return: float


@dataclass(frozen=True, slots=True)
class ModelQuality:
    """Saved walk-forward quality compared with the majority baseline."""

    walk_forward_accuracy: float
    majority_baseline_accuracy: float
    edge: float
    passes: bool


def calculate_metrics(
    actual: np.ndarray | pd.Series,
    predicted: np.ndarray | pd.Series,
) -> ClassificationMetrics:
    """Calculate macro metrics for SELL, NO TRADE, and BUY."""
    return ClassificationMetrics(
        accuracy=round(float(accuracy_score(actual, predicted)), 4),
        precision=round(
            float(
                precision_score(
                    actual,
                    predicted,
                    labels=CLASS_IDS,
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        ),
        recall=round(
            float(
                recall_score(
                    actual,
                    predicted,
                    labels=CLASS_IDS,
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        ),
        f1=round(
            float(
                f1_score(
                    actual,
                    predicted,
                    labels=CLASS_IDS,
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        ),
        confusion_matrix=confusion_matrix(
            actual,
            predicted,
            labels=CLASS_IDS,
        ).tolist(),
    )


def calculate_calibration(
    actual: np.ndarray | pd.Series,
    probabilities: np.ndarray,
) -> CalibrationMetrics:
    """Measure multiclass probability reliability using confidence bins."""
    actual_array = np.asarray(actual, dtype=int)
    probability_array = np.asarray(probabilities, dtype=float)
    one_hot = np.eye(len(CLASS_IDS))[actual_array]
    brier = float(
        np.mean(np.sum((probability_array - one_hot) ** 2, axis=1))
    )
    predicted = np.argmax(probability_array, axis=1)
    confidence = np.max(probability_array, axis=1)
    correct = (predicted == actual_array).astype(float)
    edges = np.linspace(0, 1, SETTINGS.calibration_bins + 1)
    bins: list[CalibrationBin] = []
    expected_error = 0.0

    for index in range(SETTINGS.calibration_bins):
        lower = float(edges[index])
        upper = float(edges[index + 1])
        mask = (
            (confidence >= lower)
            & (
                (confidence <= upper)
                if index == SETTINGS.calibration_bins - 1
                else (confidence < upper)
            )
        )
        count = int(mask.sum())
        if count == 0:
            continue
        mean_confidence = float(confidence[mask].mean())
        empirical_accuracy = float(correct[mask].mean())
        expected_error += (
            count / len(actual_array)
        ) * abs(mean_confidence - empirical_accuracy)
        bins.append(
            CalibrationBin(
                lower=round(lower * 100, 2),
                upper=round(upper * 100, 2),
                mean_confidence=round(mean_confidence * 100, 2),
                empirical_accuracy=round(empirical_accuracy * 100, 2),
                count=count,
            )
        )

    return CalibrationMetrics(
        log_loss=round(
            float(
                log_loss(
                    actual_array,
                    probability_array,
                    labels=CLASS_IDS,
                )
            ),
            4,
        ),
        brier_score=round(brier, 4),
        expected_calibration_error=round(expected_error * 100, 2),
        bins=bins,
    )


class ModelTrainer:
    """Train and calibrate Random Forest and XGBoost chronologically."""

    def __init__(self) -> None:
        self.feature_columns = list(FEATURE_COLUMNS)

    def model_candidates(self) -> dict[str, ClassifierMixin]:
        """Return fresh three-class model candidates."""
        return {
            "Random Forest": RandomForestClassifier(
                n_estimators=400,
                max_depth=10,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=SETTINGS.random_state,
                n_jobs=-1,
            ),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=500,
                max_depth=12,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=SETTINGS.random_state,
                n_jobs=-1,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=350,
                max_depth=4,
                learning_rate=0.03,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_weight=3,
                reg_alpha=0.05,
                reg_lambda=1.0,
                objective="multi:softprob",
                num_class=len(CLASS_IDS),
                eval_metric="mlogloss",
                tree_method="hist",
                random_state=SETTINGS.random_state,
                n_jobs=-1,
            ),
        }

    def train(
        self,
        symbol: str,
        training_frame: pd.DataFrame,
    ) -> TrainingResponse:
        """Compare calibrated candidates and save the best v5 artifact."""
        normalized_symbol = normalize_symbol(symbol)
        features, target = self._validated_training_data(training_frame)
        fit_features, fit_target, calibration_features, calibration_target, (
            test_features,
            test_target,
        ) = self._three_way_split(features, target)

        evaluations: list[EvaluationBundle] = []
        for name, candidate in self.model_candidates().items():
            LOGGER.info("Evaluating calibrated %s for %s", name, normalized_symbol)
            _, calibrated = self.fit_calibrated(
                candidate,
                fit_features,
                fit_target,
                calibration_features,
                calibration_target,
            )
            holdout_probabilities = self.aligned_probabilities(
                calibrated,
                test_features,
            )
            holdout_predictions = np.argmax(
                holdout_probabilities,
                axis=1,
            )
            trade_count, total_return = self.strategy_holdout_summary(
                test_features.index,
                holdout_probabilities,
                training_frame,
            )
            walk_metrics, walk_calibration = self.walk_forward_evaluation(
                candidate,
                features,
                target,
            )
            walk_trade_count, walk_total_return = (
                self.walk_forward_strategy_summary(
                    candidate,
                    features,
                    target,
                    training_frame["future_return"],
                )
            )
            evaluations.append(
                EvaluationBundle(
                    name=name,
                    estimator=candidate,
                    holdout=calculate_metrics(
                        test_target,
                        holdout_predictions,
                    ),
                    walk_forward=walk_metrics,
                    calibration=calculate_calibration(
                        test_target,
                        holdout_probabilities,
                    ),
                    holdout_trade_count=trade_count,
                    holdout_total_return=total_return,
                    walk_forward_trade_count=walk_trade_count,
                    walk_forward_total_return=walk_total_return,
                )
            )

        best = max(
            evaluations,
            key=lambda item: (
                item.walk_forward_trade_count > 0,
                item.walk_forward_total_return,
                item.holdout_trade_count > 0,
                item.holdout_total_return,
                item.walk_forward.f1,
                -item.calibration.expected_calibration_error,
                item.walk_forward.accuracy,
                1 if item.name == "XGBoost" else 0,
            ),
        )
        trained_at = utc_now_iso()
        distribution = self._class_distribution(target)
        majority_baseline = max(distribution.values())
        walk_accuracy = best.walk_forward.accuracy * 100
        current_artifact = self._current_artifact(normalized_symbol)
        promoted = True
        active_model = best.name
        promotion_note = ""
        backup_path: Path | None = None

        if current_artifact is not None:
            current_metadata = current_artifact["metadata"]
            promoted = self._should_promote(best, current_metadata)
            active_model = str(current_metadata.get("selected_model", best.name))
            if not promoted:
                promotion_note = (
                    f"Retained existing {active_model} model because the new "
                    "candidate did not improve the walk-forward score."
                )
        metadata = {
            "artifact_version": SETTINGS.model_schema_version,
            "candle_interval": SETTINGS.default_interval,
            "prediction_horizon_candles": (
                SETTINGS.prediction_horizon_candles
            ),
            "symbol": normalized_symbol,
            "selected_model": best.name,
            "trained_at": trained_at,
            "model_revision": trained_at,
            "training_rows": len(fit_features),
            "calibration_rows": len(calibration_features),
            "test_rows": len(test_features),
            "total_labeled_rows": len(training_frame),
            "feature_columns": self.feature_columns,
            "class_labels": CLASS_LABELS,
            "class_distribution": distribution,
            "target_buy_rate": distribution["BUY"],
            "target_no_trade_rate": distribution["NO TRADE"],
            "target_sell_rate": distribution["SELL"],
            "majority_baseline_accuracy": round(majority_baseline, 2),
            "selected_walk_forward_accuracy": round(walk_accuracy, 2),
            "quality_edge": round(walk_accuracy - majority_baseline, 2),
            "trade_return_threshold": SETTINGS.neutral_return_threshold,
            "neutral_return_threshold": SETTINGS.neutral_return_threshold,
            "minimum_signal_confidence": SETTINGS.minimum_signal_confidence,
            "minimum_quality_edge": SETTINGS.minimum_quality_edge,
            "last_training_date": training_frame.index[-1].isoformat(),
            "selected_calibration": best.calibration.model_dump(),
            "promoted": promoted,
            "active_model": active_model,
            "promotion_note": promotion_note,
            "previous_model_backup": (
                str(backup_path) if backup_path is not None else None
            ),
            "models": [
                {
                    "model_name": item.name,
                    "holdout": item.holdout.model_dump(),
                    "walk_forward": item.walk_forward.model_dump(),
                    "calibration": item.calibration.model_dump(),
                    "holdout_trade_count": item.holdout_trade_count,
                    "holdout_total_return": item.holdout_total_return,
                    "walk_forward_trade_count": (
                        item.walk_forward_trade_count
                    ),
                    "walk_forward_total_return": (
                        item.walk_forward_total_return
                    ),
                }
                for item in evaluations
            ],
        }

        if promoted:
            promotion_note = (
                "New model promoted after outperforming the retained "
                "artifact."
            )
            final_fit_x, final_fit_y, final_cal_x, final_cal_y = (
                self._fit_calibration_split(features, target)
            )
            base_model, final_model = self.fit_calibrated(
                best.estimator,
                final_fit_x,
                final_fit_y,
                final_cal_x,
                final_cal_y,
            )
            destination = artifact_path(normalized_symbol)
            if destination.exists():
                backup_path = destination.with_suffix(".previous.joblib")
                shutil.copy2(destination, backup_path)
            metadata["promoted"] = True
            metadata["active_model"] = active_model
            metadata["promotion_note"] = promotion_note
            metadata["previous_model_backup"] = (
                str(backup_path) if backup_path is not None else None
            )
            self._save_artifact(
                normalized_symbol,
                {
                    "model": final_model,
                    "base_model": base_model,
                    "metadata": json_safe(metadata),
                },
            )
            LOGGER.info("Saved calibrated %s model to %s", best.name, destination)

        return TrainingResponse(
            symbol=normalized_symbol,
            selected_model=best.name,
            trained_at=trained_at,
            training_rows=len(fit_features),
            test_rows=len(test_features),
            feature_count=len(self.feature_columns),
            target_buy_rate=distribution["BUY"],
            target_no_trade_rate=distribution["NO TRADE"],
            target_sell_rate=distribution["SELL"],
            majority_baseline_accuracy=round(majority_baseline, 2),
            models=[
                ModelEvaluation(
                    model_name=item.name,
                    holdout=item.holdout,
                    walk_forward=item.walk_forward,
                    calibration=item.calibration,
                )
                for item in evaluations
            ],
            selected_calibration=best.calibration,
            promoted=promoted,
            active_model=active_model,
            promotion_note=promotion_note or None,
            previous_model_backup=(
                str(backup_path) if backup_path is not None else None
            ),
            disclaimer=DISCLAIMER,
        )

    def continue_training(
        self,
        symbol: str,
        training_frame: pd.DataFrame,
        additional_estimators: int = SETTINGS.incremental_estimators,
        force: bool = False,
    ) -> ContinuationResponse:
        """Append estimators to a v5 base model, then recalibrate it."""
        normalized = normalize_symbol(symbol)
        if additional_estimators < 1:
            raise ValueError("additional_estimators must be at least 1.")
        artifact = self.load_artifact(normalized)
        base_model = artifact.get("base_model")
        metadata = dict(artifact["metadata"])
        if base_model is None:
            raise ValueError("The artifact has no continuable base model.")

        features, target = self._validated_training_data(training_frame)
        fit_x, fit_y, cal_x, cal_y = self._fit_calibration_split(
            features,
            target,
        )
        previous_date = pd.Timestamp(metadata["last_training_date"])
        current_date = pd.Timestamp(training_frame.index[-1])
        new_rows = int(
            (pd.DatetimeIndex(training_frame.index) > previous_date).sum()
        )
        if new_rows == 0 and not force:
            raise InsufficientDataError(
                "No newly labeled completed candles are available."
            )

        if isinstance(base_model, RandomForestClassifier):
            previous_estimators = int(base_model.n_estimators)
            total_estimators = previous_estimators + additional_estimators
            base_model.set_params(
                warm_start=True,
                n_estimators=total_estimators,
            )
            base_model.fit(fit_x, fit_y)
        elif isinstance(base_model, XGBClassifier):
            previous_estimators = int(
                base_model.get_booster().num_boosted_rounds()
            )
            parameters = base_model.get_params()
            parameters["n_estimators"] = additional_estimators
            continued = XGBClassifier(**parameters)
            continued.fit(
                fit_x,
                fit_y,
                xgb_model=base_model.get_booster(),
                verbose=False,
            )
            base_model = continued
            total_estimators = int(
                base_model.get_booster().num_boosted_rounds()
            )
        elif isinstance(base_model, ExtraTreesClassifier):
            previous_estimators = int(base_model.n_estimators)
            total_estimators = previous_estimators + additional_estimators
            base_model.set_params(
                warm_start=True,
                n_estimators=total_estimators,
            )
            base_model.fit(fit_x, fit_y)
        else:
            raise ValueError("The base model does not support continuation.")

        calibrated = CalibratedClassifierCV(
            FrozenEstimator(base_model),
            method="sigmoid",
        )
        calibrated.fit(cal_x, cal_y)
        continued_at = utc_now_iso()
        metadata.update(
            {
                "last_continued_at": continued_at,
                "model_revision": continued_at,
                "last_training_date": current_date.isoformat(),
                "total_labeled_rows": len(training_frame),
            }
        )
        self._save_artifact(
            normalized,
            {
                "model": calibrated,
                "base_model": base_model,
                "metadata": json_safe(metadata),
            },
        )
        return ContinuationResponse(
            symbol=normalized,
            model_name=str(metadata["selected_model"]),
            continued_at=continued_at,
            previous_estimators=previous_estimators,
            added_estimators=additional_estimators,
            total_estimators=total_estimators,
            new_labeled_rows=new_rows,
            previous_last_training_date=previous_date.isoformat(),
            current_last_training_date=current_date.isoformat(),
            total_labeled_rows=len(training_frame),
            forced=force,
            note=(
                "The saved base ensemble was extended and sigmoid "
                "probability calibration was refit chronologically."
            ),
            disclaimer=DISCLAIMER,
        )

    def fit_calibrated(
        self,
        estimator: ClassifierMixin,
        fit_features: pd.DataFrame,
        fit_target: pd.Series,
        calibration_features: pd.DataFrame,
        calibration_target: pd.Series,
    ) -> tuple[ClassifierMixin, CalibratedClassifierCV]:
        """Fit a base classifier, then calibrate on later rows."""
        self._require_all_classes(fit_target, "fit")
        self._require_all_classes(calibration_target, "calibration")
        base_model = clone(estimator)
        fit_weights = self._balanced_sample_weight(fit_target)
        try:
            base_model.fit(
                fit_features,
                fit_target,
                sample_weight=fit_weights,
            )
        except TypeError:
            base_model.fit(fit_features, fit_target)
        calibrated = CalibratedClassifierCV(
            FrozenEstimator(base_model),
            method="sigmoid",
        )
        calibrated.fit(calibration_features, calibration_target)
        return base_model, calibrated

    def walk_forward_metrics(
        self,
        estimator: ClassifierMixin,
        features: pd.DataFrame,
        target: pd.Series,
    ) -> ClassificationMetrics:
        """Compatibility wrapper returning walk-forward class metrics."""
        metrics, _ = self.walk_forward_evaluation(
            estimator,
            features,
            target,
        )
        return metrics

    def walk_forward_evaluation(
        self,
        estimator: ClassifierMixin,
        features: pd.DataFrame,
        target: pd.Series,
    ) -> tuple[ClassificationMetrics, CalibrationMetrics]:
        """Evaluate calibrated probabilities on expanding future folds."""
        splitter = TimeSeriesSplit(n_splits=SETTINGS.walk_forward_splits)
        actual_values: list[int] = []
        probability_rows: list[np.ndarray] = []

        for train_indices, test_indices in splitter.split(features):
            fold_x = features.iloc[train_indices]
            fold_y = target.iloc[train_indices]
            try:
                fit_x, fit_y, cal_x, cal_y = self._fit_calibration_split(
                    fold_x,
                    fold_y,
                )
                _, model = self.fit_calibrated(
                    estimator,
                    fit_x,
                    fit_y,
                    cal_x,
                    cal_y,
                )
            except InsufficientDataError:
                continue
            test_x = features.iloc[test_indices]
            actual_values.extend(target.iloc[test_indices].astype(int).tolist())
            probability_rows.extend(
                self.aligned_probabilities(model, test_x)
            )

        if not actual_values:
            raise InsufficientDataError(
                "Walk-forward calibration produced no valid folds."
            )
        actual = np.asarray(actual_values, dtype=int)
        probabilities = np.asarray(probability_rows, dtype=float)
        predicted = np.argmax(probabilities, axis=1)
        return (
            calculate_metrics(actual, predicted),
            calculate_calibration(actual, probabilities),
        )

    @staticmethod
    def aligned_probabilities(
        model: ClassifierMixin,
        features: pd.DataFrame,
    ) -> np.ndarray:
        """Return probabilities in fixed SELL, NO TRADE, BUY class order."""
        raw = model.predict_proba(features)
        aligned = np.zeros((len(features), len(CLASS_IDS)), dtype=float)
        for position, class_id in enumerate(model.classes_):
            aligned[:, int(class_id)] = raw[:, position]
        return aligned

    @staticmethod
    def _balanced_sample_weight(target: pd.Series) -> np.ndarray:
        """Return inverse-frequency row weights for imbalanced classes."""
        target_array = target.astype(int).to_numpy()
        counts = pd.Series(target_array).value_counts()
        total = len(target_array)
        class_count = len(CLASS_IDS)
        weights = {
            class_id: total / (class_count * int(counts.get(class_id, 1)))
            for class_id in CLASS_IDS
        }
        return np.asarray([weights[int(value)] for value in target_array])

    @staticmethod
    def strategy_holdout_summary(
        index: pd.Index,
        probabilities: np.ndarray,
        frame: pd.DataFrame,
    ) -> tuple[int, float]:
        """Summarize filtered holdout trades for model selection."""
        trade_returns: list[float] = []
        predictions = np.argmax(probabilities, axis=1)
        confidence = np.max(probabilities, axis=1) * 100
        for row_index, predicted, row_confidence in zip(
            index,
            predictions,
            confidence,
            strict=True,
        ):
            if row_confidence < SETTINGS.minimum_signal_confidence:
                continue
            label = CLASS_LABELS[int(predicted)]
            future_return = float(frame.loc[row_index, "future_return"])
            if label == "BUY":
                trade_returns.append(future_return)
            elif label == "SELL":
                trade_returns.append(-future_return)
        capital = 1.0
        for trade_return in trade_returns:
            capital *= 1 + trade_return
        return len(trade_returns), round((capital - 1) * 100, 4)

    def walk_forward_strategy_summary(
        self,
        estimator: ClassifierMixin,
        features: pd.DataFrame,
        target: pd.Series,
        future_return: pd.Series,
    ) -> tuple[int, float]:
        """Simulate filtered trades over expanding walk-forward folds."""
        splitter = TimeSeriesSplit(n_splits=SETTINGS.walk_forward_splits)
        trade_returns: list[float] = []
        for train_indices, test_indices in splitter.split(features):
            fold_x = features.iloc[train_indices]
            fold_y = target.iloc[train_indices]
            try:
                fit_x, fit_y, cal_x, cal_y = self._fit_calibration_split(
                    fold_x,
                    fold_y,
                )
                _, model = self.fit_calibrated(
                    estimator,
                    fit_x,
                    fit_y,
                    cal_x,
                    cal_y,
                )
            except InsufficientDataError:
                continue
            test_x = features.iloc[test_indices]
            probabilities = self.aligned_probabilities(model, test_x)
            predictions = np.argmax(probabilities, axis=1)
            confidence = np.max(probabilities, axis=1) * 100
            for row_index, predicted, row_confidence in zip(
                test_x.index,
                predictions,
                confidence,
                strict=True,
            ):
                if row_confidence < SETTINGS.minimum_signal_confidence:
                    continue
                label = CLASS_LABELS[int(predicted)]
                row_return = float(future_return.loc[row_index])
                if label == "BUY":
                    trade_returns.append(row_return)
                elif label == "SELL":
                    trade_returns.append(-row_return)

        capital = 1.0
        for trade_return in trade_returns:
            capital *= 1 + trade_return
        return len(trade_returns), round((capital - 1) * 100, 4)

    def load_artifact(self, symbol: str) -> dict[str, Any]:
        """Load and validate a current calibrated artifact."""
        path = artifact_path(symbol)
        if not path.exists():
            raise ModelNotTrainedError(
                f"No trained model exists for {normalize_symbol(symbol)}. "
                "Train this stock first."
            )
        artifact = joblib.load(path)
        metadata = artifact.get("metadata", {}) if isinstance(artifact, dict) else {}
        if metadata.get("artifact_version") != SETTINGS.model_schema_version:
            raise ModelNotTrainedError(
                f"The saved model for {normalize_symbol(symbol)} uses an "
                "older candle horizon or model format. Retrain it for "
                f"{SETTINGS.default_interval} calibrated predictions."
            )
        if "model" not in artifact:
            raise ValueError(f"Invalid model artifact: {path.name}")
        return artifact

    def is_artifact_current(self, symbol: str) -> bool:
        """Return whether a current-version artifact can be loaded."""
        try:
            self.load_artifact(symbol)
        except (ModelNotTrainedError, ValueError, OSError):
            return False
        return True

    def trained_symbols(self) -> list[str]:
        """Return symbols with current-version model artifacts."""
        symbols: set[str] = set()
        for path in SETTINGS.model_directory.glob("*.joblib"):
            try:
                artifact = joblib.load(path)
                metadata = artifact.get("metadata", {})
                if (
                    metadata.get("artifact_version")
                    == SETTINGS.model_schema_version
                    and metadata.get("symbol")
                ):
                    symbols.add(normalize_symbol(str(metadata["symbol"])))
            except Exception:
                LOGGER.exception("Ignoring invalid model artifact %s", path)
        return sorted(symbols)

    def new_labeled_rows(
        self,
        symbol: str,
        training_frame: pd.DataFrame,
    ) -> int:
        """Count true labels newer than the current artifact training date."""
        artifact = self.load_artifact(symbol)
        previous_date = pd.Timestamp(
            artifact["metadata"]["last_training_date"]
        )
        return int(
            (
                pd.DatetimeIndex(training_frame.index) > previous_date
            ).sum()
        )

    def model_quality(self, symbol: str) -> ModelQuality:
        """Read the current model's configured quality gate."""
        metadata = self.load_artifact(symbol)["metadata"]
        accuracy_value = metadata.get("selected_walk_forward_accuracy")
        if accuracy_value is None:
            selected_name = metadata.get("selected_model")
            selected = next(
                (
                    item
                    for item in metadata.get("models", [])
                    if item.get("model_name") == selected_name
                ),
                None,
            )
            if selected is None:
                raise ValueError(
                    "The model artifact has no walk-forward quality metrics."
                )
            accuracy_value = selected["walk_forward"]["accuracy"]

        accuracy = self._as_percentage(float(accuracy_value))
        baseline = self._as_percentage(
            float(metadata["majority_baseline_accuracy"])
        )
        edge = accuracy - baseline
        return ModelQuality(
            walk_forward_accuracy=round(accuracy, 2),
            majority_baseline_accuracy=round(baseline, 2),
            edge=round(edge, 2),
            passes=edge >= SETTINGS.minimum_quality_edge,
        )

    @staticmethod
    def _as_percentage(value: float) -> float:
        """Normalize persisted fractions and percentages to 0-100."""
        return value * 100 if 0 <= value <= 1 else value

    def quality_response(
        self,
        symbol: str,
        paper: PaperTradingSummary,
    ) -> ModelQualityResponse:
        """Build API-ready validation and calibration metadata."""
        artifact = self.load_artifact(symbol)
        metadata = artifact["metadata"]
        quality = self.model_quality(symbol)
        return ModelQualityResponse(
            symbol=normalize_symbol(symbol),
            model_name=str(metadata["selected_model"]),
            artifact_version=int(metadata["artifact_version"]),
            trained_at=str(metadata["trained_at"]),
            walk_forward_accuracy=quality.walk_forward_accuracy,
            majority_baseline_accuracy=quality.majority_baseline_accuracy,
            quality_edge=quality.edge,
            passes_quality_gate=quality.passes,
            minimum_quality_edge=SETTINGS.minimum_quality_edge,
            minimum_signal_confidence=SETTINGS.minimum_signal_confidence,
            minimum_paper_trades=SETTINGS.minimum_paper_trades,
            class_distribution=dict(metadata["class_distribution"]),
            calibration=CalibrationMetrics(
                **metadata["selected_calibration"]
            ),
            paper_trading=paper,
            disclaimer=DISCLAIMER,
        )

    def _validated_training_data(
        self,
        frame: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.Series]:
        if len(frame) < SETTINGS.minimum_training_rows:
            raise InsufficientDataError(
                f"Only {len(frame)} training rows are available; "
                f"at least {SETTINGS.minimum_training_rows} are required."
            )
        features = frame[self.feature_columns].astype(float)
        target = frame["target"].astype(int)
        self._require_all_classes(target, "training")
        return features, target

    def _three_way_split(
        self,
        features: pd.DataFrame,
        target: pd.Series,
    ) -> tuple[
        pd.DataFrame,
        pd.Series,
        pd.DataFrame,
        pd.Series,
        tuple[pd.DataFrame, pd.Series],
    ]:
        test_start = int(len(features) * (1 - SETTINGS.test_fraction))
        pretest_x = features.iloc[:test_start]
        pretest_y = target.iloc[:test_start]
        fit_x, fit_y, cal_x, cal_y = self._fit_calibration_split(
            pretest_x,
            pretest_y,
        )
        test_x = features.iloc[test_start:]
        test_y = target.iloc[test_start:]
        if test_x.empty:
            raise InsufficientDataError(
                "The chronological test split contains no rows."
            )
        return fit_x, fit_y, cal_x, cal_y, (test_x, test_y)

    def _fit_calibration_split(
        self,
        features: pd.DataFrame,
        target: pd.Series,
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        calibration_rows = max(
            45,
            int(len(features) * SETTINGS.calibration_fraction),
        )
        minimum_fit_rows = 60
        split = len(features) - calibration_rows
        if split < minimum_fit_rows:
            raise InsufficientDataError(
                "Not enough chronological rows for fit and calibration."
            )

        # Expand the recent calibration block backward when a rare class is
        # absent, while preserving a strictly earlier minimum fit window.
        while (
            split > minimum_fit_rows
            and set(target.iloc[split:].astype(int).unique()) != set(CLASS_IDS)
        ):
            split -= 1

        fit_x = features.iloc[:split]
        fit_y = target.iloc[:split]
        cal_x = features.iloc[split:]
        cal_y = target.iloc[split:]
        self._require_all_classes(fit_y, "fit")
        self._require_all_classes(cal_y, "calibration")
        return fit_x, fit_y, cal_x, cal_y

    @staticmethod
    def _require_all_classes(target: pd.Series, split_name: str) -> None:
        missing = set(CLASS_IDS) - set(target.astype(int).unique())
        if missing:
            labels = ", ".join(CLASS_LABELS[value] for value in sorted(missing))
            raise InsufficientDataError(
                f"The {split_name} split is missing classes: {labels}."
            )

    @staticmethod
    def _class_distribution(target: pd.Series) -> dict[str, float]:
        counts = target.value_counts(normalize=True)
        return {
            label: round(float(counts.get(class_id, 0.0) * 100), 2)
            for class_id, label in CLASS_LABELS.items()
        }

    @staticmethod
    def _current_artifact(symbol: str) -> dict[str, Any] | None:
        try:
            return joblib.load(artifact_path(symbol))
        except Exception:
            return None

    @staticmethod
    def _score_model_record(record: dict[str, Any]) -> tuple[float, float, int, float, int, float]:
        walk_forward = record.get("walk_forward", {})
        return (
            float(walk_forward.get("accuracy", 0.0)),
            float(record.get("walk_forward_total_return", 0.0)),
            int(record.get("walk_forward_trade_count", 0)),
            float(record.get("holdout_total_return", 0.0)),
            int(record.get("holdout_trade_count", 0)),
            float(record.get("holdout", {}).get("accuracy", 0.0)),
        )

    def _should_promote(
        self,
        evaluation: EvaluationBundle,
        current_metadata: dict[str, Any],
    ) -> bool:
        current_record = next(
            (
                item
                for item in current_metadata.get("models", [])
                if item.get("model_name") == current_metadata.get("selected_model")
            ),
            None,
        )
        if current_record is None:
            return True
        new_score = (
            evaluation.walk_forward.accuracy,
            evaluation.walk_forward_total_return,
            evaluation.walk_forward_trade_count,
            evaluation.holdout_total_return,
            evaluation.holdout_trade_count,
            evaluation.holdout.accuracy,
        )
        current_score = self._score_model_record(current_record)
        return new_score > current_score

    @staticmethod
    def _save_artifact(
        symbol: str,
        artifact: dict[str, Any],
    ) -> Path:
        destination = artifact_path(symbol)
        temporary = destination.with_suffix(".joblib.tmp")
        joblib.dump(artifact, temporary)
        temporary.replace(destination)
        return destination
