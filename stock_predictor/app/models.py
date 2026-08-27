"""Pydantic response models and internal result structures."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Service status returned from the root endpoint."""

    status: str
    application: str
    version: str
    disclaimer: str


class ClassificationMetrics(BaseModel):
    """Three-class classifier evaluation metrics."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]


class CalibrationBin(BaseModel):
    """One confidence-versus-accuracy reliability bucket."""

    lower: float
    upper: float
    mean_confidence: float
    empirical_accuracy: float
    count: int


class CalibrationMetrics(BaseModel):
    """Probability calibration quality on chronological test rows."""

    log_loss: float
    brier_score: float
    expected_calibration_error: float
    bins: list[CalibrationBin]


class ModelEvaluation(BaseModel):
    """Holdout and walk-forward evaluation for one model."""

    model_name: str
    holdout: ClassificationMetrics
    walk_forward: ClassificationMetrics
    calibration: CalibrationMetrics


class TrainingResponse(BaseModel):
    """Summary returned after training and selecting a model."""

    symbol: str
    selected_model: str
    trained_at: str
    training_rows: int
    test_rows: int
    feature_count: int
    target_buy_rate: float
    target_no_trade_rate: float
    target_sell_rate: float
    majority_baseline_accuracy: float
    models: list[ModelEvaluation]
    selected_calibration: CalibrationMetrics
    disclaimer: str


class ContinuationResponse(BaseModel):
    """Summary returned after extending an existing model artifact."""

    symbol: str
    model_name: str
    continued_at: str
    previous_estimators: int
    added_estimators: int
    total_estimators: int
    new_labeled_rows: int
    previous_last_training_date: str
    current_last_training_date: str
    total_labeled_rows: int
    forced: bool
    note: str
    disclaimer: str


class IndicatorSnapshot(BaseModel):
    """Latest technical indicator values displayed by the dashboard."""

    rsi: float | None
    macd: float | None
    macd_signal: float | None
    macd_trend: str
    ema20: float | None
    ema50: float | None
    ema_trend: str
    close: float | None
    atr: float | None
    nifty_trend: str
    nifty_return_5bar: float | None
    india_vix: float | None
    sector_trend: str
    sector_return_5bar: float | None


class PredictionResponse(BaseModel):
    """Latest 1-hour trading signal prediction."""

    symbol: str
    prediction: str
    model_prediction: str
    actionable: bool
    signal_reasons: list[str]
    confidence: float = Field(ge=0, le=100)
    buy_probability: float = Field(ge=0, le=100)
    no_trade_probability: float = Field(ge=0, le=100)
    sell_probability: float = Field(ge=0, le=100)
    quality_edge: float
    candle_date: str
    model_name: str
    news_sentiment: float | None = None
    news_headline_count: int | None = None
    indicators: IndicatorSnapshot
    timestamp: str
    disclaimer: str


class ScanResult(BaseModel):
    """One ranked prediction produced by the market scanner."""

    rank: int
    symbol: str
    prediction: str
    confidence: float = Field(ge=0, le=100)
    buy_probability: float = Field(ge=0, le=100)
    sell_probability: float = Field(ge=0, le=100)
    close: float | None
    rsi: float | None
    model_name: str
    candle_date: str
    meets_threshold: bool
    walk_forward_accuracy: float
    majority_baseline_accuracy: float
    quality_edge: float


class MarketScanResponse(BaseModel):
    """Ranked BUY and SELL signals across trained stock models."""

    generated_at: str
    universe: str
    universe_label: str
    universe_size: int
    threshold: float = Field(ge=50, le=100)
    requested_limit: int
    trained_models: int
    quality_eligible_models: int
    quality_filtered_models: int
    no_signal_models: int
    evidence_filtered_models: int
    scanned_models: int
    skipped_untrained: int
    failed_symbols: list[str]
    top_buy: list[ScanResult]
    top_sell: list[ScanResult]
    note: str
    disclaimer: str


class UniversePreparationStatus(BaseModel):
    """Progress for background training of a scanner universe."""

    status: str
    universe: str
    universe_label: str
    total: int
    processed: int
    trained: int
    skipped: int
    failed: int
    progress: float = Field(ge=0, le=100)
    current_symbol: str | None
    started_at: str | None
    finished_at: str | None
    errors: list[str]
    message: str


class PredictionHistoryItem(BaseModel):
    """One saved prediction."""

    id: int
    symbol: str
    prediction: str
    confidence: float
    timestamp: datetime
    candle_date: datetime | None = None
    reference_close: float | None = None
    model_name: str | None = None
    status: str = "LEGACY"
    actual_direction: str | None = None
    actual_close: float | None = None
    correct: bool | None = None
    settled_at: datetime | None = None


class PaperTradingSummary(BaseModel):
    """Settled 1-hour paper signal performance for one symbol."""

    symbol: str
    total_records: int
    pending: int
    settled: int
    correct: int
    incorrect: int
    win_rate: float | None
    average_confidence: float | None
    baseline_accuracy: float | None = None
    recent: list[PredictionHistoryItem]
    disclaimer: str


class BacktestResponse(BaseModel):
    """Walk-forward strategy backtest result."""

    symbol: str
    model_name: str
    win_rate: float
    majority_baseline_accuracy: float
    edge_over_baseline: float
    total_predictions: int
    correct_predictions: int
    incorrect_predictions: int
    starting_capital: float
    ending_capital: float
    total_return: float
    trade_count: int
    average_win: float | None
    average_loss: float | None
    profit_factor: float | None
    max_drawdown: float
    sharpe_ratio: float | None
    profit_curve: list[dict[str, Any]]
    metrics: ClassificationMetrics
    recent_results: list[dict[str, Any]]
    disclaimer: str


class MarketDataResponse(BaseModel):
    """Chart-ready historical candle and indicator data."""

    symbol: str
    candles: list[dict[str, Any]]


class QuoteResponse(BaseModel):
    """Latest available Yahoo Finance quote for one NSE symbol."""

    symbol: str
    price: float
    previous_close: float | None
    change: float | None
    change_percent: float | None
    currency: str
    exchange: str
    market_state: str
    last_trade_time: str | None
    retrieved_at: str
    source: str
    is_delayed: bool
    disclaimer: str


class ModelQualityResponse(BaseModel):
    """Saved validation, calibration, and signal-gate information."""

    symbol: str
    model_name: str
    artifact_version: int
    trained_at: str
    walk_forward_accuracy: float
    majority_baseline_accuracy: float
    quality_edge: float
    passes_quality_gate: bool
    minimum_quality_edge: float
    minimum_signal_confidence: float
    minimum_paper_trades: int
    class_distribution: dict[str, float]
    calibration: CalibrationMetrics
    paper_trading: PaperTradingSummary
    disclaimer: str


class SelfTrainingPredictionItem(BaseModel):
    """One raw forecast recorded by the self-training evaluator."""

    id: int
    symbol: str
    model_prediction: str
    displayed_signal: str
    actionable: bool
    confidence: float
    candle_date: datetime
    model_name: str
    model_version: str
    status: str
    actual_direction: str | None = None
    correct: bool | None = None
    settled_at: datetime | None = None


class SelfTrainingMetrics(BaseModel):
    """Forward accuracy for all raw and actionable model forecasts."""

    total: int
    pending: int
    settled: int
    correct: int
    incorrect: int
    accuracy: float | None
    actionable_settled: int
    actionable_correct: int
    actionable_accuracy: float | None
    majority_baseline_accuracy: float | None
    edge_over_baseline: float | None
    judgement: str


class SelfTrainingStock(BaseModel):
    """Watchlist state and forward performance for one stock."""

    symbol: str
    enabled: bool
    created_at: datetime
    last_checked_at: datetime | None = None
    last_candle_date: datetime | None = None
    last_cycle_status: str | None = None
    last_error: str | None = None
    model_current: bool
    new_labeled_rows: int | None = None
    metrics: SelfTrainingMetrics


class SelfTrainingCycleItem(BaseModel):
    """Audit record for one automated stock-learning cycle."""

    id: int
    symbol: str
    started_at: datetime
    finished_at: datetime
    status: str
    action: str
    new_labeled_rows: int
    newly_settled: int
    prediction: str | None = None
    confidence: float | None = None
    model_version: str | None = None
    message: str


class SelfTrainingDashboard(BaseModel):
    """Complete self-training dashboard state."""

    interval_seconds: int
    minimum_new_rows: int
    maximum_stocks: int
    manager_status: str
    manager_message: str
    current_symbol: str | None
    aggregate: SelfTrainingMetrics
    stocks: list[SelfTrainingStock]
    recent_cycles: list[SelfTrainingCycleItem]
    recent_predictions: list[SelfTrainingPredictionItem]
    note: str
    disclaimer: str


class SelfTrainingWatchlistRequest(BaseModel):
    """Symbols selected for automatic true-label retraining."""

    symbols: list[str] = Field(min_length=0, max_length=50)


class SelfTrainingRunStatus(BaseModel):
    """Progress of the current manual or scheduled cycle."""

    status: str
    total: int
    processed: int
    succeeded: int
    failed: int
    current_symbol: str | None
    started_at: str | None
    finished_at: str | None
    message: str
    errors: list[str]


class AdaptiveLearningPrediction(BaseModel):
    """One prediction from the one-month sequential learning replay."""

    candle_date: datetime
    prediction: str
    actual: str
    confidence: float
    correct: bool | None


class AdaptiveLearningRun(BaseModel):
    """Persisted result of one stock-specific adaptive replay."""

    id: int
    symbol: str
    status: str
    candle_interval: str
    evaluation_days: int
    started_at: datetime
    finished_at: datetime | None = None
    initial_training_rows: int
    total_predictions: int
    correct_predictions: int
    incorrect_predictions: int
    accuracy: float | None
    majority_baseline_accuracy: float | None
    edge_over_baseline: float | None
    model_path: str | None = None
    message: str
    recent_predictions: list[AdaptiveLearningPrediction] = Field(
        default_factory=list
    )


class AdaptiveLearningStatus(BaseModel):
    """Progress for the currently running one-stock replay."""

    status: str
    run_id: int | None
    symbol: str | None
    processed: int
    total: int
    progress: float = Field(ge=0, le=100)
    started_at: str | None
    finished_at: str | None
    message: str
    error: str | None = None
