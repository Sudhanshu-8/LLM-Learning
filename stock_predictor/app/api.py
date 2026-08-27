"""FastAPI routes for training, prediction, backtesting, and history."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.config import DEFAULT_SYMBOLS, SETTINGS
from app.models import (
    AdaptiveLearningRun,
    AdaptiveLearningStatus,
    BacktestResponse,
    ContinuationResponse,
    HealthResponse,
    MarketDataResponse,
    MarketScanResponse,
    ModelQualityResponse,
    PaperTradingSummary,
    PredictionHistoryItem,
    PredictionResponse,
    QuoteResponse,
    SelfTrainingDashboard,
    SelfTrainingRunStatus,
    SelfTrainingWatchlistRequest,
    TrainingResponse,
    UniversePreparationStatus,
)
from app.predictor import StockPredictionService


router = APIRouter()


def service_from(request: Request) -> StockPredictionService:
    """Return the application-level prediction service."""
    return request.app.state.prediction_service


def universe_manager_from(request: Request):
    """Return the application-level universe preparation manager."""
    return request.app.state.universe_manager


def self_training_manager_from(request: Request):
    """Return the application-level self-training manager."""
    return request.app.state.self_training_manager


def adaptive_learning_manager_from(request: Request):
    """Return the one-stock adaptive-learning manager."""
    return request.app.state.adaptive_learning_manager


@router.get("/", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return API health without starting a training job."""
    from app.config import SETTINGS

    return HealthResponse(
        status="ok",
        application=SETTINGS.app_name,
        version=SETTINGS.version,
        disclaimer=(
            "Educational and research use only. Not investment advice."
        ),
    )


@router.get("/train", response_model=TrainingResponse)
def train_model(
    request: Request,
    symbol: str = Query(default=DEFAULT_SYMBOLS[0]),
) -> TrainingResponse:
    """Train and compare models for one NSE symbol."""
    return service_from(request).train(symbol)


@router.get("/continue-train", response_model=ContinuationResponse)
def continue_model_training(
    request: Request,
    symbol: str = Query(default=DEFAULT_SYMBOLS[0]),
    additional_estimators: int = Query(
        default=SETTINGS.incremental_estimators,
        ge=1,
        le=1000,
    ),
    force: bool = Query(default=False),
) -> ContinuationResponse:
    """Append estimators to the currently selected saved model."""
    return service_from(request).continue_training(
        symbol,
        additional_estimators=additional_estimators,
        force=force,
    )


@router.get("/predict/{symbol}", response_model=PredictionResponse)
def predict_latest(
    symbol: str,
    request: Request,
) -> PredictionResponse:
    """Predict BUY, SELL, or NO TRADE for the next 4 candles."""
    return service_from(request).predict_live(symbol)


@router.get("/backtest/{symbol}", response_model=BacktestResponse)
def backtest_symbol(
    symbol: str,
    request: Request,
) -> BacktestResponse:
    """Run expanding-window out-of-sample backtesting."""
    return service_from(request).backtest(symbol)


@router.get(
    "/history/{symbol}",
    response_model=list[PredictionHistoryItem],
)
def prediction_history(
    symbol: str,
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
) -> list[PredictionHistoryItem]:
    """Return saved live prediction history."""
    return service_from(request).history(symbol, limit)


@router.get(
    "/paper-trading/{symbol}",
    response_model=PaperTradingSummary,
)
def paper_trading_summary(
    symbol: str,
    request: Request,
    refresh: bool = Query(default=True),
) -> PaperTradingSummary:
    """Settle available predictions and return paper-trade performance."""
    return service_from(request).paper_trading(symbol, refresh)


@router.get(
    "/model-quality/{symbol}",
    response_model=ModelQualityResponse,
)
def model_quality(
    symbol: str,
    request: Request,
) -> ModelQualityResponse:
    """Return validation, calibration, and paper-evidence quality."""
    return service_from(request).model_quality(symbol)


@router.get("/market/{symbol}", response_model=MarketDataResponse)
def market_data(
    symbol: str,
    request: Request,
    limit: int = Query(default=180, ge=30, le=500),
) -> MarketDataResponse:
    """Return chart-ready candle and indicator history."""
    return service_from(request).market_data(symbol, limit)


@router.get("/quote/{symbol}", response_model=QuoteResponse)
def latest_quote(
    symbol: str,
    request: Request,
) -> QuoteResponse:
    """Return the latest available delayed Yahoo Finance quote."""
    return service_from(request).quote(symbol)


@router.get("/scan", response_model=MarketScanResponse)
def scan_trained_stocks(
    request: Request,
    limit: int = Query(default=5, ge=1, le=10),
    threshold: float = Query(default=90.0, ge=50, le=100),
    universe: str = Query(default="nifty50"),
) -> MarketScanResponse:
    """Rank trained signals inside the selected index universe."""
    return service_from(request).scan_market(limit, threshold, universe)


@router.post(
    "/scanner/prepare",
    response_model=UniversePreparationStatus,
)
def prepare_scanner_universe(
    request: Request,
    universe: str = Query(default="nifty50"),
) -> UniversePreparationStatus:
    """Start background training for missing universe models."""
    return universe_manager_from(request).start(universe)


@router.get(
    "/scanner/prepare/status",
    response_model=UniversePreparationStatus,
)
def scanner_preparation_status(
    request: Request,
) -> UniversePreparationStatus:
    """Return background universe-training progress."""
    return universe_manager_from(request).status()


@router.get(
    "/self-training",
    response_model=SelfTrainingDashboard,
)
def self_training_dashboard(request: Request) -> SelfTrainingDashboard:
    """Return watchlist, raw forward accuracy, and cycle history."""
    return self_training_manager_from(request).dashboard()


@router.put(
    "/self-training/watchlist",
    response_model=SelfTrainingDashboard,
)
def update_self_training_watchlist(
    payload: SelfTrainingWatchlistRequest,
    request: Request,
) -> SelfTrainingDashboard:
    """Replace the stocks selected for local automatic learning."""
    return self_training_manager_from(request).replace_watchlist(
        payload.symbols
    )


@router.post(
    "/self-training/run",
    response_model=SelfTrainingRunStatus,
)
def run_self_training(
    request: Request,
    force: bool = Query(default=False),
) -> SelfTrainingRunStatus:
    """Start one background learning pass over selected stocks."""
    return self_training_manager_from(request).start(force=force)


@router.get(
    "/self-training/status",
    response_model=SelfTrainingRunStatus,
)
def self_training_status(request: Request) -> SelfTrainingRunStatus:
    """Return progress for the current learning pass."""
    return self_training_manager_from(request).status()


@router.post(
    "/adaptive-learning/{symbol}/start",
    response_model=AdaptiveLearningStatus,
)
def start_adaptive_learning(
    symbol: str,
    request: Request,
) -> AdaptiveLearningStatus:
    """Start a one-month 15-minute sequential replay for one stock."""
    return adaptive_learning_manager_from(request).start(symbol)


@router.get(
    "/adaptive-learning/status",
    response_model=AdaptiveLearningStatus,
)
def adaptive_learning_status(request: Request) -> AdaptiveLearningStatus:
    """Return progress for the active adaptive replay."""
    return adaptive_learning_manager_from(request).status()


@router.get(
    "/adaptive-learning/{symbol}/latest",
    response_model=AdaptiveLearningRun | None,
)
def latest_adaptive_learning(
    symbol: str,
    request: Request,
) -> AdaptiveLearningRun | None:
    """Return the newest completed or failed replay for one stock."""
    return adaptive_learning_manager_from(request).latest(symbol)
