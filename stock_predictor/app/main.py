"""FastAPI application factory and dependency wiring."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import plotly.offline
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api import router
from app.adaptive_learning import AdaptiveLearningManager
from app.backtest import BacktestEngine
from app.config import (
    DEFAULT_SYMBOLS,
    NSE_STOCK_CATALOG,
    ROOT_DIR,
    SETTINGS,
)
from app.data_service import MarketDataService
from app.database import DatabaseManager
from app.indicators import IndicatorEngine
from app.predictor import StockPredictionService
from app.self_training import SelfTrainingManager
from app.trainer import ModelTrainer
from app.universe_manager import UniversePreparationManager
from app.utils import StockPredictorError, configure_logging


LOGGER = logging.getLogger(__name__)
TEMPLATES = Jinja2Templates(directory=ROOT_DIR / "templates")
STATIC_DIRECTORY = ROOT_DIR / "static"


def ensure_plotly_asset() -> None:
    """Write Plotly JavaScript locally when it is not already available."""
    STATIC_DIRECTORY.mkdir(parents=True, exist_ok=True)
    destination = STATIC_DIRECTORY / "plotly.min.js"
    if not destination.exists():
        destination.write_text(
            plotly.offline.get_plotlyjs(),
            encoding="utf-8",
        )


def build_prediction_service() -> StockPredictionService:
    """Construct the service graph with explicit dependencies."""
    database = DatabaseManager(SETTINGS.database_path)
    data_service = MarketDataService(database)
    indicators = IndicatorEngine()
    trainer = ModelTrainer()
    backtester = BacktestEngine(trainer)
    return StockPredictionService(
        database=database,
        data_service=data_service,
        indicators=indicators,
        trainer=trainer,
        backtester=backtester,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Prepare local files and shared services at process startup."""
    configure_logging()
    SETTINGS.prepare_directories()
    ensure_plotly_asset()
    app.state.prediction_service = build_prediction_service()
    app.state.universe_manager = UniversePreparationManager(
        app.state.prediction_service
    )
    app.state.self_training_manager = SelfTrainingManager(
        app.state.prediction_service,
        app.state.prediction_service.database,
    )
    app.state.self_training_manager.start_scheduler()
    app.state.adaptive_learning_manager = AdaptiveLearningManager(
        app.state.prediction_service,
        app.state.prediction_service.database,
    )
    LOGGER.info("%s started", SETTINGS.app_name)
    yield
    app.state.self_training_manager.stop_scheduler()
    LOGGER.info("%s stopped", SETTINGS.app_name)


app = FastAPI(
    title=SETTINGS.app_name,
    version=SETTINGS.version,
    description=(
        "Educational 15-minute to 1-hour signal lab for Indian NSE stocks."
    ),
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIRECTORY), name="static")
app.include_router(router)


@app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
def dashboard(request: Request) -> HTMLResponse:
    """Render the browser dashboard."""
    return TEMPLATES.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "app_name": SETTINGS.app_name,
            "default_symbols": DEFAULT_SYMBOLS,
            "stock_catalog": [
                {"symbol": symbol, "name": name}
                for symbol, name in NSE_STOCK_CATALOG
            ],
            "quote_refresh_seconds": SETTINGS.quote_refresh_seconds,
        },
    )


@app.exception_handler(StockPredictorError)
async def stock_predictor_error(
    request: Request,
    exc: StockPredictorError,
) -> JSONResponse:
    """Return expected service failures as useful client errors."""
    del request
    return JSONResponse(
        status_code=422,
        content={"detail": str(exc)},
    )


@app.exception_handler(ValueError)
async def validation_error(
    request: Request,
    exc: ValueError,
) -> JSONResponse:
    """Return domain validation errors without a server traceback."""
    del request
    return JSONResponse(
        status_code=400,
        content={"detail": str(exc)},
    )


@app.exception_handler(Exception)
async def unexpected_error(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Log unexpected failures and return a stable response."""
    LOGGER.exception("Unhandled request error at %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "detail": (
                "An unexpected error occurred. Check data/app.log for details."
            )
        },
    )
