"""Background true-label self-training orchestration."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

from app.config import SETTINGS
from app.database import DatabaseManager
from app.models import (
    SelfTrainingDashboard,
    SelfTrainingRunStatus,
    SelfTrainingStock,
)
from app.predictor import StockPredictionService
from app.trainer import DISCLAIMER
from app.utils import normalize_symbol, utc_now_iso


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class SelfTrainingState:
    """Mutable job state protected by the manager lock."""

    status: str = "idle"
    total: int = 0
    processed: int = 0
    succeeded: int = 0
    failed: int = 0
    current_symbol: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    message: str = "Self-training is idle."
    errors: list[str] = field(default_factory=list)


class SelfTrainingManager:
    """Schedule learning cycles for a small user-selected watchlist."""

    def __init__(
        self,
        service: StockPredictionService,
        database: DatabaseManager,
    ) -> None:
        self.service = service
        self.database = database
        self._lock = threading.RLock()
        self._state = SelfTrainingState()
        self._job_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._scheduler_thread: threading.Thread | None = None

    def start_scheduler(self) -> None:
        """Start the local periodic scheduler once."""
        with self._lock:
            if (
                self._scheduler_thread is not None
                and self._scheduler_thread.is_alive()
            ):
                return
            self._stop_event.clear()
            self._scheduler_thread = threading.Thread(
                target=self._scheduler_loop,
                name="self-training-scheduler",
                daemon=True,
            )
            self._scheduler_thread.start()

    def stop_scheduler(self) -> None:
        """Request scheduler shutdown during FastAPI lifespan cleanup."""
        self._stop_event.set()

    def replace_watchlist(self, symbols: list[str]) -> SelfTrainingDashboard:
        """Validate and persist the exact enabled watchlist."""
        normalized = sorted({normalize_symbol(symbol) for symbol in symbols})
        if len(normalized) > SETTINGS.self_training_max_stocks:
            raise ValueError(
                "Self-training supports at most "
                f"{SETTINGS.self_training_max_stocks} selected stocks."
            )
        self.database.replace_self_training_watchlist(normalized)
        return self.dashboard()

    def start(self, force: bool = False) -> SelfTrainingRunStatus:
        """Start one background pass over all selected stocks."""
        with self._lock:
            if self._state.status == "running":
                return self._snapshot()
            symbols = [
                str(row["symbol"])
                for row in self.database.self_training_watchlist()
            ]
            if not symbols:
                self._state = SelfTrainingState(
                    status="completed",
                    message="Add at least one stock to the watchlist.",
                    finished_at=utc_now_iso(),
                )
                return self._snapshot()
            self._state = SelfTrainingState(
                status="running",
                total=len(symbols),
                started_at=utc_now_iso(),
                message="Running true-label learning cycles.",
            )
            self._job_thread = threading.Thread(
                target=self._run,
                args=(tuple(symbols), force),
                name="self-training-job",
                daemon=True,
            )
            self._job_thread.start()
            return self._snapshot()

    def status(self) -> SelfTrainingRunStatus:
        """Return the current background job status."""
        with self._lock:
            return self._snapshot()

    def dashboard(self) -> SelfTrainingDashboard:
        """Build watchlist, forward metrics, and audit history."""
        cycles = self.database.self_training_cycle_history(50)
        latest_cycle = {}
        for cycle in cycles:
            latest_cycle.setdefault(cycle.symbol, cycle)

        stocks: list[SelfTrainingStock] = []
        for row in self.database.self_training_watchlist():
            symbol = str(row["symbol"])
            cycle = latest_cycle.get(symbol)
            stocks.append(
                SelfTrainingStock(
                    symbol=symbol,
                    enabled=bool(row["enabled"]),
                    created_at=row["created_at"],
                    last_checked_at=row["last_checked_at"],
                    last_candle_date=row["last_candle_date"],
                    last_cycle_status=row["last_cycle_status"],
                    last_error=row["last_error"],
                    model_current=self.service.trainer.is_artifact_current(
                        symbol
                    ),
                    new_labeled_rows=(
                        cycle.new_labeled_rows if cycle else None
                    ),
                    metrics=self.database.self_training_metrics(symbol),
                )
            )

        state = self.status()
        return SelfTrainingDashboard(
            interval_seconds=SETTINGS.self_training_interval_seconds,
            minimum_new_rows=SETTINGS.self_training_min_new_rows,
            maximum_stocks=SETTINGS.self_training_max_stocks,
            manager_status=state.status,
            manager_message=state.message,
            current_symbol=state.current_symbol,
            aggregate=self.database.self_training_metrics(),
            stocks=stocks,
            recent_cycles=cycles,
            recent_predictions=(
                self.database.self_training_prediction_history(100)
            ),
            note=(
                "The scheduler scores the previous raw forecast, retrains "
                "only from completed-candle truth after enough new labels "
                "accumulate, and then records the next forecast."
            ),
            disclaimer=DISCLAIMER,
        )

    def _scheduler_loop(self) -> None:
        """Run selected stocks periodically while the local server is open."""
        interval = max(60, SETTINGS.self_training_interval_seconds)
        while not self._stop_event.wait(interval):
            try:
                self.start(force=False)
            except Exception:
                LOGGER.exception("Scheduled self-training start failed")

    def _run(self, symbols: tuple[str, ...], force: bool) -> None:
        """Process selected symbols sequentially to limit laptop load."""
        for symbol in symbols:
            with self._lock:
                self._state.current_symbol = symbol
                self._state.message = f"Checking {symbol}."
            try:
                result = self.service.self_training_cycle(
                    symbol,
                    force=force,
                )
                with self._lock:
                    self._state.succeeded += 1
                    self._state.message = str(result["message"])
            except Exception as exc:
                LOGGER.exception("Self-training failed for %s", symbol)
                message = str(exc)
                started_at = utc_now_iso()
                self.database.add_self_training_cycle(
                    symbol,
                    started_at,
                    "FAILED",
                    "FAILED",
                    0,
                    0,
                    None,
                    None,
                    None,
                    message,
                )
                self.database.update_self_training_watchlist(
                    symbol,
                    None,
                    "FAILED",
                    message,
                )
                with self._lock:
                    self._state.failed += 1
                    self._state.errors.append(f"{symbol}: {message}")
                    self._state.errors = self._state.errors[-20:]
            finally:
                with self._lock:
                    self._state.processed += 1

        with self._lock:
            self._state.status = "completed"
            self._state.current_symbol = None
            self._state.finished_at = utc_now_iso()
            self._state.message = (
                "Self-training pass completed: "
                f"{self._state.succeeded} succeeded, "
                f"{self._state.failed} failed."
            )

    def _snapshot(self) -> SelfTrainingRunStatus:
        """Convert mutable state to an API response."""
        state = self._state
        return SelfTrainingRunStatus(
            status=state.status,
            total=state.total,
            processed=state.processed,
            succeeded=state.succeeded,
            failed=state.failed,
            current_symbol=state.current_symbol,
            started_at=state.started_at,
            finished_at=state.finished_at,
            message=state.message,
            errors=list(state.errors),
        )
