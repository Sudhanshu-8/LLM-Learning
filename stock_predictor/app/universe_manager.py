"""Background preparation of model artifacts for scanner universes."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

from app.config import SCANNER_UNIVERSES
from app.models import UniversePreparationStatus
from app.predictor import StockPredictionService
from app.utils import utc_now_iso


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class PreparationState:
    """Mutable state protected by the manager lock."""

    status: str = "idle"
    universe: str = "nifty50"
    universe_label: str = "NIFTY 50"
    total: int = 50
    processed: int = 0
    trained: int = 0
    skipped: int = 0
    failed: int = 0
    current_symbol: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    errors: list[str] = field(default_factory=list)
    message: str = "Preparation has not started."


class UniversePreparationManager:
    """Train missing universe models in one resumable background thread."""

    def __init__(self, service: StockPredictionService) -> None:
        self.service = service
        self._lock = threading.RLock()
        self._state = PreparationState()
        self._thread: threading.Thread | None = None

    def start(self, universe: str = "nifty50") -> UniversePreparationStatus:
        """Start a preparation job or return the active job status."""
        normalized = universe.strip().lower()
        if normalized not in SCANNER_UNIVERSES:
            raise ValueError(
                "Unsupported scanner universe. NIFTY 50 is currently enabled."
            )

        with self._lock:
            if self._state.status == "running":
                return self._snapshot()
            symbols = tuple(SCANNER_UNIVERSES[normalized])
            self._state = PreparationState(
                status="running",
                universe=normalized,
                universe_label="NIFTY 50",
                total=len(symbols),
                started_at=utc_now_iso(),
                message="Preparing NIFTY 50 models in the background.",
            )
            self._thread = threading.Thread(
                target=self._run,
                args=(symbols,),
                name=f"{normalized}-model-preparation",
                daemon=True,
            )
            self._thread.start()
            return self._snapshot()

    def status(self) -> UniversePreparationStatus:
        """Return a thread-safe status snapshot."""
        with self._lock:
            return self._snapshot()

    def _run(self, symbols: tuple[str, ...]) -> None:
        """Train missing artifacts sequentially and retain progress."""
        for symbol in symbols:
            with self._lock:
                self._state.current_symbol = symbol
                self._state.message = f"Checking {symbol}."

            if self.service.trainer.is_artifact_current(symbol):
                with self._lock:
                    self._state.skipped += 1
                    self._state.processed += 1
                continue

            try:
                with self._lock:
                    self._state.message = f"Training {symbol}."
                self.service.train(symbol)
                with self._lock:
                    self._state.trained += 1
            except Exception as exc:
                LOGGER.exception(
                    "Universe preparation failed for %s",
                    symbol,
                )
                with self._lock:
                    self._state.failed += 1
                    self._state.errors.append(f"{symbol}: {exc}")
                    self._state.errors = self._state.errors[-20:]
            finally:
                with self._lock:
                    self._state.processed += 1

        with self._lock:
            self._state.status = "completed"
            self._state.current_symbol = None
            self._state.finished_at = utc_now_iso()
            self._state.message = (
                "NIFTY 50 preparation completed. The scanner can now rank "
                "all successfully trained models."
            )

    def _snapshot(self) -> UniversePreparationStatus:
        """Convert mutable state into an immutable API response."""
        state = self._state
        progress = (
            round((state.processed / state.total) * 100, 2)
            if state.total
            else 0.0
        )
        return UniversePreparationStatus(
            status=state.status,
            universe=state.universe,
            universe_label=state.universe_label,
            total=state.total,
            processed=state.processed,
            trained=state.trained,
            skipped=state.skipped,
            failed=state.failed,
            progress=progress,
            current_symbol=state.current_symbol,
            started_at=state.started_at,
            finished_at=state.finished_at,
            errors=list(state.errors),
            message=state.message,
        )
