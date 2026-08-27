"""SQLite storage for candles and prediction history."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.config import SETTINGS
from app.models import (
    AdaptiveLearningPrediction,
    AdaptiveLearningRun,
    PaperTradingSummary,
    PredictionHistoryItem,
    SelfTrainingCycleItem,
    SelfTrainingMetrics,
    SelfTrainingPredictionItem,
)
from app.utils import utc_now_iso


@dataclass(frozen=True, slots=True)
class StoredPrediction:
    """Raw stored prediction record."""

    id: int
    symbol: str
    prediction: str
    confidence: float
    timestamp: str
    candle_date: str | None
    reference_close: float | None
    model_name: str | None
    model_version: str | None
    neutral_threshold: float | None
    candle_interval: str
    status: str


@dataclass(frozen=True, slots=True)
class StoredSelfTrainingPrediction:
    """Raw self-training forecast waiting for its actual candle."""

    id: int
    symbol: str
    model_prediction: str
    displayed_signal: str
    actionable: bool
    confidence: float
    candle_date: str
    reference_close: float
    model_name: str
    model_version: str
    neutral_threshold: float
    candle_interval: str
    status: str


class DatabaseManager:
    """Manage local SQLite data using short-lived connections."""

    def __init__(self, database_path: Path | str) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Open, configure, transact, and close a SQLite connection."""
        connection = sqlite3.connect(self.database_path, timeout=15)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA busy_timeout = 5000")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create the required tables and supporting indexes."""
        with self.connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS stocks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    date TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL
                );

                CREATE UNIQUE INDEX IF NOT EXISTS idx_stocks_symbol_date
                    ON stocks (symbol, date);

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    prediction TEXT NOT NULL
                        CHECK (prediction IN ('BUY', 'SELL')),
                    confidence REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    candle_date TEXT,
                    reference_close REAL,
                    model_name TEXT,
                    model_version TEXT,
                    neutral_threshold REAL,
                    candle_interval TEXT NOT NULL DEFAULT '15m',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    actual_direction TEXT,
                    actual_close REAL,
                    correct INTEGER,
                    settled_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_predictions_symbol_time
                    ON predictions (symbol, timestamp DESC);

                CREATE TABLE IF NOT EXISTS self_training_watchlist (
                    symbol TEXT PRIMARY KEY,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_checked_at TEXT,
                    last_candle_date TEXT,
                    last_cycle_status TEXT,
                    last_error TEXT
                );

                CREATE TABLE IF NOT EXISTS self_training_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    model_prediction TEXT NOT NULL
                        CHECK (
                            model_prediction IN (
                                'BUY', 'SELL', 'NO TRADE'
                            )
                        ),
                    displayed_signal TEXT NOT NULL,
                    actionable INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    candle_date TEXT NOT NULL,
                    reference_close REAL NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    neutral_threshold REAL NOT NULL,
                    candle_interval TEXT NOT NULL DEFAULT '15m',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    actual_direction TEXT,
                    actual_close REAL,
                    correct INTEGER,
                    settled_at TEXT
                );

                CREATE INDEX IF NOT EXISTS
                    idx_self_training_prediction_status
                ON self_training_predictions (symbol, status);

                CREATE TABLE IF NOT EXISTS self_training_cycles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    action TEXT NOT NULL,
                    new_labeled_rows INTEGER NOT NULL DEFAULT 0,
                    newly_settled INTEGER NOT NULL DEFAULT 0,
                    prediction TEXT,
                    confidence REAL,
                    model_version TEXT,
                    candle_interval TEXT NOT NULL DEFAULT '15m',
                    message TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_self_training_cycles_time
                    ON self_training_cycles (finished_at DESC);

                CREATE TABLE IF NOT EXISTS adaptive_learning_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    status TEXT NOT NULL,
                    candle_interval TEXT NOT NULL,
                    evaluation_days INTEGER NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    initial_training_rows INTEGER NOT NULL DEFAULT 0,
                    total_predictions INTEGER NOT NULL DEFAULT 0,
                    correct_predictions INTEGER NOT NULL DEFAULT 0,
                    accuracy REAL,
                    majority_baseline_accuracy REAL,
                    edge_over_baseline REAL,
                    model_path TEXT,
                    message TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS adaptive_learning_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    candle_date TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    actual TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    correct INTEGER,
                    FOREIGN KEY(run_id)
                        REFERENCES adaptive_learning_runs(id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_adaptive_runs_symbol
                    ON adaptive_learning_runs (symbol, id DESC);

                CREATE INDEX IF NOT EXISTS idx_adaptive_predictions_run
                    ON adaptive_learning_predictions (run_id, id);
                """
            )
            self._migrate_prediction_columns(connection)
            self._migrate_self_training_columns(connection)
            self._migrate_label_constraints(connection)
            self._migrate_adaptive_correct_nullable(connection)
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_adaptive_predictions_run
                    ON adaptive_learning_predictions (run_id, id)
                """
            )
            connection.execute(
                "DROP INDEX IF EXISTS idx_predictions_paper_trade"
            )
            connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS
                    idx_predictions_paper_trade
                ON predictions (
                    symbol, candle_date, model_name, model_version,
                    candle_interval
                )
                WHERE candle_date IS NOT NULL
                  AND model_name IS NOT NULL
                  AND model_version IS NOT NULL
                """
            )
            connection.execute(
                "DROP INDEX IF EXISTS idx_self_training_prediction"
            )
            connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS
                    idx_self_training_prediction
                ON self_training_predictions (
                    symbol, candle_date, model_version, candle_interval
                )
                """
            )

    @staticmethod
    def _migrate_adaptive_correct_nullable(
        connection: sqlite3.Connection,
    ) -> None:
        """Allow skipped adaptive NO TRADE rows to store NULL correctness."""
        row = connection.execute(
            """
            SELECT sql
            FROM sqlite_master
            WHERE type = 'table'
              AND name = 'adaptive_learning_predictions'
            """
        ).fetchone()
        sql = str(row["sql"] or "") if row else ""
        if "correct INTEGER NOT NULL" not in sql:
            return
        connection.executescript(
            """
            ALTER TABLE adaptive_learning_predictions
                RENAME TO adaptive_learning_predictions_old_correct;

            CREATE TABLE adaptive_learning_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                candle_date TEXT NOT NULL,
                prediction TEXT NOT NULL,
                actual TEXT NOT NULL,
                confidence REAL NOT NULL,
                correct INTEGER,
                FOREIGN KEY(run_id)
                    REFERENCES adaptive_learning_runs(id)
                    ON DELETE CASCADE
            );

            INSERT INTO adaptive_learning_predictions (
                id, run_id, candle_date, prediction, actual,
                confidence, correct
            )
            SELECT
                id, run_id, candle_date, prediction, actual,
                confidence, correct
            FROM adaptive_learning_predictions_old_correct;

            DROP TABLE adaptive_learning_predictions_old_correct;
            """
        )

    @staticmethod
    def _migrate_label_constraints(
        connection: sqlite3.Connection,
    ) -> None:
        """Rebuild old constrained tables for BUY/SELL/NO TRADE labels."""
        rows = connection.execute(
            """
            SELECT name, sql
            FROM sqlite_master
            WHERE type = 'table'
              AND name IN ('predictions', 'self_training_predictions')
            """
        ).fetchall()
        table_sql = {str(row["name"]): str(row["sql"] or "") for row in rows}
        if "'UP', 'DOWN'" in table_sql.get("predictions", ""):
            connection.executescript(
                """
                ALTER TABLE predictions RENAME TO predictions_old_labels;

                CREATE TABLE predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    prediction TEXT NOT NULL
                        CHECK (prediction IN ('BUY', 'SELL')),
                    confidence REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    candle_date TEXT,
                    reference_close REAL,
                    model_name TEXT,
                    model_version TEXT,
                    neutral_threshold REAL,
                    candle_interval TEXT NOT NULL DEFAULT '15m',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    actual_direction TEXT,
                    actual_close REAL,
                    correct INTEGER,
                    settled_at TEXT
                );

                INSERT INTO predictions (
                    id, symbol, prediction, confidence, timestamp,
                    candle_date, reference_close, model_name, model_version,
                    neutral_threshold, candle_interval, status,
                    actual_direction, actual_close, correct, settled_at
                )
                SELECT
                    id,
                    symbol,
                    CASE prediction
                        WHEN 'UP' THEN 'BUY'
                        WHEN 'DOWN' THEN 'SELL'
                        ELSE prediction
                    END,
                    confidence,
                    timestamp,
                    candle_date,
                    reference_close,
                    model_name,
                    model_version,
                    neutral_threshold,
                    candle_interval,
                    status,
                    CASE actual_direction
                        WHEN 'UP' THEN 'BUY'
                        WHEN 'DOWN' THEN 'SELL'
                        WHEN 'NEUTRAL' THEN 'NO TRADE'
                        ELSE actual_direction
                    END,
                    actual_close,
                    correct,
                    settled_at
                FROM predictions_old_labels
                WHERE prediction IN ('UP', 'DOWN');

                DROP TABLE predictions_old_labels;
                """
            )
        if "'UP', 'DOWN', 'NEUTRAL'" in table_sql.get(
            "self_training_predictions",
            "",
        ):
            connection.executescript(
                """
                ALTER TABLE self_training_predictions
                    RENAME TO self_training_predictions_old_labels;

                CREATE TABLE self_training_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    model_prediction TEXT NOT NULL
                        CHECK (
                            model_prediction IN (
                                'BUY', 'SELL', 'NO TRADE'
                            )
                        ),
                    displayed_signal TEXT NOT NULL,
                    actionable INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    candle_date TEXT NOT NULL,
                    reference_close REAL NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    neutral_threshold REAL NOT NULL,
                    candle_interval TEXT NOT NULL DEFAULT '15m',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    actual_direction TEXT,
                    actual_close REAL,
                    correct INTEGER,
                    settled_at TEXT
                );

                INSERT INTO self_training_predictions (
                    id, symbol, model_prediction, displayed_signal,
                    actionable, confidence, timestamp, candle_date,
                    reference_close, model_name, model_version,
                    neutral_threshold, candle_interval, status,
                    actual_direction, actual_close, correct, settled_at
                )
                SELECT
                    id,
                    symbol,
                    CASE model_prediction
                        WHEN 'UP' THEN 'BUY'
                        WHEN 'DOWN' THEN 'SELL'
                        WHEN 'NEUTRAL' THEN 'NO TRADE'
                        ELSE model_prediction
                    END,
                    CASE displayed_signal
                        WHEN 'UP' THEN 'BUY'
                        WHEN 'DOWN' THEN 'SELL'
                        WHEN 'NEUTRAL' THEN 'NO TRADE'
                        ELSE displayed_signal
                    END,
                    actionable,
                    confidence,
                    timestamp,
                    candle_date,
                    reference_close,
                    model_name,
                    model_version,
                    neutral_threshold,
                    candle_interval,
                    status,
                    CASE actual_direction
                        WHEN 'UP' THEN 'BUY'
                        WHEN 'DOWN' THEN 'SELL'
                        WHEN 'NEUTRAL' THEN 'NO TRADE'
                        ELSE actual_direction
                    END,
                    actual_close,
                    correct,
                    settled_at
                FROM self_training_predictions_old_labels;

                DROP TABLE self_training_predictions_old_labels;
                """
            )

    @staticmethod
    def _migrate_prediction_columns(
        connection: sqlite3.Connection,
    ) -> None:
        """Add paper-trading columns without discarding existing history."""
        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(predictions)"
            ).fetchall()
        }
        migrations = {
            "candle_date": "TEXT",
            "reference_close": "REAL",
            "model_name": "TEXT",
            "model_version": "TEXT",
            "neutral_threshold": "REAL",
            "candle_interval": "TEXT NOT NULL DEFAULT '1d'",
            "status": "TEXT NOT NULL DEFAULT 'LEGACY'",
            "actual_direction": "TEXT",
            "actual_close": "REAL",
            "correct": "INTEGER",
            "settled_at": "TEXT",
        }
        for name, definition in migrations.items():
            if name not in columns:
                connection.execute(
                    f"ALTER TABLE predictions ADD COLUMN {name} {definition}"
                )

    @staticmethod
    def _migrate_self_training_columns(
        connection: sqlite3.Connection,
    ) -> None:
        """Tag existing self-training records with their candle horizon."""
        prediction_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(self_training_predictions)"
            ).fetchall()
        }
        if "candle_interval" not in prediction_columns:
            connection.execute(
                """
                ALTER TABLE self_training_predictions
                ADD COLUMN candle_interval TEXT NOT NULL DEFAULT '1d'
                """
            )
        cycle_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(self_training_cycles)"
            ).fetchall()
        }
        if "candle_interval" not in cycle_columns:
            connection.execute(
                """
                ALTER TABLE self_training_cycles
                ADD COLUMN candle_interval TEXT NOT NULL DEFAULT '1d'
                """
            )

    def upsert_stocks(self, symbol: str, frame: pd.DataFrame) -> int:
        """Insert or update normalized OHLCV candles."""
        rows = [
            (
                symbol,
                index.isoformat(),
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
                float(row["volume"]),
            )
            for index, row in frame.iterrows()
        ]
        if not rows:
            return 0

        with self.connection() as connection:
            connection.executemany(
                """
                INSERT INTO stocks (
                    symbol, date, open, high, low, close, volume
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, date) DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    volume = excluded.volume
                """,
                rows,
            )
        return len(rows)

    def add_prediction(
        self,
        symbol: str,
        prediction: str,
        confidence: float,
        candle_date: str,
        reference_close: float,
        model_name: str,
        model_version: str,
        neutral_threshold: float,
        candle_interval: str = SETTINGS.default_interval,
    ) -> int:
        """Persist one paper trade per symbol, candle, and model."""
        with self.connection() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO predictions (
                    symbol, prediction, confidence, timestamp,
                    candle_date, reference_close, model_name,
                    model_version, neutral_threshold, candle_interval, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')
                """,
                (
                    symbol,
                    prediction,
                    confidence,
                    utc_now_iso(),
                    candle_date,
                    reference_close,
                    model_name,
                    model_version,
                    neutral_threshold,
                    candle_interval,
                ),
            )
            if cursor.rowcount:
                return int(cursor.lastrowid)
            existing = connection.execute(
                """
                SELECT id
                FROM predictions
                WHERE symbol = ?
                  AND candle_date = ?
                  AND model_name = ?
                  AND model_version = ?
                  AND candle_interval = ?
                """,
                (
                    symbol,
                    candle_date,
                    model_name,
                    model_version,
                    candle_interval,
                ),
            ).fetchone()
            if existing is None:
                raise RuntimeError("Could not persist or find paper trade.")
            return int(existing["id"])

    def pending_predictions(self, symbol: str) -> list[StoredPrediction]:
        """Return paper trades waiting for their next completed candle."""
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    id, symbol, prediction, confidence, timestamp,
                    candle_date, reference_close, model_name,
                    model_version, neutral_threshold, candle_interval, status
                FROM predictions
                WHERE symbol = ?
                  AND status = 'PENDING'
                  AND candle_interval = ?
                ORDER BY id
                """,
                (symbol, SETTINGS.default_interval),
            ).fetchall()
        return [StoredPrediction(**dict(row)) for row in rows]

    def settle_prediction(
        self,
        prediction_id: int,
        actual_direction: str,
        actual_close: float,
        correct: bool,
    ) -> None:
        """Mark one pending prediction as settled."""
        with self.connection() as connection:
            connection.execute(
                """
                UPDATE predictions
                SET status = 'SETTLED',
                    actual_direction = ?,
                    actual_close = ?,
                    correct = ?,
                    settled_at = ?
                WHERE id = ? AND status = 'PENDING'
                """,
                (
                    actual_direction,
                    actual_close,
                    int(correct),
                    utc_now_iso(),
                    prediction_id,
                ),
            )

    def prediction_history(
        self,
        symbol: str,
        limit: int = 100,
        candle_interval: str | None = None,
    ) -> list[PredictionHistoryItem]:
        """Return recent predictions for a symbol."""
        interval_clause = (
            "AND candle_interval = ?" if candle_interval else ""
        )
        parameters: tuple[object, ...] = (symbol,)
        if candle_interval:
            parameters += (candle_interval,)
        parameters += (limit,)
        with self.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT
                    id, symbol, prediction, confidence, timestamp,
                    candle_date, reference_close, model_name, status,
                    actual_direction, actual_close, correct, settled_at,
                    model_version, neutral_threshold
                FROM predictions
                WHERE symbol = ?
                {interval_clause}
                ORDER BY id DESC
                LIMIT ?
                """,
                parameters,
            ).fetchall()
        return [PredictionHistoryItem(**dict(row)) for row in rows]

    def paper_trading_summary(
        self,
        symbol: str,
        limit: int = 50,
    ) -> PaperTradingSummary:
        """Summarize scored paper trades and return recent records."""
        with self.connection() as connection:
            aggregate = connection.execute(
                """
                SELECT
                    COUNT(*) AS total_records,
                    SUM(CASE WHEN status = 'PENDING' THEN 1 ELSE 0 END)
                        AS pending,
                    SUM(CASE WHEN status = 'SETTLED' THEN 1 ELSE 0 END)
                        AS settled,
                    SUM(
                        CASE
                            WHEN status = 'SETTLED' AND correct = 1 THEN 1
                            ELSE 0
                        END
                    ) AS correct,
                    AVG(
                        CASE
                            WHEN status = 'SETTLED' THEN confidence
                            ELSE NULL
                        END
                    ) AS average_confidence
                FROM predictions
                WHERE symbol = ?
                  AND status != 'LEGACY'
                  AND candle_interval = ?
                """,
                (symbol, SETTINGS.default_interval),
            ).fetchone()

        settled = int(aggregate["settled"] or 0)
        correct = int(aggregate["correct"] or 0)
        average_confidence = aggregate["average_confidence"]
        return PaperTradingSummary(
            symbol=symbol,
            total_records=int(aggregate["total_records"] or 0),
            pending=int(aggregate["pending"] or 0),
            settled=settled,
            correct=correct,
            incorrect=settled - correct,
            win_rate=(
                round((correct / settled) * 100, 2)
                if settled
                else None
            ),
            average_confidence=(
                round(float(average_confidence), 2)
                if average_confidence is not None
                else None
            ),
            recent=self.prediction_history(
                symbol,
                limit,
                SETTINGS.default_interval,
            ),
            disclaimer=(
                "Paper-trade results measure the 4-candle signal only. "
                "They do not include fees, slippage, or investable returns."
            ),
        )

    def replace_self_training_watchlist(
        self,
        symbols: list[str],
    ) -> None:
        """Replace the enabled self-training watchlist atomically."""
        now = utc_now_iso()
        selected = set(symbols)
        with self.connection() as connection:
            if selected:
                placeholders = ", ".join("?" for _ in selected)
                connection.execute(
                    f"""
                    UPDATE self_training_watchlist
                    SET enabled = 0, updated_at = ?
                    WHERE symbol NOT IN ({placeholders})
                    """,
                    (now, *sorted(selected)),
                )
            else:
                connection.execute(
                    """
                    UPDATE self_training_watchlist
                    SET enabled = 0, updated_at = ?
                    """,
                    (now,),
                )
            connection.executemany(
                """
                INSERT INTO self_training_watchlist (
                    symbol, enabled, created_at, updated_at
                )
                VALUES (?, 1, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    enabled = 1,
                    updated_at = excluded.updated_at,
                    last_error = NULL
                """,
                [(symbol, now, now) for symbol in sorted(selected)],
            )

    def self_training_watchlist(self) -> list[dict[str, object]]:
        """Return enabled watchlist rows."""
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    symbol, enabled, created_at, updated_at,
                    last_checked_at, last_candle_date,
                    last_cycle_status, last_error
                FROM self_training_watchlist
                WHERE enabled = 1
                ORDER BY symbol
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def update_self_training_watchlist(
        self,
        symbol: str,
        candle_date: str | None,
        status: str,
        error: str | None = None,
    ) -> None:
        """Save the latest automated-cycle state for one symbol."""
        with self.connection() as connection:
            connection.execute(
                """
                UPDATE self_training_watchlist
                SET last_checked_at = ?,
                    last_candle_date = COALESCE(?, last_candle_date),
                    last_cycle_status = ?,
                    last_error = ?,
                    updated_at = ?
                WHERE symbol = ?
                """,
                (
                    utc_now_iso(),
                    candle_date,
                    status,
                    error,
                    utc_now_iso(),
                    symbol,
                ),
            )

    def add_self_training_prediction(
        self,
        symbol: str,
        model_prediction: str,
        displayed_signal: str,
        actionable: bool,
        confidence: float,
        candle_date: str,
        reference_close: float,
        model_name: str,
        model_version: str,
        neutral_threshold: float,
        candle_interval: str = SETTINGS.default_interval,
    ) -> tuple[int, bool]:
        """Persist every raw forecast, including NO TRADE and NO SIGNAL."""
        with self.connection() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO self_training_predictions (
                    symbol, model_prediction, displayed_signal, actionable,
                    confidence, timestamp, candle_date, reference_close,
                    model_name, model_version, neutral_threshold,
                    candle_interval, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')
                """,
                (
                    symbol,
                    model_prediction,
                    displayed_signal,
                    int(actionable),
                    confidence,
                    utc_now_iso(),
                    candle_date,
                    reference_close,
                    model_name,
                    model_version,
                    neutral_threshold,
                    candle_interval,
                ),
            )
            if cursor.rowcount:
                return int(cursor.lastrowid), True
            existing = connection.execute(
                """
                SELECT id
                FROM self_training_predictions
                WHERE symbol = ?
                  AND candle_date = ?
                  AND model_version = ?
                  AND candle_interval = ?
                """,
                (symbol, candle_date, model_version, candle_interval),
            ).fetchone()
            if existing is None:
                raise RuntimeError("Could not persist raw model forecast.")
            return int(existing["id"]), False

    def pending_self_training_predictions(
        self,
        symbol: str,
    ) -> list[StoredSelfTrainingPrediction]:
        """Return raw forecasts waiting for the next completed candle."""
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    id, symbol, model_prediction, displayed_signal,
                    actionable, confidence, candle_date, reference_close,
                    model_name, model_version, neutral_threshold,
                    candle_interval, status
                FROM self_training_predictions
                WHERE symbol = ?
                  AND status = 'PENDING'
                  AND candle_interval = ?
                ORDER BY id
                """,
                (symbol, SETTINGS.default_interval),
            ).fetchall()
        return [
            StoredSelfTrainingPrediction(
                **{
                    **dict(row),
                    "actionable": bool(row["actionable"]),
                }
            )
            for row in rows
        ]

    def settle_self_training_prediction(
        self,
        prediction_id: int,
        actual_direction: str,
        actual_close: float,
        correct: bool,
    ) -> None:
        """Settle one raw forecast against its next completed candle."""
        with self.connection() as connection:
            connection.execute(
                """
                UPDATE self_training_predictions
                SET status = 'SETTLED',
                    actual_direction = ?,
                    actual_close = ?,
                    correct = ?,
                    settled_at = ?
                WHERE id = ? AND status = 'PENDING'
                """,
                (
                    actual_direction,
                    actual_close,
                    int(correct),
                    utc_now_iso(),
                    prediction_id,
                ),
            )

    def self_training_metrics(
        self,
        symbol: str | None = None,
    ) -> SelfTrainingMetrics:
        """Calculate honest forward accuracy for raw model forecasts."""
        clauses = ["candle_interval = ?"]
        parameters: tuple[object, ...] = (SETTINGS.default_interval,)
        if symbol:
            clauses.append("symbol = ?")
            parameters += (symbol,)
        where = "WHERE " + " AND ".join(clauses)
        with self.connection() as connection:
            row = connection.execute(
                f"""
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'PENDING' THEN 1 ELSE 0 END)
                        AS pending,
                    SUM(CASE WHEN status = 'SETTLED' THEN 1 ELSE 0 END)
                        AS settled,
                    SUM(
                        CASE
                            WHEN status = 'SETTLED' AND correct = 1 THEN 1
                            ELSE 0
                        END
                    ) AS correct,
                    SUM(
                        CASE
                            WHEN status = 'SETTLED' AND actionable = 1 THEN 1
                            ELSE 0
                        END
                    ) AS actionable_settled,
                    SUM(
                        CASE
                            WHEN status = 'SETTLED'
                             AND actionable = 1
                             AND correct = 1
                            THEN 1 ELSE 0
                        END
                    ) AS actionable_correct
                    ,
                    SUM(
                        CASE
                            WHEN status = 'SETTLED'
                             AND actual_direction = 'BUY'
                            THEN 1 ELSE 0
                        END
                    ) AS actual_up,
                    SUM(
                        CASE
                            WHEN status = 'SETTLED'
                             AND actual_direction = 'SELL'
                            THEN 1 ELSE 0
                        END
                    ) AS actual_down,
                    SUM(
                        CASE
                            WHEN status = 'SETTLED'
                             AND actual_direction = 'NO TRADE'
                            THEN 1 ELSE 0
                        END
                    ) AS actual_neutral
                FROM self_training_predictions
                {where}
                """,
                parameters,
            ).fetchone()

        settled = int(row["settled"] or 0)
        correct = int(row["correct"] or 0)
        actionable_settled = int(row["actionable_settled"] or 0)
        actionable_correct = int(row["actionable_correct"] or 0)
        accuracy = round(correct / settled * 100, 2) if settled else None
        majority_count = max(
            int(row["actual_up"] or 0),
            int(row["actual_down"] or 0),
            int(row["actual_neutral"] or 0),
        )
        baseline = (
            round(majority_count / settled * 100, 2)
            if settled
            else None
        )
        edge = (
            round(accuracy - baseline, 2)
            if accuracy is not None and baseline is not None
            else None
        )
        if settled < SETTINGS.minimum_paper_trades:
            judgement = "INSUFFICIENT EVIDENCE"
        elif edge is not None and edge >= SETTINGS.minimum_quality_edge:
            judgement = "PROMISING"
        else:
            judgement = "BELOW BASELINE"
        return SelfTrainingMetrics(
            total=int(row["total"] or 0),
            pending=int(row["pending"] or 0),
            settled=settled,
            correct=correct,
            incorrect=settled - correct,
            accuracy=accuracy,
            actionable_settled=actionable_settled,
            actionable_correct=actionable_correct,
            actionable_accuracy=(
                round(
                    actionable_correct / actionable_settled * 100,
                    2,
                )
                if actionable_settled
                else None
            ),
            majority_baseline_accuracy=baseline,
            edge_over_baseline=edge,
            judgement=judgement,
        )

    def self_training_prediction_history(
        self,
        limit: int = 100,
    ) -> list[SelfTrainingPredictionItem]:
        """Return recent raw forecasts across the watchlist."""
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    id, symbol, model_prediction, displayed_signal,
                    actionable, confidence, candle_date, model_name,
                    model_version, status, actual_direction, correct,
                    settled_at
                FROM self_training_predictions
                WHERE candle_interval = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (SETTINGS.default_interval, limit),
            ).fetchall()
        return [
            SelfTrainingPredictionItem(
                **{
                    **dict(row),
                    "actionable": bool(row["actionable"]),
                    "correct": (
                        bool(row["correct"])
                        if row["correct"] is not None
                        else None
                    ),
                }
            )
            for row in rows
        ]

    def add_self_training_cycle(
        self,
        symbol: str,
        started_at: str,
        status: str,
        action: str,
        new_labeled_rows: int,
        newly_settled: int,
        prediction: str | None,
        confidence: float | None,
        model_version: str | None,
        message: str,
        candle_interval: str = SETTINGS.default_interval,
    ) -> int:
        """Persist an auditable automated-learning cycle."""
        with self.connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO self_training_cycles (
                    symbol, started_at, finished_at, status, action,
                    new_labeled_rows, newly_settled, prediction,
                    confidence, model_version, candle_interval, message
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol,
                    started_at,
                    utc_now_iso(),
                    status,
                    action,
                    new_labeled_rows,
                    newly_settled,
                    prediction,
                    confidence,
                    model_version,
                    candle_interval,
                    message,
                ),
            )
            return int(cursor.lastrowid)

    def self_training_cycle_history(
        self,
        limit: int = 50,
    ) -> list[SelfTrainingCycleItem]:
        """Return recent automated-learning audit records."""
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    id, symbol, started_at, finished_at, status, action,
                    new_labeled_rows, newly_settled, prediction,
                    confidence, model_version, message
                FROM self_training_cycles
                WHERE candle_interval = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (SETTINGS.default_interval, limit),
            ).fetchall()
        return [SelfTrainingCycleItem(**dict(row)) for row in rows]

    def create_adaptive_learning_run(
        self,
        symbol: str,
        evaluation_days: int,
    ) -> int:
        """Create a running one-month adaptive-learning record."""
        with self.connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO adaptive_learning_runs (
                    symbol, status, candle_interval, evaluation_days,
                    started_at, message
                )
                VALUES (?, 'RUNNING', ?, ?, ?, ?)
                """,
                (
                    symbol,
                    SETTINGS.default_interval,
                    evaluation_days,
                    utc_now_iso(),
                    "Preparing 15-minute walk-forward learning.",
                ),
            )
            return int(cursor.lastrowid)

    def complete_adaptive_learning_run(
        self,
        run_id: int,
        initial_training_rows: int,
        total_predictions: int,
        correct_predictions: int,
        accuracy: float | None,
        majority_baseline_accuracy: float | None,
        edge_over_baseline: float | None,
        model_path: str,
        message: str,
        predictions: list[dict[str, object]],
    ) -> None:
        """Persist final metrics and prediction rows atomically."""
        with self.connection() as connection:
            connection.executemany(
                """
                INSERT INTO adaptive_learning_predictions (
                    run_id, candle_date, prediction, actual,
                    confidence, correct
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        row["candle_date"],
                        row["prediction"],
                        row["actual"],
                        row["confidence"],
                        (
                            None
                            if row["correct"] is None
                            else int(bool(row["correct"]))
                        ),
                    )
                    for row in predictions
                ],
            )
            connection.execute(
                """
                UPDATE adaptive_learning_runs
                SET status = 'COMPLETED',
                    finished_at = ?,
                    initial_training_rows = ?,
                    total_predictions = ?,
                    correct_predictions = ?,
                    accuracy = ?,
                    majority_baseline_accuracy = ?,
                    edge_over_baseline = ?,
                    model_path = ?,
                    message = ?
                WHERE id = ?
                """,
                (
                    utc_now_iso(),
                    initial_training_rows,
                    total_predictions,
                    correct_predictions,
                    accuracy,
                    majority_baseline_accuracy,
                    edge_over_baseline,
                    model_path,
                    message,
                    run_id,
                ),
            )

    def fail_adaptive_learning_run(
        self,
        run_id: int,
        message: str,
    ) -> None:
        """Mark a background adaptive-learning run as failed."""
        with self.connection() as connection:
            connection.execute(
                """
                UPDATE adaptive_learning_runs
                SET status = 'FAILED',
                    finished_at = ?,
                    message = ?
                WHERE id = ?
                """,
                (utc_now_iso(), message, run_id),
            )

    def latest_adaptive_learning_run(
        self,
        symbol: str,
        prediction_limit: int = 50,
    ) -> AdaptiveLearningRun | None:
        """Return the newest persisted replay for one stock."""
        with self.connection() as connection:
            run = connection.execute(
                """
                SELECT *
                FROM adaptive_learning_runs
                WHERE symbol = ? AND candle_interval = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (symbol, SETTINGS.default_interval),
            ).fetchone()
            if run is None:
                return None
            prediction_rows = connection.execute(
                """
                SELECT
                    candle_date, prediction, actual, confidence, correct
                FROM adaptive_learning_predictions
                WHERE run_id = ?
                ORDER BY
                    CASE
                        WHEN prediction = 'NO TRADE' THEN 1
                        ELSE 0
                    END,
                    id DESC
                LIMIT ?
                """,
                (run["id"], prediction_limit),
            ).fetchall()
            prediction_counts = connection.execute(
                """
                SELECT
                    COUNT(*) AS row_count,
                    SUM(CASE WHEN correct IS NULL THEN 1 ELSE 0 END)
                        AS skipped_count
                FROM adaptive_learning_predictions
                WHERE run_id = ?
                """,
                (run["id"],),
            ).fetchone()

        total = int(run["total_predictions"] or 0)
        correct = int(run["correct_predictions"] or 0)
        message = str(run["message"])
        row_count = int(prediction_counts["row_count"] or 0)
        skipped_count = int(prediction_counts["skipped_count"] or 0)
        if row_count and skipped_count:
            scored_count = row_count - skipped_count
            accuracy = run["accuracy"]
            edge = run["edge_over_baseline"]
            accuracy_text = (
                f"{float(accuracy):.2f}% actionable accuracy"
                if accuracy is not None
                else "no actionable BUY/SELL predictions"
            )
            edge_text = (
                f" ({float(edge):+.2f}% vs baseline)"
                if edge is not None
                else ""
            )
            message = (
                f"Replayed {row_count} recent candles; scored "
                f"{scored_count} BUY/SELL attempts with {accuracy_text}"
                f"{edge_text}; skipped {skipped_count} NO TRADE rows."
            )
        return AdaptiveLearningRun(
            id=int(run["id"]),
            symbol=str(run["symbol"]),
            status=str(run["status"]),
            candle_interval=str(run["candle_interval"]),
            evaluation_days=int(run["evaluation_days"]),
            started_at=run["started_at"],
            finished_at=run["finished_at"],
            initial_training_rows=int(run["initial_training_rows"] or 0),
            total_predictions=total,
            correct_predictions=correct,
            incorrect_predictions=total - correct,
            accuracy=run["accuracy"],
            majority_baseline_accuracy=run[
                "majority_baseline_accuracy"
            ],
            edge_over_baseline=run["edge_over_baseline"],
            model_path=run["model_path"],
            message=message,
            recent_predictions=[
                AdaptiveLearningPrediction(
                    candle_date=row["candle_date"],
                    prediction=str(row["prediction"]),
                    actual=str(row["actual"]),
                    confidence=float(row["confidence"]),
                    correct=(
                        None
                        if row["correct"] is None
                        else bool(row["correct"])
                    ),
                )
                for row in prediction_rows
            ],
        )
