"""Central configuration for the stock prediction system."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable application settings."""

    app_name: str = "NSE Signal Lab"
    version: str = "5.0.0"
    model_schema_version: int = 5
    database_path: Path = Path(
        os.getenv(
            "STOCK_DATABASE_PATH",
            str(ROOT_DIR / "data" / "stocks.db"),
        )
    )
    model_directory: Path = Path(
        os.getenv(
            "STOCK_MODEL_DIRECTORY",
            str(ROOT_DIR / "models"),
        )
    )
    log_path: Path = Path(
        os.getenv(
            "STOCK_LOG_PATH",
            str(ROOT_DIR / "data" / "app.log"),
        )
    )
    default_period: str = os.getenv("STOCK_DATA_PERIOD", "60d")
    default_interval: str = os.getenv("STOCK_DATA_INTERVAL", "15m")
    test_fraction: float = _env_float("STOCK_TEST_FRACTION", 0.2)
    walk_forward_splits: int = _env_int("STOCK_WALK_FORWARD_SPLITS", 5)
    minimum_training_rows: int = _env_int("STOCK_MINIMUM_ROWS", 250)
    random_state: int = _env_int("STOCK_RANDOM_STATE", 42)
    incremental_estimators: int = _env_int(
        "STOCK_INCREMENTAL_ESTIMATORS",
        100,
    )
    quote_cache_seconds: int = _env_int("STOCK_QUOTE_CACHE_SECONDS", 10)
    quote_refresh_seconds: int = _env_int(
        "STOCK_QUOTE_REFRESH_SECONDS",
        15,
    )
    news_cache_seconds: int = _env_int(
        "STOCK_NEWS_CACHE_SECONDS",
        300,
    )
    scanner_workers: int = _env_int("STOCK_SCANNER_WORKERS", 4)
    prediction_horizon_candles: int = _env_int(
        "STOCK_PREDICTION_HORIZON_CANDLES",
        4,
    )
    neutral_return_threshold: float = _env_float(
        "STOCK_NEUTRAL_THRESHOLD",
        0.0045,
    )
    minimum_signal_confidence: float = _env_float(
        "STOCK_MIN_SIGNAL_CONFIDENCE",
        70.0,
    )
    minimum_quality_edge: float = _env_float(
        "STOCK_MIN_QUALITY_EDGE",
        1.0,
    )
    minimum_paper_trades: int = _env_int(
        "STOCK_MIN_PAPER_TRADES",
        20,
    )
    calibration_fraction: float = _env_float(
        "STOCK_CALIBRATION_FRACTION",
        0.2,
    )
    calibration_bins: int = _env_int("STOCK_CALIBRATION_BINS", 10)
    self_training_interval_seconds: int = _env_int(
        "STOCK_SELF_TRAIN_INTERVAL_SECONDS",
        300,
    )
    self_training_min_new_rows: int = _env_int(
        "STOCK_SELF_TRAIN_MIN_NEW_ROWS",
        4,
    )
    self_training_max_stocks: int = _env_int(
        "STOCK_SELF_TRAIN_MAX_STOCKS",
        10,
    )
    adaptive_evaluation_days: int = _env_int(
        "STOCK_ADAPTIVE_EVALUATION_DAYS",
        30,
    )

    def prepare_directories(self) -> None:
        """Create local directories required at runtime."""
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_directory.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)


DEFAULT_SYMBOLS = (
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "SBIN.NS",
)

NSE_STOCK_CATALOG = (
    ("ADANIENT.NS", "Adani Enterprises"),
    ("ADANIPORTS.NS", "Adani Ports"),
    ("APOLLOHOSP.NS", "Apollo Hospitals"),
    ("ASIANPAINT.NS", "Asian Paints"),
    ("AXISBANK.NS", "Axis Bank"),
    ("BAJAJ-AUTO.NS", "Bajaj Auto"),
    ("BAJFINANCE.NS", "Bajaj Finance"),
    ("BAJAJFINSV.NS", "Bajaj Finserv"),
    ("BEL.NS", "Bharat Electronics"),
    ("BHARTIARTL.NS", "Bharti Airtel"),
    ("BPCL.NS", "Bharat Petroleum"),
    ("BRITANNIA.NS", "Britannia Industries"),
    ("CIPLA.NS", "Cipla"),
    ("COALINDIA.NS", "Coal India"),
    ("DIVISLAB.NS", "Divi's Laboratories"),
    ("DRREDDY.NS", "Dr. Reddy's Laboratories"),
    ("EICHERMOT.NS", "Eicher Motors"),
    ("ETERNAL.NS", "Eternal"),
    ("GRASIM.NS", "Grasim Industries"),
    ("HCLTECH.NS", "HCL Technologies"),
    ("HDFCBANK.NS", "HDFC Bank"),
    ("HDFCLIFE.NS", "HDFC Life"),
    ("HEROMOTOCO.NS", "Hero MotoCorp"),
    ("HINDALCO.NS", "Hindalco Industries"),
    ("HINDUNILVR.NS", "Hindustan Unilever"),
    ("ICICIBANK.NS", "ICICI Bank"),
    ("INDUSINDBK.NS", "IndusInd Bank"),
    ("INFY.NS", "Infosys"),
    ("INDIGO.NS", "InterGlobe Aviation"),
    ("IOC.NS", "Indian Oil"),
    ("ITC.NS", "ITC"),
    ("JSWSTEEL.NS", "JSW Steel"),
    ("KOTAKBANK.NS", "Kotak Mahindra Bank"),
    ("LT.NS", "Larsen & Toubro"),
    ("M&M.NS", "Mahindra & Mahindra"),
    ("MARUTI.NS", "Maruti Suzuki"),
    ("MAXHEALTH.NS", "Max Healthcare Institute"),
    ("NESTLEIND.NS", "Nestle India"),
    ("NTPC.NS", "NTPC"),
    ("ONGC.NS", "Oil and Natural Gas Corporation"),
    ("POWERGRID.NS", "Power Grid Corporation"),
    ("RELIANCE.NS", "Reliance Industries"),
    ("SBILIFE.NS", "SBI Life"),
    ("SBIN.NS", "State Bank of India"),
    ("SHRIRAMFIN.NS", "Shriram Finance"),
    ("SUNPHARMA.NS", "Sun Pharmaceutical"),
    ("TATACONSUM.NS", "Tata Consumer Products"),
    ("TMCV.NS", "Tata Motors"),
    ("TMPV.NS", "Tata Motors Passenger Vehicles"),
    ("TATASTEEL.NS", "Tata Steel"),
    ("TCS.NS", "Tata Consultancy Services"),
    ("TECHM.NS", "Tech Mahindra"),
    ("TITAN.NS", "Titan Company"),
    ("TRENT.NS", "Trent"),
    ("ULTRACEMCO.NS", "UltraTech Cement"),
    ("WIPRO.NS", "Wipro"),
    ("DMART.NS", "Avenue Supermarts"),
    ("HAL.NS", "Hindustan Aeronautics"),
    ("IRCTC.NS", "Indian Railway Catering and Tourism"),
    ("JIOFIN.NS", "Jio Financial Services"),
    ("PIDILITIND.NS", "Pidilite Industries"),
    ("SIEMENS.NS", "Siemens India"),
    ("VBL.NS", "Varun Beverages"),
)

NIFTY_50_SYMBOLS = (
    "ADANIENT.NS",
    "ADANIPORTS.NS",
    "APOLLOHOSP.NS",
    "ASIANPAINT.NS",
    "AXISBANK.NS",
    "BAJAJ-AUTO.NS",
    "BAJFINANCE.NS",
    "BAJAJFINSV.NS",
    "BEL.NS",
    "BHARTIARTL.NS",
    "CIPLA.NS",
    "COALINDIA.NS",
    "DRREDDY.NS",
    "EICHERMOT.NS",
    "ETERNAL.NS",
    "GRASIM.NS",
    "HCLTECH.NS",
    "HDFCBANK.NS",
    "HDFCLIFE.NS",
    "HINDALCO.NS",
    "HINDUNILVR.NS",
    "ICICIBANK.NS",
    "INDIGO.NS",
    "INFY.NS",
    "ITC.NS",
    "JIOFIN.NS",
    "JSWSTEEL.NS",
    "KOTAKBANK.NS",
    "LT.NS",
    "M&M.NS",
    "MARUTI.NS",
    "MAXHEALTH.NS",
    "NESTLEIND.NS",
    "NTPC.NS",
    "ONGC.NS",
    "POWERGRID.NS",
    "RELIANCE.NS",
    "SBILIFE.NS",
    "SBIN.NS",
    "SHRIRAMFIN.NS",
    "SUNPHARMA.NS",
    "TATACONSUM.NS",
    "TATASTEEL.NS",
    "TCS.NS",
    "TECHM.NS",
    "TITAN.NS",
    "TMPV.NS",
    "TRENT.NS",
    "ULTRACEMCO.NS",
    "WIPRO.NS",
)

SCANNER_UNIVERSES = {
    "nifty50": NIFTY_50_SYMBOLS,
}

CLASS_LABELS = {
    0: "SELL",
    1: "NO TRADE",
    2: "BUY",
}

MARKET_CONTEXT_SYMBOLS = {
    "nifty": "^NSEI",
    "vix": "^INDIAVIX",
}

SECTOR_INDEX_BY_STOCK = {
    **{
        symbol: "^NSEBANK"
        for symbol in (
            "AXISBANK.NS",
            "BAJAJFINSV.NS",
            "BAJFINANCE.NS",
            "HDFCBANK.NS",
            "HDFCLIFE.NS",
            "ICICIBANK.NS",
            "JIOFIN.NS",
            "KOTAKBANK.NS",
            "SBILIFE.NS",
            "SBIN.NS",
            "SHRIRAMFIN.NS",
        )
    },
    **{
        symbol: "^CNXIT"
        for symbol in (
            "HCLTECH.NS",
            "INFY.NS",
            "TCS.NS",
            "TECHM.NS",
            "WIPRO.NS",
        )
    },
    **{
        symbol: "^CNXAUTO"
        for symbol in (
            "BAJAJ-AUTO.NS",
            "EICHERMOT.NS",
            "M&M.NS",
            "MARUTI.NS",
            "TMCV.NS",
            "TMPV.NS",
        )
    },
    **{
        symbol: "^CNXPHARMA"
        for symbol in (
            "APOLLOHOSP.NS",
            "CIPLA.NS",
            "DIVISLAB.NS",
            "DRREDDY.NS",
            "MAXHEALTH.NS",
            "SUNPHARMA.NS",
        )
    },
    **{
        symbol: "^CNXMETAL"
        for symbol in (
            "HINDALCO.NS",
            "JSWSTEEL.NS",
            "TATASTEEL.NS",
        )
    },
    **{
        symbol: "^CNXFMCG"
        for symbol in (
            "ASIANPAINT.NS",
            "BRITANNIA.NS",
            "ETERNAL.NS",
            "HINDUNILVR.NS",
            "ITC.NS",
            "NESTLEIND.NS",
            "TATACONSUM.NS",
            "TITAN.NS",
            "TRENT.NS",
            "VBL.NS",
        )
    },
    **{
        symbol: "^CNXENERGY"
        for symbol in (
            "BPCL.NS",
            "COALINDIA.NS",
            "IOC.NS",
            "NTPC.NS",
            "ONGC.NS",
            "POWERGRID.NS",
            "RELIANCE.NS",
        )
    },
}

FEATURE_COLUMNS = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "return_1",
    "return_2",
    "return_3",
    "return_5",
    "rsi_7",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_diff",
    "ema_20",
    "ema_50",
    "ema_100",
    "ema_200",
    "sma_20",
    "sma_50",
    "ema20_ema50_gap",
    "ema50_ema200_gap",
    "bb_high",
    "bb_mid",
    "bb_low",
    "bb_width",
    "atr_14",
    "candle_range",
    "body_size",
    "volume_change",
    "average_volume_20",
    "price_change_pct",
    "high_low_range",
    "open_close_diff",
    "volume_ratio_20",
    "volume_spike",
    "vwap",
    "vwap_distance",
    "upper_wick_percent",
    "lower_wick_percent",
    "body_percent",
    "bullish_candle",
    "bearish_candle",
    "hammer",
    "doji",
    "bullish_engulfing",
    "bearish_engulfing",
    "close_to_ema20",
    "close_to_ema50",
    "ema_spread_pct",
    "rsi_14_lag1",
    "rsi_14_lag2",
    "rsi_14_lag3",
    "volume_ratio_20_lag1",
    "return_1_lag1",
    "return_1_lag2",
    "return_1_lag3",
    "return_1_lag4",
    "return_1_lag5",
    "nifty_return_1bar",
    "nifty_return_5bar",
    "nifty_above_ema20",
    "nifty_volatility_20bar",
    "vix_close",
    "vix_change_1bar",
    "sector_return_1bar",
    "sector_return_5bar",
    "sector_above_ema20",
    "relative_strength_5bar",
)

SETTINGS = Settings()
