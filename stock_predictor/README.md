# NSE Signal Lab

A local FastAPI research application for Indian NSE stocks. It downloads
15-minute Yahoo Finance data, builds technical and market-context features,
compares XGBoost with Random Forest, calibrates the selected model, and
predicts whether price is likely to be higher or lower after 4 candles
approximately one hour later.

The model classes are **BUY**, **SELL**, and **NO TRADE**. Weak or
low-quality predictions are shown as **NO SIGNAL**. The scanner ranks a stock
only after its model has also demonstrated enough forward paper-trading
evidence.

## Financial Warning

This project is for education and research only. It is not investment advice.
Short-horizon market direction is noisy, and calibrated confidence is still
an estimate rather than a guarantee. News, transaction costs, slippage, taxes,
liquidity, gaps, and portfolio risk are not modeled.

## Main Features

- Searchable NSE stock catalog and custom `.NS` symbols.
- Up to 60 days of adjusted 15-minute OHLCV data by default.
- Trade-aware model selection between XGBoost and Random Forest.
- Strictly chronological fit, calibration, holdout, and walk-forward splits.
- Sigmoid probability calibration.
- Reliability chart, log loss, Brier score, and expected calibration error.
- BUY, SELL, NO TRADE, and user-facing NO SIGNAL states.
- Configurable minimum confidence and quality edge.
- NIFTY 50, India VIX, sector-index, and relative-strength features.
- Live delayed price refresh.
- SQLite prediction history and automatic 4-candle settlement.
- Paper-trading win rate and majority-baseline comparison.
- Strategy backtest with total return, profit factor, drawdown, Sharpe ratio,
  and profit curve.
- NIFTY 50 scanner with model-quality and forward-evidence gates.
- Background model preparation, incremental ensemble continuation, tests,
  logging, validation, and a responsive Plotly dashboard.
- Live Yahoo Finance news sentiment used as a conservative confirmation
   layer for fresh BUY and SELL signals.
- Selected-stock true-label self-training with an automatic local scheduler.
- Raw forward-forecast accuracy, actionable accuracy, and cycle audit history.
- On-demand one-month, candle-by-candle online replay diagnostic for one
  stock.

## Project Structure

```text
stock_predictor/
|-- app/
|   |-- main.py
|   |-- api.py
|   |-- config.py
|   |-- database.py
|   |-- data_service.py
|   |-- indicators.py
|   |-- trainer.py
|   |-- predictor.py
|   |-- backtest.py
|   |-- models.py
|   `-- utils.py
|-- templates/dashboard.html
|-- static/
|   |-- dashboard.js
|   |-- styles.css
|   `-- plotly.min.js
|-- data/
|   |-- stocks.db
|   `-- app.log
|-- models/
|-- tests/
|-- train_catalog.py
|-- requirements.txt
|-- run.py
`-- README.md
```

## Installation

The existing virtual environment is a sibling of this directory:

```powershell
cd stock_predictor
..\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Python 3.11 or newer is required.

## Run in VS Code

1. Open the `stock_predictor` directory.
2. Run **Python: Select Interpreter**.
3. Select `..\venv\Scripts\python.exe`.
4. Run `python run.py` in the VS Code terminal.
5. Open http://127.0.0.1:8000/dashboard.

Swagger documentation is available at http://127.0.0.1:8000/docs.

Alternative:

```powershell
python -m uvicorn app.main:app --reload
```

## Dashboard Workflow

1. Search for a company or enter an NSE symbol.
2. Select **Train / retrain models**.
3. Refresh the prediction after training.
4. Review the three class probabilities, signal reasons, market context,
   validation edge, and reliability chart.
5. Revisit after 4 more completed 15-minute candles so paper signals settle.
6. Run the backtest for chronological out-of-sample strategy metrics.
7. Use **Build & scan NIFTY 50** to retrain old artifacts and prepare missing
   stocks gradually.
8. Use **Add current to self-training** for a small watchlist, then run a
   learning cycle or leave the local server open for scheduled checks.
9. Use **Test online replay for this stock** only as a one-stock sequential
   diagnostic. Production signals come from **Train / retrain models**.

Artifacts from older daily model schemas are intentionally rejected. Their
features, target horizon, and probabilities are incompatible with the
15-minute v5 one-hour pipeline. Retrain each symbol before prediction or
scanning.

## Target Logic

For completed candle `t`:

```text
future_return = close[t + 4] / close[t] - 1

BUY      when future_return > +0.45%
SELL     when future_return < -0.45%
NO TRADE otherwise
```

The no-trade band is configurable with `STOCK_NEUTRAL_THRESHOLD`.
The current default is slightly wider than the original 0.35% band to reduce
noise in short-horizon labels. Tiny moves are ignored because they are often
dominated by noise. The newest 4 rows have no known target yet, so they are
excluded from training and the latest complete feature row is retained for
inference.

## Features

Stock features:

- Price: open, high, low, close, volume, and returns over 1, 2, 3, and 5 bars
- Trend: EMA20, EMA50, EMA100, EMA200, SMA20, SMA50, EMA20/EMA50 gap,
  and EMA50/EMA200 gap
- Momentum: RSI7, RSI14, MACD, MACD signal, and MACD histogram
- Volatility: ATR14, candle range, body size, Bollinger Bands, and
  Bollinger width
- Volume: current volume, average volume 20, volume ratio, volume change,
  and volume spike flag
- VWAP: intraday VWAP and price-to-VWAP distance
- Candle structure: upper wick percent, lower wick percent, body percent,
  bullish candle flag, and bearish candle flag
- Pattern flags: hammer, doji, bullish engulfing, and bearish engulfing
- Sequence memory: RSI lags, volume-ratio lag, and return lags for the last
  five candles

Market-context features:

- NIFTY 50 one-bar and five-bar returns
- NIFTY 50 EMA20 trend and 20-bar volatility
- India VIX level and one-bar change
- Sector-index one-bar and five-bar returns
- Sector-index EMA20 trend
- Stock five-bar return relative to its sector

The context symbols include `^NSEI`, `^INDIAVIX`, and the relevant Yahoo
Finance NSE sector index. Stocks without a mapped sector fall back to NIFTY.

## Training and Calibration

Training uses the latest available 60 days of 15-minute data by default and
never shuffles rows. Yahoo Finance limits intraday history, so this is a
rolling window rather than a multi-year intraday archive.

1. The newest 20% is reserved as a chronological holdout.
2. Earlier data is split into an older model-fit block and a later calibration
   block.
3. The calibration block expands backward if needed to contain all three
   classes while remaining later than the fit block.
4. Expanding-window walk-forward validation repeats this chronology in every
   valid fold.
5. The production signal model is selected using filtered walk-forward trade
   results first, then validation quality. A model that never produces
   confident BUY/SELL signals will not be preferred just because its raw
   classifier score is slightly higher.
6. The selected base model is refit and sigmoid-calibrated.
7. When a retrain does not outperform the currently saved artifact, the old
   model stays active and a `.previous.joblib` backup is retained when a new
   model is promoted.

The saved artifact contains the model schema version, feature order,
thresholds, class distribution, validation metrics, reliability buckets, and
training dates.

## Confidence and NO SIGNAL

The selected calibrated model produces probabilities for SELL, NO TRADE, and
BUY. Its largest probability is displayed as confidence.

A result becomes NO SIGNAL when any rule fails:

```text
model class is NO TRADE
confidence < 70%
walk-forward edge < 1 percentage point
```

The defaults are configurable. A NO SIGNAL result is displayed with its
underlying model class and reasons, but it is not stored as a paper trade.

Calibration improves probability interpretation; it cannot make a poor model
predictive. The reliability chart compares confidence buckets with empirical
accuracy on chronological holdout rows.

## Paper Trading

An actionable BUY or SELL prediction is stored with:

- source candle and close
- model name and model version
- calibrated confidence
- no-trade threshold used by that model

After 4 later candles arrive, the application labels the actual 1-hour move
BUY, SELL, or NO TRADE using the stored threshold and marks the prediction
correct or incorrect. Repeated refreshes for the same symbol, candle, and
model version are deduplicated.

Legacy rows are retained but are not scored when their original candle
metadata is unavailable.

## Scanner Rules

The scanner first checks saved walk-forward quality:

```text
quality_edge = walk_forward_accuracy - majority_baseline_accuracy
```

A result is ranked only when all conditions pass:

```text
quality_edge >= 1 percentage point
prediction is BUY or SELL
calibrated confidence >= 70%
settled paper signals >= 20
paper win rate > majority baseline
```

Actionable predictions are still recorded while evidence accumulates, but
they do not appear in Top BUY or Top SELL lists. Therefore, an empty scanner
after a fresh v5 retrain is expected. The dashboard reports counts filtered by
quality, NO SIGNAL, insufficient evidence, and failures.

The dashboard threshold, such as 90%, only marks especially confident ranked
results. It does not bypass the built-in gates.

## Continue Training

```http
GET /continue-train?symbol=RELIANCE.NS&additional_estimators=100
```

Random Forest retains existing trees and adds new trees. XGBoost resumes from
its existing booster. The base ensemble is then recalibrated on the latest
chronological calibration block.

This is ensemble continuation, not row-by-row `partial_fit`. Without
`force=true`, continuation requires newly labeled rows. Periodic full
retraining is still important because it compares both algorithms again and
refreshes honest validation metrics.

## True-Label Self-Training

The project deliberately does not train on its own predicted BUY/SELL labels.
That would reinforce mistakes and create misleading accuracy.

For every selected stock, one self-training cycle:

1. Downloads the newest completed 15-minute candles.
2. Settles the previous raw forecast against the actual 4-candle outcome.
3. Builds the newest true target from real closing prices.
4. Counts labels newer than the saved model.
5. Fully retrains and compares both models after four new labels by default.
6. Records a fresh raw BUY, SELL, or NO TRADE forecast for future scoring.

Every raw model class is stored, even when the user-facing result is
NO SIGNAL. Therefore the dashboard reports:

- **Raw accuracy:** all settled BUY, SELL, and NO TRADE model classes.
- **Actionable accuracy:** only calls that passed confidence and quality gates.
- **Forward baseline edge:** raw accuracy minus the most common actual class.
- **Judgment:** insufficient evidence, promising, or below baseline.
- Correct, incorrect, pending, and settled counts per selected stock.
- Recent model revisions, retraining actions, and cycle failures.

The watchlist and all results persist in SQLite. Scheduled checks run while
the FastAPI process is open. Repeated checks during the same completed
15-minute candle are skipped and do not create duplicate forecasts.

Judgment remains **INSUFFICIENT EVIDENCE** until at least 20 raw forecasts have
settled. It becomes **PROMISING** only when forward raw accuracy beats the
forward majority-class baseline by the configured quality edge; otherwise it
is **BELOW BASELINE**.

Use **Run selected learning cycle** for an immediate background pass. The
default watchlist limit is ten stocks to keep laptop workload and Yahoo
Finance requests reasonable.

## One-Stock Online Replay

Select a stock and press **Test online replay for this stock**. This is an
experimental diagnostic, not the production signal model. The application runs
this background experiment:

1. Download the available 60-day, 15-minute stock and market-context data.
2. Train an online logistic classifier on candles older than the last month.
3. Predict a class for the first candle in the recent month.
4. Reveal that candle's real BUY, SELL, or NO TRADE target.
5. Score only BUY or SELL attempts. NO TRADE predictions are skipped because
   they are not actionable trades.
6. Repeat chronologically for every remaining completed candle.

The dashboard shows progress, actionable accuracy, majority-class baseline,
edge over baseline, and recent BUY/SELL attempts first. The learned online
model is saved separately as `models/<SYMBOL>_adaptive_15m.joblib`; it does
not replace the main calibrated Random Forest/XGBoost artifact.

This is prequential evaluation: each candle is predicted before its label is
used for learning. Its displayed confidence is the online model's raw class
probability, not the calibrated confidence from the main model.

## API Endpoints

```text
GET  /                                      Health check
GET  /train?symbol=RELIANCE.NS              Train and select a model
GET  /continue-train?symbol=RELIANCE.NS     Continue saved ensemble
GET  /predict/RELIANCE.NS                   Latest 1-hour signal or NO SIGNAL
GET  /backtest/RELIANCE.NS                  Walk-forward strategy backtest
GET  /history/RELIANCE.NS                   Prediction history
GET  /paper-trading/RELIANCE.NS             Settle and summarize paper trades
GET  /model-quality/RELIANCE.NS              Reliability and gate information
GET  /market/RELIANCE.NS                    Chart candles and indicators
GET  /quote/RELIANCE.NS                     Latest delayed quote
GET  /scan?universe=nifty50&limit=5          Evidence-gated scanner
POST /scanner/prepare?universe=nifty50       Prepare all current artifacts
GET  /scanner/prepare/status                 Background preparation progress
GET  /self-training                          Watchlist and forward evaluation
PUT  /self-training/watchlist                Replace selected stocks
POST /self-training/run                      Run selected stocks in background
GET  /self-training/status                   Learning-cycle progress
POST /adaptive-learning/RELIANCE.NS/start    Start one-stock monthly replay
GET  /adaptive-learning/status               Adaptive replay progress
GET  /adaptive-learning/RELIANCE.NS/latest   Latest persisted replay result
```

Example prediction shape:

```json
{
  "symbol": "RELIANCE.NS",
  "prediction": "NO SIGNAL",
  "model_prediction": "NO TRADE",
  "actionable": false,
  "signal_reasons": [
    "Expected 1-hour move is inside the no-trade range."
  ],
  "confidence": 68.4,
  "buy_probability": 18.7,
  "no_trade_probability": 68.4,
  "sell_probability": 12.9,
  "quality_edge": 2.3
}
```

## Backtesting

Backtesting uses expanding training windows and predicts only future rows. It
reports both diagnostic classification metrics and a simple strategy
simulation:

- Entry at current candle close
- Exit at close after 4 candles
- BUY uses the 1-hour return
- SELL uses the inverse 1-hour return
- NO TRADE and low-confidence predictions are ignored
- No brokerage, slippage, taxes, or position sizing in V1

Displayed metrics include starting capital, ending capital, total return, win
rate, profit factor, average win, average loss, max drawdown, Sharpe ratio,
trade count, and profit curve.

## Train the NIFTY 50 Catalog

```powershell
python train_catalog.py --universe nifty50
```

For a shorter laptop session:

```powershell
python train_catalog.py --universe nifty50 --limit 5
```

The command skips current v5 artifacts, continues after individual failures,
and can be rerun. Full preparation may take hours and may encounter Yahoo
Finance rate limits. `--force` intentionally retrains current artifacts.

## SQLite Tables

`stocks` stores normalized OHLCV rows, including 15-minute candle timestamps.

`predictions` stores direction, confidence, source candle, source close, model,
model version, no-trade threshold, paper status, actual direction, actual
close, correctness, and settlement time.

The database is migrated automatically without deleting existing history.

## Configuration

| Environment variable                  |            Default | Purpose                                |
| ------------------------------------- | -----------------: | -------------------------------------- |
| `STOCK_DATABASE_PATH`               | `data/stocks.db` | SQLite path                            |
| `STOCK_MODEL_DIRECTORY`             |         `models` | Artifact directory                     |
| `STOCK_LOG_PATH`                    |   `data/app.log` | Log path                               |
| `STOCK_DATA_PERIOD`                 |            `60d` | yfinance intraday history              |
| `STOCK_DATA_INTERVAL`               |            `15m` | Candle interval used throughout        |
| `STOCK_TEST_FRACTION`               |            `0.2` | Chronological holdout                  |
| `STOCK_WALK_FORWARD_SPLITS`         |              `5` | Expanding folds                        |
| `STOCK_MINIMUM_ROWS`                |            `250` | Minimum labeled rows                   |
| `STOCK_INCREMENTAL_ESTIMATORS`      |            `100` | Continuation size                      |
| `STOCK_SCANNER_WORKERS`             |              `4` | Concurrent prediction workers          |
| `STOCK_PREDICTION_HORIZON_CANDLES`  |              `4` | Future candles used as target          |
| `STOCK_NEUTRAL_THRESHOLD`           |         `0.0035` | Absolute no-trade return band          |
| `STOCK_MIN_SIGNAL_CONFIDENCE`       |             `70` | Minimum actionable confidence          |
| `STOCK_MIN_QUALITY_EDGE`            |              `1` | Required edge in percentage points     |
| `STOCK_MIN_PAPER_TRADES`            |             `20` | Settled signals needed for ranking     |
| `STOCK_CALIBRATION_FRACTION`        |            `0.2` | Calibration block fraction             |
| `STOCK_CALIBRATION_BINS`            |             `10` | Reliability bucket count               |
| `STOCK_SELF_TRAIN_INTERVAL_SECONDS` |            `300` | Watchlist check interval               |
| `STOCK_SELF_TRAIN_MIN_NEW_ROWS`     |              `4` | True labels required before retraining |
| `STOCK_SELF_TRAIN_MAX_STOCKS`       |             `10` | Maximum selected stocks                |
| `STOCK_ADAPTIVE_EVALUATION_DAYS`    |             `30` | Recent replay window                   |

Example:

```powershell
$env:STOCK_DATA_PERIOD = "60d"
$env:STOCK_DATA_INTERVAL = "15m"
$env:STOCK_MIN_SIGNAL_CONFIDENCE = "70"
python run.py
```

## Tests

```powershell
python -m unittest discover -s tests -v
python -m compileall -q app tests run.py train_catalog.py
node --check static\dashboard.js
python -m pip check
```

The tests are offline and cover feature engineering, three-class targets,
calibration metrics, chronological validation, continued training, database
migration, no-trade-aware settlement, NO SIGNAL rules, scanner quality and
paper-evidence gates, raw self-training forecast scoring, selected-stock
background cycles, one-month adaptive replay, universe preparation, and
symbol validation.

## Troubleshooting

### Old model format

Retrain the symbol. Older daily artifacts cannot be safely reused by the
15-minute v5 one-hour pipeline.

### Empty scanner

Check the dashboard counts. A model may be untrained, below the validation
edge, producing NO SIGNAL, or waiting for 20 settled forward predictions.

### No market data

Verify the `.NS` symbol, internet connection, and Yahoo Finance availability.
The source can be delayed, rate-limited, or temporarily incomplete.

### Port 8000 is busy

```powershell
python -m uvicorn app.main:app --port 8001
```

Open http://127.0.0.1:8001/dashboard.
