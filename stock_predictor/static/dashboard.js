const stockSearch = document.getElementById("stock-search");
const stockResults = document.getElementById("stock-results");
const stockCatalog = JSON.parse(
    document.getElementById("stock-catalog").textContent
);
const predictButton = document.getElementById("predict-button");
const trainButton = document.getElementById("train-button");
const continueTrainButton = document.getElementById("continue-train-button");
const backtestButton = document.getElementById("backtest-button");
const scanButton = document.getElementById("scan-button");
const scanRefreshButton = document.getElementById("scan-refresh-button");
const prepareScanButton = document.getElementById("prepare-scan-button");
const addSelfTrainingButton = document.getElementById(
    "add-self-training-button"
);
const runSelfTrainingButton = document.getElementById(
    "run-self-training-button"
);
const refreshSelfTrainingButton = document.getElementById(
    "refresh-self-training-button"
);
const adaptiveLearningButton = document.getElementById(
    "adaptive-learning-button"
);
const adaptiveRefreshButton = document.getElementById(
    "adaptive-refresh-button"
);
const actionButtons = [
    predictButton,
    trainButton,
    continueTrainButton,
    backtestButton,
    scanButton,
    scanRefreshButton,
    addSelfTrainingButton,
    adaptiveLearningButton,
];
const quoteRefreshMs = Math.max(
    Number(document.body.dataset.quoteRefreshSeconds || 15),
    5,
) * 1000;
let quoteRefreshInFlight = false;
let preparationPollId = null;
let selfTrainingPollId = null;
let adaptivePollId = null;
let selfTrainingSymbols = [];

function activeSymbol() {
    const value = stockSearch.value.trim().toUpperCase();
    return value.includes(".") ? value : `${value}.NS`;
}

function matchingStocks(query) {
    const normalized = query.trim().toUpperCase();
    if (!normalized) return stockCatalog.slice(0, 10);
    return stockCatalog.filter((stock) =>
        stock.symbol.includes(normalized)
        || stock.name.toUpperCase().includes(normalized)
    ).slice(0, 10);
}

function closeStockResults() {
    stockResults.classList.remove("visible");
    stockResults.innerHTML = "";
}

function renderStockResults() {
    const matches = matchingStocks(stockSearch.value);
    if (!matches.length) {
        stockResults.innerHTML = `
            <div class="stock-result empty">
                No catalog match. You can still use the typed NSE symbol.
            </div>
        `;
    } else {
        stockResults.innerHTML = matches.map((stock) => `
            <button
                type="button"
                class="stock-result"
                data-symbol="${stock.symbol}"
                role="option"
            >
                <strong>${stock.symbol.replace(".NS", "")}</strong>
                <span>${stock.name}</span>
            </button>
        `).join("");
    }
    stockResults.classList.add("visible");
}

async function loadSelectedSymbol() {
    if (!stockSearch.value.trim()) {
        showToast("Enter an NSE stock symbol.", true);
        return;
    }
    const typed = stockSearch.value.trim().toUpperCase();
    const exactMatch = stockCatalog.find((stock) =>
        stock.symbol === typed
        || stock.symbol.replace(".NS", "") === typed
        || stock.name.toUpperCase() === typed
    );
    if (exactMatch) stockSearch.value = exactMatch.symbol;
    stockSearch.value = activeSymbol();
    closeStockResults();
    await Promise.all([
        refreshMarketAndHistory(),
        refreshQuote(true),
        refreshAdaptiveLearning(),
    ]);
}

function setStatus(message, state = "ready") {
    document.getElementById("status-text").textContent = message;
    const dot = document.getElementById("status-dot");
    dot.className = `status-dot ${state === "ready" ? "" : state}`;
}

function setBusy(isBusy, message = "Working...") {
    actionButtons.forEach((button) => { button.disabled = isBusy; });
    setStatus(isBusy ? message : "Ready", isBusy ? "busy" : "ready");
}

function showToast(message, isError = false) {
    const toast = document.getElementById("toast");
    toast.textContent = message;
    toast.className = `toast visible ${isError ? "error" : ""}`;
    window.setTimeout(() => { toast.className = "toast"; }, 4200);
}

async function fetchJson(url, options = {}) {
    const response = await fetch(url, options);
    const payload = await response.json();
    if (!response.ok) {
        throw new Error(payload.detail || `Request failed: ${response.status}`);
    }
    return payload;
}

function number(value, digits = 2) {
    return value === null || value === undefined
        ? "--"
        : Number(value).toFixed(digits);
}

function formatPrice(value, currency = "INR") {
    return new Intl.NumberFormat("en-IN", {
        style: "currency",
        currency,
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
    }).format(Number(value));
}

function updateQuote(data) {
    document.getElementById("page-symbol").textContent = data.symbol;
    document.getElementById("live-price").textContent =
        formatPrice(data.price, data.currency);
    const changeElement = document.getElementById("live-change");
    const change = Number(data.change);
    const changePercent = Number(data.change_percent);
    const hasChange = data.change !== null && data.change_percent !== null;
    changeElement.textContent = hasChange
        ? `${change >= 0 ? "+" : ""}${change.toFixed(2)} (${changePercent.toFixed(2)}%)`
        : "Change unavailable";
    changeElement.className = `quote-change ${
        !hasChange ? "neutral" : change >= 0 ? "up" : "down"
    }`;
    document.getElementById("market-state").textContent =
        `${data.market_state} | DELAYED`;
    document.getElementById("quote-status-dot").className =
        `quote-status-dot ${data.market_state === "OPEN" ? "open" : ""}`;
    const timestamp = data.last_trade_time || data.retrieved_at;
    document.getElementById("quote-updated").textContent =
        `Last quote: ${new Date(timestamp).toLocaleString()}`;
}

async function refreshQuote(showErrors = false) {
    if (quoteRefreshInFlight) return;
    quoteRefreshInFlight = true;
    try {
        const symbol = encodeURIComponent(activeSymbol());
        updateQuote(await fetchJson(`/quote/${symbol}`));
    } catch (error) {
        document.getElementById("market-state").textContent = "QUOTE ERROR";
        if (showErrors) showToast(error.message, true);
    } finally {
        quoteRefreshInFlight = false;
    }
}

function updatePrediction(data) {
    document.getElementById("page-symbol").textContent = data.symbol;
    document.getElementById("as-of").textContent =
        `Latest completed 15-minute candle: ` +
        `${new Date(data.candle_date).toLocaleString()}`;
    const prediction = document.getElementById("prediction");
    prediction.textContent = data.prediction;
    prediction.className = `prediction ${data.prediction.toLowerCase().replace(" ", "-")}`;
    document.getElementById("model-name").textContent =
        `${data.model_name} | model class: ${data.model_prediction} | ` +
        `quality edge: ${Number(data.quality_edge).toFixed(2)}%`;
    document.getElementById("signal-reasons").textContent =
        data.signal_reasons.join(" ");
    document.getElementById("confidence").textContent = `${data.confidence}%`;
    document.getElementById("buy-prob").textContent = `${data.buy_probability}%`;
    document.getElementById("no-trade-prob").textContent =
        `${data.no_trade_probability}%`;
    document.getElementById("sell-prob").textContent = `${data.sell_probability}%`;
    document.getElementById("confidence-meter").style.background =
        `conic-gradient(var(--blue) ${data.confidence * 3.6}deg, #253042 0deg)`;

    const indicators = data.indicators;
    document.getElementById("rsi").textContent = number(indicators.rsi);
    document.getElementById("close").textContent = number(indicators.close);
    document.getElementById("ema-trend").textContent = indicators.ema_trend;
    document.getElementById("macd-trend").textContent = indicators.macd_trend;
    document.getElementById("atr").textContent = number(indicators.atr);
    document.getElementById("candle-date").textContent =
        new Date(data.candle_date).toLocaleString();
    document.getElementById("nifty-trend").textContent = indicators.nifty_trend;
    document.getElementById("nifty-return").textContent =
        `${number(indicators.nifty_return_5bar)}%`;
    document.getElementById("india-vix").textContent =
        number(indicators.india_vix);
    document.getElementById("sector-trend").textContent =
        `${indicators.sector_trend} (${number(indicators.sector_return_5bar)}%)`;
}

function drawChart(data) {
    const candles = data.candles;
    const dates = candles.map((row) => row.date);
    const traces = [
        {
            type: "candlestick",
            x: dates,
            open: candles.map((row) => row.open),
            high: candles.map((row) => row.high),
            low: candles.map((row) => row.low),
            close: candles.map((row) => row.close),
            name: data.symbol,
            increasing: { line: { color: "#26d49b" } },
            decreasing: { line: { color: "#ff5d74" } },
        },
        {
            type: "scatter",
            mode: "lines",
            x: dates,
            y: candles.map((row) => row.ema20),
            name: "EMA20",
            line: { color: "#6f7cff", width: 1.5 },
        },
        {
            type: "scatter",
            mode: "lines",
            x: dates,
            y: candles.map((row) => row.ema50),
            name: "EMA50",
            line: { color: "#ffc857", width: 1.5 },
        },
    ];
    Plotly.react("price-chart", traces, {
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        font: { color: "#8e9baa" },
        margin: { l: 48, r: 20, t: 20, b: 40 },
        xaxis: { rangeslider: { visible: false }, gridcolor: "#202a37" },
        yaxis: { gridcolor: "#202a37", fixedrange: false },
        legend: { orientation: "h", y: 1.08 },
    }, { responsive: true, displaylogo: false });
}

function updateBacktest(data) {
    document.getElementById("win-rate").textContent = `${data.win_rate}%`;
    document.getElementById("total-return").textContent =
        `${Number(data.total_return).toFixed(2)}%`;
    document.getElementById("max-drawdown").textContent =
        `${Number(data.max_drawdown).toFixed(2)}%`;
    document.getElementById("trade-count").textContent = data.trade_count;
    document.getElementById("avg-win-loss").textContent =
        `${data.average_win === null ? "--" : Number(data.average_win).toFixed(2)}% / ` +
        `${data.average_loss === null ? "--" : Number(data.average_loss).toFixed(2)}%`;
    document.getElementById("profit-factor").textContent =
        data.profit_factor === null ? "--" : Number(data.profit_factor).toFixed(3);
    document.getElementById("sharpe-ratio").textContent =
        data.sharpe_ratio === null ? "--" : Number(data.sharpe_ratio).toFixed(3);
    drawProfitCurve(data.profit_curve);
}

function drawProfitCurve(rows) {
    if (!rows.length) {
        Plotly.purge("profit-chart");
        return;
    }
    Plotly.react("profit-chart", [{
        type: "scatter",
        mode: "lines",
        x: rows.map((row) => row.date),
        y: rows.map((row) => row.capital),
        text: rows.map((row) => `${row.signal}: ${Number(row.return).toFixed(2)}%`),
        name: "Capital",
        line: { color: "#26d49b", width: 2 },
    }], {
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        font: { color: "#8e9baa" },
        margin: { l: 58, r: 20, t: 20, b: 40 },
        xaxis: { rangeslider: { visible: false }, gridcolor: "#202a37" },
        yaxis: { title: "Capital", gridcolor: "#202a37" },
    }, { responsive: true, displaylogo: false });
}

function updateHistory(rows) {
    const body = document.getElementById("history-body");
    if (!rows.length) {
        body.innerHTML = '<tr><td colspan="5">No predictions yet.</td></tr>';
        return;
    }
    body.innerHTML = rows.map((row) => `
        <tr>
            <td>${new Date(row.timestamp).toLocaleString()}</td>
            <td class="${row.prediction.toLowerCase()}">${row.prediction}</td>
            <td>${Number(row.confidence).toFixed(2)}%</td>
            <td class="${row.actual_direction ? row.actual_direction.toLowerCase() : ""}">
                ${row.actual_direction || "--"}
            </td>
            <td>${paperResult(row)}</td>
        </tr>
    `).join("");
}

function paperResult(row) {
    if (row.status === "LEGACY") return '<span class="result legacy">Legacy</span>';
    if (row.status === "PENDING") return '<span class="result pending">Pending</span>';
    return row.correct
        ? '<span class="result correct">Correct</span>'
        : '<span class="result incorrect">Incorrect</span>';
}

function updatePaperTrading(data) {
    document.getElementById("paper-win-rate").textContent =
        data.win_rate === null ? "--%" : `${Number(data.win_rate).toFixed(2)}%`;
    document.getElementById("paper-settled").textContent = data.settled;
    document.getElementById("paper-pending").textContent = data.pending;
    document.getElementById("paper-score").textContent =
        `${data.correct} / ${data.incorrect}`;
    updateHistory(data.recent);
}

function scanRows(rows, emptyMessage) {
    if (!rows.length) {
        return `<tr><td colspan="5">${emptyMessage}</td></tr>`;
    }
    return rows.map((row) => `
        <tr class="scan-row" data-symbol="${row.symbol}">
            <td>${row.rank}</td>
            <td>
                <button class="symbol-link" data-symbol="${row.symbol}">
                    ${row.symbol.replace(".NS", "")}
                </button>
            </td>
            <td>
                <strong class="${row.prediction.toLowerCase()}">
                    ${Number(row.confidence).toFixed(2)}%
                </strong>
                ${row.meets_threshold ? '<span class="threshold-badge">HIT</span>' : ""}
            </td>
            <td class="${row.quality_edge > 0 ? "up" : "down"}">
                ${row.quality_edge > 0 ? "+" : ""}${Number(row.quality_edge).toFixed(2)}%
            </td>
            <td>${number(row.rsi)}</td>
        </tr>
    `).join("");
}

function updateScanner(data) {
    const thresholdText = `${Number(data.threshold).toFixed(0)}%`;
    document.getElementById("scan-up-body").innerHTML = scanRows(
        data.top_buy,
        "No BUY predictions among trained models."
    );
    document.getElementById("scan-down-body").innerHTML = scanRows(
        data.top_sell,
        "No SELL predictions among trained models."
    );
    document.getElementById("scanner-summary").textContent =
        `${data.universe_label}: scanned ${data.scanned_models} of ` +
        `${data.universe_size}; ${data.skipped_untrained} untrained and ` +
        `${data.quality_filtered_models} filtered because walk-forward ` +
        `edge was too low, ${data.no_signal_models} produced NO SIGNAL, and ` +
        `${data.evidence_filtered_models} still lack sufficient forward ` +
        `paper evidence. ` +
        `HIT marks confidence at or above ${thresholdText}.`;
}

function updateModelQuality(data) {
    document.getElementById("quality-accuracy").textContent =
        `${Number(data.walk_forward_accuracy).toFixed(2)}%`;
    document.getElementById("quality-baseline").textContent =
        `${Number(data.majority_baseline_accuracy).toFixed(2)}%`;
    document.getElementById("quality-ece").textContent =
        `${Number(data.calibration.expected_calibration_error).toFixed(2)}%`;
    document.getElementById("quality-summary").textContent =
        `Quality edge ${data.quality_edge >= 0 ? "+" : ""}` +
        `${Number(data.quality_edge).toFixed(2)}%. ` +
        `${data.paper_trading.settled}/${data.minimum_paper_trades} ` +
        `paper signals settled.`;

    const bins = data.calibration.bins;
    Plotly.react("calibration-chart", [
        {
            type: "scatter",
            mode: "lines",
            x: [0, 100],
            y: [0, 100],
            name: "Perfect calibration",
            line: { color: "#596575", dash: "dash" },
        },
        {
            type: "scatter",
            mode: "lines+markers",
            x: bins.map((row) => row.mean_confidence),
            y: bins.map((row) => row.empirical_accuracy),
            text: bins.map((row) => `${row.count} predictions`),
            name: "Model reliability",
            line: { color: "#6f7cff", width: 2 },
            marker: {
                size: bins.map((row) => Math.max(8, Math.sqrt(row.count) * 2)),
                color: "#26d49b",
            },
        },
    ], {
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        font: { color: "#8e9baa" },
        margin: { l: 48, r: 20, t: 20, b: 45 },
        xaxis: { title: "Mean calibrated confidence (%)", range: [0, 100], gridcolor: "#202a37" },
        yaxis: { title: "Observed accuracy (%)", range: [0, 100], gridcolor: "#202a37" },
        legend: { orientation: "h", y: 1.08 },
    }, { responsive: true, displaylogo: false });
}

function resetModelQuality(message) {
    document.getElementById("quality-summary").textContent = message;
    document.getElementById("quality-accuracy").textContent = "--";
    document.getElementById("quality-baseline").textContent = "--";
    document.getElementById("quality-ece").textContent = "--";
    Plotly.purge("calibration-chart");
}

async function refreshModelQuality() {
    const symbol = encodeURIComponent(activeSymbol());
    try {
        updateModelQuality(await fetchJson(`/model-quality/${symbol}`));
    } catch (error) {
        resetModelQuality(error.message);
    }
}

async function scanMarket() {
    const universe = document.getElementById("scan-universe").value;
    setBusy(true, "Scanning NIFTY 50...");
    try {
        const limit = document.getElementById("scan-limit").value;
        const threshold = document.getElementById("scan-threshold").value;
        const result = await fetchJson(
            `/scan?limit=${limit}&threshold=${threshold}&universe=${universe}`
        );
        updateScanner(result);
        showToast(
            `Scanned ${result.scanned_models} trained ` +
            `${result.universe_label} stock model(s).`
        );
    } catch (error) {
        setStatus("Market scan failed", "error");
        showToast(error.message, true);
    } finally {
        setBusy(false);
    }
}

function updatePreparation(data) {
    const running = data.status === "running";
    prepareScanButton.disabled = running;
    scanButton.disabled = running;
    prepareScanButton.textContent = running
        ? "Building NIFTY 50..."
        : "Build missing & scan all 50";
    scanButton.textContent = running
        ? "Building NIFTY 50..."
        : "Build & scan NIFTY 50";
    document.getElementById("preparation-message").textContent = data.message;
    document.getElementById("preparation-percent").textContent =
        `${Number(data.progress).toFixed(0)}%`;
    document.getElementById("preparation-bar").style.width =
        `${data.progress}%`;
    document.getElementById("preparation-counts").textContent =
        `${data.processed} of ${data.total} checked | ` +
        `${data.trained} trained | ${data.skipped} existing | ` +
        `${data.failed} failed`;
    return running;
}

async function pollPreparation(runScanWhenComplete = false) {
    try {
        const result = await fetchJson("/scanner/prepare/status");
        const running = updatePreparation(result);
        if (running && preparationPollId === null) {
            preparationPollId = window.setInterval(
                () => pollPreparation(false),
                3000
            );
        }
        if (!running && preparationPollId !== null) {
            window.clearInterval(preparationPollId);
            preparationPollId = null;
            if (runScanWhenComplete && result.status === "completed") {
                await scanMarket();
            }
        }
    } catch (error) {
        showToast(error.message, true);
    }
}

async function prepareAndScanUniverse() {
    const universe = document.getElementById("scan-universe").value;
    try {
        const result = await fetchJson(
            `/scanner/prepare?universe=${universe}`,
            { method: "POST" }
        );
        updatePreparation(result);
        showToast(
            "NIFTY 50 preparation started. You can continue using the dashboard."
        );
        if (preparationPollId !== null) {
            window.clearInterval(preparationPollId);
        }
        preparationPollId = window.setInterval(
            () => pollPreparation(true),
            3000
        );
    } catch (error) {
        showToast(error.message, true);
    }
}

function updateAdaptiveStatus(data) {
    const running = data.status === "running";
    document.getElementById("adaptive-message").textContent = data.message;
    document.getElementById("adaptive-percent").textContent =
        `${Number(data.progress).toFixed(0)}%`;
    document.getElementById("adaptive-bar").style.width =
        `${data.progress}%`;
    document.getElementById("adaptive-counts").textContent =
        `${data.processed} of ${data.total} candles processed`;
    adaptiveLearningButton.disabled = running;
    adaptiveLearningButton.textContent = running
        ? `Learning ${data.symbol || ""}...`
        : "Test online replay for this stock";
    return running;
}

function updateAdaptiveResult(data) {
    if (!data) {
        document.getElementById("adaptive-summary").textContent =
            "No replay has been saved for this stock.";
        document.getElementById("adaptive-accuracy").textContent = "--%";
        document.getElementById("adaptive-baseline").textContent = "--%";
        document.getElementById("adaptive-edge").textContent = "--%";
        document.getElementById("adaptive-total").textContent = "--";
        document.getElementById("adaptive-initial").textContent = "--";
        document.getElementById("adaptive-results-body").innerHTML =
            '<tr><td colspan="5">No adaptive replay yet.</td></tr>';
        return;
    }
    document.getElementById("adaptive-summary").textContent =
        `${data.symbol}: ${data.message}`;
    document.getElementById("adaptive-accuracy").textContent =
        data.accuracy === null
            ? "--%"
            : `${Number(data.accuracy).toFixed(2)}%`;
    document.getElementById("adaptive-baseline").textContent =
        data.majority_baseline_accuracy === null
            ? "--%"
            : `${Number(data.majority_baseline_accuracy).toFixed(2)}%`;
    const edge = data.edge_over_baseline;
    document.getElementById("adaptive-edge").textContent =
        edge === null
            ? "--%"
            : `${edge >= 0 ? "+" : ""}${Number(edge).toFixed(2)}%`;
    document.getElementById("adaptive-total").textContent =
        data.total_predictions;
    document.getElementById("adaptive-initial").textContent =
        data.initial_training_rows;
    document.getElementById("adaptive-results-body").innerHTML =
        data.recent_predictions.length
            ? data.recent_predictions.map((row) => `
                <tr>
                    <td>${new Date(row.candle_date).toLocaleString()}</td>
                    <td class="${row.prediction.toLowerCase()}">
                        ${row.prediction}
                    </td>
                    <td class="${row.actual.toLowerCase()}">
                        ${row.actual === "NO TRADE" ? "SMALL MOVE" : row.actual}
                    </td>
                    <td>${Number(row.confidence).toFixed(2)}%</td>
                    <td>
                        ${row.correct === null
                            ? '<span class="result pending">Skipped</span>'
                            : row.correct
                            ? '<span class="result correct">Correct</span>'
                            : '<span class="result incorrect">Incorrect</span>'}
                    </td>
                </tr>
            `).join("")
            : '<tr><td colspan="5">The replay has no predictions.</td></tr>';
}

async function refreshAdaptiveLearning() {
    const symbol = encodeURIComponent(activeSymbol());
    updateAdaptiveResult(
        await fetchJson(`/adaptive-learning/${symbol}/latest`)
    );
}

async function startAdaptiveLearning() {
    const symbol = encodeURIComponent(activeSymbol());
    const status = await fetchJson(
        `/adaptive-learning/${symbol}/start`,
        { method: "POST" },
    );
    updateAdaptiveStatus(status);
    showToast(
        "One-month 15-minute learning started in the background."
    );
    if (adaptivePollId !== null) {
        window.clearInterval(adaptivePollId);
    }
    adaptivePollId = window.setInterval(pollAdaptiveLearning, 1000);
}

async function pollAdaptiveLearning() {
    try {
        const status = await fetchJson("/adaptive-learning/status");
        const running = updateAdaptiveStatus(status);
        if (!running && adaptivePollId !== null) {
            window.clearInterval(adaptivePollId);
            adaptivePollId = null;
            await refreshAdaptiveLearning();
            showToast(
                status.error || status.message,
                status.status === "failed",
            );
        }
    } catch (error) {
        showToast(error.message, true);
    }
}

function scoreText(correct, settled, accuracy) {
    if (!settled) return "0 settled";
    return `${correct}/${settled} (${Number(accuracy).toFixed(2)}%)`;
}

function updateSelfTraining(data) {
    selfTrainingSymbols = data.stocks.map((stock) => stock.symbol);
    const aggregate = data.aggregate;
    document.getElementById("self-raw-accuracy").textContent =
        aggregate.accuracy === null
            ? "--%"
            : `${Number(aggregate.accuracy).toFixed(2)}%`;
    document.getElementById("self-actionable-accuracy").textContent =
        aggregate.actionable_accuracy === null
            ? "--%"
            : `${Number(aggregate.actionable_accuracy).toFixed(2)}%`;
    document.getElementById("self-settled").textContent = aggregate.settled;
    document.getElementById("self-pending").textContent = aggregate.pending;
    document.getElementById("self-judgement").textContent =
        aggregate.judgement;
    document.getElementById("self-training-summary").textContent =
        `${data.stocks.length}/${data.maximum_stocks} stocks selected. ` +
        `Automatic checks run about every ` +
        `${Math.round(data.interval_seconds / 60)} minute(s); full retraining ` +
        `starts after ${data.minimum_new_rows} new true labels. ` +
        `${data.manager_message}`;

    const watchlistBody = document.getElementById("self-watchlist-body");
    watchlistBody.innerHTML = data.stocks.length
        ? data.stocks.map((stock) => `
            <tr>
                <td>
                    <button class="symbol-link" data-symbol="${stock.symbol}">
                        ${stock.symbol.replace(".NS", "")}
                    </button>
                </td>
                <td>
                    <span class="result ${
                        stock.model_current ? "correct" : "pending"
                    }">
                        ${stock.model_current ? "Ready" : "Needs training"}
                    </span>
                </td>
                <td>${stock.last_cycle_status || "Waiting"}</td>
                <td>
                    ${scoreText(
                        stock.metrics.correct,
                        stock.metrics.settled,
                        stock.metrics.accuracy,
                    )}
                </td>
                <td>
                    ${stock.metrics.edge_over_baseline === null
                        ? stock.metrics.judgement
                        : `${stock.metrics.edge_over_baseline >= 0 ? "+" : ""}` +
                          `${Number(stock.metrics.edge_over_baseline).toFixed(2)}% ` +
                          `(${stock.metrics.judgement})`}
                </td>
                <td>
                    ${scoreText(
                        stock.metrics.actionable_correct,
                        stock.metrics.actionable_settled,
                        stock.metrics.actionable_accuracy,
                    )}
                </td>
                <td>
                    <button
                        class="remove-watch-button"
                        data-remove-symbol="${stock.symbol}"
                    >Remove</button>
                </td>
            </tr>
        `).join("")
        : '<tr><td colspan="7">No stocks selected.</td></tr>';

    const predictionsBody = document.getElementById(
        "self-predictions-body"
    );
    predictionsBody.innerHTML = data.recent_predictions.length
        ? data.recent_predictions.slice(0, 20).map((row) => `
            <tr>
                <td>${row.symbol.replace(".NS", "")}</td>
                <td class="${row.model_prediction.toLowerCase()}">
                    ${row.model_prediction}
                </td>
                <td>${row.displayed_signal}</td>
                <td>${Number(row.confidence).toFixed(2)}%</td>
                <td>${row.actual_direction || "--"}</td>
                <td>${paperResult({
                    status: row.status,
                    correct: row.correct,
                })}</td>
            </tr>
        `).join("")
        : '<tr><td colspan="6">No forecasts yet.</td></tr>';

    const cyclesBody = document.getElementById("self-cycles-body");
    cyclesBody.innerHTML = data.recent_cycles.length
        ? data.recent_cycles.slice(0, 20).map((cycle) => `
            <tr title="${cycle.message}">
                <td>${cycle.symbol.replace(".NS", "")}</td>
                <td>${cycle.action.replaceAll("_", " ")}</td>
                <td>${cycle.new_labeled_rows}</td>
                <td>${cycle.prediction || "--"}</td>
                <td>${new Date(cycle.finished_at).toLocaleString()}</td>
            </tr>
        `).join("")
        : '<tr><td colspan="5">No cycles yet.</td></tr>';

    const running = data.manager_status === "running";
    runSelfTrainingButton.disabled = running;
    runSelfTrainingButton.textContent = running
        ? `Learning ${data.current_symbol || ""}...`
        : "Run selected learning cycle";
    return running;
}

async function refreshSelfTraining() {
    const data = await fetchJson("/self-training");
    const running = updateSelfTraining(data);
    if (running && selfTrainingPollId === null) {
        selfTrainingPollId = window.setInterval(
            () => pollSelfTraining(),
            3000,
        );
    }
    return data;
}

async function saveSelfTrainingWatchlist(symbols) {
    const data = await fetchJson("/self-training/watchlist", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ symbols }),
    });
    updateSelfTraining(data);
}

async function addCurrentToSelfTraining() {
    const symbol = activeSymbol();
    if (selfTrainingSymbols.includes(symbol)) {
        showToast(`${symbol} is already selected.`);
        return;
    }
    await saveSelfTrainingWatchlist([...selfTrainingSymbols, symbol]);
    showToast(`${symbol} added to true-label self-training.`);
}

async function removeSelfTrainingSymbol(symbol) {
    await saveSelfTrainingWatchlist(
        selfTrainingSymbols.filter((item) => item !== symbol)
    );
    showToast(`${symbol} removed from self-training.`);
}

async function runSelfTraining() {
    const result = await fetchJson("/self-training/run", { method: "POST" });
    showToast(result.message);
    await refreshSelfTraining();
    if (result.status === "running" && selfTrainingPollId === null) {
        selfTrainingPollId = window.setInterval(
            () => pollSelfTraining(),
            3000,
        );
    }
}

async function pollSelfTraining() {
    try {
        const status = await fetchJson("/self-training/status");
        await refreshSelfTraining();
        if (
            status.status !== "running"
            && selfTrainingPollId !== null
        ) {
            window.clearInterval(selfTrainingPollId);
            selfTrainingPollId = null;
            showToast(status.message, status.failed > 0);
        }
    } catch (error) {
        showToast(error.message, true);
    }
}

async function refreshMarketAndHistory() {
    const symbol = encodeURIComponent(activeSymbol());
    const market = await fetchJson(`/market/${symbol}`);
    const paper = await fetchJson(`/paper-trading/${symbol}?refresh=false`);
    drawChart(market);
    updatePaperTrading(paper);
    await refreshModelQuality();
    document.getElementById("page-symbol").textContent = market.symbol;
}

async function predict() {
    setBusy(true, "Generating prediction...");
    try {
        const symbol = encodeURIComponent(activeSymbol());
        const prediction = await fetchJson(`/predict/${symbol}`);
        updatePrediction(prediction);
        await Promise.all([
            refreshMarketAndHistory(),
            refreshQuote(),
        ]);
        showToast(
            prediction.actionable
                ? "Actionable signal saved for paper evaluation."
                : "NO SIGNAL: prediction was not recorded as a paper trade."
        );
    } catch (error) {
        setStatus("Prediction failed", "error");
        showToast(error.message, true);
    } finally {
        setBusy(false);
    }
}

async function train() {
    setBusy(true, "Training both models...");
    try {
        const symbol = encodeURIComponent(activeSymbol());
        const result = await fetchJson(`/train?symbol=${symbol}`);
        showToast(
            `${result.selected_model} selected for ${result.symbol}.`
        );
        await refreshMarketAndHistory();
    } catch (error) {
        setStatus("Training failed", "error");
        showToast(error.message, true);
    } finally {
        setBusy(false);
    }
}

async function continueTraining() {
    setBusy(true, "Continuing selected model...");
    try {
        const symbol = encodeURIComponent(activeSymbol());
        const result = await fetchJson(
            `/continue-train?symbol=${symbol}&additional_estimators=100`
        );
        showToast(
            `${result.model_name}: ${result.previous_estimators} to ` +
            `${result.total_estimators} estimators using ` +
            `${result.new_labeled_rows} new labeled row(s).`
        );
    } catch (error) {
        setStatus("Continuation skipped", "error");
        showToast(error.message, true);
    } finally {
        setBusy(false);
    }
}

async function backtest() {
    setBusy(true, "Running walk-forward backtest...");
    try {
        const symbol = encodeURIComponent(activeSymbol());
        const result = await fetchJson(`/backtest/${symbol}`);
        updateBacktest(result);
        showToast(`Backtest complete: ${result.win_rate}% win rate.`);
    } catch (error) {
        setStatus("Backtest failed", "error");
        showToast(error.message, true);
    } finally {
        setBusy(false);
    }
}

document.getElementById("apply-symbol").addEventListener("click", () => {
    loadSelectedSymbol().catch((error) => showToast(error.message, true));
});

stockSearch.addEventListener("input", renderStockResults);
stockSearch.addEventListener("focus", renderStockResults);
stockSearch.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
        event.preventDefault();
        loadSelectedSymbol().catch((error) => showToast(error.message, true));
    }
    if (event.key === "Escape") closeStockResults();
});
stockResults.addEventListener("click", (event) => {
    const result = event.target.closest("[data-symbol]");
    if (!result) return;
    stockSearch.value = result.dataset.symbol;
    loadSelectedSymbol().catch((error) => showToast(error.message, true));
});
document.addEventListener("click", (event) => {
    if (!event.target.closest(".stock-search")) closeStockResults();
});
predictButton.addEventListener("click", predict);
trainButton.addEventListener("click", train);
continueTrainButton.addEventListener("click", continueTraining);
backtestButton.addEventListener("click", backtest);
scanButton.addEventListener("click", prepareAndScanUniverse);
scanRefreshButton.addEventListener("click", scanMarket);
prepareScanButton.addEventListener("click", prepareAndScanUniverse);
addSelfTrainingButton.addEventListener("click", () => {
    addCurrentToSelfTraining().catch(
        (error) => showToast(error.message, true)
    );
});
runSelfTrainingButton.addEventListener("click", () => {
    runSelfTraining().catch((error) => showToast(error.message, true));
});
refreshSelfTrainingButton.addEventListener("click", () => {
    refreshSelfTraining().catch((error) => showToast(error.message, true));
});
adaptiveLearningButton.addEventListener("click", () => {
    startAdaptiveLearning().catch(
        (error) => showToast(error.message, true)
    );
});
adaptiveRefreshButton.addEventListener("click", () => {
    refreshAdaptiveLearning().catch(
        (error) => showToast(error.message, true)
    );
});
document.getElementById("scan-universe").addEventListener(
    "change",
    (event) => {
        const selectedText =
            event.target.options[event.target.selectedIndex].text;
        scanButton.textContent = `Build & scan ${selectedText}`;
        scanRefreshButton.textContent = "Quick scan trained only";
    }
);
document.querySelector(".scanner-card").addEventListener("click", (event) => {
    const link = event.target.closest(".symbol-link");
    if (!link) return;
    stockSearch.value = link.dataset.symbol;
    loadSelectedSymbol().catch((error) => showToast(error.message, true));
});
document.querySelector(".self-training-card").addEventListener(
    "click",
    (event) => {
        const removeButton = event.target.closest("[data-remove-symbol]");
        if (removeButton) {
            removeSelfTrainingSymbol(
                removeButton.dataset.removeSymbol
            ).catch((error) => showToast(error.message, true));
            return;
        }
        const link = event.target.closest(".symbol-link");
        if (!link) return;
        stockSearch.value = link.dataset.symbol;
        loadSelectedSymbol().catch(
            (error) => showToast(error.message, true)
        );
    }
);

Promise.all([
    refreshMarketAndHistory(),
    refreshQuote(true),
    pollPreparation(),
    refreshSelfTraining(),
    refreshAdaptiveLearning(),
    pollAdaptiveLearning(),
]).catch((error) => showToast(error.message, true));

window.setInterval(() => {
    if (!document.hidden) refreshQuote();
}, quoteRefreshMs);

document.addEventListener("visibilitychange", () => {
    if (!document.hidden) refreshQuote();
});
