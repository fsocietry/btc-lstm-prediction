import React, { useState, useEffect } from "react";
import axios from "axios";
import { TradingChart } from "./components/TradingChart";
import "./App.css";

function App() {
  const [timeframe, setTimeframe] = useState("1h");
  const [historyData, setHistoryData] = useState([]);
  const [predictionData, setPredictionData] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [status, setStatus] = useState("idle");

  const timeframes = ["1m", "5m", "15m", "1h", "4h", "1d"];

  const fetchData = async () => {
    try {
      setStatus("fetching");
      const apiUrl = import.meta.env.VITE_API_URL || "http://localhost:8000";
      const response = await axios.get(
        `${apiUrl}/api/market-data?timeframe=${timeframe}`
      );

      if (response.data) {
        setHistoryData(response.data.history || []);
        setPredictionData(response.data.prediction || []);
        setMetrics(response.data.metrics || {});
        setStatus("success");
      }
    } catch (error) {
      console.error("Error:", error);
      setStatus("error");
    }
  };

  useEffect(() => {
    fetchData();
    const interval = setInterval(fetchData, 15000);
    return () => clearInterval(interval);
  }, [timeframe]);

  const fmtPrice = (val) =>
    val
      ? `$${val.toLocaleString(undefined, {
          minimumFractionDigits: 2,
          maximumFractionDigits: 2,
        })}`
      : "-";

  const lastCandle = historyData[historyData.length - 1];
  const nextForecast = lastCandle
    ? predictionData.find((p) => p.time > lastCandle.time)
    : null;

  const beatsNaive =
    metrics?.rmse && metrics?.naive_rmse
      ? metrics.rmse < metrics.naive_rmse
      : null;

  const isError = status === "error";
  const statusLabel =
    status === "fetching"
      ? "Updating…"
      : isError
      ? "Connection Error"
      : "System Operational";

  return (
    <div className="app">
      <header className="glass app-header">
        <h1 className="app-title">Prediksi Bitcoin</h1>

        <div
          className={`status-pill ${isError ? "is-error" : ""} ${
            status === "fetching" ? "is-fetching" : ""
          }`}
        >
          <span className="status-dot" />
          {statusLabel}
        </div>
      </header>

      <div className="metrics-grid">
        <MetricCard label="Current Price (USD)" value={fmtPrice(metrics?.price)} />
        <MetricCard
          label="Prediksi Harga t+1"
          value={fmtPrice(nextForecast?.value)}
          subValue="Next candle LSTM prediction"
        />
        <MetricCard
          label="RMSE (Root Mean Sq Error)"
          value={metrics?.rmse ? metrics.rmse.toLocaleString() : "Analyzing…"}
          subValue={
            metrics?.naive_rmse
              ? `Baseline naif: ${metrics.naive_rmse.toLocaleString()} · ${
                  beatsNaive ? "model unggul ✓" : "belum kalahkan baseline"
                }`
              : "Backtest candle tertutup"
          }
        />
        <MetricCard
          label="MAE (Mean Absolute Error)"
          value={metrics?.mae ? metrics.mae.toLocaleString() : "Analyzing…"}
          subValue={
            metrics?.naive_mae
              ? `Baseline naif: ${metrics.naive_mae.toLocaleString()}`
              : "Avg deviation per candle"
          }
        />
      </div>

      <div className="timeframe-switch">
        {timeframes.map((tf) => (
          <button
            key={tf}
            className={`timeframe-btn ${timeframe === tf ? "is-active" : ""}`}
            onClick={() => {
              setStatus("fetching");
              setTimeframe(tf);
            }}
          >
            {tf}
          </button>
        ))}
      </div>

      <div className="glass chart-panel">
        <div className="chart-inner">
          {historyData.length > 0 ? (
            <TradingChart data={historyData} forecast={predictionData} />
          ) : (
            <div className="chart-placeholder">Initializing Data Feed…</div>
          )}
        </div>
      </div>
    </div>
  );
}

const MetricCard = ({ label, value, subValue }) => (
  <div className="glass metric-card">
    <div className="metric-card__glow" />
    <span className="metric-card__label">{label}</span>
    <div className="metric-card__body">
      <div className="metric-card__value">{value}</div>
      {subValue && <div className="metric-card__sub">{subValue}</div>}
    </div>
  </div>
);

export default App;
