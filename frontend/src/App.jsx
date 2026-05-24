import React, { useState, useEffect } from "react";
import axios from "axios";
import { TradingChart } from "./components/TradingChart";

function App() {
  const [timeframe, setTimeframe] = useState("1h");
  const [historyData, setHistoryData] = useState([]);
  const [forecastData, setForecastData] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [status, setStatus] = useState("idle");
  // Jejak prediksi t+1 yang terakumulasi sepanjang sesi
  const [predictionTrail, setPredictionTrail] = useState([]);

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
        setForecastData(response.data.forecast || []);
        setMetrics(response.data.metrics || {});
        setLoading(false);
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

  // Reset jejak saat timeframe berganti
  useEffect(() => {
    setPredictionTrail([]);
  }, [timeframe]);

  // Format Currency
  const fmtPrice = (val) =>
    val
      ? `$${val.toLocaleString(undefined, {
          minimumFractionDigits: 2,
          maximumFractionDigits: 2,
        })}`
      : "-";

  // Hitung t+1: titik forecast pertama yang waktunya setelah candle terakhir
  const lastCandle = historyData[historyData.length - 1];
  const nextForecast = lastCandle
    ? forecastData.find((f) => f.time > lastCandle.time)
    : null;

  // Simpan nextForecast ke trail setiap kali ada nilai baru (waktu berbeda)
  useEffect(() => {
    if (!nextForecast) return;
    setPredictionTrail((prev) => {
      if (prev.some((p) => p.time === nextForecast.time)) return prev;
      return [...prev, { time: nextForecast.time, value: nextForecast.value }]
        .sort((a, b) => a.time - b.time);
    });
  }, [nextForecast?.time]);

  // Garis biru: anchor dari candle terakhir + semua jejak prediksi t+1
  const forecastLine = (() => {
    if (!lastCandle || !nextForecast) return [];
    const anchor = { time: lastCandle.time, value: lastCandle.close };
    // Hanya ambil titik SETELAH lastCandle agar tidak ada duplikat timestamp
    const trailPoints = predictionTrail.filter((p) => p.time > lastCandle.time);
    const points = trailPoints.length > 0 ? trailPoints : [nextForecast];
    // Gabung dan deduplikasi berdasarkan time, pastikan ascending
    const merged = [anchor, ...points];
    const seen = new Set();
    return merged.filter((p) => {
      if (seen.has(p.time)) return false;
      seen.add(p.time);
      return true;
    });
  })();

  return (
    <div
      style={{
        backgroundColor: "#0b0e11",
        minHeight: "100vh",
        color: "#d1d4dc",
        fontFamily:
          '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif',
        display: "flex",
        flexDirection: "column",
      }}
    >
      {/* --- HEADER --- */}
      <div
        style={{
          padding: "20px 24px",
          borderBottom: "1px solid #2a2e39",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          background: "#151924",
        }}
      >
        <div>
          <h1
            style={{
              margin: 0,
              fontSize: "20px",
              fontWeight: "600",
              color: "#fff",
            }}
          >
            Prediksi Bitcoin
          </h1>
          <div style={{ fontSize: "12px", color: "#787b86", marginTop: "4px" }}>
            LSTM-Powered Prediction Dashboard
          </div>
        </div>

        <div
          style={{
            fontSize: "13px",
            color: status === "error" ? "#f23645" : "#089981",
          }}
        >
          {status === "fetching" ? "Updating..." : "System Operational"}
        </div>
      </div>

      {/* --- MAIN CONTENT --- */}
      <div
        style={{
          padding: "24px",
          flex: 1,
          display: "flex",
          flexDirection: "column",
          gap: "20px",
        }}
      >
        {/* METRICS GRID */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))",
            gap: "15px",
          }}
        >
          {/* Price Card */}
          <MetricCard
            label="Current Price (USD)"
            value={fmtPrice(metrics?.price)}
          />

          {/* Prediksi t+1 */}
          <MetricCard
            label="Prediksi Harga t+1"
            value={fmtPrice(nextForecast?.value)}
            subValue="Next candle LSTM prediction"
          />

          {/* RMSE Card */}
          <MetricCard
            label="RMSE (Root Mean Sq Error)"
            value={
              metrics?.rmse ? metrics.rmse.toLocaleString() : "Analyzing..."
            }
            subValue="Validation on last 100 candles"
          />

          {/* MAE Card */}
          <MetricCard
            label="MAE (Mean Absolute Error)"
            value={metrics?.mae ? metrics.mae.toLocaleString() : "Analyzing..."}
            subValue="Avg deviation per candle"
          />

        </div>
        {/* TIMEFRAME SELECTOR */}
        <div style={{ display: "flex", gap: "8px" }}>
          {timeframes.map((tf) => (
            <button
              key={tf}
              onClick={() => {
                setStatus("fetching");
                setTimeframe(tf);
              }}
              style={{
                padding: "8px 16px",
                backgroundColor: timeframe === tf ? "#2962ff" : "transparent",
                color: timeframe === tf ? "#fff" : "#787b86",
                border:
                  timeframe === tf ? "1px solid #2962ff" : "1px solid #2a2e39",
                cursor: "pointer",
                borderRadius: "4px",
                fontSize: "13px",
                fontWeight: "500",
                transition: "all 0.2s",
              }}
            >
              {tf}
            </button>
          ))}
        </div>

        {/* CHART AREA */}
        <div
          style={{
            flex: 1,
            minHeight: "500px",
            backgroundColor: "#151924",
            borderRadius: "6px",
            border: "1px solid #2a2e39",
            overflow: "hidden",
            position: "relative",
          }}
        >
          {historyData.length > 0 ? (
            <TradingChart data={historyData} forecast={forecastLine} />
          ) : (
            <div
              style={{
                position: "absolute",
                top: "50%",
                left: "50%",
                transform: "translate(-50%, -50%)",
                color: "#787b86",
              }}
            >
              Initializing Data Feed...
            </div>
          )}
        </div>

      </div>
    </div>
  );
}

const MetricCard = ({ label, value, subValue }) => (
  <div
    style={{
      background: "#151924",
      padding: "20px",
      borderRadius: "6px",
      border: "1px solid #2a2e39",
      display: "flex",
      flexDirection: "column",
      justifyContent: "space-between",
    }}
  >
    <div style={{ marginBottom: "12px" }}>
      <span
        style={{
          fontSize: "12px",
          color: "#787b86",
          fontWeight: "500",
          textTransform: "uppercase",
        }}
      >
        {label}
      </span>
    </div>
    <div>
      <div style={{ fontSize: "22px", fontWeight: "600", color: "#e0e3eb" }}>
        {value}
      </div>
      {subValue && (
        <div style={{ fontSize: "11px", color: "#50535e", marginTop: "4px" }}>
          {subValue}
        </div>
      )}
    </div>
  </div>
);

export default App;
