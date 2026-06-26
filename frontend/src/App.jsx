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

  useEffect(() => {
    setPredictionTrail([]);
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
    ? forecastData.find((f) => f.time > lastCandle.time)
    : null;

  useEffect(() => {
    if (!nextForecast) return;
    setPredictionTrail((prev) => {
      if (prev.some((p) => p.time === nextForecast.time)) return prev;
      return [...prev, { time: nextForecast.time, value: nextForecast.value }]
        .sort((a, b) => a.time - b.time);
    });
  }, [nextForecast?.time]);

  const forecastLine = (() => {
    if (!lastCandle || !nextForecast) return [];
    const anchor = { time: lastCandle.time, value: lastCandle.close };
    const trailPoints = predictionTrail.filter((p) => p.time > lastCandle.time);
    const points = trailPoints.length > 0 ? trailPoints : [nextForecast];
    const merged = [anchor, ...points];
    const seen = new Set();
    return merged.filter((p) => {
      if (seen.has(p.time)) return false;
      seen.add(p.time);
      return true;
    });
  })();

  const isError = status === "error";

  return (
    <div
      style={{
        minHeight: "100vh",
        display: "flex",
        flexDirection: "column",
        gap: "22px",
        padding: "28px clamp(16px, 4vw, 44px) 36px",
      }}
    >
      <header
        className="glass"
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "16px",
          padding: "20px 26px",
          borderRadius: "var(--radius-lg)",
        }}
      >
        <div>
          <h1
            style={{
              margin: 0,
              fontSize: "21px",
              fontWeight: 600,
              letterSpacing: "0.2px",
              color: "var(--text-primary)",
            }}
          >
            Prediksi Bitcoin
          </h1>
        </div>

        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "9px",
            padding: "8px 15px",
            borderRadius: "999px",
            background: "rgba(255,255,255,0.55)",
            border: "1px solid var(--glass-border)",
            fontSize: "12.5px",
            color: isError ? "var(--down-color)" : "var(--up-color)",
            backdropFilter: "blur(20px)",
          }}
        >
          <span
            style={{
              width: "8px",
              height: "8px",
              borderRadius: "50%",
              background: isError ? "var(--down-color)" : "var(--up-color)",
              boxShadow: `0 0 8px ${isError ? "rgba(224,80,106,0.6)" : "rgba(31,171,122,0.6)"}`,
              animation:
                status === "fetching" ? "drift 1.2s ease-in-out infinite alternate" : "none",
            }}
          />
          {status === "fetching"
            ? "Updating…"
            : isError
            ? "Connection Error"
            : "System Operational"}
        </div>
      </header>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
          gap: "18px",
        }}
      >
        <MetricCard
          label="Current Price (USD)"
          value={fmtPrice(metrics?.price)}
        />
        <MetricCard
          label="Prediksi Harga t+1"
          value={fmtPrice(nextForecast?.value)}
          subValue="Next candle LSTM prediction"
        />
        <MetricCard
          label="RMSE (Root Mean Sq Error)"
          value={metrics?.rmse ? metrics.rmse.toLocaleString() : "Analyzing…"}
          subValue="Validation on last 100 candles"
        />
        <MetricCard
          label="MAE (Mean Absolute Error)"
          value={metrics?.mae ? metrics.mae.toLocaleString() : "Analyzing…"}
          subValue="Avg deviation per candle"
        />
      </div>

      <div
        style={{
          display: "inline-flex",
          alignSelf: "flex-start",
          gap: "4px",
          padding: "5px",
          borderRadius: "999px",
          background: "rgba(255,255,255,0.55)",
          border: "1px solid var(--glass-border)",
          backdropFilter: "blur(24px)",
          WebkitBackdropFilter: "blur(24px)",
          boxShadow: "var(--shadow-soft)",
        }}
      >
        {timeframes.map((tf) => {
          const active = timeframe === tf;
          return (
            <button
              key={tf}
              onClick={() => {
                setStatus("fetching");
                setTimeframe(tf);
              }}
              style={{
                padding: "8px 18px",
                borderRadius: "999px",
                cursor: "pointer",
                fontSize: "13px",
                fontWeight: 600,
                letterSpacing: "0.3px",
                color: active ? "var(--text-primary)" : "var(--text-secondary)",
                background: active
                  ? "rgba(255,255,255,0.78)"
                  : "transparent",
                border: active
                  ? "1px solid rgba(255,255,255,0.9)"
                  : "1px solid transparent",
                backdropFilter: active ? "blur(14px) saturate(180%)" : "none",
                WebkitBackdropFilter: active ? "blur(14px) saturate(180%)" : "none",
                boxShadow: active
                  ? "0 4px 14px rgba(20,24,40,0.12), inset 0 1px 0 rgba(255,255,255,0.95)"
                  : "none",
                transition: "all 0.2s ease",
              }}
            >
              {tf}
            </button>
          );
        })}
      </div>

      <div
        className="glass"
        style={{
          flex: 1,
          minHeight: "520px",
          overflow: "hidden",
          padding: "8px",
        }}
      >
        <div
          style={{
            width: "100%",
            height: "100%",
            minHeight: "500px",
            borderRadius: "calc(var(--radius-lg) - 8px)",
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
                color: "var(--text-secondary)",
                fontSize: "14px",
              }}
            >
              Initializing Data Feed…
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

const MetricCard = ({ label, value, subValue }) => (
  <div
    className="glass"
    style={{
      padding: "22px 22px 20px",
      borderRadius: "var(--radius-md)",
      display: "flex",
      flexDirection: "column",
      gap: "14px",
      minHeight: "118px",
      overflow: "hidden",
    }}
  >
    <div
      style={{
        position: "absolute",
        top: "-40px",
        right: "-40px",
        width: "120px",
        height: "120px",
        borderRadius: "50%",
        background: "#ffffff",
        opacity: 0.5,
        filter: "blur(38px)",
        pointerEvents: "none",
      }}
    />
    <span
      style={{
        fontSize: "11px",
        color: "var(--text-secondary)",
        fontWeight: 600,
        textTransform: "uppercase",
        letterSpacing: "0.6px",
        zIndex: 1,
      }}
    >
      {label}
    </span>
    <div style={{ zIndex: 1 }}>
      <div
        style={{
          fontSize: "25px",
          fontWeight: 700,
          color: "var(--text-primary)",
          letterSpacing: "0.2px",
        }}
      >
        {value}
      </div>
      {subValue && (
        <div
          style={{
            fontSize: "11px",
            color: "var(--text-tertiary)",
            marginTop: "5px",
          }}
        >
          {subValue}
        </div>
      )}
    </div>
  </div>
);

export default App;
