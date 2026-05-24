import React, { useState, useEffect } from "react";
import axios from "axios";
import { TradingChart } from "./components/TradingChart";
import {
  Activity,
  TrendingUp,
  AlertTriangle,
  Cpu,
  Calculator,
  BarChart2,
  CheckCircle,
  RefreshCw,
} from "lucide-react";

function App() {
  const [timeframe, setTimeframe] = useState("1h");
  const [historyData, setHistoryData] = useState([]);
  const [forecastData, setForecastData] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [status, setStatus] = useState("idle"); // idle, fetching, error

  const timeframes = ["1m", "5m", "15m", "1h", "4h", "1d"];

  const fetchData = async () => {
    try {
      setStatus("fetching");
      const response = await axios.get(
        `http://localhost:8000/api/market-data?timeframe=${timeframe}`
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

  // Format Currency
  const fmtPrice = (val) =>
    val
      ? `$${val.toLocaleString(undefined, {
          minimumFractionDigits: 2,
          maximumFractionDigits: 2,
        })}`
      : "-";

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
        <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
          <TrendingUp size={28} color="#f7931a" />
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
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "6px",
                fontSize: "12px",
                color: "#787b86",
                marginTop: "4px",
              }}
            >
              <Activity size={12} />
              <span>LSTM-Powered Prediction Dashboard</span>
            </div>
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "15px" }}>
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: "6px",
              fontSize: "13px",
              color: status === "error" ? "#f23645" : "#089981",
            }}
          >
            {status === "fetching" ? (
              <RefreshCw size={14} className="spin" />
            ) : (
              <CheckCircle size={14} />
            )}
            <span>
              {status === "fetching" ? "Updating..." : "System Operational"}
            </span>
          </div>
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
            icon={<BarChart2 size={16} color="#2962ff" />}
          />

          {/* Algorithm Card */}
          <MetricCard
            label="Model Algorithm"
            value={metrics?.algorithm}
            icon={<Cpu size={16} color="#b22833" />}
            subValue="Keras Backend"
          />

          {/* RMSE Card */}
          <MetricCard
            label="RMSE (Root Mean Sq Error)"
            value={
              metrics?.rmse ? metrics.rmse.toLocaleString() : "Analyzing..."
            }
            icon={<Calculator size={16} color="#f7931a" />}
            subValue="Validation on last 100 candles"
          />

          {/* --- TAMBAHKAN KARTU INI UNTUK MAE --- */}
          <MetricCard
            label="MAE (Mean Absolute Error)"
            value={metrics?.mae ? metrics.mae.toLocaleString() : "Analyzing..."}
            icon={<Activity size={16} color="#ff9800" />} // Icon Orange
            subValue="Avg deviation per trade"
          />
          {/* -------------------------------------- */}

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
            <TradingChart data={historyData} forecast={forecastData} />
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

        {/* DISCLAIMER BANNER */}
        <div
          style={{
            backgroundColor: "rgba(242, 54, 69, 0.1)",
            border: "1px solid rgba(242, 54, 69, 0.3)",
            padding: "16px",
            borderRadius: "6px",
            display: "flex",
            gap: "12px",
            alignItems: "start",
          }}
        >
          <AlertTriangle
            size={20}
            color="#f23645"
            style={{ marginTop: "2px" }}
          />
          <div>
            <h4
              style={{
                margin: "0 0 4px 0",
                fontSize: "14px",
                color: "#f23645",
              }}
            >
              Risk Disclaimer
            </h4>
            <p
              style={{
                margin: 0,
                fontSize: "12px",
                color: "#b2b5be",
                lineHeight: "1.5",
              }}
            >
              Perdagangan aset kripto memiliki tingkat risiko yang tinggi dan
              tidak sesuai untuk semua investor. Prediksi yang dihasilkan oleh
              model kecerdasan buatan (LSTM) ini disediakan semata-mata untuk
              tujuan informasi dan edukasi, serta bukan merupakan saran atau
              rekomendasi keuangan. Kinerja masa lalu, termasuk metrik evaluasi
              seperti RMSE dan MAE yang ditampilkan, tidak menjamin hasil
              di masa mendatang. Seluruh keputusan investasi sepenuhnya menjadi
              tanggung jawab pengguna. Lakukan analisis dan pertimbangan secara
              bijak sebelum berinvestasi.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

// Reusable Component untuk Kartu Metrik
// Ganti komponen MetricCard yang ada di paling bawah file dengan ini:
const MetricCard = ({ label, value, icon, subValue, isError }) => (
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
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: "8px",
        marginBottom: "12px",
      }}
    >
      {icon}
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
      <div
        style={{
          fontSize: "22px",
          fontWeight: "600",
          color: isError ? "#f23645" : "#e0e3eb", // Merah jika data error/kosong
        }}
      >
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
