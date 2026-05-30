import React, { useEffect, useRef } from "react";
// PERUBAHAN PENTING: Import class series spesifik untuk Versi 5.0
import {
  createChart,
  ColorType,
  CandlestickSeries,
  LineSeries,
} from "lightweight-charts";

export const TradingChart = ({ data, forecast }) => {
  const chartContainerRef = useRef();
  const chartRef = useRef(null);
  const candleSeriesRef = useRef(null);
  const lineSeriesRef = useRef(null);

  useEffect(() => {
    if (!chartContainerRef.current) return;

    // Bersihkan chart lama agar tidak duplikat
    chartContainerRef.current.innerHTML = "";

    // 1. Buat Chart Instance dengan Tema Gelap Profesional
    const chart = createChart(chartContainerRef.current, {
      layout: {
        background: { type: ColorType.Solid, color: "#151924" },
        textColor: "#d1d4dc",
        fontFamily:
          "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
      },
      grid: {
        vertLines: { color: "rgba(42, 46, 57, 0.5)" }, // Grid lebih halus
        horzLines: { color: "rgba(42, 46, 57, 0.5)" },
      },
      width: chartContainerRef.current.clientWidth,
      height: 500, // Default height
      timeScale: {
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 20, // Memberi ruang di kanan untuk prediksi masa depan
        barSpacing: 6, // Jarak antar candle, semakin besar semakin "kaku" terlihatnya
      },
      rightPriceScale: {
        borderColor: "rgba(42, 46, 57, 0.6)",
      },
    });

    // 2. Tambah Candlestick Series (Data Asli)
    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#089981",
      downColor: "#f23645",
      borderVisible: false,
      wickUpColor: "#089981",
      wickDownColor: "#f23645",
    });

    // 3. Tambah Line Series untuk Prediksi (GARIS KAKU/TEGAS)
    const lineSeries = chart.addSeries(LineSeries, {
      color: "#2962ff", // Warna Biru Neon Profesional
      lineWidth: 2, // Ketebalan garis yang pas (tidak terlalu tipis)

      // KONFIGURASI AGAR KAKU:
      lineStyle: 0, // 0 = Solid (Garis utuh tegas, bukan putus-putus)
      crosshairMarkerVisible: false, // Hilangkan titik marker saat di-hover agar lebih bersih
      lineType: 0, // 0 = Simple (Garis lurus kaku antar titik, INI KUNCINYA)

      title: "LSTM Prediction",
      lastValueVisible: true,
      priceLineVisible: false,
    });

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    lineSeriesRef.current = lineSeries;

    // 4. Resize Observer agar responsif
    const resizeObserver = new ResizeObserver((entries) => {
      if (
        entries.length === 0 ||
        entries[0].target !== chartContainerRef.current
      )
        return;
      const newRect = entries[0].contentRect;
      chart.applyOptions({ width: newRect.width, height: newRect.height });
    });

    resizeObserver.observe(chartContainerRef.current);

    return () => {
      resizeObserver.disconnect();
      chart.remove();
    };
  }, []);

  // Update Data saat props berubah
  useEffect(() => {
    if (!chartRef.current) return;

    // lightweight-charts selalu render waktu sebagai UTC.
    // Geser timestamp sesuai timezone lokal agar jam yang tampil = waktu setempat.
    const tzOffsetSeconds = -(new Date().getTimezoneOffset()) * 60;

    if (candleSeriesRef.current && data && data.length > 0) {
      const localData = data.map((d) => ({ ...d, time: d.time + tzOffsetSeconds }));
      candleSeriesRef.current.setData(localData);
    }

    if (lineSeriesRef.current && forecast && forecast.length > 0) {
      const localForecast = forecast.map((d) => ({ ...d, time: d.time + tzOffsetSeconds }));
      lineSeriesRef.current.setData(localForecast);
    }

    // Fit content sekali saja saat data pertama kali masuk
    if (data && data.length > 0 && !chartRef.current.fitted) {
      chartRef.current.timeScale().fitContent();
      chartRef.current.fitted = true; // Flag agar tidak auto-fit terus menerus saat real-time update
    }
  }, [data, forecast]);

  return (
    <div
      ref={chartContainerRef}
      style={{ width: "100%", height: "100%", minHeight: "450px" }}
    />
  );
};
