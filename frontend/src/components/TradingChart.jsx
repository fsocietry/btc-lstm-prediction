import React, { useEffect, useRef } from "react";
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

    chartContainerRef.current.innerHTML = "";

    const chart = createChart(chartContainerRef.current, {
      layout: {
        background: { type: ColorType.Solid, color: "rgba(0, 0, 0, 0)" },
        textColor: "rgba(40, 44, 56, 0.65)",
        fontFamily:
          "-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
      },
      grid: {
        vertLines: { color: "rgba(20, 24, 40, 0.06)" },
        horzLines: { color: "rgba(20, 24, 40, 0.06)" },
      },
      width: chartContainerRef.current.clientWidth,
      height: 500,
      timeScale: {
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 20,
        barSpacing: 6,
        borderColor: "rgba(20, 24, 40, 0.1)",
      },
      rightPriceScale: {
        borderColor: "rgba(20, 24, 40, 0.1)",
      },
      crosshair: {
        vertLine: { color: "rgba(40, 44, 56, 0.35)", labelBackgroundColor: "#3a3f4b" },
        horzLine: { color: "rgba(40, 44, 56, 0.35)", labelBackgroundColor: "#3a3f4b" },
      },
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#1fab7a",
      downColor: "#e0506a",
      borderVisible: false,
      wickUpColor: "#1fab7a",
      wickDownColor: "#e0506a",
    });

    const lineSeries = chart.addSeries(LineSeries, {
      color: "#f5a300",
      lineWidth: 3,

      lineStyle: 1,
      lineType: 0,

      pointMarkersVisible: true,
      pointMarkersRadius: 4,
      crosshairMarkerVisible: true,
      crosshairMarkerRadius: 6,
      crosshairMarkerBorderColor: "#ffffff",
      crosshairMarkerBackgroundColor: "#f5a300",

      title: "LSTM Prediction",
      lastValueVisible: true,
      priceLineVisible: true,
      priceLineColor: "#f5a300",
      priceLineStyle: 1,
    });

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    lineSeriesRef.current = lineSeries;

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

  useEffect(() => {
    if (!chartRef.current) return;

    const tzOffsetSeconds = -(new Date().getTimezoneOffset()) * 60;

    if (candleSeriesRef.current && data && data.length > 0) {
      const localData = data.map((d) => ({ ...d, time: d.time + tzOffsetSeconds }));
      candleSeriesRef.current.setData(localData);
    }

    if (lineSeriesRef.current && forecast && forecast.length > 0) {
      const localForecast = forecast.map((d) => ({ ...d, time: d.time + tzOffsetSeconds }));
      lineSeriesRef.current.setData(localForecast);
    }

    if (data && data.length > 0 && !chartRef.current.fitted) {
      chartRef.current.timeScale().fitContent();
      chartRef.current.fitted = true;
    }
  }, [data, forecast]);

  return (
    <div
      ref={chartContainerRef}
      style={{ width: "100%", height: "100%", minHeight: "450px" }}
    />
  );
};
