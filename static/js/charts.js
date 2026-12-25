// ECharts helper layer for the Atratus dashboard. Each helper takes a DOM id
// plus plain data and renders one chart. No build step; echarts.min.js loads first.
function gtGauge(id, score, label) {
  var el = document.getElementById(id);
  if (!el || typeof echarts === "undefined") return;
  var chart = echarts.init(el);
  chart.setOption({
    series: [{
      type: "gauge", min: 0, max: 100, progress: { show: true, width: 14 },
      axisLine: { lineStyle: { width: 14, color: [
        [0.25, "#e5484d"], [0.5, "#f5a623"], [0.75, "#9aa0a6"], [1, "#30a46c"]] } },
      pointer: { width: 5 },
      detail: { valueAnimation: true, formatter: label, fontSize: 18, offsetCenter: [0, "70%"] },
      data: [{ value: score }],
    }],
  });
  window.addEventListener("resize", function () { chart.resize(); });
}

function gtCandles(id, ohlc) {
  // ohlc: [{date, open, close, low, high}, ...]
  var el = document.getElementById(id);
  if (!el || typeof echarts === "undefined") return;
  var chart = echarts.init(el);
  var dates = ohlc.map(function (r) { return r.date; });
  var bars = ohlc.map(function (r) { return [r.open, r.close, r.low, r.high]; });
  chart.setOption({
    tooltip: { trigger: "axis" },
    xAxis: { type: "category", data: dates, scale: true },
    yAxis: { scale: true },
    dataZoom: [{ type: "inside" }, { type: "slider" }],
    series: [{ type: "candlestick", data: bars,
      itemStyle: { color: "#30a46c", color0: "#e5484d",
        borderColor: "#30a46c", borderColor0: "#e5484d" } }],
  });
  window.addEventListener("resize", function () { chart.resize(); });
}

function gtLine(id, series) {
  // series: {labels: [...], values: [...]}
  var el = document.getElementById(id);
  if (!el || typeof echarts === "undefined") return;
  var chart = echarts.init(el);
  chart.setOption({
    tooltip: { trigger: "axis" },
    xAxis: { type: "category", data: series.labels },
    yAxis: { type: "value" },
    series: [{ type: "line", smooth: true, areaStyle: {}, data: series.values }],
  });
  window.addEventListener("resize", function () { chart.resize(); });
}

function gtHeatmap(id, p) {
  // p: {xLabels, yLabels, data: [[x, y, value], ...], min, max, colorMin?, colorMax?, unit?, isCorr?}
  var el = document.getElementById(id);
  if (!el || typeof echarts === "undefined") return;
  var chart = echarts.init(el);
  var isCorr = !!p.isCorr;
  var unit = p.unit || "";
  var cMin = (p.colorMin !== undefined && p.colorMin !== null) ? p.colorMin : p.min;
  var cMax = (p.colorMax !== undefined && p.colorMax !== null) ? p.colorMax : p.max;
  var nRows = (p.yLabels && p.yLabels.length) || 1;
  var nCols = (p.xLabels && p.xLabels.length) || 1;

  var isLight = document.documentElement.dataset.theme === "light";
  // Keep original values for tooltips; style diagonal neutrally on correlation matrices
  var seriesData = (p.data || []).map(function (pt) {
    var x = pt[0], y = pt[1], v = pt[2];
    if (isCorr && x === y) {
      return {
        value: [x, y, v],
        itemStyle: { color: isLight ? "#e2e8f0" : "#192130" },
        label: { color: isLight ? "#64748b" : "#4e5d75" }
      };
    }
    return [x, y, v];
  });

  var labelSize = isCorr ? (nCols > 18 ? 9 : 10) : 10;

  chart.setOption({
    tooltip: {
      position: "top",
      backgroundColor: isLight ? "#ffffff" : "#141a24",
      borderColor: isLight ? "#cbd5e1" : "#283346",
      textStyle: { color: isLight ? "#0f172a" : "#e6ecf5", fontSize: 12 },
      formatter: function (params) {
        var val = params.value;
        var xLbl = (p.xLabels && p.xLabels[val[0]]) || "";
        var yLbl = (p.yLabels && p.yLabels[val[1]]) || "";
        var num = Number(val[2]);
        var sign = num > 0 ? "+" : "";
        var sep = isCorr ? " &times; " : " &middot; ";
        return "<b>" + yLbl + sep + xLbl + "</b><br/>" + sign + num.toFixed(2) + unit;
      }
    },
    grid: {
      left: isCorr ? 78 : 132,
      right: 16,
      top: 12,
      bottom: isCorr ? 84 : 58
    },
    xAxis: {
      type: "category",
      data: p.xLabels,
      splitArea: { show: false },
      axisLine: { lineStyle: { color: isLight ? "#cbd5e1" : "#283346" } },
      axisLabel: {
        rotate: isCorr ? 45 : 0,
        fontSize: isCorr ? 10 : 11,
        color: isLight ? "#334155" : "#9aa8be",
        interval: 0
      }
    },
    yAxis: {
      type: "category",
      data: p.yLabels,
      inverse: isCorr,
      splitArea: { show: false },
      axisLine: { lineStyle: { color: isLight ? "#cbd5e1" : "#283346" } },
      axisLabel: {
        fontSize: isCorr ? 10 : 11,
        color: isLight ? "#0f172a" : "#cfd8e6",
        interval: 0
      }
    },
    visualMap: {
      min: cMin,
      max: cMax,
      calculable: true,
      orient: "horizontal",
      left: "center",
      bottom: 4,
      textStyle: { color: isLight ? "#334155" : "#9aa8be", fontSize: 10 },
      inRange: { color: isLight
        ? ["#dc2626", "#f87171", "#f8fafc", "#34d399", "#059669"]
        : ["#c93b42", "#5c232b", "#141a24", "#1b4d38", "#2eb872"] }
    },
    series: [{
      type: "heatmap",
      data: seriesData,
      itemStyle: {
        borderColor: isLight ? "rgba(255, 255, 255, 0.9)" : "rgba(11, 15, 23, 0.75)",
        borderWidth: 1
      },
      label: {
        show: nRows <= 26 && nCols <= 26,
        fontSize: labelSize,
        color: isLight ? "#0f172a" : "#eef3fb",
        formatter: function (params) {
          var val = params.value;
          if (isCorr && val[0] === val[1]) return "—";
          var num = Number(val[2]);
          if (isNaN(num)) return "";
          if (isCorr) {
            if (Math.abs(num) < 0.05) return "0";
            return (num > 0 ? "" : "-") + Math.abs(num).toFixed(2).replace(/^0/, "");
          }
          return (num > 0 ? "+" : "") + num.toFixed(1) + "%";
        }
      },
      emphasis: {
        itemStyle: { borderColor: "#e3a23a", borderWidth: 1.5 }
      }
    }]
  });
  window.addEventListener("resize", function () { chart.resize(); });
}

function gtBars(id, labels, values) {
  var el = document.getElementById(id);
  if (!el || typeof echarts === "undefined") return;
  var chart = echarts.init(el);
  chart.setOption({
    tooltip: { trigger: "axis" },
    xAxis: { type: "category", data: labels },
    yAxis: { type: "value" },
    series: [{ type: "bar", data: values }],
  });
  window.addEventListener("resize", function () { chart.resize(); });
}
