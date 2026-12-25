// TA chart: candles plus the found patterns of one asset; clicking a pattern draws its
// pivots, its entry, stop and target, and zooms to it. Data from /api/ta/chart/<asset>.
var TA_GREEN = "#00ffa3", TA_RED = "#ff3b5c", TA_GREY = "#7a8aa0";

function taFmt(v) {
  if (v === null || v === undefined) return "-";
  var a = Math.abs(v);
  return a >= 1000 ? v.toFixed(0) : a >= 10 ? v.toFixed(2) : a >= 1 ? v.toFixed(3) : v.toPrecision(4);
}

function taStateText(f) {
  var s = f.state === "target" ? "target hit" : f.state === "stop" ? "stopped out" : "open";
  if (f.state === "open" && f.moved_atr !== null) s += " (" + (f.moved_atr >= 0 ? "+" : "") + f.moved_atr.toFixed(1) + " ATR)";
  return s;
}

function taNice(edge, v, dir) {
  // pad the axis edge by 3% of the range and round to a tidy step
  var pad = (v.max - v.min || Math.abs(edge) || 1) * 0.03, x = edge + dir * pad;
  var step = Math.pow(10, Math.floor(Math.log10(Math.abs(v.max - v.min) || 1)) - 1);
  return (dir < 0 ? Math.floor(x / step) : Math.ceil(x / step)) * step;
}

function taPivotTags(f) {
  if (!f || !f.name) return null;
  if (f.name === "harmonic_fivezero") return ["0", "X", "A", "B", "C", "D"];
  if (f.name.indexOf("harmonic_") === 0) return ["X", "A", "B", "C", "D"];
  if (f.name === "abcd") return ["A", "B", "C", "D"];
  if (f.name === "wolfe") return ["1", "2", "3", "4", "5"];
  if (f.name === "three_drives") return ["0", "D1", "C1", "D2", "C2", "D3"];
  return null;
}

function taOverlay(f, dates) {
  // echarts series drawing one found pattern
  var col = f.proven ? (f.side > 0 ? TA_GREEN : TA_RED) : TA_GREY;
  var dash = f.proven ? "solid" : "dashed";
  var out = [];
  var tags = taPivotTags(f);
  var line = function (pts, smooth, useTags) {
    var ser = { type: "line", data: pts.map(function (p) { return [p[0], p[1]]; }), smooth: !!smooth,
      symbol: "circle", symbolSize: 6, z: 5, lineStyle: { color: col, width: 2, type: dash },
      itemStyle: { color: col }, tooltip: { show: false } };
    if (useTags && tags && pts.length === tags.length) {
      ser.label = {
        show: true,
        color: col,
        fontSize: 10,
        fontWeight: "bold",
        position: "top",
        formatter: function (par) { return tags[par.dataIndex] || ""; }
      };
    }
    out.push(ser);
  };
  if (f.draw === "rails") {
    line(f.points.filter(function (p) { return p[2] === "H"; }));
    line(f.points.filter(function (p) { return p[2] === "L"; }));
  } else if (f.points.length) {
    line(f.points, f.draw === "curve", true);
  }
  var last = dates[dates.length - 1];
  var lv = function (y, name, c, type) {
    return [{ coord: [f.date, y], name: name, lineStyle: { color: c, type: type, width: 1.5 },
              label: { formatter: name + " " + taFmt(y), color: c, position: "end" } }, { coord: [last, y] }];
  };
  var lines = [lv(f.entry, "entry", col, "solid"), lv(f.target, "target", TA_GREEN, "dotted")];
  if (f.stop !== null) lines.push(lv(f.stop, "stop", TA_RED, "dotted"));
  var mark = { type: "line", data: [], z: 6, tooltip: { show: false },
    markLine: { symbol: "none", data: lines },
    markPoint: { symbol: f.side > 0 ? "triangle" : "pin", symbolSize: 14, itemStyle: { color: col },
      data: [{ coord: [f.date, f.entry], value: f.side > 0 ? "L" : "S" }] } };
  if (f.box) {
    var candle = f.name.indexOf("cdl_") === 0;
    var boxCol = f.proven ? col : "#b8c4d6";       // unproven: a light frame, still easy to see
    mark.markArea = { silent: true,
      itemStyle: { color: boxCol, opacity: candle ? 0.22 : 0.14, borderColor: boxCol, borderWidth: 2,
                   borderType: f.proven ? "solid" : "dashed" },
      label: { show: true, position: "top", color: boxCol, fontSize: 11,
               formatter: candle ? f.label.split(" (")[0].split(" /")[0] : "" },
      data: [[{ coord: [f.box[0], f.box[2]] }, { coord: [f.box[1], f.box[3]] }]] };
  }
  out.push(mark);
  return out;
}

function taChart(hostId, listId, asset, open) {
  // open {tf, want}: draw that pattern now (the preview under the Found now table); without
  // it the page hash "#ta-<name>-<date>" or "#ta1h-<name>-<stamp>" says which
  var host = document.getElementById(hostId), list = document.getElementById(listId);
  if (!host || !list || typeof echarts === "undefined") return;
  var old = echarts.getInstanceByDom(host);
  if (old) old.dispose();
  var chart = echarts.init(host, null, { renderer: "canvas" });
  var hash = [];
  if (open) {
    hash = [null, open.tf === "1h" ? "1h" : undefined, open.want];
  } else {
    try { hash = decodeURIComponent(location.hash).match(/^#ta(1h)?-(.+)$/) || []; } catch (e) { hash = []; }
  }
  var WINDOWS = { d: [1, 5, 20], "1h": [1, 8, 24] };
  var state = { tf: hash[1] ? "1h" : "d", days: 0, provenOnly: false, data: null, pick: null };
  state.days = WINDOWS[state.tf][2];
  var dates = [];

  function draw() {
    var d = state.data;
    dates = d.bars.map(function (b) { return b[0]; });
    var series = [{ type: "candlestick", data: d.bars.map(function (b) { return [b[1], b[2], b[3], b[4]]; }),
      itemStyle: { color: TA_GREEN, color0: TA_RED, borderColor: TA_GREEN, borderColor0: TA_RED } }];
    var f = state.pick;
    if (f) series = series.concat(taOverlay(f, dates));
    // the entry, stop and target must fit on the price axis even when price is far from them
    var lv = f ? [f.entry, f.target].concat(f.stop !== null ? [f.stop] : []) : [];
    var start = 0;
    if (f) {
      var first = f.points.length ? f.points[0][0] : f.box ? f.box[0] : f.date;
      var i = Math.max(0, dates.indexOf(first) - 10);
      start = 100 * i / Math.max(1, dates.length - 1);
    }
    var isLight = document.documentElement.dataset.theme === "light";
    var axisCol = isLight ? "#94a3b8" : "#3a4558";
    var labelCol = isLight ? "#334155" : "#9aa8be";
    var splitCol = isLight ? "#e2e8f0" : "#1c2230";
    var tipBg = isLight ? "#ffffff" : "#0f172a";
    var tipBorder = isLight ? "#cbd5e1" : "#334155";
    var tipText = isLight ? "#0f172a" : "#e2e8f0";
    chart.setOption({
      animation: false, backgroundColor: "transparent",
      grid: { left: 8, right: 70, top: 16, bottom: 48, containLabel: true },
      tooltip: { trigger: "axis", axisPointer: { type: "cross" }, backgroundColor: tipBg, borderColor: tipBorder, textStyle: { color: tipText } },
      xAxis: { type: "category", data: dates, axisLine: { lineStyle: { color: axisCol } }, axisLabel: { color: labelCol } },
      yAxis: { scale: true, position: "right", splitLine: { lineStyle: { color: splitCol } },
               min: function (v) { return taNice(Math.min.apply(null, [v.min].concat(lv)), v, -1); },
               max: function (v) { return taNice(Math.max.apply(null, [v.max].concat(lv)), v, 1); },
               axisLine: { lineStyle: { color: axisCol } }, axisLabel: { color: labelCol } },
      dataZoom: [{ type: "inside", start: start, end: 100 }, { type: "slider", start: start, end: 100, height: 18 }],
      series: series,
    }, true);
  }

  function renderList() {
    var rows = state.data.found.filter(function (f) { return !state.provenOnly || f.proven; });
    list.innerHTML = "";
    if (!rows.length) {
      list.innerHTML = '<p class="empty">No pattern broke out in the last ' + state.days +
        (state.tf === "1h" ? " hourly" : " daily") + " bar(s).</p>";
      return;
    }
    rows.forEach(function (f) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "ta-found" + (f.proven ? " ta-found-proven" : "") + (state.pick === f ? " is-on" : "");
      var side = f.side > 0 ? '<span class="t-buy">LONG</span>' : '<span class="t-sell">SHORT</span>';
      var proof = f.proven ? "<b>proven</b>" + (f.edge !== null && f.edge !== undefined ? " " + (f.edge >= 0 ? "+" : "") + f.edge.toFixed(2) + " ATR" : "")
                           : '<span class="dim">no better than chance</span>';
      b.innerHTML = '<span class="ta-found-name">' + f.label + "</span> " + side +
        ' <span class="dim">' + (f.mode === "counter" ? "against trend" : f.mode === "trend" ? "with trend" : "") +
        "</span><br><span class=\"mono dim\">" + f.date + " | entry " + taFmt(f.entry) + " | stop " + taFmt(f.stop) +
        " | target " + taFmt(f.target) + " | " + taStateText(f) + "</span><br>" + proof;
      b.addEventListener("click", function () { state.pick = f; renderList(); draw(); });
      list.appendChild(b);
    });
  }

  function load() {
    fetch("/api/ta/chart/" + encodeURIComponent(asset) + "?days=" + state.days + "&timeframe=" + state.tf)
      .then(function (r) { return r.json(); })
      .then(function (d) {
        state.data = d;
        var want = hash[2];
        state.pick = d.found.find(function (f) { return want && (f.name + "-" + f.date) === want; }) ||
                     d.found.find(function (f) { return f.proven; }) || null;
        renderList();
        draw();
      })
      .catch(function () { list.innerHTML = '<p class="empty">TA chart failed to load.</p>'; });
  }

  var daysBox = document.getElementById("ta-days");
  function daysButtons() {
    if (!daysBox) return;
    daysBox.innerHTML = "";
    WINDOWS[state.tf].forEach(function (n) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "fbtn" + (n === state.days ? " active" : "");
      b.textContent = n + (state.tf === "1h" ? " h" : " d");
      b.addEventListener("click", function () { state.days = n; daysButtons(); load(); });
      daysBox.appendChild(b);
    });
  }
  var tfs = document.querySelectorAll("[data-ta-tf]");
  function tfButtons() {
    tfs.forEach(function (x) { x.classList.toggle("active", x.getAttribute("data-ta-tf") === state.tf); });
  }
  tfs.forEach(function (b) {
    b.addEventListener("click", function () {
      state.tf = b.getAttribute("data-ta-tf");
      state.days = WINDOWS[state.tf][2];
      hash = [];              // the deep link named a pattern of the other timeframe
      tfButtons();
      daysButtons();
      load();
    });
  });
  tfButtons();
  daysButtons();
  var only = document.getElementById("ta-proven-only");
  if (only) only.addEventListener("change", function () { state.provenOnly = only.checked; renderList(); });
  window.addEventListener("resize", function () { if (!chart.isDisposed()) chart.resize(); });
  load();
  return chart;
}
