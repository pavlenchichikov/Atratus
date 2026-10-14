// /ta and /intraday: the "Found now" table over all assets and the buttons that start the
// history check (scan) and, on /intraday, the hourly bar update. The table's data-tf names
// the timeframe ("d" or "1h"), data-days its default window.
(function () {
  var table = document.getElementById("found-table");
  if (!table) return;
  var tf = table.getAttribute("data-tf") || "d", days = +(table.getAttribute("data-days") || 5);
  var rows = [], timer = null;
  var tbody = table.querySelector("tbody"), note = document.getElementById("ta-found-note");
  var only = document.getElementById("found-proven"), cls = document.getElementById("found-class");
  function f2(v) {
    if (v === null || v === undefined) return "-";
    var a = Math.abs(v);
    return a >= 1000 ? v.toFixed(0) : a >= 10 ? v.toFixed(2) : a >= 1 ? v.toFixed(3) : v.toPrecision(4);
  }
  function esc(t) { var d = document.createElement("div"); d.textContent = t == null ? "" : t; return d.innerHTML; }
  function render() {
    var show = rows.filter(function (r) { return (!only.checked || r.proven) && (!cls.value || r["class"] === cls.value); });
    show.sort(function (x, y) {       // proven first, then the newest breakout
      return (y.proven - x.proven) || (x.date < y.date ? 1 : x.date > y.date ? -1 : 0) || (x.asset < y.asset ? -1 : 1);
    });
    note.textContent = show.length + " of " + rows.length + " found";
    if (!show.length) { tbody.innerHTML = '<tr><td colspan="10" class="empty">Nothing in this window.</td></tr>'; return; }
    tbody.innerHTML = show.slice(0, 500).map(function (r) {
      var since = r.state === "target" ? "target hit" : r.state === "stop" ? "stopped" :
        "open" + (r.moved_atr !== null ? " " + (r.moved_atr >= 0 ? "+" : "") + r.moved_atr.toFixed(1) + " ATR" : "");
      var proof = r.proven ? "<b>proven</b>" + (r.edge != null ? " " + (r.edge >= 0 ? "+" : "") + r.edge.toFixed(2) + " ATR" : "") : "-";
      return '<tr class="ta-row' + (r.proven ? "" : " ta-dim-row") + '" data-asset="' + esc(r.asset) +
        '" data-want="' + esc(r.name + "-" + r.date) + '"><td><a href="/asset/' + encodeURIComponent(r.asset) +
        "#ta" + (tf === "1h" ? "1h" : "") + "-" + encodeURIComponent(r.name + "-" + r.date) + '">' + esc(r.asset) + "</a></td><td>" + esc(r.label) + "</td>" +
        "<td>" + (r.side > 0 ? '<span class="t-buy">LONG</span>' : '<span class="t-sell">SHORT</span>') + "</td>" +
        "<td>" + (r.mode === "trend" ? "with" : r.mode === "counter" ? "against" : "-") + "</td><td>" + r.date + "</td>" +
        "<td>" + f2(r.entry) + "</td><td>" + f2(r.stop) + "</td><td>" + f2(r.target) + "</td><td>" + since +
        "</td><td>" + proof + "</td></tr>";
    }).join("");
  }
  function load() {
    clearTimeout(timer);
    fetch("/api/ta/found?days=" + days + "&timeframe=" + tf).then(function (r) { return r.json(); }).then(function (d) {
      rows = d.rows;
      var have = {};
      rows.forEach(function (r) { have[r["class"]] = 1; });
      var keep = cls.value;
      cls.innerHTML = '<option value="">all classes</option>' + Object.keys(have).sort().map(function (c) {
        return "<option" + (c === keep ? " selected" : "") + ">" + esc(c) + "</option>";
      }).join("");
      render();
      if (!d.ready) {
        note.textContent += d.error ? " (last pass failed: " + d.error + "; retrying)" : " (computing, refreshes itself)";
        timer = setTimeout(load, d.error ? 30000 : 8000);
      }
    }).catch(function () { tbody.innerHTML = '<tr><td colspan="10" class="empty">Failed to load.</td></tr>'; });
  }
  document.querySelectorAll("[data-found-days]").forEach(function (b) {
    b.addEventListener("click", function () {
      days = +b.getAttribute("data-found-days");
      document.querySelectorAll("[data-found-days]").forEach(function (x) { x.classList.toggle("active", x === b); });
      load();
    });
  });
  // a row opens its chart under the table, the pattern drawn; the asset link opens the card
  var preview = document.getElementById("found-preview");
  tbody.addEventListener("click", function (ev) {
    if (ev.target.closest("a")) return;
    var tr = ev.target.closest("tr[data-asset]");
    if (!tr || !preview || typeof taChart === "undefined") return;
    tbody.querySelectorAll("tr.is-on").forEach(function (x) { x.classList.remove("is-on"); });
    tr.classList.add("is-on");
    preview.hidden = false;
    document.getElementById("found-preview-title").textContent = tr.getAttribute("data-asset");
    taChart("found-preview-chart", "found-preview-list", tr.getAttribute("data-asset"),
            { tf: tf, want: tr.getAttribute("data-want") });
    preview.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
  only.addEventListener("change", render);
  cls.addEventListener("change", render);
  load();

  // a background job button: POST starts it, GET reports running / progress / how it ended
  function job(btnId, stateId, url, unit, doneText) {
    var btn = document.getElementById(btnId), st = document.getElementById(stateId);
    if (!btn || !st) return;
    function show(s) {
      btn.disabled = s.running;
      if (s.running) {
        st.textContent = "running since " + s.started + (s.total ? ": " + s.done + " / " + s.total + " " + unit : ": starting");
        setTimeout(poll, 10000);
      } else if (s.why) {
        st.textContent = "not started: " + s.why;
      } else if (s.error) {
        st.textContent = "last run failed: " + s.error + " (log: " + s.log + ")";
      } else if (s.finished) {
        st.textContent = doneText;
      } else if (s.stopped) {
        st.textContent = "last run did not finish (stopped at " + (s.done || 0) + " / " + (s.total || "?") + "): run it again";
      } else {
        st.textContent = "";
      }
    }
    function poll() { fetch(url).then(function (r) { return r.json(); }).then(show); }
    btn.addEventListener("click", function () {
      btn.disabled = true;
      fetch(url, { method: "POST" }).then(function (r) { return r.json(); }).then(show);
    });
    poll();
  }
  job("ta-scan-btn", "ta-scan-state", "/api/ta/scan?timeframe=" + tf, "assets",
      "last run finished; reload the page for the new proofs");
  job("topup-btn", "topup-state", "/api/intraday/topup", "assets",
      "last update finished; reload the page for the new bars");
})();
