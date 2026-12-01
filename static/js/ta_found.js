// /ta and /intraday: the "Found now" table over all assets and the buttons that start the
// history check (scan) and, on /intraday, the hourly bar update. The table's data-tf names
// the timeframe ("d" or "1h"), data-days its default window.
(function () {
  var table = document.getElementById("found-table");
  if (!table) return;
  var tf = table.getAttribute("data-tf") || "d", days = +(table.getAttribute("data-days") || 5);
  var rows = [], timer = null, loaded = false, ready = false;
  var tbody = table.querySelector("tbody"), note = document.getElementById("ta-found-note");
  var only = document.getElementById("found-proven"), cls = document.getElementById("found-class");
  var kindSel = document.getElementById("found-kind");
  // the asset search: part of a name filters the table; a whole known name also draws that
  // asset's chart below, so an asset with nothing in the window still shows its patterns
  var search = document.getElementById("found-asset"), known = {}, drawn = null;
  function kindOf(r) {
    if (!r || !r.name) return "chart";
    if (r.name.indexOf("cdl_") === 0) return "candle";
    if (r.name.indexOf("harmonic_") === 0) return "harmonic";
    return "chart";
  }
  try { search.value = new URLSearchParams(location.search).get("asset") || ""; } catch (e) { /* old browser */ }
  fetch("/api/palette").then(function (r) { return r.json(); }).then(function (d) {
    var dl = document.getElementById("found-assets");
    d.assets.forEach(function (a) { known[a] = 1; });
    if (dl) dl.innerHTML = d.assets.map(function (a) { return '<option value="' + esc(a) + '">'; }).join("");
    if (loaded) render();
  });
  function query() { return search.value.trim().toUpperCase(); }
  function f2(v) {
    if (v === null || v === undefined) return "-";
    var a = Math.abs(v);
    return a >= 1000 ? v.toFixed(0) : a >= 10 ? v.toFixed(2) : a >= 1 ? v.toFixed(3) : v.toPrecision(4);
  }
  function esc(t) { var d = document.createElement("div"); d.textContent = t == null ? "" : t; return d.innerHTML; }
  function render() {
    var q = query(), whole = known[q] ? q : null;
    var show = rows.filter(function (r) {
      return (!only.checked || r.proven) && (!cls.value || r["class"] === cls.value) &&
        (!kindSel || !kindSel.value || kindOf(r) === kindSel.value) &&
        (!q || (whole ? r.asset === whole : r.asset.indexOf(q) >= 0));
    });
    show.sort(function (x, y) {       // proven first, then the newest breakout
      return (y.proven - x.proven) || (x.date < y.date ? 1 : x.date > y.date ? -1 : 0) || (x.asset < y.asset ? -1 : 1);
    });
    note.textContent = show.length + " of " + rows.length + " found";
    if (whole && whole !== drawn) openChart(whole);
    if (!show.length) {
      tbody.innerHTML = '<tr><td colspan="10" class="empty">' + (!ready ? "computing..." : whole
        ? "Nothing on " + esc(whole) + " in this window" + (only.checked ? " (proven only)" : "") + "; its chart with every pattern found is below."
        : q ? "No asset matches " + esc(q) + " in this window." : "Nothing in this window.") + "</td></tr>";
      return;
    }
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
      loaded = true;
      ready = d.ready;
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
  var TF_WINDOWS = { d: [1, 5, 20], "1h": [1, 8, 24] };
  function syncWindowButtons() {
    var box = document.getElementById("found-days");
    if (box) {
      var list = TF_WINDOWS[tf] || [1, 5, 20];
      box.innerHTML = list.map(function (n) {
        return '<button type="button" class="fbtn' + (n === days ? " active" : "") + '" data-found-days="' + n + '">' +
          n + (tf === "1h" ? " h" : " d") + "</button>";
      }).join("");
    }
    document.querySelectorAll("[data-found-days]").forEach(function (b) {
      b.addEventListener("click", function () {
        days = +b.getAttribute("data-found-days");
        document.querySelectorAll("[data-found-days]").forEach(function (x) { x.classList.toggle("active", x === b); });
        load();
      });
    });
  }
  syncWindowButtons();
  document.querySelectorAll("[data-found-tf]").forEach(function (b) {
    b.addEventListener("click", function () {
      var nextTf = b.getAttribute("data-found-tf");
      if (!nextTf || nextTf === tf) return;
      tf = nextTf;
      table.setAttribute("data-tf", tf);
      days = (TF_WINDOWS[tf] || [1, 5, 20])[1];
      document.querySelectorAll("[data-found-tf]").forEach(function (x) { x.classList.toggle("active", x === b); });
      syncWindowButtons();
      load();
    });
  });
  // a row opens its chart under the table, the pattern drawn; the asset link opens the card
  var preview = document.getElementById("found-preview");
  function openChart(asset, want) {
    if (!preview || typeof taChart === "undefined") return;
    drawn = asset;
    preview.hidden = false;
    document.getElementById("found-preview-title").textContent = asset;
    taChart("found-preview-chart", "found-preview-list", asset, { tf: tf, want: want });
  }
  tbody.addEventListener("click", function (ev) {
    if (ev.target.closest("a")) return;
    var tr = ev.target.closest("tr[data-asset]");
    if (!tr || !preview) return;
    tbody.querySelectorAll("tr.is-on").forEach(function (x) { x.classList.remove("is-on"); });
    tr.classList.add("is-on");
    openChart(tr.getAttribute("data-asset"), tr.getAttribute("data-want"));
    preview.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
  only.addEventListener("change", render);
  cls.addEventListener("change", render);
  if (kindSel) kindSel.addEventListener("change", render);
  search.addEventListener("input", function () {
    var q = query();
    if (!known[q]) drawn = null;          // a new whole name draws again
    try {                                 // the address keeps the search: a link opens on it
      var u = new URL(location.href);
      if (q) u.searchParams.set("asset", q); else u.searchParams.delete("asset");
      history.replaceState(null, "", u);
    } catch (e) { /* old browser */ }
    if (loaded) render();
  });
  load();

  // a background job button: POST starts it, GET reports running / progress / how it ended
  function job(btnId, stateId, url, unit, doneText) {
    var btn = document.getElementById(btnId), st = document.getElementById(stateId);
    if (!btn || !st) return;
    var wasRunning = false;
    function show(s) {
      btn.disabled = s.running;
      if (s.running) {
        wasRunning = true;
        st.textContent = "running since " + s.started + (s.stage === "verdicts"
          ? ": all " + s.total + " " + unit + " read, now testing the patterns over them (no counter for this step)"
          : s.total ? ": " + s.done + " / " + s.total + " " + unit : ": starting");
        setTimeout(poll, 10000);
      } else if (s.why) {
        wasRunning = false;
        st.textContent = "not started: " + s.why;
      } else if (s.error) {
        wasRunning = false;
        st.textContent = "last run failed: " + s.error + " (log: " + s.log + ")";
      } else if (s.finished) {
        st.textContent = doneText;
        if (wasRunning) {
          wasRunning = false;
          setTimeout(function () { location.reload(); }, 400);
        }
      } else if (s.stopped) {
        wasRunning = false;
        st.textContent = "last run did not finish (stopped at " + (s.done || 0) + " / " + (s.total || "?") + "): run it again";
      } else {
        st.textContent = "";
      }
    }
    function poll() { fetch(url).then(function (r) { return r.json(); }).then(show); }
    btn.addEventListener("click", function () {
      btn.disabled = true;
      wasRunning = true;
      fetch(url, { method: "POST" }).then(function (r) { return r.json(); }).then(show);
    });
    poll();
  }
  job("ta-scan-btn", "ta-scan-state", "/api/ta/scan?timeframe=" + tf, "assets",
      "last run finished; reload the page for the new proofs");
  job("topup-btn", "topup-state", "/api/intraday/topup", "assets",
      "last update finished; reload the page for the new bars");
})();
