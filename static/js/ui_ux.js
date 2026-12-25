/* Shared UX enhancements: Simple/Pro mode, Dark/Light/System theme, Clean/FX toggle,
   global watchlist synced with Live pins, accessible sortable tables, toggletips,
   copy-levels feedback, portfolio prefill links, and local timezone formatting. */
(function () {
  "use strict";

  var WL_KEY = "atratus_watchlist";
  var LIVE_PINS_KEY = "atratus_live_pinned_v1";
  var MODE_KEY = "atratus_mode";
  var THEME_KEY = "atratus_theme";
  var FX_KEY = "atratus_fx";

  function isRu() {
    return (document.documentElement.lang || "en") === "ru";
  }

  function safeGet(key, fallback) {
    try {
      var v = localStorage.getItem(key);
      return v === null ? fallback : v;
    } catch (e) {
      return fallback;
    }
  }
  function safeSet(key, val) {
    try {
      if (val === null) localStorage.removeItem(key);
      else localStorage.setItem(key, val);
    } catch (e) {}
  }

  // ---- Toast notification ----
  var toastTimer = null;
  function toast(msg) {
    var el = document.getElementById("ux-toast");
    if (!el) return;
    el.textContent = msg;
    el.hidden = false;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () {
      el.classList.remove("show");
      setTimeout(function () { el.hidden = true; }, 220);
    }, 2200);
  }
  window.atratusToast = toast;

  // ---- Theme (Dark / Light / System) ----
  function resolveTheme(pref) {
    if (pref === "light" || pref === "dark") return pref;
    var sysLight = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches;
    return sysLight ? "light" : "dark";
  }
  function applyTheme(pref) {
    var meta = document.querySelector('meta[name="color-scheme"]');
    var normalized = (pref === "light" || pref === "dark") ? pref : "system";
    if (meta) meta.content = normalized === "system" ? "light dark" : normalized;
    var resolved = resolveTheme(normalized);
    document.documentElement.dataset.theme = resolved;
    document.querySelectorAll("[data-set-theme]").forEach(function (btn) {
      var active = btn.getAttribute("data-set-theme") === normalized;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
    document.dispatchEvent(new CustomEvent("atratus:theme", { detail: { theme: resolved, pref: normalized } }));
  }
  function setTheme(pref) {
    if (pref === "system") safeSet(THEME_KEY, null);
    else safeSet(THEME_KEY, pref);
    applyTheme(pref);
  }

  // ---- Clean / Terminal FX ----
  function applyFx(pref) {
    var clean = pref !== "fx";
    document.documentElement.classList.toggle("ui-clean", clean);
    document.querySelectorAll("[data-set-fx]").forEach(function (btn) {
      var isCleanBtn = btn.getAttribute("data-set-fx") === "clean";
      var active = clean === isCleanBtn;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }
  function setFx(pref) {
    safeSet(FX_KEY, pref === "fx" ? "fx" : "clean");
    applyFx(pref);
  }

  // ---- Simple / Pro Mode ----
  function applyMode(mode) {
    var isSimple = mode !== "pro";
    document.documentElement.classList.toggle("ui-simple", isSimple);
    var toggle = document.getElementById("mode-toggle");
    if (toggle) {
      toggle.setAttribute("aria-pressed", isSimple ? "false" : "true");
      toggle.querySelectorAll("[data-mode-opt]").forEach(function (sp) {
        var m = sp.getAttribute("data-mode-opt");
        sp.classList.toggle("active", (isSimple && m === "simple") || (!isSimple && m === "pro"));
      });
    }
    document.querySelectorAll("[data-set-mode]").forEach(function (btn) {
      var active = (isSimple && btn.getAttribute("data-set-mode") === "simple") ||
        (!isSimple && btn.getAttribute("data-set-mode") === "pro");
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }
  function setMode(mode) {
    var val = mode === "pro" ? "pro" : "simple";
    safeSet(MODE_KEY, val);
    applyMode(val);
    document.dispatchEvent(new CustomEvent("atratus:mode", { detail: { mode: val } }));
  }

  // ---- Search trigger ----
  function wireSearchTrigger() {
    var btn = document.getElementById("search-trigger");
    if (!btn) return;
    btn.addEventListener("click", function () {
      if (typeof window.openAtratusPalette === "function") {
        window.openAtratusPalette();
      } else {
        var ev = new KeyboardEvent("keydown", { key: "k", ctrlKey: true, bubbles: true });
        document.dispatchEvent(ev);
      }
    });
  }

  // ---- Global Watchlist (synced with atratus_live_pins) ----
  function readJsonArr(key) {
    try {
      var raw = localStorage.getItem(key);
      if (!raw) return [];
      var arr = JSON.parse(raw);
      return Array.isArray(arr) ? arr.map(function (x) { return String(x).toUpperCase().trim(); }).filter(Boolean) : [];
    } catch (e) {
      return [];
    }
  }
  function uniqueUpper(arr) {
    var seen = Object.create(null);
    var out = [];
    arr.forEach(function (item) {
      var up = String(item).toUpperCase().trim();
      if (up && !seen[up]) { seen[up] = true; out.push(up); }
    });
    return out;
  }
  function getWatchlist() {
    return uniqueUpper(readJsonArr(WL_KEY).concat(readJsonArr(LIVE_PINS_KEY)));
  }
  function saveWatchlist(arr) {
    var clean = uniqueUpper(arr);
    safeSet(WL_KEY, JSON.stringify(clean));
    safeSet(LIVE_PINS_KEY, JSON.stringify(clean));
    return clean;
  }
  function hasWatchlist(asset) {
    if (!asset) return false;
    return getWatchlist().indexOf(String(asset).toUpperCase()) !== -1;
  }
  function syncStarButtons() {
    var list = getWatchlist();
    var set = Object.create(null);
    list.forEach(function (t) { set[t] = true; });
    document.querySelectorAll(".star-btn[data-asset]").forEach(function (btn) {
      var a = (btn.getAttribute("data-asset") || "").toUpperCase();
      var on = !!set[a];
      btn.setAttribute("aria-pressed", on ? "true" : "false");
      btn.classList.toggle("is-on", on);
      btn.textContent = on ? "★" : "☆";
      btn.title = on
        ? (isRu() ? "Убрать из избранного" : "Remove from watchlist")
        : (isRu() ? "Добавить в избранное" : "Add to watchlist");
    });
    document.querySelectorAll("[data-watchlist-count]").forEach(function (el) {
      el.textContent = list.length ? String(list.length) : "";
    });
  }
  function toggleWatchlist(asset, silent) {
    var up = String(asset || "").toUpperCase().trim();
    if (!up) return false;
    var cur = getWatchlist();
    var idx = cur.indexOf(up);
    var added = idx === -1;
    if (added) cur.push(up);
    else cur.splice(idx, 1);
    saveWatchlist(cur);
    syncStarButtons();
    if (!silent) {
      toast(added
        ? (isRu() ? up + " добавлен в избранное" : up + " added to watchlist")
        : (isRu() ? up + " удалён из избранного" : up + " removed from watchlist"));
    }
    document.dispatchEvent(new CustomEvent("atratus:watchlist", { detail: { asset: up, added: added, list: cur } }));
    return added;
  }
  window.AtratusWatchlist = {
    get: getWatchlist,
    has: hasWatchlist,
    toggle: toggleWatchlist,
    save: saveWatchlist,
    sync: syncStarButtons
  };

  // ---- Copy levels helper ----
  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text).catch(function () { fallbackCopy(text); });
    }
    fallbackCopy(text);
    return Promise.resolve();
  }
  function fallbackCopy(text) {
    var ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); } catch (e) {}
    document.body.removeChild(ta);
  }

  // ---- Local timezone formatting for [data-utc] ----
  function formatLocalTimes() {
    var locale = isRu() ? "ru-RU" : "en-US";
    var tzInfo = document.getElementById("tz-info");
    if (tzInfo) {
      try {
        var tz = Intl.DateTimeFormat(locale).resolvedOptions().timeZone || "";
        var abbr = new Intl.DateTimeFormat(locale, { timeZoneName: "short" })
          .formatToParts(new Date()).find(function (p) { return p.type === "timeZoneName"; });
        tzInfo.textContent = (isRu() ? "Часовой пояс: " : "Timezone: ") + (abbr ? abbr.value : "") + (tz ? " (" + tz + ")" : "");
      } catch (e) {}
    }
    document.querySelectorAll("[data-utc]").forEach(function (el) {
      var raw = el.getAttribute("data-utc");
      if (!raw) return;
      var iso = raw.indexOf("T") === -1 ? raw.replace(" ", "T") : raw;
      if (!/(Z|[+-]\d\d:?\d\d)$/i.test(iso)) iso += "Z";
      var dt = new Date(iso);
      if (isNaN(dt.getTime())) return;
      var full = el.hasAttribute("data-utc-full");
      try {
        var fmt = full
          ? new Intl.DateTimeFormat(locale, { month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit", timeZoneName: "short" })
          : new Intl.DateTimeFormat(locale, { hour: "2-digit", minute: "2-digit", timeZoneName: "short" });
        el.title = raw + " UTC";
        el.textContent = fmt.format(dt);
      } catch (e) {}
    });
  }

  // ---- Accessible sortable tables ----
  var collator = typeof Intl !== "undefined" && Intl.Collator
    ? new Intl.Collator(undefined, { numeric: true, sensitivity: "base" })
    : null;

  function parseNumeric(raw) {
    if (raw === null || raw === undefined) return NaN;
    var s = String(raw).trim();
    if (!s || s === "—" || s === "-" || s === "n/a") return NaN;
    s = s.replace(/[$,\s%bpR×]/g, "").replace(/[−–]/g, "-");
    var m = s.match(/[-+]?\d*\.?\d+/);
    return m ? parseFloat(m[0]) : NaN;
  }

  function enhanceSortableTables() {
    document.querySelectorAll("table[data-sortable]").forEach(function (table) {
      if (table.dataset.sortWired) return;
      table.dataset.sortWired = "1";
      var thead = table.tHead;
      var tbody = table.tBodies && table.tBodies[0];
      if (!thead || !tbody || !thead.rows.length) return;
      var status = document.createElement("div");
      status.className = "sr-only";
      status.setAttribute("role", "status");
      status.setAttribute("aria-live", "polite");
      if (table.parentNode) table.parentNode.insertBefore(status, table);

      Array.prototype.forEach.call(thead.rows[0].cells, function (th) {
        var sortType = th.getAttribute("data-sort");
        if (!sortType) return;
        var label = th.textContent.trim();
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sort-btn";
        btn.setAttribute("aria-description", "Sortable");
        btn.textContent = label;
        th.textContent = "";
        th.appendChild(btn);
        btn.addEventListener("click", function () {
          var dir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
          Array.prototype.forEach.call(thead.rows[0].cells, function (h) {
            h.removeAttribute("aria-sort");
          });
          th.setAttribute("aria-sort", dir);
          var idx = th.cellIndex;
          var factor = dir === "ascending" ? 1 : -1;
          var rows = Array.prototype.slice.call(tbody.rows);
          var keyed = rows.map(function (row, i) {
            var cell = row.cells[idx];
            var raw = cell ? (cell.getAttribute("data-value") || cell.textContent.trim()) : "";
            return { row: row, i: i, raw: raw, num: sortType === "number" ? parseNumeric(raw) : NaN };
          });
          keyed.sort(function (a, b) {
            if (sortType === "number") {
              var aBad = isNaN(a.num), bBad = isNaN(b.num);
              if (aBad && bBad) return a.i - b.i;
              if (aBad) return 1;
              if (bBad) return -1;
              return (a.num - b.num) * factor || (a.i - b.i);
            }
            var cmp = collator ? collator.compare(a.raw, b.raw) : a.raw.localeCompare(b.raw);
            return cmp * factor || (a.i - b.i);
          });
          keyed.forEach(function (k) {
            if (typeof tbody.moveBefore === "function") {
              try { tbody.moveBefore(k.row, null); return; } catch (e) {}
            }
            tbody.appendChild(k.row);
          });
          status.textContent = "Sorted by " + label + ", " + dir + ", " + keyed.length + " rows";
        });
      });
    });
  }

  // ---- Toggletip fallback positioning when CSS anchor positioning is missing ----
  function wireTipPopovers() {
    var supportsAnchor = window.CSS && CSS.supports && CSS.supports("position-area", "block-start");
    document.addEventListener("toggle", function (e) {
      var pop = e.target;
      if (!pop || !pop.classList || !pop.classList.contains("tip-pop") || e.newState !== "open") return;
      if (supportsAnchor) return;
      var trigger = document.querySelector('[popovertarget="' + CSS.escape(pop.id) + '"]');
      if (!trigger) return;
      var tr = trigger.getBoundingClientRect();
      var pr = pop.getBoundingClientRect();
      var top = tr.bottom + 6;
      if (top + pr.height > window.innerHeight - 10) top = Math.max(10, tr.top - pr.height - 6);
      var left = Math.max(10, Math.min(tr.left, window.innerWidth - pr.width - 10));
      pop.style.top = top + "px";
      pop.style.left = left + "px";
    }, true);
  }

  // ---- View settings popover fallback positioning ----
  function wireSettingsPop() {
    var supportsAnchor = window.CSS && CSS.supports && CSS.supports("position-area", "block-end");
    document.addEventListener("toggle", function (e) {
      var pop = e.target;
      if (!pop || (pop.id !== "view-settings-pop" && pop.id !== "mobile-nav-pop") || e.newState !== "open") return;
      if (supportsAnchor) return;
      var trigger = document.querySelector('[popovertarget="' + pop.id + '"]');
      if (!trigger) return;
      var tr = trigger.getBoundingClientRect();
      var pr = pop.getBoundingClientRect();
      pop.style.top = Math.min(window.innerHeight - pr.height - 12, tr.bottom + 8) + "px";
      var left = pop.id === "mobile-nav-pop" ? Math.max(10, tr.left) : Math.max(10, tr.right - pr.width);
      pop.style.left = Math.min(window.innerWidth - pr.width - 10, left) + "px";
    }, true);
  }

  // ---- Global delegated clicks ----
  function wireGlobalClicks() {
    document.addEventListener("click", function (e) {
      var star = e.target.closest && e.target.closest(".star-btn[data-asset]");
      if (star) {
        e.preventDefault();
        e.stopPropagation();
        toggleWatchlist(star.getAttribute("data-asset"));
        return;
      }
      var copyBtn = e.target.closest && e.target.closest("[data-copy-levels]");
      if (copyBtn) {
        e.preventDefault();
        e.stopPropagation();
        var txt = copyBtn.getAttribute("data-copy-levels") || "";
        copyText(txt).then(function () {
          toast(isRu() ? "Уровни скопированы" : "Levels copied");
        });
        return;
      }
      var modeToggle = e.target.closest && e.target.closest("#mode-toggle");
      if (modeToggle) {
        var opt = e.target.closest("[data-mode-opt]");
        if (opt) setMode(opt.getAttribute("data-mode-opt"));
        else setMode(document.documentElement.classList.contains("ui-simple") ? "pro" : "simple");
        return;
      }
      var setModeBtn = e.target.closest && e.target.closest("[data-set-mode]");
      if (setModeBtn) { setMode(setModeBtn.getAttribute("data-set-mode")); return; }
      var setThemeBtn = e.target.closest && e.target.closest("[data-set-theme]");
      if (setThemeBtn) { setTheme(setThemeBtn.getAttribute("data-set-theme")); return; }
      var setFxBtn = e.target.closest && e.target.closest("[data-set-fx]");
      if (setFxBtn) {
        setFx(setFxBtn.getAttribute("data-set-fx"));
        toast(setFxBtn.getAttribute("data-set-fx") === "fx"
          ? (isRu() ? "Эффекты терминала включены" : "Terminal FX enabled")
          : (isRu() ? "Чистый режим включён" : "Clean mode enabled"));
      }
    });
  }

  // ---- Cross-tab & OS color-scheme sync ----
  function wireSync() {
    window.addEventListener("storage", function (e) {
      if (e.key === MODE_KEY) applyMode(safeGet(MODE_KEY, "simple"));
      else if (e.key === THEME_KEY) applyTheme(safeGet(THEME_KEY, "dark"));
      else if (e.key === FX_KEY) applyFx(safeGet(FX_KEY, "clean"));
      else if (e.key === WL_KEY || e.key === LIVE_PINS_KEY) syncStarButtons();
    });
    if (window.matchMedia) {
      var mq = window.matchMedia("(prefers-color-scheme: light)");
      var onChange = function () {
        if (!safeGet(THEME_KEY, null)) applyTheme("system");
      };
      if (mq.addEventListener) mq.addEventListener("change", onChange);
      else if (mq.addListener) mq.addListener(onChange);
    }
    // Re-sync star button tooltips and TZ label when language flips
    window.addEventListener("atratus:langchange", function () {
      syncStarButtons();
      formatLocalTimes();
    });
    var langBtn = document.getElementById("lang-btn");
    if (langBtn) langBtn.addEventListener("click", function () {
      setTimeout(function () { syncStarButtons(); formatLocalTimes(); }, 80);
    });
  }

  function init() {
    applyTheme(safeGet(THEME_KEY, "dark"));
    applyFx(safeGet(FX_KEY, "clean"));
    applyMode(safeGet(MODE_KEY, "simple"));
    wireSearchTrigger();
    wireGlobalClicks();
    wireTipPopovers();
    wireSettingsPop();
    wireSync();
    syncStarButtons();
    enhanceSortableTables();
    formatLocalTimes();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
