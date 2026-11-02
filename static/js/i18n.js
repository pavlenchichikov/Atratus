/**
 * ATRATUS WEBUI - BILINGUAL LOCALIZATION (EN / RU)
 * Instant clientside translation with persistent preference.
 */
(function () {
  "use strict";

  var STORAGE_KEY = "atratus_lang";

  var DICT = {
    ru: {
      // Navigation Menu
      "Today": "Сегодня",
      "RL": "RL Торговля",
      "Radar": "Радар",
      "Strength": "Сила тренда",
      "Hybrid": "Гибрид",
      "Sessions": "Сессии",
      "Portfolio": "Портфель",
      "Accuracy": "Точность",
      "More": "Ещё",
      "TA": "Теханализ",
      "Intraday": "Интрадей",
      "Market": "Рынок",
      "Sectors": "Сектора",
      "Correlations": "Корреляции",
      "News": "Новости",
      "Guru": "Гуру",
      "Models": "Модели",
      "Risk": "Риск",
      "Levels": "Уровни",
      "What-If": "Что-Если",
      "Loop": "Авто-цикл",
      "Analyst": "Аналитик",

      // Topbar & System Status
      "DATA": "ДАННЫЕ",
      "MODELS": "МОДЕЛИ",
      "LIVE": "ОНЛАЙН",
      "terminal": "терминал",
      "booting trading floor": "запуск торгового ядра",
      "link MOEX feed": "шлюз MOEX",
      "link YAHOO feed": "шлюз YAHOO",
      "ensemble CB+LSTM+TF+TCN": "ансамбль CB+LSTM+TF+TCN",
      "assets": "активов",

      // Footer & Command Palette
      "Atratus | signals are not investment advice": "Atratus | сигналы не являются инвестиционной рекомендацией",
      "Jump to asset or page...": "Перейти к активу или странице...",
      "enter to open": "enter открыть",
      "esc to close": "esc закрыть",

      // Radar & Dashboard
      "Strongest signals": "Сильнейшие сигналы",
      "Accuracy (verified)": "Точность (факт)",
      "signals reconciled with actuals": "сигналов сопоставлено с фактом",
      "Stale data": "Устаревшие данные",
      "assets older than 7 days": "активов старше 7 дней",
      "all data fresh": "все данные свежие",
      "Data degradation:": "Деградация данных:",
      "search ticker...": "поиск тикера...",
      "Find asset...": "Найти актив...",
      "All": "Все",
      "BUY": "ПОКУПКА",
      "SELL": "ПРОДАЖА",
      "WAIT": "ОЖИДАНИЕ",
      "no stats": "нет данных",
      "accuracy": "точность",

      // Table Headers & Columns
      "Asset": "Актив",
      "Signal": "Сигнал",
      "Price": "Цена",
      "Probability": "Вероятность",
      "Mode": "Режим",
      "Date": "Дата",
      "Recommendation": "Рекомендация",
      "RL (DPG · IQL · 1H)": "RL (DPG · IQL · 1H)",
      "Entry record": "История входов",
      "Move / hold": "Движение / удержание",
      "Entry zone": "Зона входа",
      "Stop": "Стоп",
      "Now": "Сейчас",
      "All classes": "Все классы",
      "actionable only": "только активные",
      "only proven TA": "только проверенный ТА",
      "RL actionable": "только сигналы RL",
      "RL Hub": "RL Панель",
      "Market breadth": "Ширина рынка",
      "share above the 200-day mean": "доля выше 200-дневной средней",
      "normal": "норма",
      "broad sell-off": "массовая распродажа",
      "broad sell-off: new shorts blocked": "распродажа: новые шорты заблокированы",

      // Actions, Regimes & Common Terms
      "EXECUTE NOW": "ИСПОЛНИТЬ СЕЙЧАС",
      "STAND ASIDE": "ВНЕ РЫНКА",
      "HOLD": "УДЕРЖИВАТЬ",
      "LEAN LONG": "СКЛОННОСТЬ В ЛОНГ",
      "LEAN SHORT": "СКЛОННОСТЬ В ШОРТ",
      "Bullish": "Бычий",
      "Bearish": "Медвежий",
      "Neutral": "Нейтральный",
      "Extreme Fear": "Экстремальный страх",
      "Fear": "Страх",
      "Greed": "Жадность",
      "Extreme Greed": "Экстремальная жадность",
      "Market Sentiment": "Настроение рынка",
      "Global Regime": "Глобальный режим",
      "Risk On": "Риск-аппетит",
      "Risk Off": "Защита от риска"
    }
  };

  function getLang() {
    try {
      var saved = localStorage.getItem(STORAGE_KEY);
      if (saved === "ru" || saved === "en") return saved;
      var match = document.cookie.match(/atratus_lang=(ru|en)/);
      if (match) return match[1];
    } catch (e) {}
    return "en";
  }

  function setLang(lang) {
    try {
      localStorage.setItem(STORAGE_KEY, lang);
      document.cookie = "atratus_lang=" + lang + ";path=/;max-age=31536000";
    } catch (e) {}
  }

  function translateText(text, lang) {
    if (!text || typeof text !== "string") return text;
    var trimmed = text.trim();
    if (lang === "ru") {
      if (DICT.ru[trimmed]) {
        return text.replace(trimmed, DICT.ru[trimmed]);
      }
    }
    return null;
  }

  function applyLanguage(lang) {
    document.documentElement.setAttribute("lang", lang);

    // Update switcher button
    var langTextEl = document.getElementById("lang-text");
    if (langTextEl) {
      langTextEl.textContent = lang.toUpperCase();
    }
    var btn = document.getElementById("lang-btn");
    if (btn) {
      btn.setAttribute(
        "title",
        lang === "ru" ? "Язык: Русский (нажмите для English)" : "Language: English (click for Russian)"
      );
    }

    // 1. Navigation items & dropdowns
    var navLinks = document.querySelectorAll(".topbar nav a, .nav-menu a, .nav-more summary");
    navLinks.forEach(function (el) {
      if (!el.hasAttribute("data-orig-text")) {
        el.setAttribute("data-orig-text", el.textContent.trim());
      }
      var orig = el.getAttribute("data-orig-text");
      if (lang === "ru" && DICT.ru[orig]) {
        el.textContent = DICT.ru[orig];
      } else {
        el.textContent = orig;
      }
    });

    // 2. Footer
    var footers = document.querySelectorAll("footer span");
    footers.forEach(function (el) {
      if (!el.hasAttribute("data-orig-text")) {
        el.setAttribute("data-orig-text", el.textContent.trim());
      }
      var orig = el.getAttribute("data-orig-text");
      if (lang === "ru" && DICT.ru[orig]) {
        el.textContent = DICT.ru[orig];
      } else {
        el.textContent = orig;
      }
    });

    // 3. Command Palette hints & inputs
    var palInput = document.getElementById("palette-input");
    if (palInput) {
      if (!palInput.hasAttribute("data-orig-ph")) {
        palInput.setAttribute("data-orig-ph", palInput.placeholder);
      }
      var phOrig = palInput.getAttribute("data-orig-ph");
      palInput.placeholder = (lang === "ru" && DICT.ru[phOrig]) ? DICT.ru[phOrig] : phOrig;
    }
    var palHint = document.querySelector(".palette-hint");
    if (palHint) {
      var hintSpan = palHint.querySelector("span");
      if (hintSpan) {
        if (!hintSpan.hasAttribute("data-orig-text")) {
          hintSpan.setAttribute("data-orig-text", hintSpan.textContent.trim());
        }
        var hOrig = hintSpan.getAttribute("data-orig-text");
        hintSpan.textContent = (lang === "ru" && DICT.ru[hOrig]) ? DICT.ru[hOrig] : hOrig;
      }
    }

    // 4. Search inputs on pages (radar #q, today-search)
    var searchInputs = document.querySelectorAll("#q, #today-search");
    searchInputs.forEach(function (inp) {
      if (!inp.hasAttribute("data-orig-ph")) {
        inp.setAttribute("data-orig-ph", inp.placeholder);
      }
      var orig = inp.getAttribute("data-orig-ph");
      inp.placeholder = (lang === "ru" && DICT.ru[orig]) ? DICT.ru[orig] : orig;
    });

    // 5. Stat labels, panel heads, warnstrip & table headers
    var targets = document.querySelectorAll(
      ".stat-label, .panel-head h2, .warnstrip b, table.grid th, .filters button, .chip, select option, .fbtn"
    );
    targets.forEach(function (el) {
      // Don't modify elements with specific complex children
      if (el.children.length === 0 || (el.children.length === 1 && el.children[0].tagName === "SMALL")) {
        if (!el.hasAttribute("data-orig-text")) {
          el.setAttribute("data-orig-text", el.textContent.trim());
        }
        var orig = el.getAttribute("data-orig-text");
        if (lang === "ru" && DICT.ru[orig]) {
          el.textContent = DICT.ru[orig];
        } else if (lang === "en" && orig) {
          el.textContent = orig;
        }
      }
    });

    // 6. Topbar LEDs
    var leds = document.querySelectorAll(".leds .led");
    leds.forEach(function (led) {
      var ledType = led.getAttribute("data-led");
      if (ledType) {
        var dot = led.querySelector("i");
        var key = ledType.toUpperCase();
        var label = (lang === "ru" && DICT.ru[key]) ? DICT.ru[key] : key;
        led.innerHTML = "";
        if (dot) led.appendChild(dot);
        led.appendChild(document.createTextNode(label));
      }
    });
  }

  function initI18n() {
    var currentLang = getLang();
    applyLanguage(currentLang);

    var btn = document.getElementById("lang-btn");
    if (btn) {
      btn.addEventListener("click", function (e) {
        e.preventDefault();
        var nextLang = getLang() === "ru" ? "en" : "ru";
        setLang(nextLang);
        applyLanguage(nextLang);
      });
    }

    // MutationObserver to translate dynamically rendered rows (live updates, radar filtering)
    if (window.MutationObserver) {
      var obs = new MutationObserver(function (mutations) {
        if (getLang() === "ru") {
          applyLanguage("ru");
        }
      });
      var main = document.querySelector("main");
      if (main) {
        obs.observe(main, { childList: true, subtree: true });
      }
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initI18n);
  } else {
    initI18n();
  }
})();
