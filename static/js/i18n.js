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
      "Signals": "Сигналы",
      "Execution": "Исполнение (RL)",
      "Alpha & Markets": "Альфа и Рынки",
      "Portfolio": "Портфель",
      "Research": "Исследования",
      "Sessions & Confluence": "Сессии и Конфлюенс",
      "Radar (All Assets)": "Радар (Все активы)",
      "TA Scanner": "Скан теханализа",
      "Universal RL": "Универсальный RL",
      "Intraday (1H)": "Интрадей (1H)",
      "Relative Strength": "Сила тренда",
      "Hybrid Rank": "Гибридный ранг",
      "Market Overview": "Обзор рынков",
      "Sectors": "Сектора",
      "Correlations": "Корреляции",
      "Risk Management": "Управление риском",
      "Price Levels": "Уровни цен",
      "Track Record / Accuracy": "Точность и статистика",
      "Models & Drift": "Модели и дрейф",
      "News & Sentiment": "Новости и сантимент",
      "Guru Analysis": "Стратегии гуру",
      "What-If Simulator": "Симулятор What-If",
      "Analyst Dossier": "Досье аналитика",
      "Auto Loop": "Авто-цикл",
      "RL": "RL Торговля",
      "Radar": "Радар",
      "Strength": "Сила тренда",
      "Hybrid": "Гибрид",
      "Sessions": "Сессии",
      "Accuracy": "Точность",
      "More": "Ещё",
      "TA": "Теханализ",
      "Intraday": "Интрадей",
      "Market": "Рынок",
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
      "Risk Off": "Защита от риска",
      "Trusted / Unstable": "Проверенные / Нестабильные",
      "TRUSTED": "ПРОВЕРЕНА",
      "UNSTABLE": "НЕСТАБИЛЬНА",
      "Status": "Статус",
      "Average score": "Средний скор",
      "Average model age": "Средний возраст моделей"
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

  var isTranslating = false;
  var debounceTimer = null;

  function applyLanguage(lang) {
    if (isTranslating) return;
    isTranslating = true;
    try {
      document.documentElement.setAttribute("lang", lang);

      // Update switcher button
      var langTextEl = document.getElementById("lang-text");
      if (langTextEl && langTextEl.textContent !== lang.toUpperCase()) {
        langTextEl.textContent = lang.toUpperCase();
      }
      var btn = document.getElementById("lang-btn");
      if (btn) {
        var btnTitle = lang === "ru" ? "Язык: Русский (нажмите для English)" : "Language: English (click for Russian)";
        if (btn.getAttribute("title") !== btnTitle) {
          btn.setAttribute("title", btnTitle);
        }
      }
      if (lang === "en" && !document.documentElement.dataset.i18nApplied) {
        return;
      }
      document.documentElement.dataset.i18nApplied = "1";

      // 1. Navigation items & dropdowns
      var navLinks = document.querySelectorAll(".topbar nav a, .nav-menu a, .nav-more summary");
      navLinks.forEach(function (el) {
        if (!el.hasAttribute("data-orig-text")) {
          el.setAttribute("data-orig-text", el.textContent.trim());
        }
        var orig = el.getAttribute("data-orig-text");
        var target = (lang === "ru" && DICT.ru[orig]) ? DICT.ru[orig] : orig;
        if (el.textContent !== target) {
          el.textContent = target;
        }
      });

      // 2. Footer
      var footers = document.querySelectorAll("footer span");
      footers.forEach(function (el) {
        if (!el.hasAttribute("data-orig-text")) {
          el.setAttribute("data-orig-text", el.textContent.trim());
        }
        var orig = el.getAttribute("data-orig-text");
        var target = (lang === "ru" && DICT.ru[orig]) ? DICT.ru[orig] : orig;
        if (el.textContent !== target) {
          el.textContent = target;
        }
      });

      // 3. Command Palette hints & inputs
      var palInput = document.getElementById("palette-input");
      if (palInput) {
        if (!palInput.hasAttribute("data-orig-ph")) {
          palInput.setAttribute("data-orig-ph", palInput.placeholder);
        }
        var phOrig = palInput.getAttribute("data-orig-ph");
        var targetPh = (lang === "ru" && DICT.ru[phOrig]) ? DICT.ru[phOrig] : phOrig;
        if (palInput.placeholder !== targetPh) {
          palInput.placeholder = targetPh;
        }
      }
      var palHint = document.querySelector(".palette-hint");
      if (palHint) {
        var hintSpan = palHint.querySelector("span");
        if (hintSpan) {
          if (!hintSpan.hasAttribute("data-orig-text")) {
            hintSpan.setAttribute("data-orig-text", hintSpan.textContent.trim());
          }
          var hOrig = hintSpan.getAttribute("data-orig-text");
          var targetH = (lang === "ru" && DICT.ru[hOrig]) ? DICT.ru[hOrig] : hOrig;
          if (hintSpan.textContent !== targetH) {
            hintSpan.textContent = targetH;
          }
        }
      }

      // 4. Search inputs on pages (radar #q, today-search)
      var searchInputs = document.querySelectorAll("#q, #today-search");
      searchInputs.forEach(function (inp) {
        if (!inp.hasAttribute("data-orig-ph")) {
          inp.setAttribute("data-orig-ph", inp.placeholder);
        }
        var orig = inp.getAttribute("data-orig-ph");
        var targetPh = (lang === "ru" && DICT.ru[orig]) ? DICT.ru[orig] : orig;
        if (inp.placeholder !== targetPh) {
          inp.placeholder = targetPh;
        }
      });

      // 5. Stat labels, panel heads, warnstrip & table headers
      var targets = document.querySelectorAll(
        ".stat-label, .panel-head h2, .warnstrip b, table.grid th, .filters button, .chip, select option, .fbtn"
      );
      targets.forEach(function (el) {
        if (el.children.length === 0 || (el.children.length === 1 && el.children[0].tagName === "SMALL")) {
          if (!el.hasAttribute("data-orig-text")) {
            el.setAttribute("data-orig-text", el.textContent.trim());
          }
          var orig = el.getAttribute("data-orig-text");
          var target = (lang === "ru" && DICT.ru[orig]) ? DICT.ru[orig] : (lang === "en" ? orig : null);
          if (target && el.textContent !== target) {
            el.textContent = target;
          }
        }
      });

      // 6. Topbar LEDs
      var leds = document.querySelectorAll(".leds .led");
      leds.forEach(function (led) {
        var ledType = led.getAttribute("data-led");
        if (ledType) {
          var key = ledType.toUpperCase();
          var target = (lang === "ru" && DICT.ru[key]) ? DICT.ru[key] : key;
          var last = led.lastChild;
          if (last && last.nodeType === 3) {
            if (last.nodeValue !== target) last.nodeValue = target;
          }
        }
      });
    } finally {
      isTranslating = false;
    }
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

    // Debounced MutationObserver that only reacts to newly inserted content (never triggers on our own edits)
    if (window.MutationObserver) {
      var obs = new MutationObserver(function (mutations) {
        if (isTranslating || getLang() !== "ru") return;
        var hasAddedNodes = false;
        for (var i = 0; i < mutations.length; i++) {
          if (mutations[i].addedNodes && mutations[i].addedNodes.length > 0) {
            hasAddedNodes = true;
            break;
          }
        }
        if (hasAddedNodes) {
          if (debounceTimer) clearTimeout(debounceTimer);
          debounceTimer = setTimeout(function () {
            applyLanguage("ru");
          }, 200);
        }
      });
      var main = document.querySelector("main");
      if (main) {
        obs.observe(main, { childList: true, subtree: true });
      }
    }
  }

  window.applyAtratusI18n = applyLanguage;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initI18n);
  } else {
    initI18n();
  }
})();
