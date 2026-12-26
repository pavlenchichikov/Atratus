/**
 * ATRATUS WEBUI - BILINGUAL LOCALIZATION ENGINE (EN / RU)
 * Lossless clientside translation with persistent preference,
 * ticker-safe TreeWalker traversal, and dynamic pattern rules.
 */
(function () {
  "use strict";

  var STORAGE_KEY = "atratus_lang";

  // Exact-match UI dictionary (trimmed, whitespace-normalized keys -> Russian)
  var DICT = {
    // ---- Topbar & Navigation ----
    "Today": "Сегодня",
    "Signals": "Сигналы",
    "Execution": "Исполнение",
    "Alpha & Markets": "Рынки",
    "Portfolio": "Портфель",
    "Research": "Анализ",
    "Sessions & Confluence": "Сессии и конфлюенс",
    "Radar (All Assets)": "Радар (все активы)",
    "TA Scanner": "Скан теханализа",
    "Universal RL": "Универсальный RL",
    "Intraday (1H)": "Интрадей (1H)",
    "Intraday Signals (1H)": "Интрадей-сигналы (1H)",
    "Live Monitor (1m/1s)": "Живой монитор (1m/1s)",
    "Live Trading Monitor": "Живой Live-монитор",
    "1. Active Intraday Signals Now": "1. Активные внутридневные сигналы сейчас",
    "2. Hourly Recommendations History & Fact Reconciliation": "2. История почасовых сигналов и сверка с фактом",
    "3. Hourly Chart Patterns (Found now)": "3. Внутридневные графические паттерны (1H)",
    "Data Refresh & Hourly Controls": "Обновление часовых данных и сверка",
    "Execute Now": "Вход сейчас",
    "Wait Pullback": "Ждать отката",
    "Active Hold": "Удержание",
    "Total Active Setups": "Всего активных сетапов",
    "What To Do Now": "Что делать сейчас",
    "Current Price": "Текущая цена",
    "Entry Zone": "Зона входа",
    "Stop-Loss": "Стоп-лосс",
    "Take-Profit": "Тейк-профит",
    "Snell Wait": "Выгода отката",
    "Live Terminal": "Живой график",
    "Execute Now / Pullback Hit": "Вход сейчас / Откат готов",
    "Wait Pullback / Spread": "Ждать отката / Спред",
    "Hold / Level Alerts": "Удержание / Алерты",
    "Live Forward Journal": "Живой форвард-журнал",
    "Real-Time Intraday Signals & Microstructure Execution": "Внутридневные сигналы реального времени и микроструктура (1m / 1s)",
    "Refresh Stream Now": "Обновить поток",
    "Online RL Adaptation & Live Fact Reconciliation (+15m / +60m)": "Онлайн-дообучение RL (Trust-Region) и живая сверка (+15m / +60m)",
    "Reconcile & Step Online RL Now": "Сверить с фактом и обновить Online-RL",
    "All Logged": "Все записи",
    "Hits": "Попадания",
    "Misses": "Промахи",
    "Pending (+15m/+60m)": "Ожидание (+15m/+60m)",
    "All Active": "Все активные",
    "Enter Now": "Вход сейчас",
    "TP / SL Alerts": "Тейк / Стоп",
    "All Markets": "Все рынки",
    "Relative Strength": "Сила тренда",
    "Hybrid Rank": "Гибридный ранг",
    "Market Overview": "Обзор рынков",
    "Sectors": "Сектора",
    "Correlations": "Корреляции",
    "Risk Management": "Управление риском",
    "Price Levels": "Уровни цен",
    "Track Record / Accuracy": "Точность и статистика",
    "Research Audit": "Аудит исследований",
    "Models & Drift": "Модели и дрейф",
    "News & Sentiment": "Новости и сантимент",
    "Guru Analysis": "Совет гуру",
    "What-If Simulator": "Симулятор What-If",
    "Analyst Dossier": "Досье аналитика",
    "Auto Loop": "Авто-цикл",
    "Radar": "Радар",
    "Strength": "Сила тренда",
    "Hybrid": "Гибрид",
    "Sessions": "Сессии",
    "Accuracy": "Точность",
    "More": "Ещё",
    "TA": "ТА",
    "Intraday": "Интрадей",
    "Market": "Рынок",
    "News": "Новости",
    "Guru": "Гуру",
    "Models": "Модели",
    "Risk": "Риск",
    "Levels": "Уровни",
    "What-If": "What-If",
    "Loop": "Авто-цикл",
    "Analyst": "Аналитик",
    "Experience": "Опыт",

    // ---- Topbar status, Boot & Palette ----
    "DATA": "ДАННЫЕ",
    "MODELS": "МОДЕЛИ",
    "LIVE": "ОНЛАЙН",
    "terminal": "терминал",
    "booting trading floor": "запуск торгового ядра",
    "link MOEX feed": "канал MOEX",
    "link YAHOO feed": "канал YAHOO",
    "ensemble CB+LSTM+TF+TCN": "ансамбль CB+LSTM+TF+TCN",
    "Atratus | signals are not investment advice": "Atratus | сигналы не являются индивидуальной инвестиционной рекомендацией",
    "Jump to asset or page...": "Перейти к активу или странице...",
    "enter to open": "enter — открыть",
    "esc to close": "esc — закрыть",

    // ---- Page titles & subtitles ----
    "what to do with each asset": "что делать по каждому активу",
    "Market regime": "Режим рынка",
    "market detail": "подробнее о рынке",
    "Sentiment": "Настроение",
    "fear and greed": "страх и жадность",
    "Market breadth": "Ширина рынка",
    "Accuracy leaders": "Лидеры точности",
    "accuracy will accrue after the model runs": "точность накопится после запусков модели",
    "Assets in universe": "Активов во вселенной",
    "Session Policy Win Rate": "Точность политики сессий",
    "Session Strong Accuracy": "Точность сильных сигналов",
    "Session Accuracy (All)": "Точность сессий (все)",
    "Strongest signals": "Сильнейшие сигналы",
    "Active opportunities": "Активные идеи",
    "Accuracy (verified)": "Точность (по факту)",
    "signals reconciled with actuals": "сигналов сверено с фактом",
    "Stale data": "Устаревшие данные",
    "assets older than 7 days": "активов старше 7 дней",
    "all data fresh": "все данные свежие",
    "Data degradation:": "Деградация данных:",
    "Signal journal is empty": "Журнал сигналов пуст",
    "long / short / flat positions": "лонг / шорт / вне рынка",
    "live forward": "лайв-форвард",
    "all calls": "все сигналы",
    "non-strong": "обычные",

    // ---- Today page ----
    "Actionable today": "Активные сегодня",
    "ENTER / HOLD / EXIT across all engines": "ВХОД / УДЕРЖАНИЕ / ВЫХОД по всем движкам",
    "Session Policy": "Политика сессий",
    "held-out gated session timing": "отфильтрованный тайминг сессий (out-of-sample)",
    "DPG + Double-IQL + 1H Snell stopping": "DPG + Double-IQL + 1H остановка Снелла",
    "Multi-Factor": "Мультифактор",
    "Multi-Factor (Session · Hybrid · Guru · Analyst)": "Мультифактор (Сессии · Гибрид · Гуру · Аналитик)",
    "Session · Hybrid 5d · Guru · Analyst": "Сессии · Гибрид 5д · Гуру · Аналитик",
    "Proven TA": "Проверенный ТА",
    "FDR-passing 196-indicator library": "библиотека из 196 индикаторов с фильтром FDR",
    "All classes": "Все классы",
    "All engines": "Все движки",
    "All markets": "Все рынки",
    "all classes": "все классы",
    "all types": "все типы",
    "actionable only": "только активные",
    "only proven TA": "только проверенный ТА",
    "RL actionable": "только сигналы RL",
    "RL Hub": "Панель RL",
    "Find asset...": "Найти актив...",
    "Search asset...": "Поиск актива...",
    "search ticker...": "поиск тикера...",
    "search signature or lever...": "поиск сигнатуры или рычага...",
    "No asset matches.": "Совпадений не найдено.",
    "No assets match the selected filter.": "Нет активов по выбранному фильтру.",
    "No recommendations yet: the journal is empty or still being read.": "Рекомендаций пока нет: журнал пуст или ещё загружается.",
    "normal": "норма",
    "broad sell-off": "широкая распродажа",
    "broad sell-off: new shorts blocked": "широкая распродажа: новые шорты заблокированы",
    "Risk veto": "Вето риска",
    "(stale)": "(устар.)",
    "Below 20% a class has just sold off broadly. On 2006-2026 the following weeks ran stronger than usual (rebounds likelier), and shorts then lost the most, so no new short opens in US stocks, EU stocks and EU indices (menu [SB]). It does not say the market goes up; it says a short is the wrong bet there.":
      "Ниже 20% класс активов пережил массовую распродажу. На истории 2006–2026 последующие недели чаще давали отскок, а шорты несли максимальные убытки, поэтому новые шорты в акциях США, акциях ЕС и индексах ЕС блокируются. Это не гарантирует рост, но делает шорт невыгодным.",
    "Today synthesizes all verified engines across the asset universe: held-out gated Session Timing Policy, Universal RL Consensus (DPG + Double-IQL + 1H Snell stopping), Multi-Factor Confluence (Session Split day/overnight + Hybrid 5d Rank + Guru Council Fundamentals + Independent Analyst), and FDR-proven Technical Analysis, guarded by Vol-Forecast and Tail-Risk vetoes. The Signals column breaks down every active non-TA and TA pillar per asset.":
      "Раздел «Сегодня» объединяет все проверенные движки системы: отфильтрованную политику тайминга сессий, консенсус Universal RL (DPG + Double-IQL + 1H остановка Снелла), мультифакторный конфлюенс (сессии, 5-дневный гибридный ранг, совет гуру, аналитик) и подтверждённый теханализ с защитой по прогнозу волатильности и хвостовым рискам.",

    // ---- Signals, Actions & Badges ----
    "All": "Все",
    "BUY": "ПОКУПКА",
    "SELL": "ПРОДАЖА",
    "WAIT": "ОЖИДАНИЕ",
    "FLAT": "ВНЕ РЫНКА",
    "HOLD": "ДЕРЖАТЬ",
    "HOLD LONG": "ДЕРЖАТЬ ЛОНГ",
    "HOLD SHORT": "ДЕРЖАТЬ ШОРТ",
    "ENTER LONG": "ВХОД ЛОНГ",
    "ENTER SHORT": "ВХОД ШОРТ",
    "EXIT": "ВЫХОД",
    "ACTIVE": "АКТИВЕН",
    "STAY_OUT": "ВНЕ РЫНКА",
    "STAY OUT": "ВНЕ РЫНКА",
    "STAND ASIDE": "ВНЕ РЫНКА",
    "Stand aside": "Вне рынка",
    "EXECUTE NOW": "ВХОД СЕЙЧАС",
    "LEAN LONG": "УКЛОН В ЛОНГ",
    "LEAN SHORT": "УКЛОН В ШОРТ",
    "LONG": "ЛОНГ",
    "SHORT": "ШОРТ",
    "Long": "Лонг",
    "Short": "Шорт",
    "Bullish": "Бычий",
    "Bearish": "Медвежий",
    "Neutral": "Нейтральный",
    "BULLISH": "БЫЧИЙ",
    "BEARISH": "МЕДВЕЖИЙ",
    "NEUTRAL": "НЕЙТРАЛЬНЫЙ",
    "Extreme Fear": "Экстремальный страх",
    "Fear": "Страх",
    "Greed": "Жадность",
    "Extreme Greed": "Экстремальная жадность",
    "Risk On": "Риск-аппетит",
    "Risk Off": "Уход от риска",
    "RISK-ON": "РИСК-АППЕТИТ",
    "RISK-OFF": "УХОД ОТ РИСКА",
    "STRONG LONG": "СИЛЬНЫЙ ЛОНГ",
    "STRONG SHORT": "СИЛЬНЫЙ ШОРТ",
    "1H FLAT": "1H ВНЕ РЫНКА",
    "1H WAIT": "1H ОЖИДАНИЕ",
    "no levels": "нет уровней",
    "chasing": "догон цены",
    "in zone": "в зоне",
    "the timing layer stays out": "слой тайминга вне рынка",
    "US STOCKS": "АКЦИИ США",
    "EU STOCKS": "АКЦИИ ЕС",
    "EU INDICES": "ИНДЕКСЫ ЕС",
    "ETFS": "ETF",
    "RUS": "РФ (MOEX)",
    "HALTED": "ОСТАНОВЛЕНО",
    "OK": "ОК",
    "stood aside": "вне рынка",
    "awaiting check": "ожидает проверки",
    "clean move": "чистое движение",
    "in noise": "в шуме",
    "correct": "верно",
    "wrong": "ошибка",
    "missed": "промах",
    "no stats": "нет данных",
    "no data": "нет данных",
    "no new entry": "нет нового входа",
    "past its stop": "ниже стопа",
    "diverge": "расхождение",

    // ---- Asset Classes & Groups ----
    "INDICES & MACRO": "ИНДЕКСЫ И МАКРО",
    "Indices & Macro": "Индексы и макро",
    "COMMODITIES": "СЫРЬЁ",
    "Commodities": "Сырьё",
    "US TECH": "США: ТЕХНОЛОГИИ",
    "US Tech": "США: Технологии",
    "US HEALTHCARE": "США: ЗДРАВООХРАНЕНИЕ",
    "US Healthcare": "США: Здравоохранение",
    "US FINANCE": "США: ФИНАНСЫ",
    "US Finance": "США: Финансы",
    "US CONSUMER": "США: ПОТРЕБИТЕЛЬСКИЙ",
    "US Consumer": "США: Потребительский",
    "US INDUSTRIAL": "США: ПРОМЫШЛЕННОСТЬ",
    "US Industrial": "США: Промышленность",
    "US SEMI": "США: ПОЛУПРОВОДНИКИ",
    "US Semi": "США: Полупроводники",
    "US SOFTWARE": "США: СОФТ",
    "US Software": "США: Софт",
    "EUROPE": "ЕВРОПА",
    "Europe": "Европа",
    "CRYPTO": "КРИПТА",
    "Crypto": "Крипта",
    "FOREX": "ФОРЕКС",
    "Forex": "Форекс",
    "MOEX": "МОСБИРЖА",
    "Stock US": "Акции США",
    "Stock RU": "Акции РФ",
    "Stock EU": "Акции ЕС",
    "Index": "Индекс",
    "Bonds": "Облигации",

    // ---- Common Table Headers ----
    "Asset": "Актив",
    "Assets": "Активы",
    "Signal": "Сигнал",
    "Signals (Session · Hybrid · Guru · Analyst)": "Сигналы (Сессии · Гибрид · Гуру · Аналитик)",
    "Session Signal": "Сигнал сессий",
    "Session Acc": "Точность сессий",
    "Price": "Цена",
    "Probability": "Вероятность",
    "Confidence": "Уверенность",
    "Conviction": "Убеждённость",
    "Conv": "Увер.",
    "Mode": "Режим",
    "Date": "Дата",
    "Dates": "Даты",
    "Day": "День",
    "Days": "Дни",
    "Month": "Месяц",
    "Recommendation": "Рекомендация",
    "RL (DPG · IQL · 1H)": "RL (DPG · IQL · 1H)",
    "Entry record": "История входов",
    "Move / hold": "Ход / срок",
    "Move vs band": "Ход / шум",
    "Entry zone": "Зона входа",
    "Entry": "Вход",
    "Exit": "Выход",
    "Exit at": "Выход по",
    "Entered": "Вход",
    "Exited": "Выход",
    "Stop": "Стоп",
    "Stop / Dist": "Стоп / дист.",
    "Stop away": "До стопа",
    "Target": "Цель",
    "Target first": "Сначала цель",
    "Now": "Сейчас",
    "Status": "Статус",
    "State": "Состояние",
    "Side": "Сторона",
    "Dir": "Напр.",
    "Call": "Сигнал",
    "Action": "Действие",
    "Actions": "Действия",
    "Result": "Итог",
    "Outcome": "Исход",
    "Score": "Скор",
    "Rank": "Ранг",
    "Group": "Группа",
    "Class": "Класс",
    "Asset Class": "Класс активов",
    "Market": "Рынок",
    "Sector": "Сектор",
    "Sector / Group": "Сектор / группа",
    "Part": "Сессия",
    "Range": "Диапазон",
    "Bars": "Бары",
    "Hit rate": "Точность",
    "Hit Rate": "Точность",
    "Hits": "Попадания",
    "Correct": "Верно",
    "Missed": "Промахи",
    "Miss Rate": "Ошибки",
    "Pending": "В ожидании",
    "Scored": "Проверено",
    "Issued": "Выдано",
    "Filled": "Исполнено",
    "Kept": "Оставлено",
    "Edge": "Перевес",
    "Mean Edge": "Ср. перевес",
    "Lift": "Прирост",
    "Lift vs Raw": "Прирост к базе",
    "Lift vs baseline": "Прирост к базе",
    "Move": "Движение",
    "Return": "Доходность",
    "Return / day": "Доход / день",
    "Mean Ret": "Ср. доход",
    "Mean return": "Ср. доходность",
    "Mean PnL": "Ср. PnL",
    "Net return": "Чистый доход",
    "Net per trade": "Чисто / сделка",
    "Net/Trade": "Чисто/сд.",
    "Net a held bar": "Чисто / бар",
    "Cumulative": "Накопл.",
    "5d return": "Доход 5д",
    "vs group": "к группе",
    "Taleb": "Талеб",
    "Exp.": "Ожид.",
    "Size": "Размер",
    "Qty": "Кол-во",
    "Fee": "Комиссия",
    "Risk %": "Риск %",
    "P&L": "P&L",
    "Realized P&L": "Реализ. P&L",
    "MTM P&L": "Текущий P&L",
    "Weight / Target": "Вес / цель",
    "Horizon": "Горизонт",
    "Calibration": "Калибровка",
    "Coverage": "Покрытие",
    "Drift": "Дрейф",
    "Coin": "Монетка",
    "Family": "Семейство",
    "Pattern": "Паттерн",
    "Proof": "Доказат.",
    "Proven": "Подтв.",
    "Proven on": "Подтв. на",
    "Level": "Уровень",
    "Trend": "Тренд",
    "Momentum": "Моментум",
    "Leader": "Лидер",
    "Laggard": "Аутсайдер",
    "Since": "С даты",
    "From": "С",
    "To": "По",
    "After": "После",
    "Closed": "Закрыто",
    "Held": "Удерж.",
    "Last close": "Посл. закрытие",
    "Forecast for": "Прогноз на",
    "Forecast": "Прогноз",
    "Realized": "Факт",
    "Gap": "Гэп",
    "Regime": "Режим",
    "Regime: bullish / bearish": "Режим: бычий / медвежий",
    "Sentiment: fear / greed": "Настроение: страх / жадность",
    "Volatility": "Волатильность",
    "VIX (volatility)": "VIX (волатильность)",
    "Breadth and correlation": "Ширина и корреляция",
    "Taleb risk across the market": "Хвостовой риск (Талеб) по рынку",
    "Average correlation": "Средняя корреляция",
    "Key-pairs matrix": "Матрица ключевых пар",
    "Systemic stress": "Системный стресс",

    // ---- Sessions & Confluence ----
    "Session split": "Разделение сессий",
    "High-Conviction Confluence (65–75%+)": "Сильный конфлюенс (65–75%+)",
    "No high-conviction confluence signals currently passing all filters.": "Сейчас нет сигналов сильного конфлюенса, прошедших все фильтры.",
    "Forward record": "Форвард-статистика",
    "Held bars scored": "Проверено баров удержания",
    "Entered today": "Новые входы сегодня",
    "Last results (newest first)": "Последние результаты (сначала новые)",
    "Recent scored calls": "Недавние проверенные сигналы",
    "Names (strongest first)": "Активы (сначала сильнейшие)",
    "By asset": "По активам",
    "Model Conf": "Увер. модели",
    "OOF Win": "OOF точн.",
    "Bar Hit": "Точн. бара",
    "1H RL Exec": "1H RL вход",
    "Same call on every name": "Одинаковый сигнал по всем активам",
    "Nothing scored yet.": "Пока нет проверенных результатов.",
    "Nothing scored yet: a call is scored on the next bar.": "Пока нет проверенных результатов: сигнал проверяется на следующем баре.",
    "No calls yet.": "Сигналов пока нет.",

    // ---- Universal RL & Intraday ----
    "RL Recommendations": "Рекомендации RL",
    "RL Consensus": "Консенсус RL",
    "RL Accuracy": "Точность RL",
    "RL Strong Consensus Accuracy": "Точность сильного консенсуса RL",
    "RL Accuracy (Strong)": "Точность RL (сильные)",
    "Universal RL (Strong)": "Universal RL (сильные)",
    "DPG · DoubleIQL · 1H stopping": "DPG · DoubleIQL · 1H остановка",
    "Universe Coverage": "Охват вселенной",
    "Base Ticket": "Базовый сигнал",
    "Ensemble p": "Ансамбль p",
    "Q-override": "Q-перевес",
    "1. DPG Band (Daily)": "1. DPG коридор (дневн.)",
    "1. Stateful DPG (Band)": "1. Stateful DPG (коридор)",
    "2. Offline DoubleIQL": "2. Offline DoubleIQL",
    "2. Offline IQL (Daily)": "2. Offline IQL (дневн.)",
    "3. Intraday 1H Stopping": "3. Интрадей 1H остановка",
    "Retrain RL Models Now": "Переобучить RL-модели",
    "Retraining...": "Переобучение...",
    "Universal RL Model Suite": "Комплекс моделей Universal RL",
    "Intraday patterns on 1-hour bars & hourly RL tracker": "Интрадей-паттерны на часовых барах и трекер 1H RL",
    "Hourly Recommendations & Fact Reconciliation": "Часовые рекомендации и сверка с фактом",
    "Hourly Signal Journal & Fact Reconciliation": "Журнал часовых сигналов и сверка с фактом",
    "Productivity by Asset Class": "Результативность по классам активов",
    "Productivity by RL Decision": "Результативность по решениям RL",
    "RL Decision": "Решение RL",
    "1H Decision": "Решение 1H",
    "Bar Price": "Цена бара",
    "Next 1H Bar": "След. 1H бар",
    "Mean Alpha / PnL (bp)": "Ср. альфа / PnL (б.п.)",
    "PnL (bp)": "PnL (б.п.)",
    "Hits only": "Только попадания",
    "Misses only": "Только промахи",
    "Reconcile fact now": "Сверить с фактом",
    "Rescan hourly": "Пересканировать 1H",
    "Found now": "Найдено сейчас",
    "Bars and proofs": "Бары и проверки",
    "Breakout (local)": "Пробой (локальный)",
    "Consensus": "Консенсус",

    // ---- TA Scanner ----
    "Technical analysis scan": "Скан технического анализа",
    "Live Proven TA Accuracy": "Живая точность проверенного ТА",
    "Pattern Catalog": "Каталог паттернов",
    "Patterns with and against the trend": "Паттерны по тренду и против тренда",
    "Trend systems by asset class": "Трендовые системы по классам активов",
    "Proven Verdicts": "Подтверждённые вердикты",
    "Rescan now": "Пересканировать",
    "History check": "Проверка на истории",
    "Buy and hold": "Купи и держи",
    "Family-weighted": "По семействам",
    "Breakout": "Пробой",
    "Breakouts": "Пробои",
    "Max DD": "Макс. просадка",
    "Max drawdown": "Макс. просадка",
    "Sharpe": "Шарп",
    "Sharpe at 0.1%": "Шарп при 0.1%",
    "Placebo": "Плацебо",
    "Halves": "Половины",
    "Tests": "Тесты",
    "System": "Система",
    "Verdict": "Вердикт",

    // ---- Strength & Hybrid ----
    "Relative strength": "Относительная сила",
    "12 months, skip 1": "12 месяцев, пропуск 1",
    "Book size": "Размер портфеля",
    "Cheapness": "Недооценённость",
    "Hold, equal weights": "Держать, равные веса",
    "Details: live record, model rank, full lists": "Детали: живая статистика, ранг моделей, полные списки",
    "Model 5d .. 250d": "Модель 5д .. 250д",
    "Model rank, 5 to 250 days": "Ранг моделей от 5 до 250 дней",
    "Timing x model rank": "Тайминг × ранг моделей",
    "Top - bottom third": "Верхняя − нижняя треть",
    "Top third vs group": "Верхняя треть к группе",
    "Top 20% (picks)": "Топ-20% (выбор)",
    "Bottom third": "Нижняя треть",
    "Third": "Треть",
    "Each": "Каждая",
    "Position": "Позиция",
    "Right": "Верно",
    "Scored rows": "Проверено строк",
    "Hybrid rank": "Гибридный ранг",
    "Picks beat group": "Выбор лучше группы",
    "Picks excess, 5d": "Превышение выбора, 5д",
    "Top third - bottom third, 5d": "Верхняя − нижняя треть, 5д",
    "Recent scored rows": "Недавние проверенные строки",
    "Nothing scored yet: a ranking is scored 5 trading days after its day.": "Пока нет проверенных строк: рейтинг проверяется через 5 торговых дней.",

    // ---- Portfolio, Risk & Levels ----
    "Capital (MTM)": "Капитал (MTM)",
    "Equity (MTM)": "Капитал (MTM)",
    "Exposure (Gross / Net)": "Экспозиция (брутто / нетто)",
    "Gross exposure": "Брутто-экспозиция",
    "Diversification": "Диверсификация",
    "Portfolio Heat & 1d VaR": "Нагрев портфеля и 1д VaR",
    "Holdings": "Открытые позиции",
    "Sector exposure": "Экспозиция по секторам",
    "Held-asset correlation": "Корреляция открытых позиций",
    "Closed Trades & Realized Performance": "Закрытые сделки и реализованный итог",
    "Add / update": "Добавить / обновить",
    "Open position": "Открыть позицию",
    "Record opened position": "Записать открытую позицию",
    "My positions": "Мои позиции",
    "Trade levels": "Торговые уровни",
    "Scan for new setups": "Искать новые сетапы",
    "Fill at edge": "Вход от края",
    "At risk to stop": "Риск до стопа",
    "Bound by": "Ограничено",
    "Size for % risk": "Размер под % риска",
    "% of equity": "% капитала",
    "Warnings": "Предупреждения",
    "Portfolio Risk Budget, VaR / CVaR & Stress Test": "Риск-бюджет портфеля, VaR / CVaR и стресс-тест",
    "1-Day Portfolio VaR & CVaR": "1-дневный VaR и CVaR портфеля",
    "Horizon & Crisis Stress": "Горизонт и кризисный стресс",
    "Risk Budget Utilization": "Использование риск-бюджета",
    "Risk Alerts": "Предупреждения риска",
    "Max sector / class exposure": "Макс. доля сектора / класса",
    "Next week's volatility": "Волатильность на след. неделе",
    "P(rough week)": "P(штормовой недели)",
    "Taleb risk": "Хвостовой риск (Талеб)",
    "Limits": "Лимиты",
    "Refresh": "Обновить",
    "Confirm": "Подтвердить",
    "Cancel": "Отмена",
    "Close": "Закрыть",
    "Edit": "Изм.",
    "Save": "Сохранить",
    "Add": "Добавить",
    "asset": "актив",
    "asset, e.g. SBER": "актив, напр. SBER",
    "entry price": "цена входа",
    "entry (auto)": "вход (авто)",
    "exit price": "цена выхода",
    "size USD": "размер USD",
    "stop (opt)": "стоп (опц.)",
    "qty": "кол-во",
    "Add 2+ positions to see their correlation.": "Добавьте 2 и более позиции, чтобы увидеть их корреляцию.",
    "No open positions. Add one above (it is the same book as the Risk page).": "Нет открытых позиций. Добавьте позицию выше (общая книга со страницей «Риск»).",
    "No positions - sector exposure is empty.": "Нет позиций — отраслевая экспозиция пуста.",
    "No closed trades recorded yet. Closed positions will appear here with realized P&L, win rate, and equity curve.": "Закрытых сделок пока нет. Здесь появятся реализованный P&L, винрейт и кривая капитала.",

    // ---- Performance, Models & Research ----
    "Accuracy Reconcile": "Сверка точности",
    "Accuracy by asset": "Точность по активам",
    "Accuracy over time": "Точность во времени",
    "Accuracy without noise": "Точность без шума",
    "Accuracy, every outcome": "Точность по всем исходам",
    "Active Session Models (live forward)": "Активные сессионные модели (лайв)",
    "All session targets": "Все сессионные цели",
    "Leaders (current model)": "Лидеры (текущая модель)",
    "Meta-sizing shadow": "Тень мета-сайзинга",
    "Model calls on a day forecast": "Сигналы моделей на дневной прогноз",
    "Range forecast, live": "Прогноз диапазона (лайв)",
    "Recommendations vs fact": "Рекомендации против факта",
    "Active Production Models": "Активные продакшн-модели",
    "Champions": "Чемпионы",
    "Champions by asset": "Чемпионы по активам",
    "Average score": "Средний скор",
    "Average model age": "Средний возраст моделей",
    "Policy Markets": "Рынки политики",
    "Session Split (all calls)": "Сессии (все сигналы)",
    "Session Split (strong calls)": "Сессии (сильные сигналы)",
    "Universal RL Suite": "Комплекс Universal RL",
    "Sharpe-weighted training score": "Оценка обучения с весом Шарпа",
    "held-out gated session policies": "отфильтрованные политики сессий",
    "Age (d)": "Возраст (д)",
    "CB acc": "CB точн.",
    "LSTM acc": "LSTM точн.",
    "Live acc": "Лайв точн.",
    "Ensemble": "Ансамбль",
    "Profit (train)": "Прибыль (train)",
    "Retrain due": "Пора переобучить",
    "No quality report": "Нет отчёта качества",
    "80%+ Precision Stack — Holdout vs Live Reconciliation": "Стек точности 80%+ — Holdout против Live",
    "Multi-Layer Confluence Matrix": "Многоуровневая матрица конфлюенса",
    "Asset-Class Calibration & Regime Quarantine": "Калибровка по классам и карантин режимов",
    "Calibration & Drift Gate": "Шлюз калибровки и дрейфа",
    "Live Accuracy by Confidence": "Живая точность по уверенности",
    "Active TA signals": "Активные ТА-сигналы",
    "Experiment Journal": "Журнал экспериментов",
    "Historical Experiment Archive": "Архив прошлых экспериментов",
    "Agent status": "Статус агента",
    "Alignment": "Согласованность",
    "Gate Status": "Статус шлюза",
    "High-Conf WR": "WR выс. увер.",
    "Holdout WR": "Holdout WR",
    "Live WR": "Live WR",
    "Conf Slope": "Наклон увер.",
    "IQL Adv (bp)": "IQL преим. (б.п.)",
    "Neural lift": "Прирост нейросети",
    "Median neural lift": "Медиан. прирост нейросети",
    "Layer": "Слой",
    "Model": "Модель",
    "Cycle": "Цикл",
    "Detail": "Детали",
    "Improved": "Улучшено",
    "Hours": "Часы",
    "No active RL signals available right now.": "Сейчас нет активных сигналов RL.",

    // ---- News, Guru, Sectors, What-If, Analyst ----
    "Digest of authoritative sources, ranked by significance (source weight times headline sentiment). The same feed as the news_analyzer console.":
      "Дайджест авторитетных источников, отсортированный по значимости (вес источника × тональность заголовка). Единая лента с консолью news_analyzer.",
    "No news - sources unavailable (no network or empty feed).": "Новостей нет — источники недоступны (нет сети или пустая лента).",
    "Council of Legends": "Совет легенд",
    "Guru Council": "Совет гуру",
    "Long-term value": "Долгосрочная стоимость",
    "Assets with a verdict": "Активов с вердиктом",
    "Bullish calls": "Бычьих оценок",
    "Council accuracy (60d)": "Точность совета (60д)",
    "Per-guru accuracy (60d)": "Точность по каждому гуру (60д)",
    "Average move after signal": "Среднее движение после сигнала",
    "Move when bullish": "Движение при бычьей оценке",
    "Verdicts by asset": "Вердикты по активам",
    "Guru verdict": "Вердикт гуру",
    "ML signal": "Сигнал ML",
    "Recalculate all": "Пересчитать все",
    "latest assessment for each": "последняя оценка по каждому",
    "over 60 days, non-HOLD verdicts": "за 60 дней, без вердиктов HOLD",
    "Sector momentum": "Моментум секторов",
    "Heatmap: sector by week": "Тепловая карта: сектора по неделям",
    "No sector data.": "Нет данных по секторам.",
    "Weekly sector returns (in percent) and rotation momentum. Green is inflow, red is outflow. Best and worst asset in each sector over the period.":
      "Недельная доходность секторов (в процентах) и моментум ротации. Зелёный — приток капитала, красный — отток. Лучший и худший актив в каждом секторе.",
    "Pick assets": "Выбрать активы",
    "Run simulation": "Запустить симуляцию",
    "Equity curve": "Кривая капитала",
    "Initial": "Начальный",
    "Final": "Итоговый",
    "Per asset": "По активам",
    "Not enough data to chart.": "Недостаточно данных для графика.",
    "Hypothetical backtest: what if you had invested $X, N days ago, following the model's CatBoost signals? Read-only, uses the existing trained models.":
      "Гипотетический бэктест: что было бы при вложении $X N дней назад по сигналам CatBoost? Режим чтения на текущих обученных моделях.",
    "Analyst Agent": "Аналитик-агент",
    "Run a pass": "Запустить прогон",
    "Latest scored judgments": "Последние проверенные оценки",
    "Latest session calls": "Последние сессионные сигналы",
    "Scored judgments": "Проверенные оценки",
    "Scored leans": "Проверенные уклоны",
    "Against the baselines": "Против бейзлайнов",
    "Does conviction mean anything?": "Имеет ли значение уверенность?",
    "When the agent and the payoff table agree": "Когда агент и матрица выплат совпадают",
    "Where the agent disagrees with the ensemble": "Где агент расходится с ансамблем",
    "Team specialist accuracy & critic impact": "Точность специалистов и вклад критика",
    "Intraday: the next session": "Интрадей: следующая сессия",
    "One asset at a time": "По одному активу",
    "Awaiting outcome": "Ожидает исхода",
    "Baseline": "Бейзлайн",
    "Forecaster": "Прогнозист",
    "Interval coverage": "Покрытие интервала",
    "Open to close": "От открытия к закрытию",
    "Shuffle control": "Контроль перемешивания",
    "Specialist role": "Роль специалиста",
    "Thesis": "Тезис",
    "Question": "Вопрос",
    "Error (ATR)": "Ошибка (ATR)",
    "In band": "В коридоре",

    // ---- Asset card ----
    "Active architecture": "Активная архитектура",
    "Actual (next bar)": "Факт (след. бар)",
    "All model outputs": "Выходы всех моделей",
    "Analyst: the next session": "Аналитик: следующая сессия",
    "Average actual move": "Среднее факт. движение",
    "Candles (OHLC)": "Свечи (OHLC)",
    "Correct / missed": "Верно / промах",
    "Day q": "Дневной q",
    "Direction (timing)": "Направление (тайминг)",
    "Expected payoff (1 bar)": "Ожид. выплата (1 бар)",
    "Expected vs group": "Ожидание к группе",
    "Fired today": "Сработали сегодня",
    "First hit": "Первое касание",
    "From close": "От закрытия",
    "Hide how-to-read notes": "Скрыть подсказки",
    "Show how-to-read notes": "Показать подсказки",
    "Signal journal": "Журнал сигналов",
    "1 day in 10 wider than": "1 день из 10 шире",
    "1 in 10 beyond": "1 из 10 за пределами",
    "ATR either side of the close": "ATR в каждую сторону от закрытия",
    "no active calls today": "нет активных сигналов сегодня",
    "no band recorded": "коридор не записан",
    "Predictions": "Прогнозы",
    "Reconciled": "Сверено",
    "Journalled": "В журнале",
    "Promoted": "В продакшн",
    "Demoted": "Снято",
    "Flagged": "Помечено",
    "Adopted": "Принято",
    "Generations": "Поколения",
    "Version": "Версия",
    "Value": "Значение",
    "Data": "Данные",
    "Verdicts": "Вердикты",

    // ---- Complete UI Coverage: Common & Base ----
    "Primary": "Основная навигация",
    "no match": "ничего не найдено",
    "page": "страница",
    "asset": "актив",
    "yes": "да",
    "no": "нет",
    "pending": "ожидается",
    "active": "активен",
    "normal": "норма",
    "Normal": "Норма",
    "Not enough history": "Недостаточно истории",
    "loading...": "загрузка...",
    "computing...": "вычисление...",
    "Failed to load.": "Не удалось загрузить.",
    "Nothing in this window.": "В этом окне ничего не найдено.",
    "all classes": "все классы",
    "all assets": "все активы",
    "click a column to sort": "нажмите на заголовок для сортировки",
    "click an asset to open its card": "нажмите на актив, чтобы открыть его карточку",
    "click a row to draw its pattern; the asset link opens its card": "нажмите на строку для графика паттерна; ссылка актива открывает карточку",
    "proven": "подтверждён",
    "not proven": "не подтверждён",
    "suspended": "приостановлен",
    "proven only": "только подтверждённые",
    "with": "по тренду",
    "against": "против тренда",
    "open": "открыт",
    "target hit": "цель достигнута",
    "stopped": "стоп",
    "stopped out": "закрыт по стопу",
    "long": "лонг",
    "short": "шорт",
    "chart": "графические",
    "harmonic": "гармонические",
    "candle / bar": "свечные / бары",
    "READY": "ГОТОВ",
    "OFFLINE": "ОФЛАЙН",
    "HIT": "ПОПАДАНИЕ",
    "[HIT]": "[ПОПАДАНИЕ]",
    "[MISS]": "[ПРОМАХ]",
    "[PENDING]": "[ОЖИДАНИЕ]",
    "FILL": "ВХОД",
    "OVERWEIGHT": "ПЕРЕВЕС",
    "REVIEW": "ПРОВЕРИТЬ",
    "CONFLICT": "КОНФЛИКТ",
    "30 days": "30 дней",
    "Run": "Запуск",
    "Runs": "Серии",
    "Axis": "Ось",
    "Tag": "Тег",
    "File": "Файл",
    "Phase": "Фаза",
    "Step": "Шаг",
    "When": "Когда",
    "Trades": "Сделки",
    "Win Rate": "Винрейт",
    "Win rate": "Винрейт",
    "Profit %": "Прибыль %",
    "Rows": "Строк",
    "Arm": "Вариант",
    "Shown": "Показано",
    "Threshold": "Порог",
    "Resolved": "Завершено",
    "Winners": "Прибыльных",
    "Still open": "Ещё открыты",
    "Minimum": "Минимум",
    "Maximum": "Максимум",
    "Reconcile": "Сверить",
    "Recalculate": "Пересчитать",
    "Language": "Язык",
    "Timing": "Тайминг",
    "Timing Policy": "Политика тайминга",
    "Timing policy": "Политика тайминга",
    "Timing policy (session signal)": "Политика тайминга (сессионный сигнал)",
    "Trade Win": "Точность сделок",
    "Wait Edge": "Эдж ожидания",
    "Today's calls": "Сигналы на сегодня",
    "Today's call (confidence)": "Сигнал сегодня (уверенность)",
    "Strong calls": "Сильные сигналы",
    "★ Strong": "★ Сильный",
    "★ strong": "★ сильный",
    "above most": "выше большинства",
    "middle": "середина",
    "weak": "слабый",
    "scored after the next bar": "проверяется после следующего бара",
    "Ordinary (all calls):": "Обычные (все сигналы):",
    "Overnight: from this day's close to the next open. Intraday: the next session, open to close. Day: this close to the next close.":
      "Ночь: от закрытия текущего дня до следующего открытия. Интрадей: следующая сессия от открытия до закрытия. День: от закрытия к закрытию.",
    "No calls logged yet: the data update writes them every day (or run":
      "Сигналы ещё не записаны: обновление данных сохраняет их ежедневно (или запустите",
    "No session timing policy yet: fit it with menu [TP], signal 2. Decisions are then logged by every data update.":
      "Политика сессионного тайминга ещё не обучена: запустите меню [TP], сигнал 2. После этого решения записываются при каждом обновлении данных.",
    "strong call: the rule's top or bottom tenth": "сильный сигнал: верхняя или нижняя десятая по правилу",
    "held bars scored, right, net": "проверено баров в позиции, верно, нетто",

    // ---- Today & Radar ----
    "broad sell-off: new shorts blocked": "широкая распродажа: новые шорты заблокированы",
    "broad sell-off": "широкая распродажа",
    "ordinary session accuracy (all calls)": "обычная точность сессий (все сигналы)",
    "held policy bars": "бары удержания политики",
    "strong rule calls": "сильные сигналы по правилам",
    "The session each signal forecasts. It is computed from the previous close, so it is normally the next trading day.":
      "Сессия, на которую рассчитан сигнал. Вычисляется по предыдущему закрытию, обычно это следующий торговый день.",
    "HAR forecast of the next session's move: half its expected high-to-low range. Colour: wider or calmer than this asset's usual day (median range of 60 bars).":
      "HAR-прогноз движения следующей сессии: половина ожидаемого диапазона high-low. Цвет показывает, шире или спокойнее день обычного (медиана за 60 баров).",
    "Expected move: (2p - 1) x the usual size of tomorrow's close-to-close move. What the call is worth before costs, if p is right; live accuracy of p is still being collected.":
      "Ожидаемое движение: (2p − 1) × обычный размер дневного движения close-to-close. Потенциал сигнала до комиссий при точной оценке p; живая статистика p продолжает накапливаться.",
    "- predictions are written to the journal and appear here. Accuracy fills in after a couple of days, once signals are reconciled with actual price moves.":
      "— прогнозы записываются в журнал и появляются здесь. Точность заполняется через пару дней после сверки с фактическим движением цены.",
    "long / short / flat positions": "позиции лонг / шорт / кэш",
    "live forward": "лайв-форвард",
    "all calls · non-strong": "все сигналы · обычные",
    "no stats": "нет статистики",
    "no data": "нет данных",

    // ---- Sessions ----
    "The trees + nets assembly (LightGBM, ExtraTrees, Transformer, GRU) on the two parts of the daily move: the overnight gap (previous close to open) and the session (open to close). Calls: RU BUY overnight, SELL intraday and for the day; EU BUY overnight and for the day; US BUY overnight on calm-market days; crypto BUY / SELL for the day; commodities BUY / SELL overnight; forex BUY / SELL for the day. It runs beside the main model and does not change it. Each call is scored on the next bar like the main model's correct (BUY right when the move is up), next to the same side taken on every name of the market.":
      "Ансамбль деревьев и нейросетей (LightGBM, ExtraTrees, Transformer, GRU) для двух частей дневного движения: ночного гэпа (close→open) и торговой сессии (open→close). Сигналы: РФ — BUY на ночь, SELL интрадей и на день; ЕС — BUY на ночь и на день; США — BUY на ночь в спокойный рынок; крипто и форекс — BUY/SELL на день; сырьё — BUY/SELL на ночь. Работает параллельно основной модели. Каждый сигнал сверяется на следующем баре в сравнении с базовой стороной рынка.",
    "The timing policy fitted on this page's session probabilities (menu [TP], signal 2), one parameter set per market that passed its held-out gate: filters entries by signal conviction, trend alignment, pullback depth, and volatility, and closes profitable swing positions when ATR-scaled take-profit targets hit. Closed-trade win rate and net return per completed round trip are tracked alongside daily held-bar accuracy and validated held-out OOF win rate.":
      "Политика тайминга, обученная на сессионных вероятностях (меню [TP], сигнал 2) — отдельный набор параметров на каждый рынок, прошедший отложенную проверку: фильтрует входы по уверенности, тренду, откату и волатильности, а также фиксирует прибыль по ATR-целям. Отображается точность закрытых сделок и чистый доход на сделку наряду с точностью баров и OOF-валидацией.",
    "Cross-model high-conviction synergy: unites day-ahead session probability (q/z tail dispersion ≥ 1.5), Hybrid Rank sector momentum, market volatility filter (calm vs storm veto), and intraday 1H Snell RL execution timing. Filters out market noise to deliver high precision (65–75%+) by trading only when all independent engines confirm direction.":
      "Межмодельная синергия высокой уверенности: объединяет сессионные вероятности (хвост q/z ≥ 1.5), секторный моментум Hybrid Rank, фильтр волатильности (штормовое вето) и часовой 1H Snell RL тайминг. Отсекает рыночный шум и торгует только при согласии всех независимых слоёв.",
    "Measured in history (2022-2026, rules chosen on 2016-2020, inputs v2 with the day's range and on RU the MOEX hourly bars): RU overnight 82% vs 69%, RU intraday SELL 63% vs 57%, RU day SELL 61% vs 53%, EU overnight 56% vs 53%, EU day 54% vs 52%, US overnight 62% vs 53%. Added later (every day scored): commodities overnight BUY (top 10%, small predicted move) 63% vs 53% and SELL (bottom 5%, calm market) 66% vs 47%; forex day (with a currency model and central-bank carry) BUY (top 5%, small predicted move) 59% vs 52% and SELL 51% vs 48%; crypto day BUY 49% vs 47% and SELL 55% vs 53% (2025-2026, a falling market: better than the market's side, the weakest of all). Flat moves are not scored. A few weeks of calls are needed before a row says anything.":
      "Исторические замеры (2022–2026, правила отобраны на 2016–2020, признаки v2 с дневным диапазоном и часовыми барами MOEX для РФ): РФ ночь 82% против 69%, РФ интрадей SELL 63% против 57%, РФ день SELL 61% против 53%, ЕС ночь 56% против 53%, ЕС день 54% против 52%, США ночь 62% против 53%. Позже добавлены: сырьё ночь BUY 63% против 53% и SELL 66% против 47%; форекс день BUY 59% против 52% и SELL 51% против 48%; крипто день BUY 49% против 47% и SELL 55% против 53%. Нулевые движения не оцениваются.",
    "Every name of RU, EU and US, every day, like the main model's journal. Each name gets its market's side for each part (the side that wins most often there: RU BUY overnight, SELL intraday and day; EU BUY overnight and day; US BUY overnight; crypto, commodities and forex have no such side, so there it is BUY in the upper half of the day's ranking and SELL in the lower half) and the assembly's rank toward that side as the confidence: 90% = more likely than 90% of the market's names. ★ = a strong call (the rules above, the edge measured in history). Hover a mark for the day, the call and the move.":
      "Все активы РФ, ЕС и США каждый день, как в журнале основной модели. Каждый актив получает доминирующую сторону своего рынка (для крипто, сырья и форекса — верхняя половина рейтинга BUY, нижняя SELL) и перцентиль уверенности ансамбля (90% = выше 90% бумаг рынка). ★ — сильный сигнал с подтверждённым историческим эджем. Наведите на метку, чтобы увидеть дату, сигнал и факт.",

    // ---- Universal RL & Intraday ----
    "DPG · Offline IQL · Intraday 1H across all assets": "DPG · Offline IQL · Интрадей 1H по всем активам",
    "models not trained yet": "модели ещё не обучены",
    "scheduler: rl_retrain (every 168h) · CLI: python train_rl.py": "планировщик: rl_retrain (раз в 168ч) · CLI: python train_rl.py",
    "bp/bar": "б.п./бар",
    "bp/trade": "б.п./сделка",
    "assets": "активов",
    "Retraining...": "Переобучение...",
    "Retrain RL Models Now": "Переобучить RL-модели",
    "older than 14 days — recommended to retrain": "старше 14 дней — рекомендуется переобучить",
    "All three RL algorithms are trained as universal cross-sectional policies and applied uniformly to every asset in":
      "Все три RL-алгоритма обучены как универсальные кросс-секционные политики и равномерно применяются ко всем активам в",
    "and": "и",
    "with zero per-asset exclusions. Retraining runs in the background on GPU + 12 CPU threads (~1-2 min) via":
      "без исключений по отдельным бумагам. Переобучение идёт в фоне на GPU + 12 потоках CPU (~1–2 мин) через",
    "and atomically swaps weights in": "и атомарно обновляет веса в",
    "Universal RL models are still training or not yet built. Click \"Retrain RL Models Now\" above or run":
      "Универсальные RL-модели ещё обучаются или не собраны. Нажмите «Переобучить RL-модели» выше или запустите",
    "How to read:": "Как читать:",
    "STRONG LONG / SHORT": "СИЛЬНЫЙ ЛОНГ / ШОРТ",
    "means both independent daily RL policies (Stateful DPG No-Trade Band and Offline CatBoost DoubleIQL) agree on holding the same direction after transaction costs.":
      "означает, что обе независимые дневные RL-политики (Stateful DPG с зоной бездействия и Offline CatBoost DoubleIQL) согласны в направлении с учётом издержек.",
    "Intraday 1H Stopping": "Часовая остановка 1H",
    "evaluates the current hourly session via Snell-envelope backward induction to tell whether an order should fill at the current hour (":
      "оценивает текущую часовую сессию методом огибающей Снелла, определяя, входить ли на текущем часе (",
    ") or wait for an expected intra-session pullback (": ") или ждать внутридневного отката (",
    "WAIT PULLBACK": "ЖДАТЬ ОТКАТА",
    "DoubleIQL Q-advantage overrode the Stage-A rules anchor": "Преимущество DoubleIQL Q переопределило базовое правило Stage-A",
    "Shreve-Soner GRU No-Trade Band": "Зона бездействия Shreve-Soner GRU",
    "Expectile V + Conservative Anchor": "Expectile V + консервативный якорь",
    "Longstaff-Schwartz Snell Envelope": "Огибающая Снелла (Лонгстафф-Шварц)",
    "patterns on 1-hour bars & hourly RL tracker": "паттерны на часовых барах и трекер 1H RL",
    "Update hourly bars": "Обновить часовые бары",
    "no hourly scan yet: nothing is marked proven until one has run": "часового скана ещё не было: подтверждённые паттерны появятся после запуска",
    "Hourly bars do not update on their own: press \"Update hourly bars\" (or run [4H] in the menu) before reading this tab. \"Reconcile fact now\" matches hourly model recommendations against actual closed 1H bars in":
      "Часовые бары не обновляются сами: нажмите «Обновить часовые бары» (или [4H] в меню). «Сверить с фактом» сопоставляет часовые рекомендации с закрытыми 1H барами в",
    ", evaluating hits, misses, and realized alpha.": ", рассчитывая попадания, промахи и реализованную альфу.",
    "RL · DPG · IQL · 1H Stopping": "RL · DPG · IQL · Остановка 1H",
    "Total Hourly Calls": "Всего часовых сигналов",
    "Time (UTC)": "Время (UTC)",
    "No recorded hourly recommendations yet. Click \"Reconcile fact now\" or run top-up.":
      "Часовых рекомендаций пока нет. Нажмите «Сверить с фактом» или обновите бары.",
    "Every hour after the close of each 1-hour bar (via": "Каждый час после закрытия 1H бара (через",
    "or the scheduler), Atratus logs live predictions across all RL and ensemble models and reconciles previous calls against actual subsequent 1H price action. A":
      "или планировщик) Atratus записывает прогнозы всех RL- и ансамблевых моделей и сверяет прошлые сигналы с фактическим движением следующего 1H бара.",
    "is recorded when the directional move is realized or when a": "засчитывается при реализации направленного движения или когда сигнал",
    "signal correctly anticipates an intraday retracement before entry.": "верно предсказывает внутридневной откат перед входом.",
    "represents the realized directional return in basis points (1 bp = 0.01%).": "показывает реализованную направленную доходность в базисных пунктах (1 б.п. = 0.01%).",
    "breakout within the last": "пробой за последние",
    "Every chart, candle and bar pattern that broke out in the last hourly bars (bars, not clock hours: a market that is closed adds none). Proven = across all assets (or the asset's class) its trades beat random entries at the same hour of day on bars of the same direction and size, in both halves of history. The edge is in HOURLY ATR per trade, several times smaller in price than a daily pattern's. A candle marked (reversed) is the signal taken against the textbook reading, tested as a signal of its own. The entry is the breakout bar's level, known only when that hour has closed. The asset link opens its hourly chart with the pattern drawn. Trend systems and hour-of-day effects were measured on hourly bars and do not pay; they are not shown.":
      "Все графические, свечные и баровые паттерны с пробоем за последние часовые бары (учитываются именно торговые бары). Подтверждён = на всём рынке (или в классе активов) сделки превосходят случайные входы в тот же час дня в обеих половинах истории. Эдж указан в часовых ATR. Пометка (reversed) означает инвертированную трактовку свечи. Ссылка на актив открывает часовой график с разметкой паттерна.",

    // ---- TA Scanner ----
    "Technical analysis": "Технический анализ",
    "no scan yet": "скана ещё не было",
    "Finding patterns needs no scan: they are found from the bars in the database, so the daily data update is enough. The scan (about an hour) decides which patterns are PROVEN; run it once a week, after a new TA version, or after a large data repair. It changes no model and no prediction. Not during a training run (the button refuses), nor during RS or an A/B run (the button cannot see those).":
      "Для поиска паттернов скан не нужен — они находятся по барам из БД после ежедневного обновления. Исторический скан (~1 час) определяет, какие паттерны ПОДТВЕРЖДЕНЫ; запускайте его раз в неделю или после обновления данных. Модели и прогнозы он не меняет.",
    "Every chart, candle and bar pattern that broke out in the window. Proven = across all assets (or the asset's class) its trades beat random entries on bars of the same direction and size in both halves of history; the edge is in ATR per trade. Unproven ones are recognised but no better than chance. The asset link opens its TA chart with the pattern drawn.":
      "Все графические, свечные и баровые паттерны с пробоем в выбранном окне. Подтверждён = превосходит случайный вход в обеих половинах истории; эдж указан в ATR на сделку. Неподтверждённые распознаны, но статистически не лучше случайности.",
    "No scan yet: run [TA] in the menu (or python ta_scan.py).": "Скана ещё не было: запустите [TA] в меню (или python ta_scan.py).",
    "edge = mean hit minus its bar (drift and break-even), n >= 30": "эдж = средняя точность минус порог (дрейф и безубыток), n >= 30",
    "portfolio of the class, same risk per asset, after costs; halves = first 70% / last 30% of dates":
      "портфель класса с равным риском на актив после комиссий; половины = первые 70% / последние 30% дат",
    "edge = R a trade (in ATR) over a random entry of the same side in the same 200-day trend on a bar of the same direction and size, stop at the last opposite swing, measured-move target":
      "эдж = результат сделки (в ATR) сверх случайного входа той же стороны в том же 200-дневном тренде; стоп за противоположным свингом, цель — измеренное движение",
    "edge = mean hold rate minus the placebo at the same distance": "эдж = средняя частота удержания уровня минус плацебо на той же дистанции",
    "via family": "через семейство",
    "via both sides": "по обеим сторонам",
    "Volume-confirmed: the breakout bar trades at least 1.5x its 20-bar average volume and the pattern is at least 3 ATR tall (chosen on data before mid-2022, checked once on the rest). \"Via family\": the pattern's own sample is small, so it is judged with all patterns of its side; it must still be positive itself. \"Against the trend\": the classical reversal use (a long below the 200-day average), judged apart from the trend-following use. A row marked [CLASS] is the same test within one asset class, shown where it proves. \"Both sides\": the shape's long and short trades in one test, not a signal itself (\"pool holds\" when it passes); \"via both sides\": a side proven by it, positive in both halves, one-sided 5% itself and not different from the other side.":
      "Подтверждено объёмом: объём бара пробоя ≥ 1.5× от среднего за 20 баров, высота паттерна ≥ 3 ATR. «Через семейство»: малая выборка паттерна оценивается совместно со всем семейством при собственном положительном эдже. «Против тренда»: контртрендовый разворот, оценивается отдельно. [CLASS] — проверка внутри одного класса активов. «По обеим сторонам» — объединённый тест лонга и шорта.",

    // ---- Strength & Hybrid ----
    "Which assets to hold inside each group this month. Ranked once a month by the past 12 months (skipping the latest; Moscow names together with cheapness). It picks the stronger names in a group; it does not say whether the group goes up or down.":
      "Какие активы держать внутри каждой группы в этом месяце. Пересчитывается раз в месяц по доходности за 12 месяцев (без последнего; для MOEX вместе с недооценённостью). Выбирает сильнейшие бумаги внутри группы, не прогнозируя направление всей группы.",
    "Hold this month": "Держать в этом месяце",
    "Book size: below 100% when the group is more volatile than usual (HAR range); \"each\" is the share of that group's money per name. Rebalance once a month. History 2000-2026: the top third earned +1.15% a month against +0.84% for the whole group, worst drawdown -36% against -44%. Currencies, commodities and crypto are not ranked (nothing found there).":
      "Размер портфеля: ниже 100%, когда волатильность группы выше нормы (HAR); «каждая» — доля капитала группы на бумагу. Ребалансировка раз в месяц. История 2000–2026: верхняя треть +1.15%/мес против +0.84% по группе, макс. просадка −36% против −44%. Валюты, сырьё и крипто не ранжируются.",
    "Top third of each group against the group's average over the month after each ranking. Written once per closed month by the data update, never recomputed.":
      "Верхняя треть каждой группы против среднего по группе за месяц после ранжирования. Записывается один раз по закрытию месяца и не пересчитывается.",
    "(running)": "(текущий)",
    "Nothing scored yet: a ranking is scored once the month after it has begun.":
      "Пока нет проверенных месяцев: рейтинг оценивается по завершении следующего месяца.",
    "CatBoost on the project's features, one model per horizon: the probability that an asset beats its group over the next 5, 10, 20, 60, 120 or 250 trading days (US stocks, EU stocks, ETFs, Moscow). Logged every data update; each row is scored h bars after entry. Correct = the asset landed in the half of its group the model put it in (probabilities run below 50%, so the rank counts, not the side of 50%).":
      "CatBoost на признаках проекта, отдельная модель на горизонт: вероятность, что актив обгонит свою группу на 5, 10, 20, 60, 120 или 250 торговых дней (акции США, ЕС, ETF, MOEX). Сверка идёт через h баров по попаданию в предсказанную половину группы.",
    "Nothing scored yet: the first 5-day rows are scored a week after they were logged.":
      "Пока нет проверенных строк: первые 5-дневные прогнозы проверяются через неделю.",
    "Every bar the served timing policy held a position, split by the asset's 20-day model-rank third that day (out-of-sample history before 2026-10-20, the live log after). With = LONG in the top third or SHORT in the bottom third, against = the reverse. Return = the position's next-day return, averaged per date; t over dates. If the rank adds to the timing, \"with\" beats \"against\".":
      "Каждый бар удержания позиции политикой тайминга в разбивке по 20-дневному рангу модели (до 2026-10-20 OOF, после — лайв). «По» = ЛОНГ в верхней трети или ШОРТ в нижней; «против» — наоборот. Если ранг усиливает тайминг, «по» превосходит «против».",
    "No timing positions with a model rank yet.": "Пока нет позиций тайминга с рангом модели.",
    "Book size this month:": "Размер портфеля в этом месяце:",
    "of usual": "от обычного",
    "Ranked on the past year and cheapness together (Smart-Lab IFRS: P/BV, EV/EBITDA, P/E, each report counted from its publication date).":
      "Ранжирование по доходности за год и недооценённости (МСФО Smart-Lab: P/BV, EV/EBITDA, P/E с даты публикации отчёта).",
    "No ranking stored yet. The data update writes one after each month closes, or run":
      "Рейтинг ещё не сохранён. Он записывается после закрытия месяца, либо запустите",
    "probability of beating the group over 5 / 10 / 20 / 60 / 120 / 250 trading days":
      "вероятность обогнать группу на горизонте 5 / 10 / 20 / 60 / 120 / 250 торговых дней",
    "The trees + nets assembly (LightGBM, ExtraTrees, Transformer, GRU, distance to the 52-week high) ranks every asset inside its group for the next 5 trading days. It runs beside the main model and does not change it. Each day's ranking is logged and scored once 5 bars have passed: correct when an asset ranked in the upper half of its group also beat the group's median.":
      "Ансамбль деревьев и нейросетей (LightGBM, ExtraTrees, Transformer, GRU, дистанция до 52-нед. максимума) ранжирует каждый актив внутри группы на 5 торговых дней. Работает параллельно основной модели. Сверка через 5 баров: верно, если актив из верхней половины обогнал медиану группы.",
    "Rankings overlap (one per day, each held 5 days), so t counts every 5th day only. A coin scores about 50% accuracy and 0 spread; several weeks are needed before a group says anything.":
      "Рейтинги пересекаются (раз в день, удержание 5 дней), поэтому t считается по каждому 5-му дню. Монетка даёт ~50% точности и нулевой спред.",
    "Today's ranking": "Рейтинг на сегодня",
    "No ranking logged yet: the data update writes one every day (or run":
      "Рейтинг ещё не записан: обновление данных сохраняет его ежедневно (или запустите",

    // ---- Market & Correlations ----
    "Global market regime and sentiment. The regime (bullish/bearish) is built from VIX, the S&P 500 trend and the dollar (DXY). Sentiment is a composite fear and greed index from volatility, market momentum and signal breadth.":
      "Глобальный режим рынка и сантимент. Режим (бычий/медвежий) строится по VIX, тренду S&P 500 и доллару (DXY). Сантимент — сводный индекс страха и жадности по волатильности, моментуму и ширине сигналов.",
    "0 bearish - 100 bullish": "0 медвежий — 100 бычий",
    "S&P 500 (trend)": "S&P 500 (тренд)",
    "S&P 500 (detail)": "S&P 500 (детали)",
    "Dollar (DXY)": "Доллар (DXY)",
    "0 fear - 100 greed": "0 страх — 100 жадность",
    "Low volatility, a rising market and a BUY skew push the index toward greed; a VIX spike and a SELL skew push it toward fear.":
      "Низкая волатильность, рост рынка и перевес BUY сдвигают индекс к жадности; всплеск VIX и перевес SELL — к страху.",
    "S&P 500 momentum": "Моментум S&P 500",
    "Signal breadth": "Ширина сигналов",
    "no asset is under a tail-risk gate": "ни один актив не ограничен по хвостовому риску",
    "Taleb risk is where each asset's current volatility sits in its own history, 0 to 100. High volatility is what came before the big moves; fat-tail kurtosis, which the index used to be built on, did not predict them once volatility was known. Above the soft cut the risk manager shrinks the position; above the hard cut it allows no new entry, long or short.":
      "Риск Талеба — перцентиль текущей волатильности актива в его собственной истории (0–100). Выше мягкого порога риск-менеджер уменьшает размер позиции; выше жёсткого — блокирует новые входы.",
    "0 dispersed - 100 all as one": "0 разрозненно — 100 все вместе",
    "High average pairwise correlation means diversification has stopped working: positions that look separate fall together. The full matrix is on":
      "Высокая средняя парная корреляция означает отказ диверсификации: разные позиции падают одновременно. Полная матрица — на",
    "Average pairwise correlation": "Средняя парная корреляция",
    "Correlation matrix of key assets and a systemic-stress indicator. When everything moves together (high average correlation) it is risk-off and diversification stops working. Low correlation means the market is dispersed and assets trade on their own.":
      "Матрица корреляций ключевых активов и индикатор системного стресса. Когда всё движется синхронно (высокая корреляция), включается risk-off и диверсификация перестаёт работать.",
    "0 dispersed - 100 stress": "0 разрозненно — 100 стресс",
    "Average pairwise correlation of key assets.": "Средняя парная корреляция ключевых активов.",

    // ---- Portfolio, Risk & Levels ----
    "Live command center over open positions (synced with Risk & broker fills): MTM equity, risk contribution, live signal conflicts, rebalancing targets, correlation, and realized performance.":
      "Единый центр управления открытыми позициями (синхронизирован с Risk и сделками брокера): капитал MTM, вклад в риск, конфликты с сигналами, цели ребалансировки, корреляции и реализованный итог.",
    "over limit": "превышен лимит",
    "Red = highly correlated holdings (hidden concentration).": "Красный = высокая корреляция позиций (скрытая концентрация).",
    "Entry / Price": "Вход / Цена",
    "drawdown from peak": "просадка от пика",
    "Unrealized P&L": "Нереализованный P&L",
    "Peak": "Пик",
    "Drawdown scale": "Множитель просадки",
    "Portfolio heat": "Нагрев портфеля",
    "Open positions": "Открытые позиции",
    "Portfolio exposure (gross)": "Экспозиция портфеля (брутто)",
    "Single position": "Одна позиция",
    "Portfolio heat (stop risk)": "Нагрев портфеля (риск до стопов)",
    "Daily loss (halt)": "Дневной убыток (стоп-кран)",
    "Drawdown (halt)": "Просадка (стоп-кран)",
    "Max net directional exposure": "Макс. чистая направленная экспозиция",
    "Target annual volatility": "Целевая годовая волатильность",
    "Drawdown tier 1 (size x0.75)": "Просадка уровень 1 (размер ×0.75)",
    "Drawdown tier 2 (size x0.50)": "Просадка уровень 2 (размер ×0.50)",
    "Kelly fraction": "Доля Келли",
    "Min Kelly threshold": "Мин. порог Келли",
    "Taleb risk: no new entry above": "Риск Талеба: запрет входа выше",
    "rank of today's volatility in the asset's own history": "перцентиль текущей волатильности в истории актива",
    "Taleb risk: size cut above": "Риск Талеба: снижение размера выше",
    "Correlation penalty": "Штраф за корреляцию",
    "Account equity": "Капитал счёта",
    "real account the sheet sizes from; changing it restarts the book": "реальный капитал для расчёта размеров; изменение сбрасывает книгу",
    "Risk per trade": "Риск на сделку",
    "Fee per side": "Комиссия на сторону",
    "commission plus spread, charged on entry and on exit": "комиссия плюс спред на вход и на выход",
    "Net exposure": "Чистая экспозиция",
    "Sector concentration": "Концентрация по секторам",
    "VaR 95% (1d)": "VaR 95% (1д)",
    "CVaR / ES 95% (1d)": "CVaR / ES 95% (1д)",
    "VaR 99% (1d)": "VaR 99% (1д)",
    "CVaR / ES 99% (1d)": "CVaR / ES 99% (1д)",
    "Horizon & Crisis Stress (ρ → 1.0)": "Горизонт и кризисный стресс (ρ → 1.0)",
    "VaR 95% (5d)": "VaR 95% (5д)",
    "Crisis ρ→1 (1d 99%)": "Кризис ρ→1 (1д 99%)",
    "Crisis ρ→1 (5d 99%)": "Кризис ρ→1 (5д 99%)",
    "Portfolio Vol / Div. Ratio": "Волат. портфеля / коэфф. диверсиф.",
    "Probability that the next 5 days are rougher than the asset's usual year (LightGBM over the whole universe; history AUC 0.70). It does not say up or down: a rough week calls for a smaller position and a wider stop.":
      "Вероятность, что следующие 5 дней будут волатильнее обычного года актива (LightGBM по всей вселенной, AUC 0.70). Направление не предсказывает: штормовая неделя требует меньшего размера и более широкого стопа.",
    "No probabilities logged yet: the data update writes them every day (or run":
      "Вероятности ещё не записаны: обновление данных сохраняет их ежедневно (или запустите",
    "From the HTML report: RSI overbought/oversold, a fearful VIX regime, and stale-model reminders. Scans all assets, so it loads on demand.":
      "Из отчёта: перекупленность/перепроданность RSI, страх по VIX и напоминания об устаревших моделях. Сканирует все активы по запросу.",
    "Loading alerts...": "Загрузка предупреждений...",
    "Highest Taleb risk now: where today's volatility sits in each asset's own history, 0 to 100. Above the soft cut position size is reduced; above the hard cut no new entry is allowed, long or short.":
      "Максимальный риск Талеба сейчас: перцентиль текущей волатильности актива (0–100). Выше мягкого порога размер снижен; выше жёсткого новые входы запрещены.",
    "size reduced": "размер снижен",
    "No tail-risk data yet - needs price history in market.db.": "Нет данных по хвостовому риску — нужна история цен в market.db.",
    "The system does not see intraday price. Check at the broker whether the market is inside the entry zone; outside it, skip the setup. Exit is on signal change, the stop is insurance only. Equity is unset on":
      "Система не видит внутридневную цену. Проверьте у брокера, находится ли цена в зоне входа; вне зоны сетап пропускается. Выход по смене сигнала, стоп — только страховка. Капитал не задан на",
    ", so sizes are percentages.": ", поэтому размеры указаны в процентах.",
    "Sizes are not shown.": "Размеры позиций скрыты.",
    "Sniper 80%+ active": "Снайпер 80%+ активен",
    "trailing": "трейлинг",
    "set equity on": "задайте капитал на",
    "No open positions recorded. Record a trade you placed at the broker below, and its stop, result and risk will be measured from your entry.":
      "Открытых позиций нет. Запишите сделку брокера ниже — стоп, результат и риск будут рассчитаны от вашей цены входа.",
    "How often the next session reached the zone's best edge (the bottom for a long, the top for a short) on this asset's past days, each counted in its own expected range":
      "Как часто следующая сессия достигала лучшего края зоны (низа для лонга, верха для шорта) в истории актива",

    // ---- Models, Performance & Research ----
    "Session Split": "Сессионные модели",
    "gated session policy": "отфильтрованная политика сессий",
    "cross-sectional ranker": "кросс-секционный ранжировщик",
    "no scored calls": "нет проверенных сигналов",
    "no report": "нет отчёта",
    "The file": "Файл",
    "appears after": "появится после",
    "full breakdown →": "подробный разбор →",
    "no trades yet": "сделок пока нет",
    "Signal vs noise": "Сигнал против шума",
    "model BUY/SELL calls with an outcome, whole journal": "сигналы BUY/SELL с исходом за весь журнал",
    "An outcome is noise when the next move is smaller than half the asset's median daily move over the previous 60 bars: whether a call was \"right\" by less than that says nothing. The tables below score only the rest. A level whose band clears 50% is a way to tell a strong call from a weak one; a table where every band straddles 50% says that property carries no signal.":
      "Исход считается шумом, если следующее движение меньше половины медианного дневного хода актива за 60 баров. Таблицы ниже оценивают только значимые движения. Уровень с доверительным интервалом выше 50% отделяет сильные сигналы от слабых.",
    "matured rows of the recommendation journal": "созревшие строки журнала рекомендаций",
    "95% band": "95% интервал",
    "No matured recommendations yet: predict.py journals one row per asset a day, and each resolves after its holding period.":
      "Созревших рекомендаций пока нет: predict.py записывает строку в день, сверка идёт после периода удержания.",
    "Technical analysis vs fact": "Теханализ против факта",
    "journaled TA events with an outcome, by family": "события ТА в журнале с исходом по семействам",
    "Proven: n": "Подтв.: n",
    "Proven: right": "Подтв.: верно",
    "A family earns nothing unless \"Right\" beats \"Drift\"; the proven columns are what may drive a recommendation.":
      "Семейство не даёт преимущества, если «Верно» не выше «Дрейфа»; на рекомендации влияют только подтверждённые столбцы.",
    "No matured TA events yet: predict.py journals them daily.": "Созревших событий ТА пока нет: predict.py записывает их ежедневно.",
    "HAR forecast of the next bar's range vs what happened": "HAR-прогноз диапазона следующего бара против факта",
    "Wider than typical": "Шире обычного",
    "Wider than the 1-in-10 level": "Шире уровня 1-из-10",
    "should be about 10%": "должно быть около 10%",
    "Far above 50% / 10% means the forecast runs narrow and stops set from it sit too close; far below means it runs wide.":
      "Сильно выше 50% / 10% означает заниженный прогноз диапазона (стопы слишком близко); сильно ниже — завышенный.",
    "Wide = HAR forecast at least 1.25x the asset's usual day, calm = at most 0.80x (the radar's colours). A band clear of 50% on wide days says the direction calls are worth more when a big move is expected.":
      "Широкий день = HAR ≥ 1.25× обычного дня, спокойный ≤ 0.80×. Интервал выше 50% в широкие дни означает, что сигналы точнее при ожидании сильного движения.",
    "No resolved days yet. The forecast is logged from 2026-10-09 with every radar run and checked when the next bar lands.":
      "Завершённых дней пока нет. Прогноз записывается с 2026-10-09 при каждом прогоне радара и сверяется на следующем баре.",
    "Current-model accuracy will accrue after predict.py runs.": "Точность текущей модели накопится после запусков predict.py.",
    "What the entry zones and stops on the asset card actually did. A trade fills at the worse edge of its zone and ends on the stop or on the signal turning away, both legs charged. Returns are over FILLED trades: an issue that never reached its zone is not a losing trade, it is no trade.":
      "Фактический результат зон входа и стопов с карточек активов. Вход по худшему краю зоны, выход по стопу или смене сигнала с учётом комиссий. Доходность считается только по исполненным сделкам.",
    "Sniper 80%+ benchmark (held-out TEST):": "Эталон Снайпер 80%+ (отложенный TEST):",
    "winners ·": "прибыльных ·",
    "No live Sniper 80%+ levels issued yet - predict.py writes one row per qualified setup.":
      "Живых уровней Снайпер 80%+ пока нет — predict.py записывает каждый квалифицированный сетап.",
    "Nothing has resolved yet, so there is no outcome to report.": "Пока нет завершённых сделок для отчёта.",
    "No level has resolved yet.": "Пока ни один уровень не завершился.",
    "observation phase": "фаза наблюдения",
    "No shadow data yet - runs accrue once predict.py logs meta_prob (shadow on) and those predictions reconcile.":
      "Теневых данных пока нет — накопятся после логирования meta_prob и сверки прогнозов.",
    "reconciled predictions by stated confidence": "сверенные прогнозы по заявленной уверенности",
    "No reconciled predictions yet.": "Сверенных прогнозов пока нет.",
    "Nothing reconciled yet.": "Пока ничего не сверено.",
    "No generations recorded.": "Поколения ещё не записаны.",
    "runs of one side: consecutive same-side calls ride one move, so a run is one bet":
      "серии одного направления: подряд идущие сигналы одной стороны считаются одной ставкой",
    "chance a coin gets at least as many runs right": "вероятность случайно угадать не меньше серий",
    "Rolling signal accuracy over time: the current model generation (":
      "Скользящая точность сигналов во времени: текущее поколение моделей (",
    ") is kept separate from all generations so an old track record does not blend with the new model. Accuracy leaders below.":
      ") отделено от прошлых поколений, чтобы старая история не смешивалась с новой моделью. Ниже — лидеры по точности.",

    // ---- Research ----
    "Research & 80%+ Policy Lab": "Лаборатория исследований и политик 80%+",
    "Out-of-sample vs live reconciliation across Sniper 80%+ Levels, Stage-2 BH-FDR Technical Patterns, 1H Universal RL (DPG · IQL), Session Timing, and Asset-Class Calibration Drift.":
      "Сверка OOF против лайва по уровням Снайпер 80%+, ТА-паттернам Stage-2 BH-FDR, 1H Universal RL (DPG · IQL), сессионному таймингу и калибровке классов активов.",
    "Refresh Policy Snapshot": "Обновить снимок политик",
    "Sniper Trade Levels": "Торговые уровни Снайпер",
    "Proven TA (BH-FDR)": "Подтверждённый ТА (BH-FDR)",
    "Universal RL (DPG · IQL)": "Универсальный RL (DPG · IQL)",
    "Universal RL (DPG · IQL · 1H)": "Универсальный RL (DPG · IQL · 1H)",
    "Target ≥ 80.0% win rate · Wilson 95% lower bound": "Цель ≥ 80.0% точности · нижняя 95% граница Уилсона",
    "Direct comparison of unfiltered baseline noise against each high-precision execution pillar on out-of-sample holdouts and resolved live database records.":
      "Прямое сравнение нефильтрованного бейзлайна с каждым высокоточным слоем исполнения на OOF-выборке и в живой БД.",
    "Pillar": "Слой",
    "Unfiltered Base": "Без фильтра",
    "Wilson 95% LB": "Уилсон 95% ниж.",
    "Scope & Evidence": "Охват и база",
    "pending (0)": "ожидается (0)",
    "Attribution from raw daily signals to 80%+ sniper execution": "Декомпозиция от сырых дневных сигналов до снайперского исполнения 80%+",
    "How realized win rate and per-trade expectancy scale as independent confirmation layers (Session Timing, Stage-2 BH-FDR TA, 1H Universal RL, and Sniper Level Qualification) filter the raw daily ensemble.":
      "Как растут точность и матожидание сделки по мере фильтрации дневного ансамбля независимыми слоями подтверждения (тайминг сессий, ТА BH-FDR, 1H RL и уровни Снайпер).",
    "Signal / Confluence Layer": "Слой сигнала / конфлюенса",
    "Resolved Trades": "Заверш. сделок",
    "Detects live directional degradation and confidence inversion (": "Выявляет деградацию направления и инверсию уверенности (",
    ") across asset classes so raw daily signals are quarantined before causing drawdown.":
      ") по классам активов, помещая проблемные сигналы в карантин до просадки.",
    "Policy Action": "Действие политики",
    "Ticker-level quarantine candidates": "Кандидаты на карантин по тикерам",
    "(WR < 38%, n ≥ 20 in rolling window):": "(WR < 38%, n ≥ 20 в скользящем окне):",
    "Policy Layers (Execution & Sizing History)": "Слои политик (история исполнения и сайзинга)",
    "never computed": "ещё не рассчитывалось",
    "On Live Signals": "На живых сигналах",
    "no live decisions logged": "живых решений не записано",
    "Calibration check across probability distance from 0.50: sizing up on strong signals only works when higher confidence maps to higher realized accuracy and return.":
      "Проверка калибровки по удалению вероятности от 0.50: увеличивать размер на сильных сигналах имеет смысл, только если более высокая уверенность даёт лучшую точность.",
    "Top live conviction signals from the continuous-action Universal RL policy and whether they agree with the daily directional model.":
      "Топ живых сигналов высокой уверенности из непрерывной политики Universal RL и их согласие с дневной моделью.",
    "RL Action": "Действие RL",
    "Proven TA Pattern Discovery": "Поиск подтверждённых ТА-паттернов",
    "Stage-2 BH-FDR · 45 shapes": "Stage-2 BH-FDR · 45 фигур",
    "Statistically validated technical patterns and support/resistance levels passing out-of-sample holdout and Benjamini-Hochberg FDR screening.":
      "Статистически подтверждённые технические паттерны и уровни поддержки/сопротивления, прошедшие OOF-проверку и отбор Бенджамини–Хохберга (BH-FDR).",
    "Chart patterns detected": "Найдено графич. паттернов",
    "S/R level clusters": "Кластеров уровней S/R",
    "Trend regimes tracked": "Трендовых режимов",
    "Last scan": "Последний скан",
    "Open Technical Analysis →": "Открыть теханализ →",
    "TA summary not yet cached.": "Сводка ТА ещё не кэширована.",
    "Assets in this step": "Активов на шаге",
    "Left in this step": "Осталось на шаге",
    "Left in the run": "Осталось в прогоне",
    "The agent has not published any progress yet.": "Агент ещё не опубликовал прогресс.",
    "Campaign director": "Директор кампании",
    "Recipe": "Рецепт",
    "Posterior": "Апостериор",
    "Chosen by": "Выбрано",
    "Recent Winners": "Последние победители",
    "No research runs yet.": "Исследовательских запусков пока нет.",
    "ADOPTABLE": "ПРИГОДЕН",
    "not adoptable": "непригоден",

    // ---- Guru, What-If, Experience & Analyst ----
    "Long-term": "Долгосрочные",
    "value": "стоимостные",
    "verdicts from the council (Lynch, Buffett, Graham, Munger), shown only for assets with real fundamentals. This is a value overlay, not a short-term signal - the ML column is the primary trade signal and is always shown. Accuracy is tracked at the 60-day value horizon.":
      "вердикты совета (Линч, Баффет, Грэм, Мангер) только для активов с реальными фундаментальными данными. Это стоимостной фильтр, а не краткосрочный сигнал — основным остаётся столбец ML. Точность измеряется на 60-дневном горизонте.",
    "Lynch": "Линч",
    "Buffett": "Баффет",
    "Graham": "Грэм",
    "Munger": "Мангер",
    "No verdicts - run": "Вердиктов нет — запустите",
    "to assess assets.": "для оценки активов.",
    "Re-fetch fundamentals (Smart-Lab + yfinance) and re-score every stock. Runs for a few minutes.":
      "Повторно загрузить фундаментальные данные (Smart-Lab + yfinance) и пересчитать все акции. Занимает несколько минут.",
    "ML and guru disagree": "ML и совет гуру расходятся",
    "Setup": "Настройка",
    "Top N by score": "Топ-N по скору",
    "Top N": "Топ N",
    "Capital $": "Капитал $",
    "Days back": "Дней назад",
    "Strategy": "Стратегия",
    "equal": "равные веса",
    "kelly": "Келли",
    "add asset": "добавить актив",
    "Tried": "Проверено",
    "genome signatures ever evaluated": "всего оценённых сигнатур геномов",
    "produced a recorded finding": "дали зафиксированный результат",
    "Cleared once": "Прошли раз",
    "passed the held-out gate": "прошли отложенный шлюз",
    "Replicated": "Воспроизведены",
    "passed it twice or more": "прошли дважды и более",
    "reached production": "вышли в продакшн",
    "Levers": "Рычаги",
    "Lever": "Рычаг",
    "Genomes": "Геномы",
    "Genome": "Геном",
    "No levers recorded.": "Рычаги не записаны.",
    "No genomes recorded.": "Геномы не записаны.",
    "No generations recorded.": "Поколения не записаны.",
    "No findings recorded.": "Результаты не записаны.",
    "No verdicts recorded.": "Вердикты не записаны.",
    "Nearest neighbours": "Ближайшие соседи",
    "Shared levers": "Общие рычаги",
    "Overlap": "Пересечение",
    "No neighbours recorded.": "Соседи не записаны.",
    "Powered": "Мощность",
    "Verdict:": "Вердикт:",
    "Agent": "Агент",
    "agent": "агент",
    "Session": "Сессия",
    "Rate": "Доля",
    "why": "почему",
    "stand aside:": "в стороне:",
    "risk:": "риск:",
    "stand aside": "в стороне",
    "trade": "торговать",
    "Trade it?": "Торговать?",
    "filled by the daily cycle, not by hand": "заполняется ежедневным циклом автоматически",
    "nothing scored yet": "пока нет проверенных",
    "Five conditions, all of which have to hold. The word alone says nothing about which one is missing, so they are listed.":
      "Пять обязательных условий. Само слово вердикта не говорит, какого именно не хватает, поэтому все перечислены ниже.",
    "unshuffled MAE": "MAE без перемеш.",
    "shuffled MAE": "MAE с перемеш.",
    "survives shuffle": "переживает перемеш.",
    "disagreeing judgments": "расходящиеся оценки",
    "agent MAE there": "MAE агента там",
    "ensemble MAE there": "MAE ансамбля там",
    "No judgment has a matching ensemble signal yet.": "Пока нет оценок с сопоставленным сигналом ансамбля.",
    "pre-critic hit": "до критика",
    "post-critic hit": "после критика",
    "critic flips": "развороты критика",
    "cannot tell yet": "пока нельзя сказать",
    "inverted": "инвертирована",
    "informative": "информативна",
    "No directional call has resolved yet.": "Направленных оценок ещё не завершилось.",
    "they agree": "совпадают",
    "MAE when they agree": "MAE при совпадении",
    "MAE when they disagree": "MAE при расхождении",
    "Nothing carries a forecast yet.": "Пока нет записей с прогнозом.",
    "coin 50.0%": "монетка 50.0%",
    "(lead assets)": "(ведущие активы)",
    "Direction by conviction:": "Направление по уверенности:",
    "No session calls yet.": "Сессионных сигналов пока нет.",
    "The intraday standings could not be computed.": "Не удалось рассчитать интрадей-статистику.",
    "a pass is already running": "прогон уже запущен",
    "Run now": "Запустить сейчас",
    "Nothing scored for": "Нет проверенных оценок для",
    "yet.": "пока.",
    "No scored judgments yet. Run a pass, then let the daily cycle fill the outcomes; a judgment is only scorable once its horizon has elapsed.":
      "Проверенных оценок пока нет. Запустите прогон и дождитесь закрытия горизонта в ежедневном цикле.",

    // ---- Asset Card ----
    "Update data + forecast": "Обновить данные + прогноз",
    "Update hourly + intraday levels": "Обновить 1H + интрадей-уровни",
    "Downloads fresh bars for this asset only and makes its forecast; the other assets wait for the full data update":
      "Загружает свежие бары только для этого актива и пересчитывает прогноз; остальные ждут полного обновления",
    "Downloads fresh hourly bars for this asset only and recomputes its intraday levels":
      "Загружает свежие часовые бары для этого актива и пересчитывает внутридневные уровни",
    "no forecast yet": "прогноза ещё нет",
    "Active exposure stance decided by the current session timing policy.": "Активная позиция по текущей политике сессионного тайминга.",
    "Place in group, 20 days": "Место в группе, 20 дней",
    "Cross-sectional momentum standing of this asset relative to its sector peers over 20 days.":
      "Кросс-секционный моментум актива относительно аналогов в группе за 20 дней.",
    "Usual range, 20 days": "Обычный диапазон, 20 дней",
    "Expected two-sided price envelope based on the historical 20-day median amplitude.":
      "Ожидаемый двусторонний коридор цены на основе медианной 20-дневной амплитуды.",
    "Direction comes from the timing policy; the group place does not say up or down, only whether this asset tends to do better than its neighbours. Details below: click a title to open it.":
      "Направление задаёт политика тайминга; место в группе не говорит вверх или вниз — только сильнее или слабее актив своих соседей. Подробности ниже по клику на заголовок.",
    "Target order entry price band based on current volatility and session levels.":
      "Целевая зона лимитного входа с учётом текущей волатильности и уровней сессии.",
    "Risk invalidation stop price level.": "Уровень стоп-лосса, отменяющий сценарий.",
    "TA levels": "Уровни ТА",
    "Nearest proven technical support and resistance levels.": "Ближайшие подтверждённые уровни поддержки и сопротивления.",
    "Profit target objective for this session trade.": "Целевой уровень фиксации прибыли по сделке.",
    "Typical move / hold": "Обычный ход / удержание",
    "Expected percentage move magnitude and holding duration.": "Ожидаемая амплитуда движения и длительность удержания.",
    "Historical accuracy record of this signal type.": "Историческая точность данного типа сигнала.",
    "Now (hourly)": "Сейчас (1H)",
    "Intraday execution progress tracking hourly bars.": "Прогресс внутридневного исполнения по часовым барам.",
    "position": "позиция",
    "Guru Council and the analyst have their own panels further down this card.":
      "Совет гуру и аналитик вынесены в отдельные панели ниже на этой карточке.",
    "TA levels show the nearest proven support and resistance levels and their historical hold rate.":
      "Уровни ТА показывают ближайшие подтверждённые поддержку/сопротивление и частоту их удержания в истории.",
    "DPG · IQL · Intraday 1H": "DPG · IQL · Интрадей 1H",
    "all assets on /rl": "все активы на /rl",
    "Continuous stateful policy adjusting asset allocation inside dynamic threshold bounds.":
      "Непрерывная политика с памятью состояния, корректирующая позицию внутри динамических границ.",
    "Offline Q-learning value estimate over state transitions to filter marginal trades.":
      "Офлайн-оценка Q-обучения для отсева пограничных сделок.",
    "Optimal stopping decision on hourly bars within the trading session.":
      "Оптимальная остановка на часовых барах внутри торговой сессии.",
    "Hourly Hit Rate:": "Точность 1H:",
    "All hourly signals →": "Все часовые сигналы →",
    "Universal cross-asset RL layer:": "Универсальный межрыночный слой RL:",
    "Stateful DPG": "Stateful DPG",
    "learns a dynamic Shreve-Soner no-trade band to filter costly whipsaws;":
      "обучает динамическую зону бездействия Shreve-Soner для фильтрации ложных разворотов;",
    "Offline DoubleIQL": "Offline DoubleIQL",
    "overrides the rules anchor only when both CatBoost Q-critics confirm positive net advantage;":
      "переопределяет базовое правило только когда оба Q-критика CatBoost подтверждают чистый плюс;",
    "times intra-session execution on 1H bars.": "выбирает момент входа внутри сессии на часовых барах.",
    "patterns that broke out in the last": "паттерны с пробоем за последние",
    "No TA signal fired on the latest bar.": "На последнем баре ни один ТА-сигнал не сработал.",
    "This asset's TA record (best first)": "История ТА этого актива (лучшие сверху)",
    "Hit": "Точн.",
    "Needs": "Порог",
    "Recent lower": "Ниж. граница",
    "Trend systems (judged by money over the asset class)": "Трендовые системы (оценка по доходности класса)",
    "Levels within 3 ATR": "Уровни в пределах 3 ATR",
    "What the numbers mean": "Что означают показатели",
    "Range tomorrow": "Диапазон на завтра",
    "Intraday levels": "Внутридневные уровни",
    "Reaches up today": "Достигнет верха сегодня",
    "Reaches down today": "Достигнет низа сегодня",
    "no level fitted on this side yet": "уровень с этой стороны ещё не откалиброван",
    "Historical payoff for this call": "Историческая выплата по этому сигналу",
    "Key risk.": "Ключевой риск.",
    "Revised.": "Пересмотрено.",
    "Read this carefully.": "Читайте внимательно.",
    "the analyst page": "странице аналитика",
    "Track record": "История точности",
    "Strength page": "Страница «Сила»",
    "Sessions page": "странице «Сессии»",
    "No active session split forecast for today's session.": "На сегодняшнюю сессию нет активного сессионного прогноза.",
    "Not evaluated for this asset": "Для этого актива не рассчитывается",
    "Session split assembly covers RU, EU, US, Crypto, Commodities, and Forex trading hours.":
      "Сессионный ансамбль охватывает торговые часы РФ, ЕС, США, крипто, сырья и форекса.",
    "next bar after signal": "следующий бар после сигнала",
    "Outcome streak": "Серия исходов",
    "old - new": "старые — новые",
    "Place": "Место",
    "Past: beat share": "История: доля побед",
    "Usual move": "Обычный ход",
    "Usual range, price": "Обычный диапазон, цена",
    "up-triangle = enter, down-triangle = exit": "треугольник вверх = вход, вниз = выход",
    "Model recommendation": "Рекомендация модели",
    "Active Session Consensus": "Активный консенсус сессий",
    "Session historical accuracy": "Историческая точность сессий",
    "Session timing policy": "Политика сессионного тайминга",
    "Active Signal": "Активный сигнал",
    "No predictions available for this asset.": "Для этого актива нет прогнозов.",
    "Legacy Daily Models (Historical CatBoost / LSTM / Transformer / TCN)":
      "Архивные дневные модели (CatBoost / LSTM / Transformer / TCN)",
    "CatBoost (Daily)": "CatBoost (дневная)",
    "LSTM (Daily)": "LSTM (дневная)",
    "Transformer (Daily)": "Transformer (дневная)",
    "TCN (Daily)": "TCN (дневная)",
    "Archived legacy daily ensemble. Production execution has transitioned to cross-sectional sessions and universal RL.":
      "Архивный дневной ансамбль. Продакшн-исполнение переведено на кросс-секционные сессии и универсальный RL.",
    "Production Engine & Governance": "Продакшн-движок и управление",
    "Cross-Sectional Sessions": "Кросс-секционные сессии",
    "Market cluster": "Рыночный кластер",
    "Timing action": "Действие тайминга",
    "Policy state": "Состояние политики",
    "Session held": "Удержание сессии",
    "Net PnL edge": "Чистый эдж PnL",
    "Universal RL consensus": "Консенсус Universal RL",
    "Live accuracy": "Живая точность",
    "Production models operate under unified cross-sectional session splitting and universal reinforcement learning governance.":
      "Продакшн-модели работают под единым управлением кросс-секционных сессий и универсального RL.",
    "Legacy Single-Asset Champion Meta": "Архивные метаданные одиночного чемпиона",
    "Legacy mode": "Архивный режим",
    "Lookback": "Окно (lookback)",
    "Features": "Признаки",
    "Trained": "Обучена",
    "Training score": "Оценка обучения",
    "Legacy status": "Архивный статус",
    "CatBoost acc (train)": "Точность CatBoost (train)",
    "LSTM acc (train)": "Точность LSTM (train)",
    "Trades (closed positions)": "Сделки (закрытые позиции)",
    "Recommendation journal": "Журнал рекомендаций",
    "Nothing journaled yet: predict.py writes one row a day.": "В журнале пока пусто: predict.py добавляет по строке в день.",
    "For": "На дату",
    "Night q": "Ночь q",
    "Intra q": "Интра q",
    "noise": "шум",
    "No history - run": "Нет истории — запустите",
    "no payoff table fitted yet": "таблица выплат ещё не обучена",
    "position history (old to new)": "история позиций (от старых к новым)",
    "the realized price move exceeded the 60-day noise band": "фактическое движение превысило 60-дневный коридор шума",
    "the realized price move stayed inside the 60-day noise band": "фактическое движение осталось внутри 60-дневного коридора шума",
    "WAIT / flat call — no directional prediction made": "сигнал WAIT / кэш — направленного прогноза не было",

    // ---- Rendered Runtime Phrases (Radar, Today, Sessions, RL, Research, Performance, Analyst, News, Asset) ----
    "RL (DPG · IQL · 1H)": "RL (DPG · IQL · 1H)",
    "RL STRONG LONG": "RL СИЛЬНЫЙ ЛОНГ",
    "RL STRONG SHORT": "RL СИЛЬНЫЙ ШОРТ",
    "RL LONG (Session)": "RL ЛОНГ (Сессия)",
    "RL SHORT (Session)": "RL ШОРТ (Сессия)",
    "RL LONG (DPG)": "RL ЛОНГ (DPG)",
    "RL SHORT (DPG)": "RL ШОРТ (DPG)",
    "RL LONG (IQL)": "RL ЛОНГ (IQL)",
    "RL SHORT (IQL)": "RL ШОРТ (IQL)",
    "RL STRONG LONG · 1H EXECUTE NOW": "RL СИЛЬНЫЙ ЛОНГ · 1H ВХОД СЕЙЧАС",
    "RL STRONG SHORT · 1H EXECUTE NOW": "RL СИЛЬНЫЙ ШОРТ · 1H ВХОД СЕЙЧАС",
    "Session Policy ENTER": "Политика сессий: ВХОД",
    "Session Policy EXIT": "Политика сессий: ВЫХОД",
    "Session Policy HOLD": "Политика сессий: УДЕРЖАНИЕ",
    "LONG (Session)": "ЛОНГ (Сессия)",
    "SHORT (Session)": "ШОРТ (Сессия)",
    "before zone": "до зоны входа",
    "in entry zone": "в зоне входа",
    "stop crossed": "стоп пробит",
    "the timing layer closes the position": "слой тайминга закрывает позицию",
    "LONG open; the timing layer keeps it": "ЛОНГ открыт; слой тайминга удерживает",
    "SHORT open; the timing layer keeps it": "ШОРТ открыт; слой тайминга удерживает",
    "policy: holding": "политика: удержание",
    "policy: exit - momentum faded": "политика: выход — моментум угас",
    "policy: exit - signal flipped": "политика: выход — смена сигнала",
    "policy: exit - target reached": "политика: выход — цель достигнута",
    "policy: exit - stop hit": "политика: выход — стоп-лосс",
    "policy: flat": "политика: кэш",
    "low-q": "низкий q",
    "target reached": "цель достигнута",
    "LONG open; session timing policy keeps it": "ЛОНГ открыт; политика сессионного тайминга удерживает",
    "SHORT open; session timing policy keeps it": "ШОРТ открыт; политика сессионного тайминга удерживает",
    "day": "день",
    "overnight": "ночь",
    "intraday": "интрадей",
    "us": "США",
    "eu": "ЕС",
    "ru": "РФ",
    "crypto": "крипто",
    "commodity": "сырьё",
    "forex": "форекс",
    "markets": "рынки",
    "opinion": "мнения",
    "macro": "макро",
    "analysis": "аналитика",
    "community": "сообщество",
    "stacking": "стэкинг",
    "fixed": "фикс.",
    "avg": "среднее",
    "oscillator": "осциллятор",
    "trend": "тренд",
    "volume": "объём",
    "statistical": "статистика",
    "volatility": "волатильность",
    "candle": "свечи",
    "structure": "структура",
    "pattern": "паттерн",
    "divergence": "дивергенция",
    "system": "система",
    "calm": "спокойный",
    "wide": "широкий",
    "Confidence |p - 0.5|": "Уверенность |p − 0.5|",
    "under 0.05": "ниже 0.05",
    "over 0.20": "выше 0.20",
    "Members on the call's side": "Моделей на стороне сигнала",
    "Same call days in a row": "Дней подряд с тем же сигналом",
    "Timing policy action": "Действие политики тайминга",
    "RAW ENTER": "СЫРОЙ ВХОД",
    "ADOPTED (OOF 80%+)": "ПРИНЯТО (OOF 80%+)",
    "PASS 80%+": "ПРОЙДЕНО 80%+",
    "NEAR 80%": "БЛИЗКО К 80%",
    "Proven TA (Stage-2 BH-FDR)": "Подтверждённый ТА (Stage-2 BH-FDR)",
    "Universal RL 1H (DPG · IQL)": "Универсальный RL 1H (DPG · IQL)",
    "Session Timing Policy": "Политика сессионного тайминга",
    "1. Raw Daily Ensemble (BUY / SELL)": "1. Сырой дневной ансамбль (BUY / SELL)",
    "2. Daily + Live Quality Gate (sig_shown)": "2. Дневной + шлюз качества (sig_shown)",
    "3. Daily + Session Timing Alignment": "3. Дневной + согласие тайминга сессий",
    "4. Daily + Proven TA (BH-FDR) Alignment": "4. Дневной + согласие подтверждённого ТА",
    "5. 1H Universal RL Standalone (DPG)": "5. 1H Universal RL отдельно (DPG)",
    "6. 1H Universal RL + Daily Strong Confluence": "6. 1H Universal RL + сильный дневной конфлюенс",
    "7. Sniper 80%+ Levels Gate (162 assets, OOF)": "7. Шлюз уровней Снайпер 80%+ (162 актива, OOF)",
    "Suppress raw daily signals; require Sniper 80%+ or 1H RL confluence":
      "Подавлять сырые дневные сигналы; требовать Снайпер 80%+ или 1H RL",
    "control": "контроль",
    "the shuffled forecaster must score WORSE, by a clear margin": "перемешанный прогноз должен быть ХУЖЕ с явным отрывом",
    "coverage": "покрытие",
    "75 to 85 percent of moves inside the stated interval": "75–85% движений внутри заявленного интервала",
    "beats zero": "лучше нуля",
    "better than forecasting no move at all": "лучше, чем прогнозировать нулевое движение",
    "beats empirical": "лучше эмпирики",
    "better than the cell's own historical payoff": "лучше исторической выплаты самой ячейки",
    "sample": "выборка",
    "zero": "нулевой",
    "empirical": "эмпирический",
    "ensemble": "ансамбль",
    "fundamental": "фундаментальный",
    "yes, so it measured nothing": "да, значит сигнал не доказан",
    "Move vs noise band:": "Движение против коридора шума:",
    "How to read the header: the signal is the model's call for the session of":
      "Как читать шапку: сигнал — это прогноз модели на сессию",
    "A second opinion on each asset, formed without ever seeing the ensemble's probability or its signal. It emits a discrete judgment, never a percentage; the number on the asset card comes from what that judgment cell has historically been worth. Until the log reaches 500 scored judgments, nothing here is evidence of anything.":
      "Второе мнение по каждому активу без доступа к вероятности или сигналу ансамбля. Выдаёт дискретную оценку, а не процент; число на карточке — историческая ценность такой оценки. Пока не накопится 500 проверенных оценок, статистика предварительная.",
    "Mean absolute error in ATR units, so lower is better and the scale is the same across a bond ETF and a small-cap. `zero` forecasts no move at all; `empirical` is what that judgment cell has historically been worth; `ensemble` is the same forecast made from the ensemble's own direction.":
      "Средняя абсолютная ошибка в единицах ATR (меньше — лучше, единая шкала для любых активов). `zero` — прогноз нулевого движения; `empirical` — историческая выплата ячейки; `ensemble` — прогноз направления ансамбля.",
    "Every forecast is detached from the outcome it was made for and the score recomputed. A real edge collapses. `survives_shuffle` true is a FAILURE of the measurement, not a success of the forecaster.":
      "Каждый прогноз отвязывается от своего исхода и пересчитывается. Реальный эдж при этом исчезает. Если тест перемешивания пройден (true) — это ошибка измерения, а не успех прогнозиста.",
    "The subset that justifies a second opinion at all. If it is not better here, it is not adding one.":
      "Подвыборка, оправдывающая второе мнение. Если здесь нет преимущества, второе мнение не добавляет ценности.",

    // ---- Live Monitor Guide, Picker & Settings ----
    "? How to use Live Monitor": "? Как пользоваться Live-монитором",
    "⚙ Live Monitor Settings": "⚙ Настройки Live-монитора",
    "Auto-refresh": "Автообновление",
    "Default Chart TF": "Таймфрейм графика",
    "Chart Depth (bars)": "Глубина графика (баров)",
    "Max Active Rows": "Макс. строк в таблице",
    "Spread Guard (bp)": "Лимит спреда (б.п.)",
    "Online RL Layer": "Слой Online RL",
    "Trust-Region RL (On)": "Trust-Region RL (Вкл)",
    "Base Anchor Only (Off)": "Только базовый якорь (Выкл)",
    "Show VWAP": "Показать VWAP",
    "Show Entry Zone": "Зона входа",
    "Show Stop-Loss": "Стоп-лосс",
    "Show Take-Profit": "Тейк-профит",
    "Audio Alert on Enter": "Звук при новом сигнале входа",
    "Clear Watchlist": "Очистить избранное",
    "Reset Settings": "Сбросить настройки",
    "+ Pin & Chart": "+ В Live и график",
    "Quick:": "Быстро:",
    "Pinned:": "Избранное:",
    "Pinned Only": "Только избранное",
    "Filter or Enter to open...": "Фильтр или Enter для открытия...",
    "Refresh Stream Now": "Обновить поток",
    "1H Intraday Log": "1H Интрадей журнал",
    "Live Trading Monitor": "Live-монитор торгов",
    "Live Terminal Chart": "Живой график терминала",
    "All Active": "Все активные",
    "Enter Now": "Вход сейчас",
    "Wait Pullback": "Ждать отката",
    "TP / SL Alerts": "Алерты TP / SL",
    "30 sec": "30 сек",
    "Paused": "Пауза",
    "Reconcile & Step Online RL Now": "Сверить с фактом и обновить Online RL",
    "How the Live Monitor works:": "Как работает Live-монитор:",
    "trade direction is set by multi-engine confluence across": "направление сделки задаётся мультимодельным консенсусом",
    "while sub-hourly entry timing requires fresh": "а внутричасовой момент входа требует свежих",
    "bars, favorable": "баров, выгодного дисконта к",
    "discount (no chasing), supportive order flow": "(без погони за ценой), поддержки потока ордеров",
    "low": "низкого",
    "and the": "и слоя",
    "layer (OOS-gated online adaptation on reconciled": "(онлайн-адаптация с OOS-шлюзом на сверенных исходах",
    "outcomes).": ").",
    "immediate intraday fill approved": "немедленный внутридневной вход одобрен",
    "retracement into entry zone confirmed": "откат в зону входа подтверждён",
    "Snell expects a better fill inside the hour": "Снелл ожидает более выгодную цену внутри часа",
    "bid-ask spread exceeds your Spread Guard": "спред стакана превышает ваш лимит спреда",
    "price approaching target level": "цена приближается к целевому тейк-профиту",
    "protective stop level crossed": "пересечён защитный уровень стоп-лосса",
    "pinned ticker streaming live quotes (no active daily entry)": "закреплённый тикер со стримом котировок (без активного дневного входа)",
    "2. Inspect microstructure:": "2. Анализируйте микроструктуру:",
    "click any row in the table to load its live candlesticks,": "нажмите на любую строку таблицы, чтобы открыть живые свечи,",
    ", order flow (": ", поток ордеров (",
    "), bid-ask spread, and": "), спред стакана и",
    "timing advantage.": "тайминг-преимущество.",
    "3. Configure Settings:": "3. Настройте под себя:",
    "open": "откройте",
    "Live Monitor Settings": "Настройки Live-монитора",
    "to adjust auto-refresh interval, default timeframe (": "для выбора интервала обновления, таймфрейма (",
    "), chart depth, spread guard threshold, Online RL toggle, chart overlays, and audio alerts.": "), глубины графика, лимита спреда, слоя Online RL, оверлеев и звуковых алертов.",
    "4. Reconcile & Adapt:": "4. Сверка и дообучение:",
    "every": "каждый",
    "is logged and reconciled at": "записывается и сверяется через",
    ". Use": ". Нажмите",
    "below to verify outcomes and adapt Trust-Region thresholds.": "ниже, чтобы сверить исходы и обновить Trust-Region пороги.",
    "Search asset...": "Поиск актива...",
    "Search assets or pages": "Поиск активов и страниц",
    "Simple": "Базовый",
    "Pro": "Pro",
    "Display settings": "Настройки вида",
    "Theme": "Тема",
    "Dark": "Тёмная",
    "Light": "Светлая",
    "System": "Системная",
    "Visual style": "Стиль",
    "Clean": "Чистый",
    "Terminal FX": "Эффекты",
    "Interface": "Режим",
    "Watchlist": "Избранное",
    "★ Watchlist": "★ Избранное",
    "Quick Guide": "Краткая инструкция",
    "Copy levels": "Копировать уровни",
    "Copy": "Копир.",
    "+ Portfolio": "+ Портфель",
    "Add to Portfolio": "В портфель",
    "Position Size Calculator": "Калькулятор объёма позиции",
    "Calc Size": "Рассчитать объём",
    "Capital": "Капитал",
    "Risk %": "Риск %",
    "Entry zone": "Зона входа",
    "Stop-loss": "Стоп-лосс",
    "Target": "Цель",
    "R:R ratio": "Риск / Прибыль",
    "Display currency": "Валюта отображения",
    "Rate": "Курс",
    "How to read Radar": "Как читать Радар",
    "How to read Today": "Как читать Сегодня",
    "How to read TA Scanner": "Как читать сканер ТА",
    "How to use Portfolio": "Как работать с портфелем",
    "How to read Sessions": "Как читать Сессии",
    "How to read the header": "Как читать заголовок карточки",
    "Levels copied": "Уровни скопированы",
    "No signals cached yet — click \"Daily Update\" in Atratus Hub or run a scan to populate signals.": "Сигналы ещё не рассчитаны — нажмите «Ежедневное обновление» в Atratus Hub или запустите сканирование.",
    "On the 1H chart, bars are checked continuously during the session; when the entry trigger confirms inside the zone, the signal changes from waiting to active entry.": "На часовом графике свечи проверяются непрерывно в течение сессии; когда триггер входа подтверждается внутри зоны, сигнал переходит из ожидания в активный вход.",
    "Where to read signals:": "Где смотреть сигналы:",
    "live intraday setups": "текущие живые внутридневные сигналы",
    "next to any asset to open the streaming monitor with": "напротив любого актива, чтобы открыть потоковый монитор с",
    "and order flow": "и потоком ордеров",

    // ---- Topbar, Display Settings & Navigation ----
    "Live": "Лайв",
    "Analytics": "Аналитика",
    "Menu": "Меню",
    "Local time": "Местное время",
    "⏻ Exit": "⏻ Выход",
    "Exit WebUI": "Закрыть WebUI",
    "Shut down Atratus WebUI server": "Остановить сервер Atratus WebUI",
    "Switch language": "Сменить язык",
    "Switch between Simple and Pro views": "Переключить режим (Базовый / Профи)",
    "Interface": "Интерфейс",
    "Interface complexity": "Сложность интерфейса",
    "Simple": "Базовый",
    "Pro": "Профи",
    "Theme": "Тема",
    "Dark": "Тёмная",
    "Light": "Светлая",
    "System": "Система",
    "Effects": "Эффекты",
    "Clean": "Чистый",
    "Terminal FX": "Эффекты",
    "Display settings": "Настройки вида",
    "Open search": "Открыть поиск",
    "Mobile menu": "Мобильное меню",
    "Primary": "Основное меню",

    // ---- Quick Guides (Radar, Today, TA, Sessions, Portfolio) ----
    "? How to read Radar": "? Как читать Радар",
    "? How to read Today": "? Как читать «Сегодня»",
    "? How to read TA Scanner": "? Как читать сканер ТА",
    "? How to use Portfolio": "? Как работать с портфелем",
    "? How to read Sessions": "? Как читать Сессии",
    "Simple vs Pro:": "Базовый и Профи:",
    "Use the topbar toggle to show only core columns (Asset, Signal, 30d trend, Levels, Actions) or unlock quant metrics (RL, Conviction, Session, Hybrid, HAR range).": "Переключатель в шапке оставляет главные колонки (Актив, Сигнал, Тренд 30д, Уровни, Действия) или открывает все квант-метрики (RL, Уверенность, Сессия, Гибрид, HAR).",
    "Levels & Actions:": "Уровни и действия:",
    "Star any ticker (★) to pin it to your Watchlist across Radar, Today, TA, and Live. Copy levels in one click or send them straight to Portfolio.": "Отметьте звёздочкой (★) любой тикер, чтобы закрепить его в Избранном на всех вкладках. Копируйте уровни в один клик или отправляйте сразу в Портфель.",
    "Search & Sort:": "Поиск и сортировка:",
    "Filter by ticker or company name, toggle": "Фильтруйте по тикеру или названию, включайте",
    ", or click any column header to sort.": "или нажимайте на заголовок любого столбца для сортировки.",
    "Actionable first:": "Сначала активные:",
    "Rows needing an action (ENTER / HOLD / EXIT) appear at the top. Filter by ticker, company name, or click": "Строки с действием (ВХОД / УДЕРЖ. / ВЫХОД) показываются сверху. Фильтруйте по тикеру, названию или нажмите",
    "to see only your favorites.": "чтобы видеть только избранное.",
    "Levels & execution:": "Уровни и исполнение:",
    "Entry zone, Stop-loss, and Target are ready to copy in one click or send to your Portfolio with automatic risk sizing.": "Зона входа, стоп-лосс и цель готовы к копированию в один клик или отправке в Портфель с авторасчётом объёма.",
    "Switch to": "Переключитесь на",
    "in the topbar to inspect RL consensus, multi-factor pillars, raw model outputs, and intraday status.": "в шапке, чтобы увидеть консенсус RL, мультифакторные слои, сырые выходы моделей и 1H-статус.",
    "Proven only:": "Только подтверждённые:",
    "Keep this checked to see only patterns whose historical breakouts beat random entries after costs in both halves of history.": "Оставьте галочку, чтобы видеть только паттерны, чьи исторические пробои обошли случайный вход после комиссий в обеих половинах истории.",
    "Preview chart:": "Предпросмотр графика:",
    "Click any row in \"Found now\" to preview the breakout, entry, stop, and target directly on the page, or click the ticker link to open its full card.": "Нажмите на любую строку в «Найдено сейчас», чтобы открыть график с пробоем, входом, стопом и целью прямо здесь, или кликните по тикеру для полной карточки.",
    "Overnight vs Session:": "Ночь и сессия:",
    "Splits each daily move into overnight gap (close-to-open) and intraday session (open-to-close) to target the cleanest edge per market.": "Делит дневной ход на ночной гэп (close-to-open) и внутридневную сессию (open-to-close), выбирая чистейшее преимущество для каждого рынка.",
    "High-Conviction Confluence:": "Сильный конфлюенс:",
    "Combines session timing, trend, technical patterns, and risk filters; click any ticker to open its Decision Card and levels.": "Объединяет тайминг сессий, тренд, теханализ и фильтры риска; нажмите на тикер, чтобы открыть карточку решения и уровни.",
    "Risk-based sizing:": "Расчёт объёма от риска:",
    "Enter Entry, Stop, and Risk % in the form below and click": "Введите Вход, Стоп и Риск % в форме ниже и нажмите",
    "to calculate position size from your capital automatically.": "чтобы автоматически рассчитать размер позиции от капитала.",
    "1-click import:": "Импорт в 1 клик:",
    "Click": "Нажмите",
    "on Radar, Today, or any Asset card to prefill Ticker, Direction, Entry, and Stop here.": "на Радаре, Сегодня или карточке актива, чтобы подставить Тикер, Направление, Вход и Стоп сюда.",
    "Display currency:": "Валюта отображения:",
    "Switch between USD ($), RUB (₽), and EUR (€) for convenient reading; saved backend records always stay in USD.": "Переключайте USD ($), RUB (₽) и EUR (€) для удобства; сохранённые записи в базе всегда хранятся в USD.",

    // ---- Live RL Monitor & Settings ----
    "⚙ Live Monitor Settings": "⚙ Настройки Live-монитора",
    "Live Monitor Settings": "Настройки Live-монитора",
    "Refresh Interval": "Интервал обновления",
    "Default Chart TF": "Таймфрейм графика",
    "Chart Depth (bars)": "Глубина графика (баров)",
    "Max Active Rows": "Макс. активных строк",
    "Feed Threads (Workers)": "Потоки загрузки (воркеры)",
    "Spread Guard (bp)": "Защита спреда (б.п.)",
    "Online RL Layer": "Слой Online RL",
    "Target Precision": "Целевая точность",
    "Mistake-Driven RL (On)": "RL на ошибках (Вкл)",
    "Base Anchor Only (Off)": "Только базовый якорь (Выкл)",
    "90% (Ultra Sniper)": "90% (Ультра-снайпер)",
    "85% (High Precision)": "85% (Высокая точность)",
    "80% (Balanced)": "80% (Баланс)",
    "75% (High Volume)": "75% (Больше сигналов)",
    "1m (Minutes)": "1m (Минуты)",
    "1s (Ticks)": "1s (Тики)",
    "Paused": "Пауза",
    "Show VWAP & ±1σ": "Показать VWAP и ±1σ",
    "Show EMA-20": "Показать EMA-20",
    "Show Bandit Moves": "Показать ходы бандита",
    "Show Signal Markers": "Показать маркеры сигналов",
    "Show Entry Zone": "Показать зону входа",
    "Show Stop-Loss": "Показать стоп-лосс",
    "Show Take-Profit": "Показать тейк-профит",
    "Audio Alert on Enter": "Звук при сигнале входа",
    "held (+)": "удерж. (+)",
    "held (-)": "удерж. (-)",
    "Active held position moved in signal direction": "Удерживаемая позиция пошла в сторону сигнала",
    "Active held position moved against signal direction": "Удерживаемая позиция пошла против сигнала",
    "Telegram Alerts on Enter": "Отправлять сигналы в Telegram",
    "Send to Telegram": "Отправить в Telegram",
    "Clear Watchlist": "Очистить избранное",
    "Reset Defaults": "Сбросить настройки",
    "+ Pin & Chart": "+ Закрепить и график",
    "Add / Open Asset": "Добавить / открыть актив",
    "Reconcile & Step Online RL Now": "Сверить и обучить Online RL сейчас",
    "1m & 1s streams · Sub-Hourly Snell · VWAP & OFI": "Потоки 1m и 1s · Субчасовой Снелл · VWAP и OFI",
    "awaiting better intraday fill": "ожидание лучшей цены внутри дня",
    "active holds · TP/SL proximity": "активные удержания · близость к TP/SL",
    "TAKE PROFIT NEAR": "БЛИЗКО К ТЕЙК-ПРОФИТУ",
    "STOP BREACHED": "СТОП ПРОБИТ",
    "CRYPTO (Binance 1s + 1m + L1)": "КРИПТА (Binance 1s + 1m + L1)",
    "RUS (MOEX 1s Ticks + 1m + L1)": "РФ (MOEX 1s тики + 1m + L1)",
    "— immediate intraday fill approved": "— немедленный вход одобрен",
    "— retracement into entry zone confirmed": "— откат в зону входа подтверждён",
    "— Snell expects a better fill inside the hour": "— Снелл ждёт лучшую цену в течение часа",
    "— bid-ask spread exceeds your Spread Guard": "— спред выше порога защиты спреда",
    "— price approaching target level": "— цена подходит к целевому уровню",
    "— protective stop level crossed": "— защитный стоп-уровень пересечён",
    "— pinned ticker streaming live quotes (no active daily entry)": "— закреплённый тикер с живыми котировками (без дневного сигнала)",
    "Watchlist empty — pin any asset to stream it here": "Избранное пусто — закрепите любой актив для трансляции",
    "Pinned:": "Закреплено:",
    "Unpin": "Открепить",
    "Pin / Unpin": "Закрепить / открепить",

    // ---- TA, Intraday, RL, Today, Radar extra labels ----
    "scan": "скан",
    "no scan yet": "скана ещё не было",
    "after live evaluation": "после проверки в лайве",
    "Find asset or name...": "Поиск тикера или названия...",
    "search ticker or name...": "поиск тикера или названия...",
    "Search ticker...": "Поиск тикера...",
    "Today recommendations": "Рекомендации на сегодня",
    "RL (DPG · IQL · 1H)": "RL (DPG · IQL · 1H)",
    "Signals (Session · Hybrid · Guru · Analyst)": "Сигналы (Сессия · Гибрид · Гуру · Аналитик)",
    "Levels (Entry · SL · TP)": "Уровни (Вход · Стоп · Цель)",
    "Target (R:R)": "Цель (R:R)",
    "PEAD drift": "PEAD-дрейф",
    "US Equities": "Акции США",
    "EU Equities": "Акции ЕС",
    "ETFs": "ETF",
    "Direction": "Направление",
    "RL (DPG / IQL)": "RL (DPG / IQL)",
    "Live 1m/1s →": "Лайв 1m/1s →",
    "Data Refresh & Hourly Controls": "Обновление данных и 1H управление",
    "Hourly Signal Journal & Fact Reconciliation": "Журнал часовых сигналов и сверка факта",
    "2. Hourly Recommendations History & Fact Reconciliation": "2. История часовых рекомендаций и сверка факта",
    "No active intraday setups right now. Click \"Update hourly bars\" below to refresh data.": "Сейчас нет активных интрадей-сетапов. Нажмите «Обновить часовые бары» ниже.",
    "High-Conviction Confluence v2 (Calibrated Multi-Engine)": "Сильный конфлюенс v2 (калиброванный мульти-движок)",
    "Synergy & Shield": "Синергия и щит",
    "Cal. P(win)": "Калибр. P(win)",
    "Tier": "Уровень",
    "★ Strong": "★ Сильный",
    "No calls logged yet: run Daily Update in Atratus Hub to populate session calls.": "Сигналы ещё не записаны: запустите Ежедневное обновление в Atratus Hub.",
    "No scan yet: click \"Rescan now\" above or run TA Scan in Atratus Hub.": "Скана ещё нет: нажмите «Пересканировать» выше или запустите TA Scan в Atratus Hub.",
    "No closed trades recorded yet. Closed positions will appear here with realized P&L, win rate, and equity curve.": "Закрытых сделок пока нет. Здесь появятся закрытые позиции с реализованным P&L, точностью и кривой капитала.",
    "Closed Trades & Realized Performance": "Закрытые сделки и реализованный результат",
    "Realized P&L": "Реализ. P&L",
    "Portfolio Heat & 1d VaR": "Нагрев портфеля и 1д VaR",
    "Portfolio Risk Budget, VaR / CVaR & Stress Test": "Бюджет риска, VaR / CVaR и стресс-тест",
    "1-Day Portfolio VaR & CVaR": "1-дневный VaR и CVaR портфеля",
    "Leading Macro Stress & Liquidity": "Опережающий макростресс и ликвидность",
    "Levels Fact Reconciliation": "Сверка уровней с фактом",
    "Live Journal (level_log)": "Живой журнал (level_log)",
    "Live Win Rate (Active Policy)": "Точность в лайве (активная политика)",
    "Avg Net Return (Closed)": "Сред. чистая доходность (закрытые)",
    "Active / Waiting": "Активные / ожидание",
    "OOS Policy Validation": "Валидация политики OOS",
    "Retrain RL Models Now": "Переобучить RL-модели сейчас",
    "Retraining...": "Переобучение...",
    "READY": "ГОТОВО",
    "OFFLINE": "ОФЛАЙН",
    "models not trained yet": "модели ещё не обучены",
    "older than 14 days — recommended to retrain": "старше 14 дней — рекомендуется переобучить",
    "via family": "через семейство",
    "via both sides": "через обе стороны",
    "pool holds": "пул подтверждён",
    "Research & 80%+ Policy Lab": "Исследования и лаборатория политик 80%+",
    "Universal RL (DPG · IQL)": "Универсальный RL (DPG · IQL)",
    "Universal RL (DPG · IQL · 1H)": "Универсальный RL (DPG · IQL · 1H)",
    "Calibration & Drift Gate": "Калибровка и контроль дрейфа",
    "Asset-Class Calibration & Regime Quarantine": "Калибровка классов и карантин режимов",
    "Policy Layers (Execution & Sizing History)": "Слои политик (история исполнения и сайзинга)",
    "Open Technical Analysis →": "Открыть теханализ →",
    "All hourly signals →": "Все часовые сигналы →",
    "full breakdown →": "полный разбор →",
    "Risk % per trade for automatic sizing": "Риск % на сделку для авторасчёта объёма",
    "S/R Room & HAR q90": "Запас S/R и HAR q90",
    "Event Shield & Flow": "Щит событий и поток",
    "Calculating...": "Расчёт...",
    "Set Entry & Stop in Portfolio to size risk.": "Задайте Вход и Стоп в Портфеле для расчёта риска."
  };

  // Helper to translate composite RL/reason strings
  function translateRLSnippet(s) {
    return s
      .replace(/\bRL RL (LONG|SHORT)\b/g, "RL $1")
      .replace(/\bSTRONG LONG\b/g, "СИЛЬНЫЙ ЛОНГ")
      .replace(/\bSTRONG SHORT\b/g, "СИЛЬНЫЙ ШОРТ")
      .replace(/\bHOLD LONG\b/g, "УДЕРЖ. ЛОНГ")
      .replace(/\bHOLD SHORT\b/g, "УДЕРЖ. ШОРТ")
      .replace(/\bENTER LONG\b/g, "ВХОД ЛОНГ")
      .replace(/\bENTER SHORT\b/g, "ВХОД ШОРТ")
      .replace(/\bEXECUTE NOW\b/g, "ВХОД СЕЙЧАС")
      .replace(/\bWAIT PULLBACK\b/g, "ЖДАТЬ ОТКАТА")
      .replace(/\bLONG \(Session\)/g, "ЛОНГ (Сессия)")
      .replace(/\bSHORT \(Session\)/g, "ШОРТ (Сессия)")
      .replace(/\bLONG \(DPG\)/g, "ЛОНГ (DPG)")
      .replace(/\bSHORT \(DPG\)/g, "ШОРТ (DPG)")
      .replace(/\bLONG \(IQL\)/g, "ЛОНГ (IQL)")
      .replace(/\bSHORT \(IQL\)/g, "ШОРТ (IQL)")
      .replace(/\bHybrid 5d TOP\b/g, "Гибрид 5д ТОП")
      .replace(/\bHybrid 5d BOT\b/g, "Гибрид 5д НИЗ")
      .replace(/\bSession day\b/g, "Сессия день")
      .replace(/\bSession overnight\b/g, "Сессия ночь")
      .replace(/\bSession intraday\b/g, "Сессия интрадей")
      .replace(/\bGuru BUY\b/g, "Гуру ПОКУПКА")
      .replace(/\bGuru AVOID\b/g, "Гуру ИЗБЕГАТЬ")
      .replace(/\bGuru HOLD\b/g, "Гуру ДЕРЖАТЬ")
      .replace(/\bAnalyst UP\b/g, "Аналитик ВВЕРХ")
      .replace(/\bAnalyst DOWN\b/g, "Аналитик ВНИЗ")
      .replace(/\bAnalyst FLAT\b/g, "Аналитик БОКОВИК")
      .replace(/\bEXIT\b/g, "ВЫХОД")
      .replace(/\bFLAT\b/g, "КЭШ");
  }

  // Dynamic pattern translations (checked when exact lookup misses)
  var PATTERNS = [
    [/^pos:\s*([+-]?\d+)$/i, "поз.: $1"],
    [/^accuracy\s+(\d+%)\s*\((\d+\/\d+)\)$/i, "точность $1 ($2)"],
    [/^all\s+([0-9.]+%)\s*\((\d+\/\d+)\)\s*·\s*pol\s+([0-9.]+%)(?:\s*·\s*★\s*([0-9.]+%))?$/i, function (_, a, b, c, d) {
      return "все " + a + " (" + b + ") · пол. " + c + (d ? " · ★ " + d : "");
    }],
    [/^pol\s+([0-9.]+%)\s*\((\d+\/\d+)\)$/i, "пол. $1 ($2)"],
    [/^Universal RL:\s*(.+)$/i, function (_, rest) { return "Универсальный RL: " + translateRLSnippet(rest); }],
    [/^(DPG\s+.+\s·\s*IQL\s+.+)$/, function (_, full) { return translateRLSnippet(full); }],
    [/^\(((?:HOLD|ENTER|EXIT|FLAT|STRONG|1H)[^)]+)\)$/, function (_, inner) { return "(" + translateRLSnippet(inner) + ")"; }],
    [/^(?:RL\s+){1,2}(?:STRONG\s+)?(?:LONG|SHORT)(?:\s*\((?:Session|DPG|IQL)\))?(?:\s*·\s*1H\s+(?:EXECUTE NOW|WAIT PULLBACK|FLAT))?$/, function (full) {
      return translateRLSnippet(full);
    }],
    [/^Session Policy:\s*holding\s+(LONG|SHORT)\s*·\s*aligned:\s*(.+)$/i, function (_, side, rest) {
      return "Политика сессий: удержание " + (side.toUpperCase() === "LONG" ? "ЛОНГ" : "ШОРТ") + " · согласие: " + translateRLSnippet(rest);
    }],
    [/^Session Policy\s*\((overnight|day|intraday)\s+strong\s+q=([0-9.]+),\s*([0-9.]+%)\s+live win\)(.*)$/i, function (_, sess, q, wr, rest) {
      var sm = { day: "день", overnight: "ночь", intraday: "интрадей" };
      return "Политика сессий (" + (sm[sess.toLowerCase()] || sess) + " сильн. q=" + q + ", " + wr + " лайв)" + translateRLSnippet(rest);
    }],
    [/^Session Policy:\s*ENTER:([+-]?\d+)\s*\(([^)]+)\)(.*)$/i, function (_, dir, stat, tail) {
      return "Политика сессий: ВХОД " + dir + " (" + stat.replace(/\bwin\b/i, "точн.") + ")" + translateRLSnippet(tail);
    }],
    [/^Multi-Factor\s*\((\d+)\s+pillars\):\s*(.+)$/i, function (_, n, rest) {
      return "Мультифактор (" + n + " слоя): " + translateRLSnippet(rest);
    }],
    [/^Hybrid 5d (TOP|BOT)\s+(\d+%)$/i, function (_, tb, pct) {
      return "Гибрид 5д " + (tb.toUpperCase() === "TOP" ? "ТОП" : "НИЗ") + " " + pct;
    }],
    [/^Guru\s+(BUY|AVOID|HOLD)\s+(\d+%)$/i, function (_, act, pct) {
      var m = { BUY: "ПОКУПКА", AVOID: "ИЗБЕГАТЬ", HOLD: "ДЕРЖАТЬ" };
      return "Гуру " + (m[act.toUpperCase()] || act) + " " + pct;
    }],
    [/^Analyst\s+(UP|DOWN|FLAT)\s*\(c=(\d+)\)$/i, function (_, dir, c) {
      var m = { UP: "ВВЕРХ", DOWN: "ВНИЗ", FLAT: "БОКОВИК" };
      return "Аналитик " + (m[dir.toUpperCase()] || dir) + " (ув. " + c + ")";
    }],
    [/^no proven edge:\s*entry hit\s+(\d+%)\s*\(n=(\d+)\),\s*needs\s+(\d+%)\s+for a\s+(\d+)-bar hold$/i,
      "нет подтверждённого эджа: вход $1 (n=$2), нужно $3 для удержания $4 б."],
    [/^Session\s+(day|overnight|intraday)\s+(BUY|SELL)\*?\s*q=([0-9.]+)$/i, function (_, sess, side, q) {
      var sm = { day: "день", overnight: "ночь", intraday: "интрадей" };
      var sd = side.toUpperCase() === "BUY" ? "ПОКУПКА" : "ПРОДАЖА";
      return "Сессия " + (sm[sess.toLowerCase()] || sess) + " " + sd + " q=" + q;
    }],
    [/^(RUS|US|EU|FOREX|CRYPTO|COMM(?:ODITIES)?)\s*\(top\s+(\d+%)\)$/i, "$1 (топ $2)"],
    [/^(\d+)\s+sniper-qualified assets\s*·\s*adopted\s+(.+)$/i, "$1 снайпер-активов · принято $2"],
    [/^(\d+)\s+proven rules\s*·\s*(\d+)\s+live assets scored$/i, "$1 подтв. правил · $2 активов в лайве"],
    [/^Strong confluence:\s*([0-9.]+%)\s*WR\s*\((\d+)\s+trades,\s*([+-]?[0-9.]+)\s*bp\)$/i, "Сильный конфлюенс: $1 WR ($2 сделок, $3 б.п.)"],
    [/^(\d+\/\d+)\s+markets adopted$/i, "$1 рынков принято"],
    [/^n=(\d+)\s*\(([+-]?[0-9.]+)\s*bp\)\s*·\s*Active\s+(\d+)\s*\(Agree\s+(\d+)\)$/i, "n=$1 ($2 б.п.) · Активн. $3 (Соглас. $4)"],
    [/^DPG\s+([+-]?[0-9.]+)\s*bp\/bar\s*·\s*IQL\s+([+-]?[0-9.]+)\s*bp\/bar$/i, "DPG $1 б.п./бар · IQL $2 б.п./бар"],
    [/^(\d+)\s+needed before the verdict means anything$/i, "нужно $1 до значимого вердикта"],
    [/^(\d+)\s+of\s+(\d+),\s*target\s+(\d+%)$/i, "$1 из $2, цель $3"],
    [/^(\d+)\s+scored judgments$/i, "$1 проверенных оценок"],
    [/^([+-]?[0-9.]+)\s+vs agent$/i, "$1 против агента"],
    [/^policy:\s*holding,\s*for\s+([^,]+),\s*(LONG|SHORT)\s+since\s+(\d+)\s+sessions\s*\(([^)]+)\)$/i, "политика: удержание на $1, $2 уже $3 сесс. ($4)"],
    [/^usually\s+([+-]?[0-9.]+%)\s+vs\s+(.+?)\s+over\s+(\d+)\s+days$/i, "обычно $1 против $2 за $3 дней"],
    [/^close\s+([0-9.,]+),\s*(±[0-9.]+%),\s*half of past 20-day moves stayed inside$/i, "закрытие $1, $2 (половина прошлых 20-дн. ходов внутри)"],
    [/^([0-9.]+%)\s*\(n=(\d+),\s*all assets,\s*([^)]+)\),\s*needs\s+([0-9.]+%)$/i, "$1 (n=$2, все активы, $3), нужно $4"],
    [/^target reached at\s+([0-9.,]+)\s*\(stale,\s*([^,]+),\s*refresh the hourly bars\)$/i, "цель достигнута на $1 (устарело, $2, обновите 1H бары)"],
    [/^net\/trade\s*·\s*(\d+)\s+trades across\s+(\d+)\s+qualified assets$/i, "нетто/сделка · $1 сделок по $2 квалиф. активам"],
    [/^Stop touched in\s+(\d+%)\s+of matured rows,\s*target in\s+(\d+%)\./i, "Стоп задет в $1 созревших строк, цель в $2."],
    [/^(\d+)\s+of\s+(\d+)\s+assets at 100%;\s*independent coin flips would give at least\s+([0-9.]+)\./i, "$1 из $2 активов со 100%; случайное подбрасывание дало бы от $3."],
    [/^(\d{4}-\d{2}-\d{2})\s+to\s+(\d{4}-\d{2}-\d{2})$/, "$1 — $2"],
    [/^([0-9.]+)\s+to\s+([0-9.]+)$/, "$1 — $2"],
    [/^(\d+)\s+active positions of\s+(\d+)$/i, "$1 активных позиций из $2"],
    [/^(\d+)\s+actionable of\s+(\d+)$/i, "$1 активных из $2"],
    [/^(\d+)\s+of\s+(\d+)\s+actionable$/i, "$1 из $2 активных"],
    [/^(\d+)\s+of\s+(\d+)\s+gated$/i, "$1 из $2 под ограничением"],
    [/^(\d+)\s+of\s+(\d+)\s+found$/i, "найдено $1 из $2"],
    [/^(\d+)\s+of\s+(\d+)\s+calls$/i, "$1 из $2 сигналов"],
    [/^(\d+)\s+of\s+(\d+)\s*\(([^)]+)\)$/i, "$1 из $2 ($3)"],
    [/^(\d+)\s+of\s+(\d+)$/i, "$1 из $2"],
    [/^updated\s+(\d+)s\s+ago$/i, "обновлено $1 сек назад"],
    [/^updated\s+(\d+)m\s+ago$/i, "обновлено $1 мин назад"],
    [/^Updated\s+(.+?)\s+ago\.\s*Run started\s+(.+)\.$/i, "Обновлено $1 назад. Запуск начат $2."],
    [/^accuracy\s+(\d+%)$/i, "точность $1"],
    [/^BUY\s+([0-9.]+)$/, "ПОКУПКА $1"],
    [/^SELL\s+([0-9.]+)$/, "ПРОДАЖА $1"],
    [/^WAIT\s+([0-9.]+)$/, "ОЖИДАНИЕ $1"],
    [/^(\d+)\s+BUY$/i, "$1 ПОКУПКА"],
    [/^(\d+)\s+SELL$/i, "$1 ПРОДАЖА"],
    [/^bull\s*\/\s*bear\s*·\s*(\d+)\/100$/i, "бычий / медвежий · $1/100"],
    [/^fear\s*\/\s*greed\s*·\s*(\d+)\/100$/i, "страх / жадность · $1/100"],
    [/^of\s+(\d+)$/i, "из $1"],
    [/^needs\s+([0-9.]+%?)$/i, "нужно $1"],
    [/^(\d+)\s+up\s+(\d+)\s+down$/i, "$1 вверх · $2 вниз"],
    [/^\((\d+)\s+proven\)$/i, "($1 подтв.)"],
    [/^(\d+)\s+runs?$/i, "$1 сер."],
    [/^(\d+)\/(\d+)\s+live trades\s*\(([^)]+)\)\s*·\s*OOF\s*([0-9.]+%)$/i, "$1/$2 сделок ($3) · OOF $4"],
    [/^(\d+)\/(\d+)\s+live trades\s*\(([^)]+)\)$/i, "$1/$2 сделок ($3)"],
    [/^(\d+)\/(\d+)\s+held bars\s*\(([^)]+)\)\s*·\s*OOF\s*([0-9.]+%)$/i, "$1/$2 баров ($3) · OOF $4"],
    [/^(\d+)\/(\d+)\s+held bars\s*\(([^)]+)\)$/i, "$1/$2 баров ($3)"],
    [/^(\d+)\/(\d+)\s+strong calls\s*·\s*edge\s*([+-]?[0-9.]+)\s*pp(?:\s+over\s+(\d+)d)?$/i, "$1/$2 сильных · эдж $3 п.п."],
    [/^(\d+)\/(\d+)\s+strong\s*\(([^)]+)\)\s*·\s*(\d+)d\s+live$/i, "$1/$2 сильных ($3) · $4 дн. в лайве"],
    [/^(\d+)\/(\d+)\s+strong\s*·\s*live forward$/i, "$1/$2 сильных · лайв-форвард"],
    [/^(\d+)\/(\d+)\s+ordinary\s*\(([^)]+)\)\s*·\s*B\s*([0-9.]+%?)\s*\/\s*S\s*([0-9.]+%?)$/i, "$1/$2 обычных ($3) · B $4 / S $5"],
    [/^(\d+)\/(\d+)\s+ordinary\s*\(([^)]+)\)/i, "$1/$2 обычных ($3)"],
    [/^(\d+)\s+day\s*\/\s*overnight\s*\/\s*intraday calls$/i, "$1 дневных / ночных / интрадей сигналов"],
    [/^(\d+)d\s+live$/i, "$1 дн. в лайве"],
    [/^share above the 200-day mean,\s*(.+)$/i, "доля выше 200-дневной средней, $1"],
    [/^cross-sectional universe\s*·\s*(\d+)\s+mapped$/i, "кросс-секционная вселенная · $1 в базе"],
    [/^(\d+)\s+of\s+(\d+)\s+at 100%;\s+coin flips give at least\s+([0-9.]+)\.?$/i, "$1 из $2 со 100%; случайность даёт от $3"],
    [/^Today's ranking\s*\(models of\s+([^)]+)\)$/i, "Рейтинг на сегодня (модели от $1)"],
    [/^\(models of\s+([^)]+)\)$/i, "(модели от $1)"],
    [/^All assets\s*\((\d+)\)$/i, "Все активы ($1)"],
    [/^All classes\s*\((\d+)\)$/i, "Все классы ($1)"],
    [/^RL actionable\s*\((\d+)\)$/i, "Сигналы RL ($1)"],
    [/^Strong consensus DPG\+IQL\s*\((\d+)\)$/i, "Сильный консенсус DPG+IQL ($1)"],
    [/^Active \+ 1H Execute Now\s*\((\d+)\)$/i, "Активные + 1H вход сейчас ($1)"],
    [/^Hold this month\s*\(([^)]+)\)$/i, "Держать в этом месяце ($1)"],
    [/^Accuracy\s*\(last\s+(\d+)\)$/i, "Точность (посл. $1)"],
    [/^Without noise\s*\(([^)]+)\)$/i, "Без шума ($1)"],
    [/^Session split\s*\(([^)]+)\)$/i, "Сессии ($1)"],
    [/^Model rank vs\s+(.+)$/i, "Ранг модели против $1"],
    [/^Model rank by horizon,\s*vs\s+(.+)$/i, "Ранг модели по горизонтам против $1"],
    [/^trained\s+(.+?)\s*\((\d+)d\s+ago\)$/i, "обучены $1 ($2 дн. назад)"],
    [/^trained\s+(.+)$/i, "обучены $1"],
    [/^oldest\s+(.+?)\s*\((\d+)\s*d\)$/i, "старейшая $1 ($2 дн.)"],
    [/^scan\s+(.+?)\s+UTC$/i, "скан $1 UTC"],
    [/^last scan\s+(.+?)\s+UTC\s*:\s*older than 7 days,\s*rescan$/i, "последний скан $1 UTC: старше 7 дней, пересканируйте"],
    [/^last scan\s+(.+?)\s+UTC$/i, "последний скан $1 UTC"],
    [/^last hourly scan\s+(.+?)\s+UTC,\s*(\d+)\s+assets$/i, "последний 1H скан $1 UTC, $2 активов"],
    [/^newest hourly bar\s+(.+?)\s+UTC$/i, "свежий 1H бар $1 UTC"],
    [/^(\d+)\s+chart\s*·\s*(\d+)\s+harmonic\s*·\s*(\d+)\s+candle\/bar\s*·\s*1D & 1H$/i, "$1 графич. · $2 гармонич. · $3 свечн./бар · 1D и 1H"],
    [/^(\d+)\s+matured proven signals after live evaluation$/i, "$1 созревших подтверждённых сигналов в лайве"],
    [/^(\d+)\s+pooled patterns\s*·\s*(\d+)\s+per-asset signals$/i, "$1 общих паттернов · $2 сигналов по активам"],
    [/^(\d+)\s+assets over threshold$/i, "$1 активов выше порога"],
    [/^(\d+)\s+assets scored$/i, "$1 активов оценено"],
    [/^(\d+)\s+assets$/i, "$1 активов"],
    [/^(\d+)\s+threads$/i, "$1 потоков"],
    [/^(\d+)\s+bars$/i, "$1 баров"],
    [/^(\d+)\s+sec$/i, "$1 сек"],
    [/^(\d+)\s+immediate\s*·\s*(\d+)\s+pullback ready$/i, "$1 немедленно · $2 готов откат"],
    [/^Toggle watchlist for\s+(.+)$/i, "Избранное: $1"],
    [/^scan\s+(.+)$/i, "скан $1"],
    [/^(\d+)\s+matured proven signals$/i, "$1 созревших подтв. сигналов"],
    [/^(\d+)\s+names\s*·\s*(.+)$/i, "$1 бумаг · $2"],
    [/^(\d+)\s+days$/i, "$1 дней"],
    [/^(\d+)\s+open$/i, "$1 открыто"],
    [/^(\d+)\s+setups$/i, "$1 сетапов"],
    [/^(\d+)\s+levers$/i, "$1 рычагов"],
    [/^(\d+)\s+genomes$/i, "$1 геномов"],
    [/^Genome\s+(.+)$/i, "Геном $1"],
    [/^(\d+)\s+clears$/i, "$1 прохождений"],
    [/^(\d+)\s+evaluated\s*·\s*(\d+)\s+pending next bar$/i, "$1 сверено · $2 ждут след. бара"],
    [/^(\d+)\s+hits\s*\/\s*(\d+)\s+evaluated$/i, "$1 попаданий / $2 сверено"],
    [/^(\d+)\s+misses$/i, "$1 промахов"],
    [/^total\s+([+-]?[0-9.]+)\s*bp$/i, "всего $1 б.п."],
    [/^(\d+)\s+pending 1H bar close$/i, "$1 ждут закрытия 1H бара"],
    [/^(\d+)\s+strong L\s*·\s*(\d+)\s+strong S\s*·\s*(\d+)\s+exec 1H now$/i, "$1 сильн. L · $2 сильн. S · $3 вход 1H сейчас"],
    [/^(\d+)\s+sniper assets\s*·\s*(\d+)\s+OOF trades$/i, "$1 снайпер-активов · $2 OOF сделок"],
    [/^Stage-2\s+([0-9.]+%)\s*·\s*(\d+)\s+proven rules$/i, "Stage-2 $1 · $2 подтв. правил"],
    [/^OOF\s+([0-9.]+%)\s*·\s*Strong\s+([0-9.]+%)$/i, "OOF $1 · Сильные $2"],
    [/^(\d+)\s+sniper-only\s*·\s*(\d+)\s+inverted$/i, "$1 только снайпер · $2 инверт."],
    [/^(\d+)\s+adoptable\s*·\s*(\d+)\s+replicated$/i, "$1 пригодных · $2 воспроизв."],
    [/^Rolling\s+(\d+)\s+trading days\s*·\s*(\d+)\s+healthy\s*·\s*(\d+)\s+inverted\s*·\s*(\d+)\s+sniper-only$/i,
      "Окно $1 торг. дней · $2 норма · $3 инверт. · $4 только снайпер"],
    [/^as of\s+(.+?)\s*·\s*(\d+)\s+trading days$/i, "на $1 · $2 торг. дней"],
    [/^(\d+)\s+experiments\s*·\s*(\d+)\s+winners over\s+(\d+)\s+runs\s*\(expand\)$/i,
      "$1 экспериментов · $2 победителей за $3 запусков (развернуть)"],
    [/^REPLICATED\s*\(([^)]+)\)$/i, "ВОСПРОИЗВЕДЁН ($1)"],
    [/^MTM P&L:\s*([+-]?[0-9.,]+)\$\s*\(([^)]+)\)$/i, "MTM P&L: $1$ ($2)"],
    [/^Free cash:\s*\$([0-9.,]+)\s*·\s*(\d+)\s+pos$/i, "Свободный кэш: $$1 · $2 поз."],
    [/^VaR 95% \(1d\):\s*([0-9.]+%)\s*\(\$([0-9.,]+)\)$/i, "VaR 95% (1д): $1 ($$2)"],
    [/^HHI over sectors\s*·\s*Div\.\s*ratio\s*([0-9.]+x)$/i, "HHI по секторам · Диверсиф. $1"],
    [/^(\d+)\s+closed\s*·\s*Win\s*([0-9.]+%)\s*·\s*PF\s*([0-9.]+|∞|-)\s*·\s*Net\s*([+-]?[0-9.,]+)\$$/i,
      "Закрыто $1 · Точн. $2 · PF $3 · Итог $4$"],
    [/^Start:\s*\$([0-9.,]+)$/i, "Старт: $$1"],
    [/^Fees paid:\s*\$([0-9.,]+)$/i, "Комиссии: $$1"],
    [/^Current:\s*\$([0-9.,]+)$/i, "Текущий: $$1"],
    [/^corr:\s*([+-]?[0-9.]+)$/i, "корр.: $1"],
    [/^highly correlated with held:\s*(.+)$/i, "сильная корреляция с открытыми: $1"],
    [/^Market stress\s*([0-9.]+%)\s*\(trigger\s*([0-9.]+%)\)$/i, "Стресс рынка $1 (триггер $2)"],
    [/^Extreme\s*\(above\s*(\d+),\s*no new entry\)$/i, "Экстрим (выше $1, без новых входов)"],
    [/^Elevated\s*\(above\s*(\d+),\s*size reduced\)$/i, "Повышенный (выше $1, размер снижен)"],
    [/^size cut above\s*(\d+)\s*·\s*no new entry above\s*(\d+)$/i, "снижение размера выше $1 · запрет входа выше $2"],
    [/^\(halt at\s*([0-9.]+%)\)$/i, "(стоп-кран на $1)"],
    [/^Size for\s*([0-9.]+%)\s*risk$/i, "Размер под риск $1"],
    [/^([0-9.]+%)\s*of equity$/i, "$1 капитала"],
    [/^([0-9.]+)\s+typical days$/i, "$1 обычн. дней"],
    [/^over by\s*(.+)$/i, "превышение на $1"],
    [/^since\s+([^,]+),\s*(\d+)\s*d$/i, "с $1, $2 дн."],
    [/^since\s+(.+)$/i, "с $1"],
    [/^credibility\s*(\d+%)$/i, "надёжность $1"],
    [/^score\s*([+-]?[0-9.]+)$/i, "скор $1"],
    [/^forecast for\s+(.+)$/i, "прогноз на $1"],
    [/^from the\s+(.+?)\s+close$/i, "от закрытия $1"],
    [/^(\d+)\s+session\(s\)$/i, "$1 сесс."],
    [/^band\s*\[([^,]+),\s*([^\]]+)\]\s*·\s*center\s*(.+)$/i, "коридор [$1, $2] · центр $3"],
    [/^band\s*\[([^,]+),\s*([^\]]+)\]$/i, "коридор [$1, $2]"],
    [/^band\s*(±[0-9.]+%)$/i, "коридор $1"],
    [/^bar\s*(\d+)\/(\d+)\s*·\s*wait\s*([+-]?[0-9.]+)\s*bp/i, "бар $1/$2 · ожидание $3 б.п."],
    [/^open\s*\(?([+-]?[0-9.]+)\s*ATR\)?$/i, "открыт ($1 ATR)"],
    [/^proven\s*([+-]?[0-9.]+)\s*ATR$/i, "подтверждён $1 ATR"],
    [/^([+-]?[0-9.]+)\s*bp\/tr$/i, "$1 б.п./сд."],
    [/^([+-]?[0-9.]+)\s*bp\/bar$/i, "$1 б.п./бар"],
    [/^([+-]?[0-9.]+)\s*bp$/i, "$1 б.п."],
    [/^([+-]?[0-9.]+)\s*pp$/i, "$1 п.п."],
    [/^([0-9.]+%)\s*\(n=(\d+),\s*all assets\)$/i, "$1 (n=$2, все активы)"],
    [/^(\d+)\s+calls,\s*(±[0-9.]+)\s*pts$/i, "$1 сигналов, $2 п.п."],
    [/^(\d+)\s+calls;\s*([0-9.]+%)\s+of outcomes were noise$/i, "$1 сигналов; $2 исходов — шум"],
    [/^should be about 50%;\s*(\d+)\s+asset-days,\s*(±[0-9.]+)\s*pts$/i, "должно быть ~50%; $1 активо-дней, $2 п.п."],
    [/^(\d+)\s+assets,\s*worst first$/i, "$1 активов, худшие сверху"],
    [/^(\d+)\s+of\s+(\d+)\s+absent:\s*/i, "$1 из $2 отсутствуют: "],
    [/^(\d+)\s+untrained$/i, "$1 без модели"],
    [/^(\d+)\s+with no bar today$/i, "$1 без бара сегодня"],
    [/^(\d+)\s+unexplained$/i, "$1 без причины"],
    [/^Latest data:\s*(.+)$/i, "Свежие данные: $1"],
    [/^(\d+)\s+trained models$/i, "Обучено моделей: $1"],
    [/^running since\s+(.+)$/i, "запущено с $1"],
    [/^No asset matches\s+(.+?)\s+in this window\.$/i, "Актив $1 не найден в этом окне."],
    [/^Nothing on\s+(.+?)\s+in this window(.*)$/i, "По $1 ничего нет в этом окне$2"],
    [/^gated\s+(.+)$/i, "фильтр $1"],
    [/^Horizon:\s*(.+)$/i, "Горизонт: $1"],
    [/^·\s*resolves\s+(.+)$/i, "· итог $1"],
    [/^judged\s+(.+)$/i, "оценено $1"],
    [/^read:\s*(.+)$/i, "вывод: $1"],
    [/^beats:\s*(.+)$/i, "лучше: $1"],
    [/^still needs:\s*(.+)$/i, "нужно ещё: $1"],
    [/^Usual move,\s*(\d+)\s+days?$/i, "Обычный ход, $1 дн."],
    [/^close to close, either way;\s*1 in 10 beyond\s*(±[0-9.]+%)$/i, "от закрытия к закрытию; 1 из 10 шире $1"],
    [/^([0-9.]+)\s+ATR objective\s*\(([^)]+)\)$/i, "цель $1 ATR ($2)"],
    [/^([0-9.]+)\s+ATR either side of the close$/i, "$1 ATR в каждую сторону от закрытия"],
    [/^a limit at\s+(.+?)\s+filled next day on\s+([0-9.]+%)\s+of past days$/i, "лимит $1 исполнялся на след. день в $2 прошлых дней"],
    [/^over\s+(\d+)\s+journal entries$/i, "по $1 записям журнала"],
    [/^(\d+)\s+correct of\s+(\d+)(.*)$/i, "$1 верно из $2$3"],
    [/^([A-Z0-9._^-]+)\s+third$/i, "$1 треть"],
    [/^top third$/i, "верхняя треть"],
    [/^middle third$/i, "средняя треть"],
    [/^bottom third$/i, "нижняя треть"],
    [/^RL Win Rate:\s*([0-9.]+%)\s*\((\d+\/\d+)\)$/i, "Винрейт RL: $1 ($2)"],
    [/^(\d+\/\d+)\s*\(([+-]?[0-9.]+)\s*bp\)\s*·\s*Wait\s*([0-9.]+%)$/i, "$1 ($2 б.п.) · Ждать $3"],
    [/^(\d+\/\d+)\s*\(([+-]?[0-9.]+)\s*bp\)\s*·\s*OOF\s*([0-9.]+%)$/i, "$1 ($2 б.п.) · OOF $3"],
    [/^(\d+\/\d+)\s*\(([+-]?[0-9.]+)\s*bp\)\s*·\s*DPG\s*([0-9.%-]+)\s*·\s*IQL\s*([0-9.%-]+)(.*)$/i, "$1 ($2 б.п.) · DPG $3 · IQL $4$5"],
    [/^(\d+\/\d+)\s*\(([+-]?[0-9.]+)\s*bp\)$/i, "$1 ($2 б.п.)"],
    [/^(\d+\/\d+)\s*·\s*OOF\s*([0-9.]+%)\s*·\s*(.+)$/i, "$1 · OOF $2 · $3"],
    [/^(\d+)\s+d$/i, "$1 д"],
    [/^(\d+)\s+h$/i, "$1 ч"]
  ];

  // Page title dictionary (before " - Atratus" or " | Atratus")
  var TITLE_MAP = {
    "Today": "Сегодня",
    "Radar": "Радар",
    "Sessions": "Сессии",
    "Universal RL": "Универсальный RL",
    "RL Recommendations": "Рекомендации RL",
    "Intraday": "Интрадей (1H)",
    "TA Scanner": "Скан теханализа",
    "Technical analysis": "Технический анализ",
    "Relative Strength": "Сила тренда",
    "Strength": "Сила тренда",
    "Hybrid Rank": "Гибридный ранг",
    "Hybrid": "Гибридный ранг",
    "Market": "Обзор рынков",
    "Sectors": "Сектора",
    "Correlations": "Корреляции",
    "Portfolio": "Портфель",
    "Risk": "Управление риском",
    "Levels": "Уровни цен",
    "Performance": "Точность и статистика",
    "Accuracy": "Точность и статистика",
    "Research": "Аудит исследований",
    "Models": "Модели и дрейф",
    "News": "Новости и сантимент",
    "Guru": "Совет гуру",
    "What-If": "Симулятор What-If",
    "Analyst": "Досье аналитика",
    "Experience": "Опыт"
  };

  var SKIP_TAGS = {
    SCRIPT: 1,
    STYLE: 1,
    NOSCRIPT: 1,
    SVG: 1,
    CODE: 1,
    PRE: 1,
    TEXTAREA: 1
  };

  var OBS_OPTS = { childList: true, subtree: true, characterData: true };
  var origTextMap = new WeakMap();
  var origDocTitle = null;
  var observer = null;
  var isTranslating = false;
  var debounceTimer = null;
  var pendingRoots = [];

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
      document.cookie = "atratus_lang=" + lang + ";path=/;max-age=31536000;SameSite=Lax";
    } catch (e) {}
  }

  function isProtectedElement(el) {
    if (!el || el.nodeType !== 1) return false;
    if (SKIP_TAGS[el.tagName]) return true;
    if (el.hasAttribute("data-no-i18n")) return true;
    if (el.classList) {
      if (
        el.classList.contains("asset-link") ||
        el.classList.contains("brand") ||
        el.classList.contains("brand-mark") ||
        el.classList.contains("brand-word") ||
        el.classList.contains("lang-switch-btn") ||
        el.classList.contains("lang-opt") ||
        el.classList.contains("lang-sep")
      ) {
        return true;
      }
    }
    // Never translate ticker symbols in ticker tape or leaderboard links
    if (el.tagName === "B" && el.parentElement && el.parentElement.classList && el.parentElement.classList.contains("tk")) {
      return true;
    }
    return false;
  }

  function translateCore(str) {
    if (!str) return null;
    // Normalize internal whitespace for dictionary lookup
    var norm = str.replace(/\s+/g, " ").trim();
    if (!norm) return null;
    if (DICT[norm]) return DICT[norm];

    // Skip pure numbers, dates, punctuation, or short uppercase tickers not in DICT
    if (/^[0-9.,%+\-/$€£₽:;·\s()]+$/.test(norm)) return null;
    if (/^[A-Z0-9._^-]{1,10}$/.test(norm)) return null;

    for (var i = 0; i < PATTERNS.length; i++) {
      var re = PATTERNS[i][0];
      if (re.test(norm)) {
        return norm.replace(re, PATTERNS[i][1]);
      }
    }
    return null;
  }

  function translatePreservingEdges(orig) {
    var m = orig.match(/^(\s*)([\s\S]*?)(\s*)$/);
    if (!m || !m[2]) return null;
    var tr = translateCore(m[2]);
    if (!tr || tr === m[2]) return null;
    return m[1] + tr + m[3];
  }

  function translateAttributes(root, lang) {
    var els = root.querySelectorAll
      ? root.querySelectorAll("input[placeholder], textarea[placeholder], [title], [aria-label], input[type='submit'], input[type='button']")
      : [];
    for (var i = 0; i < els.length; i++) {
      var el = els[i];
      if (el.id === "lang-btn" || isProtectedElement(el)) continue;
      if (el.hasAttribute("placeholder")) {
        if (!el.hasAttribute("data-orig-ph")) {
          el.setAttribute("data-orig-ph", el.getAttribute("placeholder") || "");
        }
        var phOrig = el.getAttribute("data-orig-ph");
        var phTarget = lang === "ru" ? (translateCore(phOrig) || phOrig) : phOrig;
        if (el.placeholder !== phTarget) {
          el.placeholder = phTarget;
        }
      }
      if (el.hasAttribute("title")) {
        if (!el.hasAttribute("data-orig-title")) {
          el.setAttribute("data-orig-title", el.getAttribute("title") || "");
        }
        var tOrig = el.getAttribute("data-orig-title");
        var tTarget = lang === "ru" ? (translateCore(tOrig) || tOrig) : tOrig;
        if (el.getAttribute("title") !== tTarget) {
          el.setAttribute("title", tTarget);
        }
      }
      if (el.hasAttribute("aria-label")) {
        if (!el.hasAttribute("data-orig-aria")) {
          el.setAttribute("data-orig-aria", el.getAttribute("aria-label") || "");
        }
        var aOrig = el.getAttribute("data-orig-aria");
        var aTarget = lang === "ru" ? (translateCore(aOrig) || aOrig) : aOrig;
        if (el.getAttribute("aria-label") !== aTarget) {
          el.setAttribute("aria-label", aTarget);
        }
      }
      if (el.tagName === "INPUT" && (el.type === "submit" || el.type === "button") && el.value) {
        if (!el.hasAttribute("data-orig-val")) {
          el.setAttribute("data-orig-val", el.value);
        }
        var vOrig = el.getAttribute("data-orig-val");
        var vTarget = lang === "ru" ? (translateCore(vOrig) || vOrig) : vOrig;
        if (el.value !== vTarget) {
          el.value = vTarget;
        }
      }
    }
  }

  function walkAndTranslate(root, lang) {
    if (!root) return;
    if (root.nodeType === 1 && isProtectedElement(root)) return;

    var walker = document.createTreeWalker(
      root,
      NodeFilter.SHOW_TEXT,
      {
        acceptNode: function (node) {
          var p = node.parentElement;
          while (p && p !== root.parentElement) {
            if (isProtectedElement(p)) return NodeFilter.FILTER_REJECT;
            p = p.parentElement;
          }
          if (!node.nodeValue || !node.nodeValue.trim()) {
            return NodeFilter.FILTER_SKIP;
          }
          return NodeFilter.FILTER_ACCEPT;
        }
      }
    );

    var node;
    while ((node = walker.nextNode())) {
      if (!origTextMap.has(node)) {
        origTextMap.set(node, node.nodeValue);
      }
      var orig = origTextMap.get(node);
      if (lang === "ru") {
        var translated = translatePreservingEdges(orig);
        if (translated !== null && node.nodeValue !== translated) {
          node.nodeValue = translated;
        }
      } else {
        if (node.nodeValue !== orig) {
          node.nodeValue = orig;
        }
      }
    }

    translateAttributes(root, lang);
  }

  function updateTitle(lang) {
    if (origDocTitle === null) {
      origDocTitle = document.title;
    }
    if (lang === "en") {
      if (document.title !== origDocTitle) document.title = origDocTitle;
      return;
    }
    var m = origDocTitle.match(/^(.+?)\s*[-|—]\s*Atratus$/);
    if (m && TITLE_MAP[m[1].trim()]) {
      document.title = TITLE_MAP[m[1].trim()] + " — Atratus";
    }
  }

  function updateSwitcherUI(lang) {
    var btn = document.getElementById("lang-btn");
    if (!btn) return;
    var title = lang === "ru"
      ? "Язык: Русский — нажмите, чтобы переключить на English"
      : "Language: English — click to switch to Русский";
    if (btn.getAttribute("title") !== title) {
      btn.setAttribute("title", title);
    }
    btn.setAttribute("aria-pressed", lang === "ru" ? "true" : "false");
    btn.setAttribute("aria-label", lang === "ru" ? "Переключить язык на английский" : "Switch language to Russian");
  }

  function applyLanguage(lang, root) {
    if (isTranslating) return;
    isTranslating = true;
    if (!root) {
      if (debounceTimer) {
        clearTimeout(debounceTimer);
        debounceTimer = null;
      }
      pendingRoots = [];
    }
    if (observer) {
      observer.disconnect();
    }
    try {
      document.documentElement.setAttribute("lang", lang);
      updateSwitcherUI(lang);
      updateTitle(lang);

      if (lang === "en" && !document.documentElement.dataset.i18nApplied) {
        return;
      }
      document.documentElement.dataset.i18nApplied = "1";

      walkAndTranslate(root || document.body, lang);
    } finally {
      isTranslating = false;
      if (observer && document.body) {
        observer.observe(document.body, OBS_OPTS);
      }
    }
  }

  function flushPending() {
    debounceTimer = null;
    if (isTranslating || getLang() !== "ru" || pendingRoots.length === 0) {
      pendingRoots = [];
      return;
    }
    var roots = pendingRoots.slice();
    pendingRoots = [];
    for (var i = 0; i < roots.length; i++) {
      if (roots[i] && roots[i].isConnected) {
        applyLanguage("ru", roots[i]);
      }
    }
  }

  function switchLanguage(nextLang) {
    if (nextLang !== "ru" && nextLang !== "en") return;
    setLang(nextLang);
    applyLanguage(nextLang);
    try {
      window.dispatchEvent(new CustomEvent("atratus:langchange", { detail: { lang: nextLang } }));
    } catch (e) {}
  }

  function initI18n() {
    if (window.MutationObserver && document.body) {
      observer = new MutationObserver(function (mutations) {
        if (isTranslating || getLang() !== "ru") return;
        for (var i = 0; i < mutations.length; i++) {
          var m = mutations[i];
          if (m.type === "characterData" && m.target && m.target.nodeType === 3) {
            var parent = m.target.parentElement;
            if (parent && !isProtectedElement(parent)) {
              origTextMap.set(m.target, m.target.nodeValue);
              pendingRoots.push(parent);
            }
          } else if (m.addedNodes) {
            for (var j = 0; j < m.addedNodes.length; j++) {
              var n = m.addedNodes[j];
              if (n.nodeType === 1 && !isProtectedElement(n)) {
                pendingRoots.push(n);
              } else if (n.nodeType === 3 && n.parentElement && !isProtectedElement(n.parentElement)) {
                origTextMap.set(n, n.nodeValue);
                pendingRoots.push(n.parentElement);
              }
            }
          }
        }
        if (pendingRoots.length > 0 && !debounceTimer) {
          debounceTimer = setTimeout(flushPending, 60);
        }
      });
      observer.observe(document.body, OBS_OPTS);
    }

    var currentLang = getLang();
    applyLanguage(currentLang);

    var btn = document.getElementById("lang-btn");
    if (btn) {
      btn.addEventListener("click", function (e) {
        e.preventDefault();
        var cur = getLang();
        var optEl = e.target && e.target.closest ? e.target.closest("[data-lang-opt]") : null;
        var clickedLang = optEl ? optEl.getAttribute("data-lang-opt") : null;
        var nextLang = (clickedLang === "ru" || clickedLang === "en") && clickedLang !== cur
          ? clickedLang
          : (cur === "ru" ? "en" : "ru");
        switchLanguage(nextLang);
      });
    }

    window.addEventListener("storage", function (e) {
      if (e.key === STORAGE_KEY && (e.newValue === "ru" || e.newValue === "en")) {
        applyLanguage(e.newValue);
      }
    });
  }

  window.applyAtratusI18n = applyLanguage;
  window.switchAtratusLang = switchLanguage;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initI18n);
  } else {
    initI18n();
  }
})();
