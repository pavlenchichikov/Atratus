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
    "Verdicts": "Вердикты"
  };

  // Dynamic pattern translations (checked when exact lookup misses)
  var PATTERNS = [
    [/^(\d+)\s+active positions of\s+(\d+)$/i, "$1 активных позиций из $2"],
    [/^(\d+)\s+actionable of\s+(\d+)$/i, "$1 активных из $2"],
    [/^updated\s+(\d+)s\s+ago$/i, "обновлено $1 сек назад"],
    [/^updated\s+(\d+)m\s+ago$/i, "обновлено $1 мин назад"],
    [/^accuracy\s+(\d+%)$/i, "точность $1"],
    [/^BUY\s+([0-9.]+)$/, "ПОКУПКА $1"],
    [/^SELL\s+([0-9.]+)$/, "ПРОДАЖА $1"],
    [/^WAIT\s+([0-9.]+)$/, "ОЖИДАНИЕ $1"],
    [/^bull\s*\/\s*bear\s*·\s*(\d+)\/100$/i, "бычий / медвежий · $1/100"],
    [/^fear\s*\/\s*greed\s*·\s*(\d+)\/100$/i, "страх / жадность · $1/100"],
    [/^of\s+(\d+)$/i, "из $1"],
    [/^needs\s+(\d+%)$/i, "нужно $1"],
    [/^(\d+)\s+up\s+(\d+)\s+down$/i, "$1 вверх · $2 вниз"],
    [/^\((\d+)\s+proven\)$/i, "($1 подтв.)"],
    [/^(\d+)\s+runs?$/i, "$1 сер."],
    [/^(\d+)\/(\d+)\s+live trades\s*\(([^)]+)\)$/i, "$1/$2 сделок ($3)"],
    [/^(\d+)\/(\d+)\s+held bars\s*\(([^)]+)\)$/i, "$1/$2 баров ($3)"],
    [/^(\d+)\/(\d+)\s+strong\s*\(([^)]+)\)\s*·\s*(\d+)d\s+live$/i, "$1/$2 сильных ($3) · $4 дн. в лайве"],
    [/^(\d+)\/(\d+)\s+strong\s*·\s*live forward$/i, "$1/$2 сильных · лайв-форвард"],
    [/^(\d+)\/(\d+)\s+ordinary\s*\(([^)]+)\)/i, "$1/$2 обычных ($3)"],
    [/^(\d+)d\s+live$/i, "$1 дн. в лайве"],
    [/^share above the 200-day mean,\s*(.+)$/i, "доля выше 200-дневной средней, $1"],
    [/^cross-sectional universe\s*·\s*(\d+)\s+mapped$/i, "кросс-секционная вселенная · $1 в базе"],
    [/^(\d+)\s+of\s+(\d+)\s+at 100%;\s+coin flips give at least\s+([0-9.]+)\.?$/i, "$1 из $2 со 100%; случайность даёт от $3"],
    [/^Today's ranking\s*\(models of\s+([^)]+)\)$/i, "Рейтинг на сегодня (модели от $1)"],
    [/^All assets\s*\((\d+)\)$/i, "Все активы ($1)"],
    [/^All classes\s*\((\d+)\)$/i, "Все классы ($1)"],
    [/^RL actionable\s*\((\d+)\)$/i, "Сигналы RL ($1)"],
    [/^Strong consensus DPG\+IQL\s*\((\d+)\)$/i, "Сильный консенсус DPG+IQL ($1)"],
    [/^Active \+ 1H Execute Now\s*\((\d+)\)$/i, "Активные + 1H вход сейчас ($1)"],
    [/^Hold this month\s*\(([^)]+)\)$/i, "Держать в этом месяце ($1)"],
    [/^Accuracy\s*\(last\s+(\d+)\)$/i, "Точность (посл. $1)"],
    [/^trained\s+(.+?)\s*\((\d+)d\s+ago\)$/i, "обучены $1 ($2 дн. назад)"],
    [/^(\d+)\s+assets$/i, "$1 активов"],
    [/^(\d+)\s+days$/i, "$1 дней"],
    [/^(\d+)\s+of\s+(\d+)\s+absent:\s*/i, "$1 из $2 отсутствуют: "],
    [/^(\d+)\s+untrained$/i, "$1 без модели"],
    [/^(\d+)\s+with no bar today$/i, "$1 без бара сегодня"],
    [/^(\d+)\s+unexplained$/i, "$1 без причины"],
    [/^([0-9.]+%)\s*\(n=(\d+),\s*all assets\)$/i, "$1 (n=$2, все активы)"],
    [/^([+-]?[0-9.]+)\s*bp\/tr$/i, "$1 б.п./сд."],
    [/^([+-]?[0-9.]+)\s*bp\/bar$/i, "$1 б.п./бар"]
  ];

  // Page title dictionary (before " - Atratus")
  var TITLE_MAP = {
    "Today": "Сегодня",
    "Radar": "Радар",
    "Sessions": "Сессии",
    "Universal RL": "Универсальный RL",
    "Intraday": "Интрадей (1H)",
    "TA Scanner": "Скан теханализа",
    "Relative Strength": "Сила тренда",
    "Hybrid Rank": "Гибридный ранг",
    "Market": "Обзор рынков",
    "Sectors": "Сектора",
    "Correlations": "Корреляции",
    "Portfolio": "Портфель",
    "Risk": "Управление риском",
    "Levels": "Уровни цен",
    "Performance": "Точность и статистика",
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

  var origTextMap = new WeakMap();
  var origDocTitle = null;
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
    var els = root.querySelectorAll ? root.querySelectorAll("input[placeholder], textarea[placeholder], [title]") : [];
    for (var i = 0; i < els.length; i++) {
      var el = els[i];
      if (el.id === "lang-btn") continue;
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
    var m = origDocTitle.match(/^(.+?)\s*-\s*Atratus$/);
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

    if (window.MutationObserver && document.body) {
      var obs = new MutationObserver(function (mutations) {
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
          debounceTimer = setTimeout(flushPending, 120);
        }
      });
      obs.observe(document.body, { childList: true, subtree: true, characterData: true });
    }
  }

  window.applyAtratusI18n = applyLanguage;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initI18n);
  } else {
    initI18n();
  }
})();
