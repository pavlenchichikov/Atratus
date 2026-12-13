using System;
using System.Collections.Generic;
using System.IO;

namespace Atratus.Launcher
{
    public class CommandItem
    {
        public string Category { get; set; }
        public string CategoryEn { get; set; }
        public string CategoryRu { get; set; }
        public string Id { get; set; }
        public string NameEn { get; set; }
        public string NameRu { get; set; }
        public string DescEn { get; set; }
        public string DescRu { get; set; }
        public string Command { get; set; }
        public string Tag { get; set; }
        public bool IsService { get; set; }
        public string Env { get; set; }

        public string Name
        {
            get { return Loc.CurrentLanguage == AppLanguage.RU ? NameRu : NameEn; }
        }

        public string Description
        {
            get { return Loc.CurrentLanguage == AppLanguage.RU ? DescRu : DescEn; }
        }

        public string CategoryTitle
        {
            get { return Loc.CurrentLanguage == AppLanguage.RU ? CategoryRu : CategoryEn; }
        }

        public CommandItem(string cat, string catEn, string catRu, string id, string nameEn, string nameRu, string descEn, string descRu, string cmd, string tag = "FAST", bool isService = false, string env = "base")
        {
            Category = cat;
            CategoryEn = catEn;
            CategoryRu = catRu;
            Id = id;
            NameEn = nameEn;
            NameRu = nameRu;
            DescEn = descEn;
            DescRu = descRu;
            Command = cmd;
            Tag = tag;
            IsService = isService;
            Env = env;
        }
    }

    public static class CommandRegistry
    {
        public static CommandItem Find(string id)
        {
            foreach (CommandItem item in GetCommands())
            {
                if (item.Id.Equals(id, StringComparison.OrdinalIgnoreCase))
                    return item;
            }
            return null;
        }

        public static List<CommandItem> GetCommands()
        {
            return new List<CommandItem>
            {
                // DAILY OPERATIONS
                new CommandItem("daily", "Daily Operations", "Главные операции", "WU",
                    "Web UI (FastAPI Radar)", "Веб-интерфейс (WebUI Radar)",
                    "Interactive web dashboard at http://127.0.0.1:8000: 840+ asset cards, radar, price levels & status",
                    "Интерактивный радар в браузере (порт 8000): карточки 840+ активов, графики, уровни цен и живой статус",
                    "-m uvicorn webapp:app --port 8000", "WEB", true, "base"),

                new CommandItem("daily", "Daily Operations", "Главные операции", "2",
                    "Update Data & Predict (One-Click)", "Обновить данные и прогноз (1 клик)",
                    "Refresh all market bars via Data Engine and immediately run Sessions & Timing Radar predictions",
                    "Обновление всех котировок через Data Engine и мгновенный расчёт прогнозов радара в один клик",
                    "predict.py --update", "DAILY", false, "base"),

                new CommandItem("daily", "Daily Operations", "Главные операции", "3",
                    "Predict (Radar)", "Радар прогнозов (Predict)",
                    "Score all assets against champion models on disk, journal live signals & score prior day calls",
                    "Скоринг всех активов по моделям-чемпионам, запись новых сигналов в журнал и проверка исходов вчерашних прогнозов",
                    "predict.py", "FAST", false, "base"),

                new CommandItem("daily", "Daily Operations", "Главные операции", "4",
                    "Data Engine Update", "Обновление котировок (Data Update)",
                    "Fetch daily & weekly bars (Yahoo, MOEX, Binance) with automated defect scanning and repair",
                    "Загрузка дневных и недельных свечей (Yahoo, MOEX, Binance) с авто-проверкой и починкой дефектов market.db",
                    "data_engine.py", "DATA", false, "base"),

                new CommandItem("daily", "Daily Operations", "Главные операции", "4H",
                    "Hourly Bars (Intraday Top-Up)", "Часовые бары (Intraday Top-Up)",
                    "Top up 1-hour bars in intraday.db feeding reach-probability odds on asset cards",
                    "Дозагрузка 1-часовых свечей в intraday.db для расчета внутридневных вероятностей достижения целевых уровней",
                    "intraday_fetch.py --top-up", "DATA", false, "base"),

                new CommandItem("daily", "Daily Operations", "Главные операции", "HREC",
                    "Hourly Reconcile & Accuracy", "Сверка почасовых рекомендаций",
                    "Reconcile past 1H recommendations against realized market bars and compute hit rates",
                    "Сверка прошлых 1-часовых прогнозов с реальными рыночными свечами и расчет винрейта",
                    "intraday_fetch.py --reconcile-only", "EVAL", false, "base"),

                // RL & TRAINING
                new CommandItem("rl", "RL & Training", "RL и Обучение", "RL",
                    "Universal RL Suite (Train RL)", "Universal RL Suite (Обучение RL)",
                    "Train full quantitative RL suite: Shreve-Soner DPG, Double-IQL & Snell Optimal Stopping",
                    "Запуск обучения трех моделей подкрепления: Shreve-Soner DPG, Double-IQL и оптимальной остановки Snell",
                    "train_rl.py", "GPU", false, "torch_gpu"),

                new CommandItem("rl", "Universal RL", "Universal RL", "RLS",
                    "RL Checkpoints & Status", "Статус и чекпоинты RL",
                    "Inspect RL checkpoints freshness, model weights and out-of-sample evaluation metrics",
                    "Проверка актуальности чекпоинтов RL, свежести моделей и валидационных метрик Out-Of-Sample",
                    "train_rl.py --status", "FAST", false, "base"),

                // SIGNALS & VALIDATION
                new CommandItem("signals", "Signals & Backtest", "Сигналы и Бэктест", "6",
                    "Backtest Simulation", "Бэктест стратегий (Backtest)",
                    "Simulate predictions over historical bars with return, drawdown and winrate calculation",
                    "Симуляция работы моделей на истории котировок с расчетом PnL, просадок и винрейта",
                    "backtest.py", "SIM", false, "base"),

                new CommandItem("signals", "Signals & Backtest", "Сигналы и Бэктест", "E",
                    "Export Signals CSV", "Экспорт сигналов в CSV",
                    "Export latest signals snapshot, probabilities and price levels into tabular CSV file",
                    "Выгрузка актуального среза рыночных рекомендаций, вероятностей и уровней в файл сигналов",
                    "export_signals.py", "EXPORT", false, "base"),

                new CommandItem("signals", "Signals & Backtest", "Сигналы и Бэктест", "L",
                    "Signal Journal Log", "Журнал прогнозов (Signal Log)",
                    "Inspect prediction journal as plain text log with historical outcome verifications",
                    "Текстовый лог журнала реальных прогнозов с историческими результатами проверки",
                    "signal_log.py", "LOG", false, "base"),

                new CommandItem("signals", "Signals & Backtest", "Сигналы и Бэктест", "H",
                    "HTML Performance Report", "HTML-отчет эффективности",
                    "Generate comprehensive visual HTML report on portfolio equity and prediction accuracy",
                    "Генерация подробного наглядного HTML-отчета по доходности и статистике сигналов",
                    "performance_report.py", "REPORT", false, "base"),

                new CommandItem("signals", "Signals & Backtest", "Сигналы и Бэктест", "Q",
                    "Equity Curve Simulation", "Кривая капитала (Equity Curve)",
                    "Simulate compounding equity curve from following system trade signals",
                    "Моделирование сложного процента и роста депозита при следовании сигналам системы",
                    "equity_curve.py", "SIM", false, "base"),

                new CommandItem("signals", "Signals & Backtest", "Сигналы и Бэктест", "SG",
                    "Publish Signals to Site", "Публикация сигналов на сайт",
                    "Push latest signals snapshot to Supabase database for public web landing presentation",
                    "Отправка свежего среза сигналов в базу данных Supabase для отображения на лендинге",
                    "push_signals.py", "CLOUD", false, "base"),

                new CommandItem("signals", "Signals & Backtest", "Сигналы и Бэктест", "CONF",
                    "High-Conviction Confluence", "Фильтр слияния (Confluence 65-75%+)",
                    "Scan 4-way multi-model confluence: session edges, hybrid rank momentum, storm veto & 1H Snell RL",
                    "Фильтр максимальной уверенности: сессии, гибридный ранг, вето волатильности и 1H Snell RL",
                    "-m core.confluence_engine", "ALPHA", false, "base"),

                // ANALYTICS & MACRO
                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "N",
                    "News Analyzer", "Анализатор новостей (News)",
                    "Fetch and evaluate news headlines per asset with quantum sentiment scoring",
                    "Сбор и анализ новостных заголовков по активам с оценкой сантимента и рыночного фона",
                    "news_analyzer.py", "INFO", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "D",
                    "News Digest", "Дайджест новостей (Digest)",
                    "Concise summary of top macroeconomic developments and thematic market digest",
                    "Краткая сводка основных макроэкономических новостей и рыночных тем",
                    "news_analyzer.py --digest", "INFO", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "R",
                    "Market Regime Detector", "Детектор режима рынка (Regime)",
                    "Classify market state into bull trend, bear trend, or high-noise volatile regime",
                    "Классификация рыночной фазы: бычий импульс, медвежий тренд или зона повышенного шума",
                    "regime_detector.py", "MACRO", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "C",
                    "Correlation Monitor", "Монитор корреляций (Correlation)",
                    "Multi-asset cross-correlation analysis to prevent clustered and correlated portfolio risk",
                    "Анализ корреляционных связей между активами для предотвращения скрытого скопления риска",
                    "correlation_alert.py", "RISK", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "WL",
                    "Watchlist Manager", "Управление вотчлистом (Watchlist)",
                    "Configure custom personal watchlist across equities, commodities, forex and crypto",
                    "Настройка персонального списка отслеживаемых акций, валют и криптовалют",
                    "watchlist.py", "CONFIG", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "P",
                    "Paper Trading Account", "Демо-счет (Paper Trading)",
                    "Track paper execution, active mock positions, cash balance and theoretical returns",
                    "Учет симулированных сделок, расчет открытых позиций и фиксация бумажной прибыли",
                    "paper_trading.py", "DEMO", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "W1",
                    "What-If Sim (Top-5, 90d)", "Симулятор What-If (Top-5, 90d)",
                    "Backtest top-5 highest-confidence signals over 90 trading days with equal weighting",
                    "Симуляция портфеля из топ-5 сильнейших сигналов за 90 дней с равными долями",
                    "whatif_simulator.py --top 5 --days 90 --strategy equal", "SIM", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "W2",
                    "What-If Sim (Top-10, 90d)", "Симулятор What-If (Top-10, 90d)",
                    "Backtest diversified top-10 signal basket over 90 trading days with equal weighting",
                    "Симуляция диверсифицированного портфеля из топ-10 сигналов за 90 дней",
                    "whatif_simulator.py --top 10 --days 90 --strategy equal", "SIM", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "W3",
                    "What-If Sim (Top-5, 180d)", "Симулятор What-If (Top-5, 180d)",
                    "Longer-horizon backtest of top-5 highest-confidence signals over 180 trading days",
                    "Долгосрочная симуляция топ-5 сигналов на горизонте 180 торговых дней",
                    "whatif_simulator.py --top 5 --days 180 --strategy equal", "SIM", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "W4",
                    "What-If Sim (Kelly Sized)", "Симулятор What-If (Kelly Sizing)",
                    "Portfolio simulation using dynamic Kelly capital allocation and Taleb risk caps",
                    "Симуляция портфеля с динамическим взвешиванием долей по критерию Келли",
                    "whatif_simulator.py --top 5 --days 90 --strategy kelly", "SIM", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "W5",
                    "What-If Sim (Custom Basket)", "Симулятор What-If (Свой набор)",
                    "Interactive simulation: specify custom tickers, holding period and starting capital",
                    "Интерактивный симулятор: выберите произвольные тикеры, период дней и стартовый капитал",
                    "whatif_simulator.py", "SIM", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "PF",
                    "Asset Performance Analysis", "Доходность актива (Performance)",
                    "Measure single asset performance over customizable periods compared against benchmark index",
                    "Детальный расчет доходности выбранного инструмента за разные периоды в сравнении с индексом",
                    "performance.py", "STATS", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "MC",
                    "Macro Calendar (CBR + FOMC)", "Макрокалендарь (CBR + FOMC)",
                    "Refresh central bank rate decision schedules into macro_calendar.json",
                    "Обновление дат заседаний Банка России и ФРС США в файле macro_calendar.json",
                    "macro_calendar.py", "MACRO", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "ST",
                    "Group Relative Strength", "Относительная сила (Strength)",
                    "12-month momentum ranking within sectors and asset classes with paper track record",
                    "12-месячный моментум-рейтинг внутри каждого сектора и класса активов с историей отработки",
                    "-m core.rel_strength --record", "RANK", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "RM",
                    "Relative Model Rank", "Модельный ранг (Model Rank)",
                    "CatBoost probability that an asset beats its sector over 5..250 trading days",
                    "Вероятность опережения сектора на горизонтах 5..250 торговых дней по CatBoost",
                    "-m core.rel_model", "RANK", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "HY",
                    "Hybrid Rank (Trees + Nets)", "Гибридный ранг (Hybrid Rank)",
                    "LightGBM + ExtraTrees + Transformer + GRU assembly ranking intra-group 5-day returns",
                    "Ансамбль деревьев и сетей ранжирует активы на следующие 5 дней с записью факта отработки",
                    "-m core.hybrid_rank --record", "RANK", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "VR",
                    "Volatility Regime Forecast", "Режим волатильности (Vol Regime)",
                    "Predict probability of elevated volatility over next 5 days for sizing and dynamic stops",
                    "Прогноз вероятности штормовой недели для автоматической адаптации размера позиции и стоп-лосса",
                    "-m core.vol_regime --record", "RISK", false, "base"),

                new CommandItem("analytics", "Market Analytics", "Аналитика и Рынки", "SS",
                    "Session Split Analyzer", "Разделение сессий (Session Split)",
                    "Distinct predictive models for overnight gap vs daytime session across US, EU, RU & Crypto",
                    "Раздельные сигналы на овернайт-гэп и дневное движение по РФ, США, крипте и сырью",
                    "-m core.session_split --record", "SIGNALS", false, "base"),

                // ANALYST AGENT (LLM)
                new CommandItem("analyst", "Analyst (LLM)", "Аналитик (LLM)", "AN",
                    "Analyst Score & Standings", "Оценка аналитика (Score)",
                    "Standings of Analyst Agent judgments against statistical baselines and verdict",
                    "Сравнение точности суждений LLM-аналитика с тремя статистическими бейзлайнами",
                    "analyst.py score", "EVAL", false, "base"),

                new CommandItem("analyst", "Analyst (LLM)", "Аналитик (LLM)", "ANB",
                    "Analyst Backfill Outcomes", "Заполнение исходов (Backfill)",
                    "Fill realized outcomes for analyst judgments whose horizon has elapsed",
                    "Заполнение фактических результатов по прогнозам аналитика с истекшим горизонтом",
                    "analyst.py backfill", "EVAL", false, "base"),

                new CommandItem("analyst", "Analyst (LLM)", "Аналитик (LLM)", "ANF",
                    "Analyst Fit Payoff Table", "Пересчёт таблицы выплат (Fit)",
                    "Refit payoff_stats.json from prediction_log for analyst sizing and context",
                    "Пересчёт payoff_stats.json из prediction_log для контекста и сайзинга аналитика",
                    "train_payoff.py", "FIT", false, "base"),

                new CommandItem("analyst", "Analyst (LLM)", "Аналитик (LLM)", "ANR",
                    "Analyst Run (All Eligible)", "Запуск аналитика (Run)",
                    "Run one LLM judgment per eligible asset plus earnings scan (uses configured LLM)",
                    "Запуск оценки по каждому подходящему активу и скана отчётности (использует настроенный LLM)",
                    "analyst.py run", "LLM", false, "base"),

                new CommandItem("analyst", "Analyst (LLM)", "Аналитик (LLM)", "ANA",
                    "Analyst Auto Scout + Report", "Авто-аналитик и отчёт (Auto)",
                    "Scout picks assets, analyst evaluates them and writes daily report in reports/",
                    "Скаут отбирает активы, аналитик оценивает их и сохраняет дневной отчёт в reports/",
                    "analyst.py auto", "LLM", false, "base"),

                new CommandItem("analyst", "Analyst (LLM)", "Аналитик (LLM)", "ANI",
                    "Analyst Intraday (Next Session)", "Интрадей-аналитик (Next Session)",
                    "Judge next session direction, gap, range and stand-aside before market open",
                    "Оценка следующей торговой сессии (направление, гэп, диапазон) до открытия рынка",
                    "analyst.py intraday", "LLM", false, "base"),

                new CommandItem("analyst", "Analyst (LLM)", "Аналитик (LLM)", "ANIS",
                    "Analyst Intraday Score", "Точность интрадей-аналитика",
                    "Fill finished intraday sessions and compute per-question accuracy",
                    "Заполнение завершённых интрадей-сессий и расчёт точности ответов аналитика",
                    "analyst.py intraday-score", "EVAL", false, "base"),

                new CommandItem("analyst", "Analyst (LLM)", "Аналитик (LLM)", "ANL",
                    "Analyst Learn Lessons", "Обучение на ошибках (Learn)",
                    "Extract and store lessons from every scored analyst judgment",
                    "Извлечение уроков и выводов из каждого проверенного прогноза аналитика",
                    "analyst.py learn", "LLM", false, "base"),

                new CommandItem("analyst", "Analyst (LLM)", "Аналитик (LLM)", "ANH",
                    "Analyst Hunt Data Sources", "Поиск источников данных (Hunt)",
                    "Search the web for new free raw data endpoints and keep only fresh dated series",
                    "Поиск новых бесплатных источников сырых данных в сети с проверкой свежести",
                    "analyst.py hunt --market all", "WEB", false, "base"),

                new CommandItem("analyst", "Analyst (LLM)", "Аналитик (LLM)", "ANS",
                    "Analyst Source Registry", "Реестр источников (Sources)",
                    "List registered raw data sources and their active status",
                    "Просмотр реестра внешних источников сырых данных и их текущего статуса",
                    "analyst.py sources", "INFO", false, "base"),

                new CommandItem("analyst", "Analyst (LLM)", "Аналитик (LLM)", "ANX",
                    "Analyst Macro View", "Макро-обзор аналитика (Macro)",
                    "Build today's top-down macroeconomic view from raw data sources",
                    "Формирование актуального top-down макроэкономического обзора из сырых данных",
                    "analyst.py macro", "MACRO", false, "base"),

                new CommandItem("analyst", "Analyst (LLM)", "Аналитик (LLM)", "ANM",
                    "Analyst Models & Roles", "Модели и роли LLM (Brains)",
                    "Inspect and configure LLM providers/models per analyst role (local, Ollama, Claude, OpenAI)",
                    "Просмотр и настройка моделей и провайдеров LLM для каждой роли аналитика",
                    "analyst.py brains", "CONFIG", false, "base"),

                // RESEARCH & TA SCANS
                new CommandItem("research", "Research & TA", "Research и Теханализ", "SR",
                    "Session Research Status", "Статус Session Research",
                    "Show active session_split research config and latest cross-sectional A/B results",
                    "Текущая конфигурация session_split и результаты последнего кросс-секционного A/B теста",
                    "session_research.py status", "LAB", false, "base"),

                new CommandItem("research", "Research & TA", "Research и Теханализ", "SRS",
                    "Session Research Search (GPU)", "Поиск фичей и параметров (GPU)",
                    "Multi-fold walk-forward A/B search with BH-FDR, ICIR, Sharpe & net blend on GPU",
                    "Мульти-фолд walk-forward A/B поиск с BH-FDR, ICIR, Sharpe и тюнингом нейросетей на GPU",
                    "session_research.py search --market ALL --gpu --with-nets", "GPU", false, "torch_gpu"),

                new CommandItem("research", "Research & TA", "Research и Теханализ", "SRSL",
                    "Session Research LLM (GPU)", "LLM-поиск гипотез (GPU)",
                    "LLM-guided hypothesis search (Anthropic/OpenAI/Ollama) with GPU walk-forward A/B",
                    "Генерация гипотез через LLM (Anthropic/OpenAI/Ollama) с проверкой walk-forward A/B на GPU",
                    "session_research.py search --market ALL --proposer llm --gpu --with-nets", "LLM", false, "torch_gpu"),

                new CommandItem("research", "Research & TA", "Research и Теханализ", "SRAB",
                    "Session Research A/B Check", "A/B проверка кандидата",
                    "Head-to-head out-of-sample A/B verification of saved candidate vs active config",
                    "Прямая out-of-sample A/B проверка сохранённого кандидата против активного конфига",
                    "session_research.py ab --gpu", "EVAL", false, "torch_gpu"),

                new CommandItem("research", "Research & TA", "Research и Теханализ", "SRA",
                    "Adopt Session Research Config", "Принять конфиг Session Research",
                    "Promote statistically verified candidate config into session_split production",
                    "Внедрение подтверждённого A/B-тестом конфига в продакшн session_split",
                    "session_research.py adopt", "PROD", false, "base"),

                new CommandItem("research", "Research & TA", "Research и Теханализ", "SRR",
                    "Revert Session Research Config", "Откатить конфиг Session Research",
                    "Roll back session_split research config to previous snapshot or defaults",
                    "Откат конфигурации session_split к предыдущему снимку или базовым настройкам",
                    "session_research.py revert", "ROLLBACK", false, "base"),

                new CommandItem("research", "Research & TA", "Research и Теханализ", "TA",
                    "TA Daily Scan Runner", "Теханализ: дневной скан (TA Daily)",
                    "Scan price patterns, candle formations, and support/resistance levels with FDR control",
                    "Проверка паттернов, свечей и уровней с математическим контролем ложных открытий (FDR BH)",
                    "ta_scan.py", "TA", false, "base"),

                new CommandItem("research", "TA & Scans", "Теханализ и Сканы", "TAS",
                    "TA Daily Scan Summary", "Теханализ: сводка дневного скана",
                    "Show summary of the latest daily technical analysis scan",
                    "Просмотр сводки последнего дневного скана технического анализа",
                    "ta_scan.py --summary", "TA", false, "base"),

                new CommandItem("research", "TA & Scans", "Теханализ и Сканы", "TAH",
                    "TA Hourly Scan Runner", "Теханализ: часовой скан (TA Hourly)",
                    "Intraday pattern scan across 1-hour bars feeding the Intraday tab",
                    "Внутридневной тест паттернов на 1-часовых свечах для вкладки Intraday",
                    "ta_scan_hourly.py", "TA", false, "base"),

                new CommandItem("research", "TA & Scans", "Теханализ и Сканы", "TAHS",
                    "TA Hourly Scan Summary", "Теханализ: сводка часового скана",
                    "Show summary of the latest 1-hour intraday technical analysis scan",
                    "Просмотр сводки последнего часового скана технического анализа",
                    "ta_scan_hourly.py --summary", "TA", false, "base"),

                // POLICIES & EXECUTION
                new CommandItem("policies", "Trading Policies", "Политики торговли", "TP",
                    "Timing Policy (Stage A)", "Политика тайминга: правила (Stage A)",
                    "Fit signal-filtering timing rules deciding when to enter instead of blindly on every bar",
                    "Обучение правил фильтрации входов: определяют, когда именно входить по сигналу вместо каждого бара",
                    "train_timing.py", "FIT", false, "base"),

                new CommandItem("policies", "Trading Policies", "Политики торговли", "TB",
                    "Timing Q-Model (Stage B)", "Политика тайминга: Q-модель (Stage B)",
                    "Train Fitted-Q RL challenger against adopted timing rules with correlation check",
                    "Обучение RL-челленджера (Fitted Q) против принятых правил тайминга с проверкой корреляции",
                    "train_timing.py --stage b", "GPU", false, "torch_gpu"),

                new CommandItem("policies", "Trading Policies", "Политики торговли", "TO",
                    "Timing Online Tick", "Онлайн-обновление тайминга (Online Tick)",
                    "Online refit of timing Q on newest bars with trust-region anchor to rules",
                    "Дообучение Q-модели на самых свежих барах с контролем доверительного коридора вокруг правил",
                    "train_timing_online.py", "GPU", false, "torch_gpu"),

                new CommandItem("policies", "Trading Policies", "Политики торговли", "TL",
                    "Trade Levels in ATR", "Торговые уровни в ATR (Trade Levels)",
                    "Fit optimal entry zones and dynamic stop-loss multipliers in ATR units",
                    "Подбор оптимальных зон входа и динамических стоп-лоссов в долях ATR по всей истории",
                    "train_levels.py", "FIT", false, "base"),

                new CommandItem("policies", "Trading Policies", "Политики торговли", "SZ",
                    "Position Sizing Policy", "Политика сайзинга (Position Sizing)",
                    "Fit position sizing rules with exposure matching across asset universe",
                    "Обучение оптимального размера позиции с выравниванием совокупной экспозиции",
                    "train_sizing.py", "FIT", false, "base"),

                new CommandItem("policies", "Trading Policies", "Политики торговли", "DR",
                    "Direction Rule Policy", "Правило направления (Direction Rule)",
                    "Evaluate whether to follow ensemble direction based on live outcome track record",
                    "Оценка доверия к направлению сигнала на базе реальных живых исходов торговли",
                    "train_direction.py", "FIT", false, "base"),

                new CommandItem("policies", "Trading Policies", "Политики торговли", "RC",
                    "Recalibrate Probabilities", "Рекалибровка вероятностей (Recalibrate)",
                    "Refit global live-calibration layer from verified forward prediction outcomes",
                    "Переобучение глобального слоя живой калибровки вероятностей по подтвержденным исходам",
                    "recalibrate_live.py", "CALIB", false, "base"),

                new CommandItem("policies", "Trading Policies", "Политики торговли", "OS",
                    "Out-of-Sample Policy Test", "Проверка на независимых активах (OOS)",
                    "Replicate fitted policies on assets never scored by the gate for true independent evidence",
                    "Репликация правил на активах, которые гейт никогда не видел при первичном обучении",
                    "policy_status.py --unseen", "AUDIT", false, "base"),

                new CommandItem("policies", "Trading Policies", "Политики торговли", "PS",
                    "Policy Status Dashboard", "Дашборд статуса политик",
                    "Reconcile net realized contribution of every active policy layer against live production signals",
                    "Сверка реального вклада каждого уровня политик в итоговую прибыль живых сигналов",
                    "policy_status.py", "REPORT", false, "base"),

                new CommandItem("policies", "Trading Policies", "Политики торговли", "TR",
                    "Timing Replay Evaluation", "Реплей решений тайминга",
                    "Bar-by-bar evaluation of whether each historical timing decision paid off",
                    "Побарный аудит правильности каждого принятого решения о входе или пропуске сделки",
                    "train_timing.py --replay", "AUDIT", false, "base"),

                // SERVICES & UTILITIES
                new CommandItem("services", "Services & Database", "Сервисы и База", "7",
                    "Telegram Signal Bot", "Телеграм-бот сигналов",
                    "Real-time background Telegram bot delivering trade signals, price levels and alerts",
                    "Фоновый бот для доставки свежих сигналов, уровней цен и алертов в ваш Telegram-канал",
                    "alert_bot.py", "SERVICE", true, "base"),

                new CommandItem("services", "Services & Database", "Сервисы и База", "8",
                    "Task Scheduler Daemon", "Планировщик задач (Scheduler)",
                    "Automated background scheduler running data updates and model runs on schedule",
                    "Фоновый демон для автоматического запуска регулярных задач по расписанию",
                    "scheduler.py", "SERVICE", true, "base"),

                new CommandItem("services", "Services & Database", "Сервисы и База", "9",
                    "Database Audit", "Аудит базы данных (DB Audit)",
                    "Read-only diagnostic audit of SQLite market.db for column, index and table integrity",
                    "Безопасная диагностика SQLite-базы market.db: проверка колонок, индексов и структуры таблиц",
                    "db_check.py", "CHECK", false, "base"),

                new CommandItem("services", "Services & Database", "Сервисы и База", "F",
                    "Database Defect Repair", "Исправление дефектов базы (DB Fix)",
                    "Interactive repair utility for 4 known market.db data anomalies (merged bars, weekly dupes)",
                    "Инструмент устранения 4 известных аномалий котировок (склеенные бары, недельные дубли и т.д.)",
                    "db_check.py --fix", "HEAL", false, "base"),

                new CommandItem("services", "Services & Database", "Сервисы и База", "B",
                    "Database Backup Snapshot", "Резервная копия базы (DB Backup)",
                    "Create instant timestamped backup copy of market.db aside from production",
                    "Создание моментальной резервной копии market.db в архивный файл с меткой времени",
                    "db_backup.py", "BACKUP", false, "base"),

                new CommandItem("services", "Services & Database", "Сервисы и База", "I",
                    "Install / Repair Dependencies", "Проверка и установка библиотек",
                    "Verify and install exact package dependencies from requirements.txt without caching",
                    "Проверка и установка точных версий зависимостей из requirements.txt без использования кэша",
                    "-m pip install -r requirements.txt --no-cache-dir", "SETUP", false, "base")
            };
        }

        public static string ResolvePython(string envType)
        {
            string overridePy = Environment.GetEnvironmentVariable("ATRATUS_PYTHON");
            if (!string.IsNullOrEmpty(overridePy) && File.Exists(overridePy))
            {
                return overridePy;
            }

            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            if (envType == "torch_gpu")
            {
                string localGpuVenv = Path.Combine(baseDir, @".venv_gpu\Scripts\python.exe");
                if (File.Exists(localGpuVenv)) return localGpuVenv;
            }
            string localVenv = Path.Combine(baseDir, @".venv\Scripts\python.exe");
            if (File.Exists(localVenv)) return localVenv;

            string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

            if (envType == "torch_gpu")
            {
                string[] torchCandidates = new string[]
                {
                    Path.Combine(userProfile, @"anaconda3\envs\torch_gpu\python.exe"),
                    Path.Combine(userProfile, @"miniconda3\envs\torch_gpu\python.exe"),
                    @"C:\ProgramData\anaconda3\envs\torch_gpu\python.exe"
                };
                foreach (string p in torchCandidates)
                {
                    if (File.Exists(p)) return p;
                }
            }

            string[] baseCandidates = new string[]
            {
                Path.Combine(userProfile, @"anaconda3\python.exe"),
                Path.Combine(userProfile, @"miniconda3\python.exe"),
                @"C:\ProgramData\anaconda3\python.exe"
            };
            foreach (string p in baseCandidates)
            {
                if (File.Exists(p)) return p;
            }

            return "python";
        }
    }
}
