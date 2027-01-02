using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;

namespace Atratus.Launcher
{
    public enum OptionKind
    {
        Choice,
        Text,
        Bool,
        ModelPicker
    }

    public class OptionChoice
    {
        public string Value { get; set; }
        public string LabelEn { get; set; }
        public string LabelRu { get; set; }

        public string Label
        {
            get { return Loc.CurrentLanguage == AppLanguage.RU ? LabelRu : LabelEn; }
        }

        public OptionChoice(string value, string labelEn, string labelRu)
        {
            Value = value;
            LabelEn = labelEn;
            LabelRu = labelRu;
        }

        public override string ToString()
        {
            return Label;
        }
    }

    public class CommandOption
    {
        public string Key { get; set; }
        public string LabelEn { get; set; }
        public string LabelRu { get; set; }
        public string HintEn { get; set; }
        public string HintRu { get; set; }
        public OptionKind Kind { get; set; }
        public string DefaultValue { get; set; }
        public List<OptionChoice> Choices { get; set; }
        public string ProviderOptionKey { get; set; }
        public string VisibleWhenKey { get; set; }
        public string[] VisibleWhenValues { get; set; }

        public string Label
        {
            get { return Loc.CurrentLanguage == AppLanguage.RU ? LabelRu : LabelEn; }
        }

        public string Hint
        {
            get { return Loc.CurrentLanguage == AppLanguage.RU ? HintRu : HintEn; }
        }

        public CommandOption(string key, string labelEn, string labelRu, OptionKind kind, string defaultValue,
            string hintEn = "", string hintRu = "")
        {
            Key = key;
            LabelEn = labelEn;
            LabelRu = labelRu;
            Kind = kind;
            DefaultValue = defaultValue ?? "";
            HintEn = hintEn ?? "";
            HintRu = hintRu ?? "";
            Choices = new List<OptionChoice>();
        }

        public bool IsVisibleFor(Dictionary<string, string> values)
        {
            if (string.IsNullOrEmpty(VisibleWhenKey) || VisibleWhenValues == null || VisibleWhenValues.Length == 0)
                return true;

            string cur;
            if (!values.TryGetValue(VisibleWhenKey, out cur) || cur == null) cur = "";
            foreach (string v in VisibleWhenValues)
            {
                if (cur.Equals(v, StringComparison.OrdinalIgnoreCase))
                    return true;
            }
            return false;
        }
    }

    public class LaunchSpec
    {
        public string Arguments { get; set; }
        public string Env { get; set; }
        public Dictionary<string, string> EnvVars { get; set; }

        public LaunchSpec(string arguments, string env)
        {
            Arguments = arguments;
            Env = env;
            EnvVars = new Dictionary<string, string>();
        }
    }

    public static class CommandOptionsRegistry
    {
        private static readonly HashSet<string> ConfigurableIds = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "SETUP", "TRAIN", "3", "4", "RL", "LIVE", "AL",
            "HY", "VR", "SS", "PF", "W5",
            "ANR", "ANA", "ANI", "ANM", "ANH", "ANS", "ANSK",
            "TA",
            "TP", "TB", "TL", "SZ", "DR", "PS", "TR",
            "F"
        };

        public static bool HasOptions(string commandId)
        {
            return !string.IsNullOrEmpty(commandId) && ConfigurableIds.Contains(commandId);
        }

        private static List<OptionChoice> ProviderChoices(bool includeDefault, bool includeNone)
        {
            List<OptionChoice> list = new List<OptionChoice>();
            if (includeDefault)
                list.Add(new OptionChoice("", "Default (from [ANM] Models)", "По умолчанию (из [ANM] Модели)"));
            if (includeNone)
                list.Add(new OptionChoice("none", "None (disable fallback)", "Нет (отключить фолбэк)"));
            list.Add(new OptionChoice("ollama", "ollama (local model on this PC)", "ollama (локальная модель на этом ПК)"));
            list.Add(new OptionChoice("ollama-cloud", "ollama-cloud (Ollama Cloud)", "ollama-cloud (облако Ollama Cloud)"));
            list.Add(new OptionChoice("claude-code", "claude-code (subscription, no API bill)", "claude-code (подписка, без счёта API)"));
            list.Add(new OptionChoice("anthropic", "anthropic (paid API)", "anthropic (платный API)"));
            list.Add(new OptionChoice("openai", "openai (paid API)", "openai (платный API)"));
            return list;
        }

        private static List<OptionChoice> ModeChoices(bool includeDefault)
        {
            List<OptionChoice> list = new List<OptionChoice>();
            if (includeDefault)
                list.Add(new OptionChoice("", "Default (from [ANM])", "По умолчанию (из [ANM])"));
            list.Add(new OptionChoice("solo", "solo (one analyst)", "solo (один аналитик)"));
            list.Add(new OptionChoice("team", "team (4 specialists + lead)", "team (4 специалиста + лид)"));
            return list;
        }

        private static List<OptionChoice> DepthChoices()
        {
            return new List<OptionChoice>
            {
                new OptionChoice("", "Default (full for named / brief for sweep)", "По умолчанию (full для списка / brief для всех)"),
                new OptionChoice("brief", "brief (fast, compact)", "brief (быстрый, краткий)"),
                new OptionChoice("full", "full (standard dossier)", "full (полный разбор)"),
                new OptionChoice("deep", "deep (full + critic pass)", "deep (полный + критик)")
            };
        }

        private static List<OptionChoice> SkillChoices(bool includeAuto)
        {
            List<OptionChoice> list = new List<OptionChoice>();
            if (includeAuto)
            {
                list.Add(new OptionChoice("", "Auto (by market & triggers)", "Авто (по рынку и триггерам)"));
            }

            List<string> found = new List<string>();
            try
            {
                string baseDir = AppDomain.CurrentDomain.BaseDirectory;
                string skillsDir = Path.Combine(baseDir, "analyst_skills");
                if (!Directory.Exists(skillsDir))
                {
                    string parentDir = Directory.GetParent(baseDir.TrimEnd('\\', '/')) != null
                        ? Directory.GetParent(baseDir.TrimEnd('\\', '/')).FullName
                        : baseDir;
                    string alt = Path.Combine(parentDir, "analyst_skills");
                    if (Directory.Exists(alt)) skillsDir = alt;
                }
                if (Directory.Exists(skillsDir))
                {
                    string[] dirs = Directory.GetDirectories(skillsDir);
                    Array.Sort(dirs, StringComparer.OrdinalIgnoreCase);
                    foreach (string d in dirs)
                    {
                        if (File.Exists(Path.Combine(d, "SKILL.md")))
                        {
                            found.Add(Path.GetFileName(d));
                        }
                    }
                }
            }
            catch { }

            if (found.Count == 0)
            {
                found.AddRange(new string[] { "moex-equities", "us-earnings", "crypto-perps", "macro-rate-day", "tail-risk-veto" });
            }

            foreach (string slug in found)
            {
                list.Add(new OptionChoice(slug, slug, slug));
            }
            return list;
        }

        private static List<OptionChoice> RoleChoices()
        {
            return new List<OptionChoice>
            {
                new OptionChoice("solo", "solo (single analyst)", "solo (одиночный аналитик)"),
                new OptionChoice("lead", "lead (team chair)", "lead (лид команды)"),
                new OptionChoice("macro", "macro (macro specialist)", "macro (макро-специалист)"),
                new OptionChoice("fundamental", "fundamental (fundamental specialist)", "fundamental (фундаментал)"),
                new OptionChoice("technical", "technical (technical specialist)", "technical (теханализ)"),
                new OptionChoice("news", "news (news specialist)", "news (новости)"),
                new OptionChoice("critic", "critic (deep critic pass)", "critic (критик)"),
                new OptionChoice("scout", "scout (auto asset picker)", "scout (скаут активов)"),
                new OptionChoice("memory", "memory (lesson writer)", "memory (память и уроки)"),
                new OptionChoice("hunter", "hunter (source hunter)", "hunter (поиск источников)")
            };
        }

        public static List<CommandOption> GetOptions(string commandId)
        {
            string id = (commandId ?? "").ToUpperInvariant();
            List<CommandOption> opts = new List<CommandOption>();

            if (id == "SETUP")
            {
                CommandOption prof = new CommandOption("profile", "Setup Profile", "Профиль настройки", OptionKind.Choice, "lite",
                    "Lite (~15-20 min): daily Radar & Levels; Full: all models + 1H RL; Live: 1m/1s monitor only",
                    "Lite (~15-20 мин): радар и уровни; Full: все модели + 1H RL; Live: только 1m/1s монитор");
                prof.Choices.Add(new OptionChoice("lite", "Quick Start (Lite, ~15-20 min)", "Быстрый старт (Lite, ~15-20 мин)"));
                prof.Choices.Add(new OptionChoice("full", "Full Setup (All Models + 1H RL)", "Полная установка (все модели + 1H RL)"));
                prof.Choices.Add(new OptionChoice("live", "Live Intraday RL Only (~5 min)", "Только Live RL (1m/1s интрадей, ~5 мин)"));
                opts.Add(prof);

                opts.Add(new CommandOption("check_only", "Readiness check only (--check)", "Только проверка готовности (--check)",
                    OptionKind.Bool, "false",
                    "Inspect Python, GPU, disk space, databases and trained models without modifying anything",
                    "Проверить Python, GPU, диск, базы данных и обученные модели без запуска обучения"));

                opts.Add(new CommandOption("force", "Re-run completed steps (--force)", "Перезапустить готовые шаги (--force)",
                    OptionKind.Bool, "false",
                    "Force re-downloading / retraining even if artifacts already exist",
                    "Принудительно переобучить и пересчитать уже готовые этапы"));
            }
            else if (id == "TRAIN")
            {
                CommandOption scope = new CommandOption("scope", "Training / Retraining Scope", "Режим обучения / переобучения", OptionKind.Choice, "new",
                    "Note: Both initial training and subsequent retraining take significant time (GPU is faster than CPU). Choose New/Per-Asset/Market for fast updates.",
                    "Важно: и первичное, и повторное обучение занимают время (GPU быстрее CPU). Для быстрого обновления выберите «Новые», «Поактивно» или «Один рынок».");
                scope.Choices = new List<OptionChoice>
                {
                    new OptionChoice("new", "Only New Assets (fast incremental)", "Только новые активы (быстро)"),
                    new OptionChoice("assets", "Per-Asset (selected tickers)", "Поактивно (указать тикеры)"),
                    new OptionChoice("market", "Single Market (Session Split + Timing)", "Один рынок (Session Split + Timing)"),
                    new OptionChoice("core", "Core Retrain (setup_wizard lite --force)", "Базовое переобучение (lite --force)"),
                    new OptionChoice("full", "Full Retrain (all models + 1H RL, slow)", "Полное переобучение (все модели + 1H RL, долго)"),
                    new OptionChoice("status", "Check Coverage & ETA (--status)", "Проверить покрытие БД и оценку времени")
                };
                opts.Add(scope);

                CommandOption trAssets = new CommandOption("assets", "Asset Tickers (comma-separated)", "Тикеры активов (через запятую)", OptionKind.Text, "SBER,NVDA,BTC",
                    "e.g. SBER,GMKN,DOMRF,NVDA,BTC",
                    "напр. SBER,GMKN,DOMRF,NVDA,BTC");
                trAssets.VisibleWhenKey = "scope";
                trAssets.VisibleWhenValues = new string[] { "assets" };
                opts.Add(trAssets);

                CommandOption trMkt = new CommandOption("market", "Market", "Рынок", OptionKind.Choice, "RUS");
                trMkt.Choices = new List<OptionChoice>
                {
                    new OptionChoice("RUS", "RUS (MOEX equities, FORTS, OFZ)", "RUS (MOEX акции, FORTS, ОФЗ)"),
                    new OptionChoice("US", "US equities & ADRs", "US (акции США и ADR)"),
                    new OptionChoice("EU", "EU equities", "EU (Европа)"),
                    new OptionChoice("CRYPTO", "CRYPTO", "CRYPTO (криптовалюты)"),
                    new OptionChoice("COMMOD", "COMMOD (commodities)", "COMMOD (сырьё)"),
                    new OptionChoice("FOREX", "FOREX", "FOREX (валюты)"),
                    new OptionChoice("INDICES", "INDICES", "INDICES (индексы)"),
                    new OptionChoice("ETFS", "ETFS", "ETFS (биржевые фонды)")
                };
                trMkt.VisibleWhenKey = "scope";
                trMkt.VisibleWhenValues = new string[] { "market" };
                opts.Add(trMkt);
            }
            else if (id == "ANR")
            {
                opts.Add(new CommandOption("assets", "Assets (comma-separated)", "Активы (через запятую)", OptionKind.Text, "",
                    "Blank = watchlist + earnings today (e.g. SBER,NVDA,BTC)",
                    "Пусто = вотчлист + отчёты сегодня (напр. SBER,NVDA,BTC)"));

                CommandOption prov = new CommandOption("provider", "LLM Provider", "Провайдер LLM", OptionKind.Choice, "",
                    "Choose model provider or leave default from [ANM]",
                    "Выберите провайдера модели или оставьте по умолчанию из [ANM]");
                prov.Choices = ProviderChoices(true, false);
                opts.Add(prov);

                CommandOption model = new CommandOption("model", "Model ID", "Модель (ID)", OptionKind.ModelPicker, "",
                    "Pick from list or type exact model ID (blank = provider default)",
                    "Выберите из списка или введите точный ID модели (пусто = по умолчанию)");
                model.ProviderOptionKey = "provider";
                model.VisibleWhenKey = "provider";
                model.VisibleWhenValues = new string[] { "ollama", "ollama-cloud", "claude-code", "anthropic", "openai" };
                opts.Add(model);

                opts.Add(new CommandOption("horizons", "Horizons (trading days)", "Горизонты (торговых дней)", OptionKind.Text, "1",
                    "e.g. 1 or 1,5,20 (1=next close, 5=week, 20=month)",
                    "напр. 1 или 1,5,20 (1=след. день, 5=неделя, 20=месяц)"));

                CommandOption mode = new CommandOption("mode", "Analysis Mode", "Режим анализа", OptionKind.Choice, "");
                mode.Choices = ModeChoices(true);
                opts.Add(mode);

                CommandOption depth = new CommandOption("depth", "Depth", "Глубина анализа", OptionKind.Choice, "");
                depth.Choices = DepthChoices();
                opts.Add(depth);

                CommandOption sk = new CommandOption("skill", "Domain Skill (Playbook)", "Скилл / Playbook", OptionKind.Choice, "",
                    "Auto selects up to 2 matching playbooks by market & triggers, or force a specific skill",
                    "Авто подбирает до 2 скиллов по рынку и триггерам, либо можно выбрать конкретный скилл");
                sk.Choices = SkillChoices(true);
                opts.Add(sk);

                opts.Add(new CommandOption("revise", "Replace held long calls (--revise)", "Пересмотреть удержанные прогнозы (--revise)",
                    OptionKind.Bool, "false"));
            }
            else if (id == "ANA")
            {
                opts.Add(new CommandOption("max_assets", "Max Assets", "Макс. активов", OptionKind.Text, "5",
                    "How many assets the scout picks (default 5)",
                    "Сколько активов отберёт скаут (по умолчанию 5)"));

                CommandOption prov = new CommandOption("provider", "LLM Provider", "Провайдер LLM", OptionKind.Choice, "");
                prov.Choices = ProviderChoices(true, false);
                opts.Add(prov);

                CommandOption model = new CommandOption("model", "Model ID", "Модель (ID)", OptionKind.ModelPicker, "");
                model.ProviderOptionKey = "provider";
                model.VisibleWhenKey = "provider";
                model.VisibleWhenValues = new string[] { "ollama", "ollama-cloud", "claude-code", "anthropic", "openai" };
                opts.Add(model);

                CommandOption mode = new CommandOption("mode", "Analysis Mode", "Режим анализа", OptionKind.Choice, "");
                mode.Choices = ModeChoices(true);
                opts.Add(mode);

                CommandOption depth = new CommandOption("depth", "Depth", "Глубина анализа", OptionKind.Choice, "");
                depth.Choices = DepthChoices();
                opts.Add(depth);
            }
            else if (id == "ANI")
            {
                CommandOption act = new CommandOption("action", "Intraday Action", "Действие (Интрадей)", OptionKind.Choice, "run");
                act.Choices = new List<OptionChoice>
                {
                    new OptionChoice("run", "Run next session judgment", "Запустить прогноз на следующую сессию"),
                    new OptionChoice("score", "Score finished sessions", "Оценить точность завершённых сессий"),
                    new OptionChoice("history", "Backtest past sessions (--back)", "Исторический прогон прошлых сессий (--back)")
                };
                opts.Add(act);

                CommandOption assets = new CommandOption("assets", "Assets (comma-separated)", "Активы (через запятую)", OptionKind.Text, "",
                    "Blank = default intraday panel", "Пусто = стандартная интрадей-панель");
                assets.VisibleWhenKey = "action";
                assets.VisibleWhenValues = new string[] { "run", "history" };
                opts.Add(assets);

                CommandOption prov = new CommandOption("provider", "LLM Provider", "Провайдер LLM", OptionKind.Choice, "");
                prov.Choices = ProviderChoices(true, false);
                prov.VisibleWhenKey = "action";
                prov.VisibleWhenValues = new string[] { "run", "history" };
                opts.Add(prov);

                CommandOption model = new CommandOption("model", "Model ID", "Модель (ID)", OptionKind.ModelPicker, "");
                model.ProviderOptionKey = "provider";
                model.VisibleWhenKey = "provider";
                model.VisibleWhenValues = new string[] { "ollama", "ollama-cloud", "claude-code", "anthropic", "openai" };
                opts.Add(model);

                CommandOption backN = new CommandOption("back_n", "Past sessions (--back)", "Прошлых сессий (--back)", OptionKind.Text, "65");
                backN.VisibleWhenKey = "action";
                backN.VisibleWhenValues = new string[] { "history" };
                opts.Add(backN);

                CommandOption rewindFrom = new CommandOption("rewind_from", "Judge dates from (YYYY-MM-DD)", "Оценивать даты с (ГГГГ-ММ-ДД)", OptionKind.Text, "2026-07-01");
                rewindFrom.VisibleWhenKey = "action";
                rewindFrom.VisibleWhenValues = new string[] { "history" };
                opts.Add(rewindFrom);
            }
            else if (id == "ANM")
            {
                CommandOption act = new CommandOption("action", "Configuration Action", "Действие настройки", OptionKind.Choice, "show");
                act.Choices = new List<OptionChoice>
                {
                    new OptionChoice("show", "Show current models & settings", "Показать текущие модели и настройки"),
                    new OptionChoice("set_default", "Set default model (all roles)", "Задать модель по умолчанию (для всех ролей)"),
                    new OptionChoice("set_role", "Set model for a specific role", "Задать модель для конкретной роли"),
                    new OptionChoice("unset_role", "Reset role back to default", "Сбросить роль к модели по умолчанию"),
                    new OptionChoice("ping", "Ping all configured models", "Проверить доступность всех моделей (Ping)"),
                    new OptionChoice("set_mode", "Set default mode (solo / team)", "Задать режим по умолчанию (solo / team)"),
                    new OptionChoice("set_auto_max", "Set auto-run asset count", "Задать кол-во активов для Auto-режима"),
                    new OptionChoice("set_web_calls", "Set web calls per judgment", "Задать лимит веб-поисков на прогноз"),
                    new OptionChoice("set_max_hours", "Set max hours warning", "Задать порог предупреждения по часам"),
                    new OptionChoice("set_hold", "Toggle hold long-horizon calls", "Удерживать длинные прогнозы до исхода (on/off)"),
                    new OptionChoice("set_autoloop", "Toggle auto analyst in loop cycle", "Запуск Auto-аналитика в цикле LC (on/off)"),
                    new OptionChoice("set_fallback", "Set fallback model", "Задать резервную модель (Fallback)"),
                    new OptionChoice("local_show", "Show local Ollama GPU/RAM settings", "Показать локальные настройки Ollama (GPU/RAM)")
                };
                opts.Add(act);

                CommandOption role = new CommandOption("role", "Analyst Role", "Роль аналитика", OptionKind.Choice, "solo");
                role.Choices = RoleChoices();
                role.VisibleWhenKey = "action";
                role.VisibleWhenValues = new string[] { "set_role", "unset_role" };
                opts.Add(role);

                CommandOption prov = new CommandOption("provider", "LLM Provider", "Провайдер LLM", OptionKind.Choice, "ollama");
                prov.Choices = ProviderChoices(false, true);
                prov.VisibleWhenKey = "action";
                prov.VisibleWhenValues = new string[] { "set_default", "set_role", "set_fallback" };
                opts.Add(prov);

                CommandOption model = new CommandOption("model", "Model ID", "Модель (ID)", OptionKind.ModelPicker, "");
                model.ProviderOptionKey = "provider";
                model.VisibleWhenKey = "action";
                model.VisibleWhenValues = new string[] { "set_default", "set_role", "set_fallback" };
                opts.Add(model);

                CommandOption modeVal = new CommandOption("mode_val", "Default Mode", "Режим по умолчанию", OptionKind.Choice, "team");
                modeVal.Choices = ModeChoices(false);
                modeVal.VisibleWhenKey = "action";
                modeVal.VisibleWhenValues = new string[] { "set_mode" };
                opts.Add(modeVal);

                CommandOption numVal = new CommandOption("num_val", "Value", "Значение", OptionKind.Text, "5",
                    "Number (e.g. 5 for auto size, 6 for web calls, 8 for hours)",
                    "Число (напр. 5 для активов, 6 для веб-поисков, 8 для часов)");
                numVal.VisibleWhenKey = "action";
                numVal.VisibleWhenValues = new string[] { "set_auto_max", "set_web_calls", "set_max_hours" };
                opts.Add(numVal);

                CommandOption boolVal = new CommandOption("bool_val", "Enable (ON)", "Включить (ON)", OptionKind.Bool, "false");
                boolVal.VisibleWhenKey = "action";
                boolVal.VisibleWhenValues = new string[] { "set_hold", "set_autoloop" };
                opts.Add(boolVal);
            }
            else if (id == "ANH")
            {
                CommandOption mkt = new CommandOption("market", "Target Market", "Целевой рынок", OptionKind.Choice, "all");
                mkt.Choices = new List<OptionChoice>
                {
                    new OptionChoice("all", "all markets", "Все рынки (all)"),
                    new OptionChoice("us", "US equities", "США (us)"),
                    new OptionChoice("ru", "MOEX / Russia", "Россия / MOEX (ru)"),
                    new OptionChoice("eu", "Europe", "Европа (eu)"),
                    new OptionChoice("crypto", "Crypto", "Криптовалюты (crypto)"),
                    new OptionChoice("commodity", "Commodities", "Сырьё (commodity)"),
                    new OptionChoice("fx", "Forex", "Валюты (fx)"),
                    new OptionChoice("macro", "Macro", "Макроэкономика (macro)")
                };
                opts.Add(mkt);
            }
            else if (id == "ANS")
            {
                CommandOption act = new CommandOption("action", "Sources Action", "Действие с реестром", OptionKind.Choice, "list");
                act.Choices = new List<OptionChoice>
                {
                    new OptionChoice("list", "List registered sources", "Показать список источников"),
                    new OptionChoice("recheck", "Re-check all sources", "Перепроверить все источники (--recheck)"),
                    new OptionChoice("off", "Switch a source OFF", "Отключить источник (--off)"),
                    new OptionChoice("on", "Switch a source ON", "Включить источник (--on)")
                };
                opts.Add(act);

                CommandOption sname = new CommandOption("source_name", "Source Name", "Имя источника", OptionKind.Text, "");
                sname.VisibleWhenKey = "action";
                sname.VisibleWhenValues = new string[] { "off", "on" };
                opts.Add(sname);
            }
            else if (id == "ANSK")
            {
                CommandOption act = new CommandOption("action", "Skills Action", "Действие со скиллами", OptionKind.Choice, "list");
                act.Choices = new List<OptionChoice>
                {
                    new OptionChoice("list", "List installed skills", "Показать установленные скиллы"),
                    new OptionChoice("enable", "Enable a skill (--enable)", "Включить скилл (--enable)"),
                    new OptionChoice("disable", "Disable a skill (--disable)", "Отключить скилл (--disable)")
                };
                opts.Add(act);

                CommandOption sname = new CommandOption("skill_name", "Skill", "Скилл", OptionKind.Choice, "");
                sname.Choices = SkillChoices(false);
                sname.VisibleWhenKey = "action";
                sname.VisibleWhenValues = new string[] { "enable", "disable" };
                opts.Add(sname);
            }
            else if (id == "HY")
            {
                CommandOption act = new CommandOption("action", "Hybrid Rank Action", "Действие Hybrid Rank", OptionKind.Choice, "record");
                act.Choices = new List<OptionChoice>
                {
                    new OptionChoice("record", "Log today's ranking (--record)", "Записать сегодняшний рейтинг (--record)"),
                    new OptionChoice("show", "Show forward record (correct / missed)", "Показать живую статистику (correct / missed)"),
                    new OptionChoice("train", "Refit models on GPU (--train, monthly)", "Переобучить модели на GPU (--train, раз в мес.)")
                };
                opts.Add(act);

                CommandOption slots = new CommandOption("net_slots", "GPU Net Slots (GTRADE_HY_NET_SLOTS)", "Сетей одновременно (GPU: 3-6, CPU: 2)", OptionKind.Text, "4");
                slots.VisibleWhenKey = "action";
                slots.VisibleWhenValues = new string[] { "train" };
                opts.Add(slots);

                CommandOption readers = new CommandOption("readers", "Window Reader Processes (GTRADE_HY_READERS)", "Процессов нарезки окон (пусто = авто)", OptionKind.Text, "");
                readers.VisibleWhenKey = "action";
                readers.VisibleWhenValues = new string[] { "train" };
                opts.Add(readers);
            }
            else if (id == "VR")
            {
                CommandOption act = new CommandOption("action", "Volatility Regime Action", "Действие Vol Regime", OptionKind.Choice, "record");
                act.Choices = new List<OptionChoice>
                {
                    new OptionChoice("record", "Log today's probabilities (--record)", "Записать сегодняшние вероятности (--record)"),
                    new OptionChoice("show", "Show forward record", "Показать живую статистику отработки"),
                    new OptionChoice("train", "Refit models (--train)", "Переобучить модели (--train)")
                };
                opts.Add(act);
            }
            else if (id == "SS")
            {
                CommandOption act = new CommandOption("action", "Session Split Action", "Действие Session Split", OptionKind.Choice, "record");
                act.Choices = new List<OptionChoice>
                {
                    new OptionChoice("record", "Log today's calls (--record)", "Записать сегодняшние сигналы (--record)"),
                    new OptionChoice("show", "Show forward record per market", "Показать точность по рынкам и сессиям"),
                    new OptionChoice("train", "Refit models on GPU (--train, monthly)", "Переобучить модели на GPU (--train, раз в мес.)")
                };
                opts.Add(act);

                CommandOption ssMkt = new CommandOption("market", "Markets filter (blank = all 8)", "Фильтр рынков (пусто = все 8)", OptionKind.Text, "",
                    "e.g. RUS or US,CRYPTO (leave blank for all)",
                    "напр. RUS или US,CRYPTO (пусто = все рынки)");
                ssMkt.VisibleWhenKey = "action";
                ssMkt.VisibleWhenValues = new string[] { "train" };
                opts.Add(ssMkt);
            }
            else if (id == "RL")
            {
                CommandOption algo = new CommandOption("algo", "RL Component", "Компонент Universal RL", OptionKind.Choice, "all");
                algo.Choices = new List<OptionChoice>
                {
                    new OptionChoice("all", "Train ALL 3 RL models (DPG + IQL + Intraday Snell)", "Обучить ВСЕ 3 модели RL (DPG + IQL + Intraday Snell)"),
                    new OptionChoice("intraday", "Train 1H Intraday Snell Stopping only", "Обучить только 1H Intraday Snell Stopping"),
                    new OptionChoice("dpg", "Train Shreve-Soner DPG only", "Обучить только Shreve-Soner DPG"),
                    new OptionChoice("iql", "Train Double-IQL only", "Обучить только Double-IQL"),
                    new OptionChoice("status", "Checkpoints & OOS Status (--status)", "Проверить статус и метрики (--status)")
                };
                opts.Add(algo);
            }
            else if (id == "LIVE")
            {
                CommandOption act = new CommandOption("mode", "Live Mode", "Режим Live-монитора", OptionKind.Choice, "monitor");
                act.Choices = new List<OptionChoice>
                {
                    new OptionChoice("monitor", "Continuous Live Monitor (--monitor)", "Живой монитор в реальном времени (--monitor)"),
                    new OptionChoice("once", "Single Live Snapshot (--once)", "Разовый снимок активных сигналов (--once)"),
                    new OptionChoice("topup", "Top-up 1m / 1s Bars into intraday.db (--top-up)", "Дозагрузка 1m / 1s баров в intraday.db (--top-up)"),
                    new OptionChoice("reconcile", "Reconcile & Update Online RL (--learn)", "Сверка исходов и дообучение Online-RL (--learn)")
                };
                opts.Add(act);

                CommandOption mkt = new CommandOption("market", "Market Filter", "Фильтр рынка", OptionKind.Choice, "ALL");
                mkt.Choices = new List<OptionChoice>
                {
                    new OptionChoice("ALL", "ALL active signals", "Все активные сигналы (ALL)"),
                    new OptionChoice("CRYPTO", "CRYPTO (Binance 1s + 1m + book)", "Криптовалюты (Binance 1s + 1m)"),
                    new OptionChoice("RUS", "RUS (MOEX live ticks + 1m)", "Россия (MOEX живые тики + 1m)"),
                    new OptionChoice("US", "US equities & ETFs (1m + pre/post)", "США и ETF (1m + пре/постмаркет)"),
                    new OptionChoice("FOREX", "FOREX (1m)", "Валюты (FOREX 1m)"),
                    new OptionChoice("COMMOD", "COMMODITIES (1m)", "Сырьё (COMMOD 1m)"),
                    new OptionChoice("EU", "EU equities (1m)", "Европа (EU 1m)")
                };
                opts.Add(mkt);

                opts.Add(new CommandOption("interval", "Refresh Seconds (--interval)", "Период обновления, сек (--interval)", OptionKind.Text, "5"));
                opts.Add(new CommandOption("limit", "Max Watched Assets (--limit)", "Макс. число активов в потоке (--limit)", OptionKind.Text, "180"));

                CommandOption tpLive = new CommandOption("target_precision", "Online RL Target Precision", "Целевая точность Online RL", OptionKind.Choice, "85");
                tpLive.Choices = new List<OptionChoice>
                {
                    new OptionChoice("85", "85% (Balanced — default)", "85% (Сбалансированный — по умолчанию)"),
                    new OptionChoice("80", "80% (Active)", "80% (Активный)"),
                    new OptionChoice("75", "75% (High-Frequency)", "75% (Частые сигналы)"),
                    new OptionChoice("90", "90% (Strict)", "90% (Строгий)"),
                    new OptionChoice("95", "95% (Ultra-Strict)", "95% (Ультра-строгий)")
                };
                opts.Add(tpLive);
            }
            else if (id == "AL")
            {
                CommandOption modeAl = new CommandOption("mode", "Live RL Training Mode", "Режим обучения Live RL", OptionKind.Choice, "autolearn");
                modeAl.Choices = new List<OptionChoice>
                {
                    new OptionChoice("autolearn", "24/7 Live RL Auto-Learner (--autolearn)", "24/7 Автообучение Live RL (--autolearn)"),
                    new OptionChoice("bootstrap", "Fast 1m Experience Replay (--bootstrap-rl)", "Ускоренное обучение на 1m истории (--bootstrap-rl)"),
                    new OptionChoice("learn", "One-shot Reconcile & RL Step (--learn)", "Разовая сверка и шаг Online RL (--learn)")
                };
                opts.Add(modeAl);

                CommandOption tpAl = new CommandOption("target_precision", "Target Precision (--target-precision)", "Целевая точность (--target-precision)", OptionKind.Choice, "85");
                tpAl.Choices = new List<OptionChoice>
                {
                    new OptionChoice("85", "85% (Balanced — default)", "85% (Сбалансированный — по умолчанию)"),
                    new OptionChoice("80", "80% (Active)", "80% (Активный)"),
                    new OptionChoice("75", "75% (High-Frequency)", "75% (Частые сигналы)"),
                    new OptionChoice("90", "90% (Strict)", "90% (Строгий)"),
                    new OptionChoice("95", "95% (Ultra-Strict)", "95% (Ультра-строгий)")
                };
                opts.Add(tpAl);

                CommandOption mktAl = new CommandOption("market", "Market Filter", "Фильтр рынка", OptionKind.Choice, "ALL");
                mktAl.Choices = new List<OptionChoice>
                {
                    new OptionChoice("ALL", "All Markets", "Все рынки"),
                    new OptionChoice("CRYPTO", "Crypto (Binance 1m + 1s)", "Крипта (Binance 1m + 1s)"),
                    new OptionChoice("RUS", "MOEX Russia (Real-Time / ISS)", "Мосбиржа MOEX"),
                    new OptionChoice("US", "US Equities", "Акции США"),
                    new OptionChoice("EU", "EU Equities", "Акции Европы"),
                    new OptionChoice("FOREX", "Forex", "Форекс"),
                    new OptionChoice("COMMOD", "Commodities", "Сырье"),
                    new OptionChoice("ETFS", "ETFs", "ETF"),
                    new OptionChoice("INDICES", "Indices", "Индексы")
                };
                opts.Add(mktAl);

                opts.Add(new CommandOption("interval", "Cycle Interval, sec (--interval)", "Интервал цикла, сек (--interval)", OptionKind.Text, "60"));
                opts.Add(new CommandOption("limit", "Max Watched Assets (--limit)", "Макс. число активов (--limit)", OptionKind.Text, "180"));
                opts.Add(new CommandOption("telegram", "Send Live Alerts to Telegram (--telegram)", "Отправлять Live-сигналы в Telegram (--telegram)", OptionKind.Bool, "false"));
            }
            else if (id == "TA")
            {
                CommandOption act = new CommandOption("action", "TA Scan Mode", "Режим теханализа", OptionKind.Choice, "daily");
                act.Choices = new List<OptionChoice>
                {
                    new OptionChoice("daily", "Run Daily TA Scan (ta_scan.py)", "Запустить дневной скан (ta_scan.py)"),
                    new OptionChoice("daily_summary", "Daily TA Summary (--summary)", "Сводка дневного скана (--summary)"),
                    new OptionChoice("hourly", "Run Hourly TA Scan (ta_scan_hourly.py)", "Запустить часовой скан (ta_scan_hourly.py)"),
                    new OptionChoice("hourly_summary", "Hourly TA Summary (--summary)", "Сводка часового скана (--summary)")
                };
                opts.Add(act);

                CommandOption hz = new CommandOption("horizons", "Horizons in bars (GTRADE_TA_HORIZONS)", "Горизонты в барах (GTRADE_TA_HORIZONS)", OptionKind.Text, "1,5,20");
                hz.VisibleWhenKey = "action";
                hz.VisibleWhenValues = new string[] { "daily", "hourly" };
                opts.Add(hz);

                CommandOption alpha = new CommandOption("alpha", "FDR Alpha (GTRADE_TA_ALPHA)", "Уровень FDR BH (GTRADE_TA_ALPHA)", OptionKind.Text, "0.05");
                alpha.VisibleWhenKey = "action";
                alpha.VisibleWhenValues = new string[] { "daily", "hourly" };
                opts.Add(alpha);

                CommandOption jobs = new CommandOption("jobs", "Parallel Processes (GTRADE_TA_JOBS)", "Процессов параллельно (GTRADE_TA_JOBS)", OptionKind.Text, "6");
                jobs.VisibleWhenKey = "action";
                jobs.VisibleWhenValues = new string[] { "daily", "hourly" };
                opts.Add(jobs);

                CommandOption taAssets = new CommandOption("assets", "Assets filter (optional, CSV)", "Фильтр активов (опц., через запятую)", OptionKind.Text, "");
                taAssets.VisibleWhenKey = "action";
                taAssets.VisibleWhenValues = new string[] { "daily", "hourly" };
                opts.Add(taAssets);
            }
            else if (id == "PF")
            {
                opts.Add(new CommandOption("asset", "Asset Ticker (required)", "Тикер актива (обязательно)", OptionKind.Text, "SBER",
                    "e.g. SBER, NVDA, BTC, GOLD", "напр. SBER, NVDA, BTC, GOLD"));
                opts.Add(new CommandOption("windows", "Windows (optional)", "Периоды (опционально)", OptionKind.Text, "",
                    "Blank = all (or e.g. 1M,3M,6M,YTD,1Y,3Y,5Y,MAX)",
                    "Пусто = все (или напр. 1M,3M,6M,YTD,1Y,3Y,5Y,MAX)"));
                opts.Add(new CommandOption("benchmark", "Benchmark (optional)", "Бенчмарк (опционально)", OptionKind.Text, "",
                    "Blank = class index, or 'none'", "Пусто = индекс класса, или 'none'"));
            }
            else if (id == "W5")
            {
                opts.Add(new CommandOption("top", "Top-N Signals (--top, blank if custom assets)", "Топ-N сигналов (--top, пусто для своего списка)", OptionKind.Text, "5",
                    "e.g. 5 or 10 (leave blank to use custom assets below)", "напр. 5 или 10 (оставьте пустым для списка тикеров ниже)"));
                opts.Add(new CommandOption("assets", "Custom Assets (space-separated, optional)", "Свой список активов (через пробел, опц.)", OptionKind.Text, "",
                    "e.g. BTC ETH NVDA SBER", "напр. BTC ETH NVDA SBER"));
                opts.Add(new CommandOption("days", "Trading Days (--days)", "Торговых дней (--days)", OptionKind.Text, "90"));
                opts.Add(new CommandOption("capital", "Capital USD (--capital)", "Капитал USD (--capital)", OptionKind.Text, "10000"));
                CommandOption strat = new CommandOption("strategy", "Sizing Strategy", "Стратегия аллокации", OptionKind.Choice, "equal");
                strat.Choices = new List<OptionChoice>
                {
                    new OptionChoice("equal", "equal (equal weights)", "equal (равные доли)"),
                    new OptionChoice("kelly", "kelly (Kelly sizing)", "kelly (критерий Келли)")
                };
                opts.Add(strat);
            }
            else if (id == "3")
            {
                opts.Add(new CommandOption("jobs", "Parallel Processes (GTRADE_PREDICT_JOBS)", "Параллельных процессов (GTRADE_PREDICT_JOBS)", OptionKind.Text, "",
                    "Blank = auto default", "Пусто = автоматически"));
                opts.Add(new CommandOption("assets", "Assets filter (optional, CSV)", "Фильтр активов (опц., через запятую)", OptionKind.Text, "",
                    "Blank = all assets (e.g. SBER,NVDA,BTC)", "Пусто = все активы (напр. SBER,NVDA,BTC)"));
                opts.Add(new CommandOption("update", "Update market data first (--update)", "Сначала обновить котировки (--update)", OptionKind.Bool, "false"));
            }
            else if (id == "4")
            {
                opts.Add(new CommandOption("assets", "Assets filter (optional, CSV)", "Фильтр активов (опц., через запятую)", OptionKind.Text, "",
                    "Blank = all assets (e.g. SBER,GMKN,NVDA)", "Пусто = все активы"));
                opts.Add(new CommandOption("new_only", "Only missing/new assets (--new-only)", "Только новые активы (--new-only)", OptionKind.Bool, "false"));
                opts.Add(new CommandOption("fast", "Fast mode: skip global macro/repair (--fast)", "Быстрый режим (--fast)", OptionKind.Bool, "false"));
            }
            else if (id == "TP")
            {
                opts.Add(new CommandOption("budget", "Search Iterations", "Итераций поиска", OptionKind.Text, "300"));
                opts.Add(new CommandOption("patience", "Restart Patience (0 = never)", "Терпение до рестарта (0 = без рестарта)", OptionKind.Text, "40"));
            }
            else if (id == "TB")
            {
                opts.Add(new CommandOption("iters", "Q Iterations", "Итераций Q-обучения", OptionKind.Text, "6"));
                opts.Add(new CommandOption("rounds", "Collection Rounds", "Раундов сбора данных", OptionKind.Text, "3"));
            }
            else if (id == "TL" || id == "SZ")
            {
                opts.Add(new CommandOption("budget", "Search Iterations", "Итераций поиска", OptionKind.Text, "300"));
                if (id == "TL")
                {
                    opts.Add(new CommandOption("assets", "Assets filter (optional, CSV)", "Фильтр активов (опц., через запятую)", OptionKind.Text, ""));
                }
            }
            else if (id == "DR")
            {
                opts.Add(new CommandOption("days", "Live Days", "Живых торговых дней", OptionKind.Text, "120"));
            }
            else if (id == "PS")
            {
                opts.Add(new CommandOption("days", "Last N trading days (blank = all)", "Последние N дней (пусто = вся история)", OptionKind.Text, ""));
            }
            else if (id == "TR")
            {
                opts.Add(new CommandOption("assets", "Assets (comma-separated or ALL)", "Активы (через запятую или ALL)", OptionKind.Text, "ALL"));
            }
            else if (id == "F")
            {
                CommandOption mode = new CommandOption("mode", "DB Check Mode", "Режим проверки БД", OptionKind.Choice, "fix");
                mode.Choices = new List<OptionChoice>
                {
                    new OptionChoice("fix", "Auto-repair fixable problems (--fix)", "Авто-исправление проблем (--fix)"),
                    new OptionChoice("scan", "Read-only diagnostic audit", "Только диагностика (без изменений)"),
                    new OptionChoice("stats", "Table statistics only (--stats)", "Только статистика таблиц (--stats)")
                };
                opts.Add(mode);
            }

            return opts;
        }

        private static string Val(Dictionary<string, string> values, string key, string fallback = "")
        {
            string v;
            if (values != null && values.TryGetValue(key, out v) && v != null)
                return v.Trim();
            return fallback;
        }

        private static bool IsTrue(Dictionary<string, string> values, string key)
        {
            string v = Val(values, key, "false");
            return v.Equals("true", StringComparison.OrdinalIgnoreCase) || v == "1" || v.Equals("y", StringComparison.OrdinalIgnoreCase);
        }

        private static string QuoteIfNeeded(string s)
        {
            if (string.IsNullOrEmpty(s)) return "";
            if (s.IndexOf(' ') >= 0 && !(s.StartsWith("\"") && s.EndsWith("\"")))
                return "\"" + s.Replace("\"", "") + "\"";
            return s;
        }

        public static LaunchSpec BuildLaunch(CommandItem item, Dictionary<string, string> values)
        {
            string id = (item.Id ?? "").ToUpperInvariant();
            LaunchSpec spec = new LaunchSpec(item.Command, item.Env);

            if (id == "ANR")
            {
                StringBuilder sb = new StringBuilder("analyst.py run");
                string assets = Val(values, "assets");
                if (!string.IsNullOrEmpty(assets)) sb.Append(" --assets ").Append(QuoteIfNeeded(assets));
                string prov = Val(values, "provider");
                if (!string.IsNullOrEmpty(prov))
                {
                    sb.Append(" --llm ").Append(prov);
                    string model = Val(values, "model");
                    if (!string.IsNullOrEmpty(model)) sb.Append(" --model ").Append(QuoteIfNeeded(model));
                }
                string hz = Val(values, "horizons");
                if (!string.IsNullOrEmpty(hz) && hz != "1") sb.Append(" --horizons ").Append(QuoteIfNeeded(hz));
                string mode = Val(values, "mode");
                if (!string.IsNullOrEmpty(mode)) sb.Append(" --mode ").Append(mode);
                string depth = Val(values, "depth");
                if (!string.IsNullOrEmpty(depth)) sb.Append(" --depth ").Append(depth);
                string sk = Val(values, "skill");
                if (!string.IsNullOrEmpty(sk)) sb.Append(" --skill ").Append(QuoteIfNeeded(sk));
                if (IsTrue(values, "revise")) sb.Append(" --revise");
                spec.Arguments = sb.ToString();
            }
            else if (id == "ANA")
            {
                StringBuilder sb = new StringBuilder("analyst.py auto");
                string maxA = Val(values, "max_assets");
                if (!string.IsNullOrEmpty(maxA)) sb.Append(" --max-assets ").Append(maxA);
                string prov = Val(values, "provider");
                if (!string.IsNullOrEmpty(prov))
                {
                    sb.Append(" --llm ").Append(prov);
                    string model = Val(values, "model");
                    if (!string.IsNullOrEmpty(model)) sb.Append(" --model ").Append(QuoteIfNeeded(model));
                }
                string mode = Val(values, "mode");
                if (!string.IsNullOrEmpty(mode)) sb.Append(" --mode ").Append(mode);
                string depth = Val(values, "depth");
                if (!string.IsNullOrEmpty(depth)) sb.Append(" --depth ").Append(depth);
                spec.Arguments = sb.ToString();
            }
            else if (id == "ANI")
            {
                string act = Val(values, "action", "run");
                if (act == "score")
                {
                    spec.Arguments = "analyst.py intraday-score";
                }
                else
                {
                    StringBuilder sb = new StringBuilder("analyst.py intraday");
                    string assets = Val(values, "assets");
                    if (!string.IsNullOrEmpty(assets)) sb.Append(" --assets ").Append(QuoteIfNeeded(assets));
                    string prov = Val(values, "provider");
                    if (!string.IsNullOrEmpty(prov))
                    {
                        sb.Append(" --llm ").Append(prov);
                        string model = Val(values, "model");
                        if (!string.IsNullOrEmpty(model)) sb.Append(" --model ").Append(QuoteIfNeeded(model));
                    }
                    if (act == "history")
                    {
                        string backN = Val(values, "back_n", "65");
                        if (!string.IsNullOrEmpty(backN)) sb.Append(" --back ").Append(backN);
                        string rf = Val(values, "rewind_from", "2026-07-01");
                        if (!string.IsNullOrEmpty(rf)) spec.EnvVars["GTRADE_ANALYST_REWIND_FROM"] = rf;
                    }
                    spec.Arguments = sb.ToString();
                }
            }
            else if (id == "ANM")
            {
                string act = Val(values, "action", "show");
                string prov = Val(values, "provider");
                string model = Val(values, "model");
                string specStr = string.IsNullOrEmpty(model) ? prov : (prov + ":" + model);

                if (act == "show") spec.Arguments = "analyst.py brains";
                else if (act == "ping") spec.Arguments = "analyst.py brains --ping";
                else if (act == "local_show") spec.Arguments = "-m core.ollama_settings show";
                else if (act == "set_default") spec.Arguments = "analyst.py brains --set \"default=" + specStr + "\"";
                else if (act == "set_role") spec.Arguments = "analyst.py brains --set \"" + Val(values, "role", "solo") + "=" + specStr + "\"";
                else if (act == "unset_role") spec.Arguments = "analyst.py brains --unset " + QuoteIfNeeded(Val(values, "role", "solo"));
                else if (act == "set_mode") spec.Arguments = "analyst.py brains --set \"GTRADE_ANALYST_MODE=" + Val(values, "mode_val", "team") + "\"";
                else if (act == "set_auto_max") spec.Arguments = "analyst.py brains --set \"GTRADE_ANALYST_AUTO_MAX=" + Val(values, "num_val", "5") + "\"";
                else if (act == "set_web_calls") spec.Arguments = "analyst.py brains --set \"GTRADE_ANALYST_WEB_CALLS=" + Val(values, "num_val", "6") + "\"";
                else if (act == "set_max_hours") spec.Arguments = "analyst.py brains --set \"GTRADE_ANALYST_MAX_HOURS=" + Val(values, "num_val", "8") + "\"";
                else if (act == "set_hold") spec.Arguments = "analyst.py brains --set \"GTRADE_ANALYST_HOLD_CALLS=" + (IsTrue(values, "bool_val") ? "1" : "0") + "\"";
                else if (act == "set_autoloop") spec.Arguments = "analyst.py brains --set \"GTRADE_ANALYST_AUTO=" + (IsTrue(values, "bool_val") ? "1" : "0") + "\"";
                else if (act == "set_fallback")
                {
                    string fb = prov == "none" ? "none" : specStr;
                    spec.Arguments = "analyst.py brains --set \"GTRADE_ANALYST_FALLBACK=" + fb + "\"";
                }
            }
            else if (id == "ANH")
            {
                spec.Arguments = "analyst.py hunt --market " + Val(values, "market", "all");
            }
            else if (id == "ANS")
            {
                string act = Val(values, "action", "list");
                string sname = Val(values, "source_name");
                if (act == "recheck") spec.Arguments = "analyst.py sources --recheck";
                else if (act == "off" && !string.IsNullOrEmpty(sname)) spec.Arguments = "analyst.py sources --off " + QuoteIfNeeded(sname);
                else if (act == "on" && !string.IsNullOrEmpty(sname)) spec.Arguments = "analyst.py sources --on " + QuoteIfNeeded(sname);
                else spec.Arguments = "analyst.py sources";
            }
            else if (id == "ANSK")
            {
                string act = Val(values, "action", "list");
                string sname = Val(values, "skill_name");
                if (act == "enable" && !string.IsNullOrEmpty(sname)) spec.Arguments = "analyst.py skills --enable " + QuoteIfNeeded(sname);
                else if (act == "disable" && !string.IsNullOrEmpty(sname)) spec.Arguments = "analyst.py skills --disable " + QuoteIfNeeded(sname);
                else spec.Arguments = "analyst.py skills";
            }
            else if (id == "SETUP")
            {
                string prof = Val(values, "profile", "lite");
                string lang = Loc.CurrentLanguage == AppLanguage.RU ? "ru" : "en";
                StringBuilder sb = new StringBuilder("setup_wizard.py --profile " + prof + " --lang " + lang);
                if (IsTrue(values, "check_only")) sb.Append(" --check");
                if (IsTrue(values, "force")) sb.Append(" --force");
                spec.Arguments = sb.ToString();
                spec.Env = "base";
            }
            else if (id == "TRAIN")
            {
                string sc = Val(values, "scope", "new");
                string langTr = Loc.CurrentLanguage == AppLanguage.RU ? "ru" : "en";
                if (sc == "status")
                {
                    spec.Arguments = "retrain_models.py --status";
                    spec.Env = "base";
                }
                else
                {
                    StringBuilder sbTr = new StringBuilder("retrain_models.py --scope " + sc + " --lang " + langTr);
                    if (sc == "assets")
                    {
                        string trA = Val(values, "assets", "SBER,NVDA,BTC");
                        if (!string.IsNullOrEmpty(trA)) sbTr.Append(" --assets ").Append(QuoteIfNeeded(trA));
                    }
                    else if (sc == "market")
                    {
                        sbTr.Append(" --market ").Append(Val(values, "market", "RUS"));
                    }
                    spec.Arguments = sbTr.ToString();
                    spec.Env = (sc == "new" || sc == "assets") ? "base" : "torch_gpu";
                }
            }
            else if (id == "HY")
            {
                string act = Val(values, "action", "record");
                if (act == "train")
                {
                    spec.Arguments = "-m core.hybrid_rank --train";
                    spec.Env = "torch_gpu";
                    string slots = Val(values, "net_slots");
                    if (!string.IsNullOrEmpty(slots)) spec.EnvVars["GTRADE_HY_NET_SLOTS"] = slots;
                    string readers = Val(values, "readers");
                    if (!string.IsNullOrEmpty(readers)) spec.EnvVars["GTRADE_HY_READERS"] = readers;
                }
                else if (act == "show")
                {
                    spec.Arguments = "-m core.hybrid_rank";
                    spec.Env = "base";
                }
                else
                {
                    spec.Arguments = "-m core.hybrid_rank --record";
                    spec.Env = "base";
                }
            }
            else if (id == "VR")
            {
                string act = Val(values, "action", "record");
                if (act == "train") spec.Arguments = "-m core.vol_regime --train";
                else if (act == "show") spec.Arguments = "-m core.vol_regime";
                else spec.Arguments = "-m core.vol_regime --record";
            }
            else if (id == "SS")
            {
                string act = Val(values, "action", "record");
                if (act == "train")
                {
                    StringBuilder ssSb = new StringBuilder("-m core.session_split --train");
                    string ssMkt = Val(values, "market");
                    if (!string.IsNullOrEmpty(ssMkt)) ssSb.Append(" --market ").Append(QuoteIfNeeded(ssMkt));
                    spec.Arguments = ssSb.ToString();
                    spec.Env = "torch_gpu";
                }
                else if (act == "show")
                {
                    spec.Arguments = "-m core.session_split";
                    spec.Env = "base";
                }
                else
                {
                    spec.Arguments = "-m core.session_split --record";
                    spec.Env = "base";
                }
            }
            else if (id == "RL")
            {
                string algo = Val(values, "algo", "all");
                if (algo == "status")
                {
                    spec.Arguments = "train_rl.py --status";
                    spec.Env = "base";
                }
                else
                {
                    spec.Arguments = "train_rl.py --algo " + algo;
                    spec.Env = "torch_gpu";
                }
            }
            else if (id == "LIVE")
            {
                string mode = Val(values, "mode", "monitor");
                StringBuilder sb = new StringBuilder("live_intraday.py");
                if (mode == "once") sb.Append(" --once");
                else if (mode == "topup") sb.Append(" --top-up");
                else if (mode == "reconcile") sb.Append(" --learn");
                else sb.Append(" --monitor");

                string mkt = Val(values, "market", "ALL");
                if (!string.IsNullOrEmpty(mkt) && mkt != "ALL") sb.Append(" --market ").Append(mkt);
                string iv = Val(values, "interval", "5");
                if (!string.IsNullOrEmpty(iv) && mode == "monitor") sb.Append(" --interval ").Append(iv);
                string lim = Val(values, "limit", "30");
                if (!string.IsNullOrEmpty(lim)) sb.Append(" --limit ").Append(lim);
                string tpLive = Val(values, "target_precision", "90");
                if (!string.IsNullOrEmpty(tpLive)) sb.Append(" --target-precision ").Append(tpLive);
                spec.Arguments = sb.ToString();
            }
            else if (id == "AL")
            {
                string modeAl = Val(values, "mode", "autolearn");
                StringBuilder sb = new StringBuilder("live_intraday.py");
                if (modeAl == "bootstrap") sb.Append(" --bootstrap-rl");
                else if (modeAl == "learn") sb.Append(" --learn");
                else sb.Append(" --autolearn");

                string tpAl = Val(values, "target_precision", "90");
                if (!string.IsNullOrEmpty(tpAl)) sb.Append(" --target-precision ").Append(tpAl);

                string mktAl = Val(values, "market", "ALL");
                if (!string.IsNullOrEmpty(mktAl) && mktAl != "ALL") sb.Append(" --market ").Append(mktAl);

                string ivAl = Val(values, "interval", "60");
                if (!string.IsNullOrEmpty(ivAl) && modeAl == "autolearn") sb.Append(" --interval ").Append(ivAl);

                string limAl = Val(values, "limit", "45");
                if (!string.IsNullOrEmpty(limAl) && modeAl == "autolearn") sb.Append(" --limit ").Append(limAl);

                if (IsTrue(values, "telegram") && modeAl == "autolearn") sb.Append(" --telegram");
                spec.Arguments = sb.ToString();
            }
            else if (id == "TA")
            {
                string act = Val(values, "action", "daily");
                if (act == "daily_summary") spec.Arguments = "ta_scan.py --summary";
                else if (act == "hourly") spec.Arguments = "ta_scan_hourly.py";
                else if (act == "hourly_summary") spec.Arguments = "ta_scan_hourly.py --summary";
                else spec.Arguments = "ta_scan.py";

                if (act == "daily" || act == "hourly")
                {
                    string hz = Val(values, "horizons");
                    if (!string.IsNullOrEmpty(hz)) spec.EnvVars["GTRADE_TA_HORIZONS"] = hz;
                    string alpha = Val(values, "alpha");
                    if (!string.IsNullOrEmpty(alpha)) spec.EnvVars["GTRADE_TA_ALPHA"] = alpha;
                    string jobs = Val(values, "jobs");
                    if (!string.IsNullOrEmpty(jobs)) spec.EnvVars["GTRADE_TA_JOBS"] = jobs;
                    string taA = Val(values, "assets");
                    if (!string.IsNullOrEmpty(taA)) spec.Arguments = spec.Arguments + " --assets " + QuoteIfNeeded(taA);
                }
            }
            else if (id == "PF")
            {
                StringBuilder sb = new StringBuilder("performance.py --asset ");
                sb.Append(QuoteIfNeeded(Val(values, "asset", "SBER")));
                string win = Val(values, "windows");
                if (!string.IsNullOrEmpty(win)) sb.Append(" --windows ").Append(QuoteIfNeeded(win));
                string bmk = Val(values, "benchmark");
                if (!string.IsNullOrEmpty(bmk)) sb.Append(" --benchmark ").Append(QuoteIfNeeded(bmk));
                spec.Arguments = sb.ToString();
            }
            else if (id == "W5")
            {
                StringBuilder sb = new StringBuilder("whatif_simulator.py");
                string assets = Val(values, "assets");
                string top = Val(values, "top", "5");
                if (!string.IsNullOrEmpty(assets)) sb.Append(" ").Append(assets);
                else if (!string.IsNullOrEmpty(top)) sb.Append(" --top ").Append(top);
                string days = Val(values, "days", "90");
                if (!string.IsNullOrEmpty(days)) sb.Append(" --days ").Append(days);
                string cap = Val(values, "capital", "10000");
                if (!string.IsNullOrEmpty(cap)) sb.Append(" --capital ").Append(cap);
                string strat = Val(values, "strategy", "equal");
                if (!string.IsNullOrEmpty(strat)) sb.Append(" --strategy ").Append(strat);
                spec.Arguments = sb.ToString();
            }
            else if (id == "3")
            {
                StringBuilder p3 = new StringBuilder(IsTrue(values, "update") ? "predict.py --update" : "predict.py");
                string p3a = Val(values, "assets");
                if (!string.IsNullOrEmpty(p3a)) p3.Append(" --assets ").Append(QuoteIfNeeded(p3a));
                spec.Arguments = p3.ToString();
                string jobs = Val(values, "jobs");
                if (!string.IsNullOrEmpty(jobs)) spec.EnvVars["GTRADE_PREDICT_JOBS"] = jobs;
            }
            else if (id == "4")
            {
                StringBuilder p4 = new StringBuilder("data_engine.py");
                string p4a = Val(values, "assets");
                if (!string.IsNullOrEmpty(p4a)) p4.Append(" --assets ").Append(QuoteIfNeeded(p4a));
                if (IsTrue(values, "new_only")) p4.Append(" --new-only");
                if (IsTrue(values, "fast")) p4.Append(" --fast");
                spec.Arguments = p4.ToString();
            }
            else if (id == "TP")
            {
                StringBuilder sb = new StringBuilder("train_timing.py");
                string b = Val(values, "budget");
                if (!string.IsNullOrEmpty(b)) sb.Append(" --budget ").Append(b);
                string p = Val(values, "patience");
                if (!string.IsNullOrEmpty(p)) sb.Append(" --patience ").Append(p);
                spec.Arguments = sb.ToString();
            }
            else if (id == "TB")
            {
                StringBuilder sb = new StringBuilder("train_timing.py --stage b");
                string it = Val(values, "iters");
                if (!string.IsNullOrEmpty(it)) sb.Append(" --iters ").Append(it);
                string rd = Val(values, "rounds");
                if (!string.IsNullOrEmpty(rd)) sb.Append(" --rounds ").Append(rd);
                spec.Arguments = sb.ToString();
            }
            else if (id == "TL")
            {
                StringBuilder tlSb = new StringBuilder("train_levels.py");
                string b = Val(values, "budget");
                if (!string.IsNullOrEmpty(b)) tlSb.Append(" --budget ").Append(b);
                string tlA = Val(values, "assets");
                if (!string.IsNullOrEmpty(tlA)) tlSb.Append(" --assets ").Append(QuoteIfNeeded(tlA));
                spec.Arguments = tlSb.ToString();
            }
            else if (id == "SZ")
            {
                string b = Val(values, "budget");
                spec.Arguments = string.IsNullOrEmpty(b) ? "train_sizing.py" : ("train_sizing.py --budget " + b);
            }
            else if (id == "DR")
            {
                string d = Val(values, "days");
                spec.Arguments = string.IsNullOrEmpty(d) ? "train_direction.py" : ("train_direction.py --days " + d);
            }
            else if (id == "PS")
            {
                string d = Val(values, "days");
                spec.Arguments = string.IsNullOrEmpty(d) ? "policy_status.py" : ("policy_status.py --days " + d);
            }
            else if (id == "TR")
            {
                string a = Val(values, "assets");
                spec.Arguments = (string.IsNullOrEmpty(a) || a.Equals("ALL", StringComparison.OrdinalIgnoreCase))
                    ? "train_timing.py --replay"
                    : ("train_timing.py --replay --assets " + QuoteIfNeeded(a));
            }
            else if (id == "F")
            {
                string m = Val(values, "mode", "fix");
                if (m == "fix") spec.Arguments = "db_check.py --fix";
                else if (m == "stats") spec.Arguments = "db_check.py --stats";
                else spec.Arguments = "db_check.py";
            }

            return spec;
        }

        public static List<string> FetchModels(string provider, string rootDir)
        {
            List<string> models = new List<string>();
            if (string.IsNullOrEmpty(provider) || provider.Equals("none", StringComparison.OrdinalIgnoreCase))
                return models;

            try
            {
                string pyPath = CommandRegistry.ResolvePython("base");
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = pyPath,
                    Arguments = "-m core.model_picker list " + provider,
                    WorkingDirectory = rootDir,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true,
                    StandardOutputEncoding = Encoding.UTF8
                };
                psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";

                using (Process p = Process.Start(psi))
                {
                    string output = p.StandardOutput.ReadToEnd();
                    p.WaitForExit(8000);
                    string[] lines = output.Split(new char[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
                    foreach (string raw in lines)
                    {
                        string line = raw.Trim();
                        if (line.StartsWith("["))
                        {
                            int closeIdx = line.IndexOf(']');
                            if (closeIdx > 1 && closeIdx + 1 < line.Length)
                            {
                                string modelId = line.Substring(closeIdx + 1).Trim();
                                if (!string.IsNullOrEmpty(modelId))
                                    models.Add(modelId);
                            }
                        }
                    }
                }
            }
            catch { }

            if (models.Count == 0)
            {
                if (provider == "claude-code")
                {
                    models.Add("sonnet");
                    models.Add("opus");
                    models.Add("haiku");
                }
                else if (provider == "anthropic")
                {
                    models.Add("claude-opus-5-5");
                    models.Add("claude-sonnet-5");
                    models.Add("claude-haiku-4-5-20251001");
                }
                else if (provider == "openai")
                {
                    models.Add("gpt-4o");
                    models.Add("gpt-4o-mini");
                }
            }

            return models;
        }
    }
}
