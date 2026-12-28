using System;
using System.Diagnostics;
using System.IO;

namespace Atratus.Launcher
{
    public enum AppLanguage
    {
        EN,
        RU
    }

    public static class Loc
    {
        public static AppLanguage CurrentLanguage = AppLanguage.EN;
        public static bool IsProMode = false;

        private static string ConfigPath
        {
            get
            {
                return Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "launcher", "lang.cfg");
            }
        }

        private static string ModeConfigPath
        {
            get
            {
                return Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "launcher", "mode.cfg");
            }
        }

        static Loc()
        {
            LoadLanguage();
            LoadUiMode();
        }

        public static void LoadUiMode()
        {
            try
            {
                if (File.Exists(ModeConfigPath))
                {
                    string txt = File.ReadAllText(ModeConfigPath).Trim().ToUpper();
                    IsProMode = (txt == "PRO" || txt == "ADVANCED");
                }
                else
                {
                    IsProMode = false;
                }
            }
            catch
            {
                IsProMode = false;
            }
        }

        public static void SetUiMode(bool pro)
        {
            IsProMode = pro;
            try
            {
                string dir = Path.GetDirectoryName(ModeConfigPath);
                if (!Directory.Exists(dir)) Directory.CreateDirectory(dir);
                File.WriteAllText(ModeConfigPath, pro ? "PRO" : "SIMPLE");
            }
            catch { }
        }

        public static void ToggleUiMode()
        {
            SetUiMode(!IsProMode);
        }

        public static string ModeSimpleLabel
        {
            get { return CurrentLanguage == AppLanguage.RU ? "Базовый" : "Simple"; }
        }

        public static string ModeAdvancedLabel
        {
            get { return CurrentLanguage == AppLanguage.RU ? "Расширенный" : "Advanced"; }
        }

        public static string ModeToggleBtn
        {
            get
            {
                return IsProMode ? ModeAdvancedLabel : ModeSimpleLabel;
            }
        }

        public static void LoadLanguage()
        {
            try
            {
                if (File.Exists(ConfigPath))
                {
                    string txt = File.ReadAllText(ConfigPath).Trim().ToUpper();
                    if (txt == "RU") CurrentLanguage = AppLanguage.RU;
                    else CurrentLanguage = AppLanguage.EN;
                }
                else
                {
                    CurrentLanguage = AppLanguage.EN;
                }
            }
            catch
            {
                CurrentLanguage = AppLanguage.EN;
            }
        }

        public static void SetLanguage(AppLanguage lang)
        {
            CurrentLanguage = lang;
            try
            {
                string dir = Path.GetDirectoryName(ConfigPath);
                if (!Directory.Exists(dir)) Directory.CreateDirectory(dir);
                File.WriteAllText(ConfigPath, lang.ToString());
            }
            catch { }
        }

        public static void ToggleLanguage()
        {
            SetLanguage(CurrentLanguage == AppLanguage.EN ? AppLanguage.RU : AppLanguage.EN);
        }

        // UI Strings
        public static string AppTitle
        {
            get { return "Atratus"; }
        }

        public static string AppSubtitle
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "Market signals, levels & portfolio control"
                    : "Сигналы рынка, уровни и управление портфелем";
            }
        }

        public static string SectionHeader
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN ? "WORKSPACE" : "РАЗДЕЛЫ";
            }
        }

        public static string SearchPlaceholder
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "Search actions..."
                    : "Поиск действия...";
            }
        }

        public static string WebUiOnline
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "WebUI Online"
                    : "WebUI запущен";
            }
        }

        public static string WebUiOffline
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "WebUI Offline"
                    : "WebUI остановлен";
            }
        }

        public static string WebUiChecking
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "Checking..."
                    : "Проверка...";
            }
        }

        public static string OpenBrowserBtn
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "Open WebUI"
                    : "Открыть WebUI";
            }
        }

        public static string LaunchWebUiBtn
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "Launch WebUI"
                    : "Запустить WebUI";
            }
        }

        public static string DailyUpdateBtn
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "Daily Update & Forecast"
                    : "Обновить и прогноз";
            }
        }

        public static string ConsoleToggleBtn(bool open)
        {
            if (CurrentLanguage == AppLanguage.RU)
                return open ? "Лог ▾" : "Лог ▸";
            return open ? "Console ▾" : "Console ▸";
        }

        public static string StatusIdle
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "Ready"
                    : "Готово";
            }
        }

        public static string HeroReadySubtitle
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "Open the dashboard in your browser or run a one-click daily refresh."
                    : "Откройте дашборд в браузере или выполните ежедневное обновление в 1 клик.";
            }
        }

        public static string HeroRunLabel
        {
            get { return CurrentLanguage == AppLanguage.EN ? "Run" : "Запуск"; }
        }

        public static string HeroOptionsLabel
        {
            get { return CurrentLanguage == AppLanguage.EN ? "Options" : "Опции"; }
        }

        public static string StatusRunning(string id, string name)
        {
            return CurrentLanguage == AppLanguage.EN
                ? string.Format("Running: {0}...", name)
                : string.Format("Выполняется: {0}...", name);
        }

        public static string StatusFinished(string name, int exitCode)
        {
            return CurrentLanguage == AppLanguage.EN
                ? string.Format("\n>>> [FINISHED] {0} (Exit Code: {1})\n", name, exitCode)
                : string.Format("\n>>> [ЗАВЕРШЕНО] {0} (Код возврата: {1})\n", name, exitCode);
        }

        public static string StatusStopped(string name)
        {
            return CurrentLanguage == AppLanguage.EN
                ? string.Format("\n>>> [FINISHED] {0} (Stopped by user)\n", name)
                : string.Format("\n>>> [ЗАВЕРШЕНО] {0} (Остановлено пользователем)\n", name);
        }

        public static string StatusStart(string name, string cmd, string py)
        {
            return CurrentLanguage == AppLanguage.EN
                ? string.Format("\n>>> [START] {0}\n    Command:     {1}\n    Interpreter: {2}\n---------------------------------------------------------------------------\n", name, cmd, py)
                : string.Format("\n>>> [СТАРТ] {0}\n    Команда:     {1}\n    Интерпретатор: {2}\n---------------------------------------------------------------------------\n", name, cmd, py);
        }

        public static string BtnStop
        {
            get { return CurrentLanguage == AppLanguage.EN ? "Stop Process" : "Остановить"; }
        }

        public static string BtnCopy
        {
            get { return CurrentLanguage == AppLanguage.EN ? "Copy Log" : "Скопировать"; }
        }

        public static string BtnClear
        {
            get { return CurrentLanguage == AppLanguage.EN ? "Clear" : "Очистить"; }
        }

        public static string LangToggleBtn
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN ? "EN / RU" : "RU / EN";
            }
        }

        public static string ReadyStatus(string dir)
        {
            return CurrentLanguage == AppLanguage.EN
                ? "Ready | Workspace: " + dir
                : "Готов к работе | Директория: " + dir;
        }

        public static string WebUiAutoPrompt
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "    [WebUI] Starting server on http://127.0.0.1:8000...\n    [Browser] Web page will open automatically once ready!\n"
                    : "    [WebUI] Запускаем веб-сервер на http://127.0.0.1:8000...\n    [Браузер] Страница откроется в браузере автоматически!\n";
            }
        }

        public static string ProcessBusyPrompt(string current)
        {
            return CurrentLanguage == AppLanguage.EN
                ? "A process is currently active: " + current + "\n\nDo you want to terminate it and start the new task?"
                : "Сейчас выполняется задача: " + current + "\n\nПрервать её и запустить новую?";
        }

        public static string ProcessBusyTitle
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN ? "Process Active" : "Процесс уже активен";
            }
        }

        public static string TaskConflictPrompt(string conflicting, string next)
        {
            return CurrentLanguage == AppLanguage.EN
                ? "A conflicting task is currently running: " + conflicting
                  + "\n\nStop it to start \"" + next + "\"? (Other parallel tasks will keep running.)"
                : "Сейчас выполняется конфликтующая задача: " + conflicting
                  + "\n\nОстановить её и запустить «" + next + "»? (Остальные параллельные задачи продолжат работу.)";
        }

        public static string ActiveTasksBadge(int count)
        {
            return CurrentLanguage == AppLanguage.EN
                ? count + " running"
                : "Активно: " + count;
        }

        public static void OpenBrowser(string url)
        {
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = "cmd.exe",
                    Arguments = "/c start \"\" \"" + url + "\"",
                    CreateNoWindow = true,
                    UseShellExecute = false
                };
                Process.Start(psi);
            }
            catch
            {
                try
                {
                    ProcessStartInfo fallback = new ProcessStartInfo
                    {
                        FileName = url,
                        UseShellExecute = true
                    };
                    Process.Start(fallback);
                }
                catch { }
            }
        }
    }
}
