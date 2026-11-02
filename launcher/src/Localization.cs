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

        private static string ConfigPath
        {
            get
            {
                return Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "launcher", "lang.cfg");
            }
        }

        static Loc()
        {
            LoadLanguage();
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
            get { return "ATRATUS // QUANT HUB"; }
        }

        public static string AppSubtitle
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "Multi-Model Quantitative Trading Platform // Signals, Levels, Universal RL"
                    : "Мульти-модельная количественная торговая платформа // Сигналы, Уровни, Universal RL";
            }
        }

        public static string SectionHeader
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN ? "SYSTEM SECTIONS" : "РАЗДЕЛЫ СИСТЕМЫ";
            }
        }

        public static string SearchPlaceholder
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "Search command by name or code (e.g. rl, predict, 5)..."
                    : "Поиск команды по коду или названию (напр. rl, predict, 5)...";
            }
        }

        public static string WebUiOnline
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "● WebUI: Online (port 8000)"
                    : "● WebUI: Онлайн (порт 8000)";
            }
        }

        public static string WebUiOffline
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "○ WebUI: Offline"
                    : "○ WebUI: Выключен";
            }
        }

        public static string WebUiChecking
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "● WebUI: Checking..."
                    : "● WebUI: Проверка...";
            }
        }

        public static string OpenBrowserBtn
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "🌐 Open WebUI in Browser"
                    : "🌐 Открыть WebUI в браузере";
            }
        }

        public static string StatusIdle
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN
                    ? "● Status: Idle (Ready to launch)"
                    : "● Статус: Простой (Готов к запуску)";
            }
        }

        public static string StatusRunning(string id, string name)
        {
            return CurrentLanguage == AppLanguage.EN
                ? string.Format("● Running: [{0}] {1}...", id, name)
                : string.Format("● Выполняется: [{0}] {1}...", id, name);
        }

        public static string StatusFinished(string name, int exitCode)
        {
            return CurrentLanguage == AppLanguage.EN
                ? string.Format("\n>>> [FINISHED] {0} (Exit Code: {1})\n", name, exitCode)
                : string.Format("\n>>> [ЗАВЕРШЕНО] {0} (Код возврата: {1})\n", name, exitCode);
        }

        public static string StatusStart(string name, string cmd, string py)
        {
            return CurrentLanguage == AppLanguage.EN
                ? string.Format("\n>>> [START] {0}\n    Command:     {1}\n    Interpreter: {2}\n---------------------------------------------------------------------------\n", name, cmd, py)
                : string.Format("\n>>> [СТАРТ] {0}\n    Команда:     {1}\n    Интерпретатор: {2}\n---------------------------------------------------------------------------\n", name, cmd, py);
        }

        public static string BtnStop
        {
            get { return CurrentLanguage == AppLanguage.EN ? "⏹ Stop Process" : "⏹ Остановить"; }
        }

        public static string BtnCopy
        {
            get { return CurrentLanguage == AppLanguage.EN ? "📋 Copy Log" : "📋 Скопировать"; }
        }

        public static string BtnClear
        {
            get { return CurrentLanguage == AppLanguage.EN ? "🧹 Clear" : "🧹 Очистить"; }
        }

        public static string LangToggleBtn
        {
            get
            {
                return CurrentLanguage == AppLanguage.EN ? "🌐 Lang: EN" : "🌐 Язык: RU";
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
