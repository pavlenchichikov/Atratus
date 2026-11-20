using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Threading;

namespace Atratus.Launcher
{
    class CliProgram
    {
        private static Process currentProcess = null;

        static void Main(string[] args)
        {
            Console.OutputEncoding = Encoding.UTF8;
            Console.Title = "ATRATUS : QUANTITATIVE CONTROL TERMINAL";
            Console.CancelKeyPress += OnCancelKeyPress;

            string rootDir = AppDomain.CurrentDomain.BaseDirectory;
            Directory.SetCurrentDirectory(rootDir);

            // Handle CLI flags if any
            if (args != null && args.Length > 0)
            {
                if (args[0].Equals("--ru", StringComparison.OrdinalIgnoreCase)) Loc.SetLanguage(AppLanguage.RU);
                if (args[0].Equals("--en", StringComparison.OrdinalIgnoreCase)) Loc.SetLanguage(AppLanguage.EN);
            }

            while (true)
            {
                RenderMenu();
                Console.ForegroundColor = ConsoleColor.White;
                string prompt = Loc.CurrentLanguage == AppLanguage.RU
                    ? "\n Введите код команды (или LANG для смены языка, 0 для выхода): "
                    : "\n Enter command code (or LANG to toggle language, 0 to exit): ";
                Console.Write(prompt);
                string input = Console.ReadLine();

                if (string.IsNullOrWhiteSpace(input)) continue;
                input = input.Trim();

                if (input == "0" || input.Equals("exit", StringComparison.OrdinalIgnoreCase) || input.Equals("q", StringComparison.OrdinalIgnoreCase))
                {
                    string bye = Loc.CurrentLanguage == AppLanguage.RU
                        ? "\nЗавершение работы терминала Atratus. До свидания!"
                        : "\nExiting Atratus Terminal. Goodbye!";
                    Console.WriteLine(bye);
                    break;
                }

                if (input.Equals("lang", StringComparison.OrdinalIgnoreCase))
                {
                    Loc.ToggleLanguage();
                    continue;
                }

                ExecuteChoice(input, rootDir);
                Console.ForegroundColor = ConsoleColor.DarkGray;
                string retPrompt = Loc.CurrentLanguage == AppLanguage.RU
                    ? "\n[Нажмите Enter для возврата в главное меню]"
                    : "\n[Press Enter to return to main menu]";
                Console.WriteLine(retPrompt);
                Console.ReadLine();
            }
        }

        static void RenderMenu()
        {
            try { Console.Clear(); } catch { }
            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine("=========================================================================================");
            Console.ForegroundColor = ConsoleColor.Green;
            Console.WriteLine(@"        /\                 _____ _____  _____ _____ ");
            Console.WriteLine(@"       /  \   .-'''-.     |  _  |_   _||  _  |  _  |");
            Console.WriteLine(@"      /    \ /       \    | |_| | | |  | |_| | |_| |");
            Console.WriteLine(@"     /  /\  \  .-. .-.^\  |  _  | | |  |  _  |  _  |");
            Console.WriteLine(@"    /  /  \  \(o o ) |  \ |_| |_| |_|  |_| |_|_| |_|");
            Console.WriteLine(@"   /__/    \__\  ^   /__/       A T R A T U S       ");
            Console.WriteLine(@"        \      /  \_/                               ");
            Console.WriteLine(@"         \____/          signals, levels, and the evidence for both");
            Console.WriteLine();
            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine("                A T R A T U S   T E R M I N A L   //   Q U A N T   H U B");
            Console.ForegroundColor = ConsoleColor.DarkGray;
            Console.WriteLine(string.Format("          {0}", Loc.AppSubtitle));
            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine("=========================================================================================");

            List<CommandItem> commands = CommandRegistry.GetCommands();
            string currentCategory = "";

            foreach (CommandItem item in commands)
            {
                if (item.CategoryTitle != currentCategory)
                {
                    currentCategory = item.CategoryTitle;
                    Console.ForegroundColor = ConsoleColor.Yellow;
                    Console.WriteLine(string.Format("\n  --- {0} ---", currentCategory.ToUpper()));
                }

                Console.ForegroundColor = item.IsService ? ConsoleColor.Magenta : ConsoleColor.Green;
                Console.Write(string.Format("    [{0}]", item.Id.PadRight(4)));
                Console.ForegroundColor = ConsoleColor.White;
                string nm = CommandOptionsRegistry.HasOptions(item.Id) ? (item.Name + " [*]") : item.Name;
                Console.Write(string.Format(" {0}", nm.PadRight(36)));
                Console.ForegroundColor = ConsoleColor.DarkGray;
                Console.WriteLine(string.Format("· {0}", item.Description));
            }

            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine("\n=========================================================================================");
            Console.ForegroundColor = ConsoleColor.DarkCyan;
            Console.Write(string.Format("    [LANG] {0}    ", Loc.CurrentLanguage == AppLanguage.RU ? "Язык интерфейса: RU (нажмите для смены на EN)" : "Active Language: EN (press to switch to RU)"));
            Console.ForegroundColor = ConsoleColor.DarkYellow;
            Console.WriteLine(string.Format("[0   ] {0}", Loc.CurrentLanguage == AppLanguage.RU ? "Выход из программы" : "Exit Terminal"));
        }

        static void ExecuteChoice(string input, string rootDir)
        {
            List<CommandItem> commands = CommandRegistry.GetCommands();
            CommandItem selected = commands.Find(delegate(CommandItem c) { return c.Id.Equals(input, StringComparison.OrdinalIgnoreCase); });

            if (selected == null)
            {
                Console.ForegroundColor = ConsoleColor.Red;
                string errMsg = Loc.CurrentLanguage == AppLanguage.RU
                    ? string.Format("\n[ОШИБКА] Неизвестная команда: '{0}'. Пожалуйста, выберите код из меню выше.", input)
                    : string.Format("\n[ERROR] Unknown command code: '{0}'. Please select from menu above.", input);
                Console.WriteLine(errMsg);
                return;
            }

            LaunchSpec spec = new LaunchSpec(selected.Command, selected.Env);
            if (CommandOptionsRegistry.HasOptions(selected.Id))
            {
                spec = PromptCliOptions(selected, rootDir);
                if (spec == null)
                {
                    Console.ForegroundColor = ConsoleColor.Yellow;
                    Console.WriteLine(Loc.CurrentLanguage == AppLanguage.RU ? "\n[Отменено]" : "\n[Cancelled]");
                    Console.ResetColor();
                    return;
                }
            }

            string pyPath = CommandRegistry.ResolvePython(spec.Env);

            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine(string.Format("\n>>> [LAUNCH]: {0}", selected.Name));
            Console.ForegroundColor = ConsoleColor.DarkGray;
            Console.WriteLine(string.Format("    Interpreter: {0}", pyPath));
            Console.WriteLine(string.Format("    Command:     {0}", spec.Arguments));
            foreach (KeyValuePair<string, string> kv in spec.EnvVars)
            {
                Console.WriteLine(string.Format("    ENV:         {0}={1}", kv.Key, kv.Value));
            }
            Console.WriteLine(string.Format("    Workspace:   {0}", rootDir));

            if (selected.Id.Equals("WU", StringComparison.OrdinalIgnoreCase))
            {
                Console.ForegroundColor = ConsoleColor.Green;
                Console.WriteLine(Loc.WebUiAutoPrompt);
                Console.ResetColor();

                ThreadPool.QueueUserWorkItem(delegate
                {
                    bool launched = false;
                    for (int i = 0; i < 40; i++)
                    {
                        Thread.Sleep(300);
                        try
                        {
                            using (TcpClient client = new TcpClient())
                            {
                                IAsyncResult ar = client.BeginConnect("127.0.0.1", 8000, null, null);
                                if (ar.AsyncWaitHandle.WaitOne(300) && client.Connected)
                                {
                                    client.EndConnect(ar);
                                    Loc.OpenBrowser("http://127.0.0.1:8000");
                                    launched = true;
                                    break;
                                }
                            }
                        }
                        catch { }
                    }
                    if (!launched)
                    {
                        Loc.OpenBrowser("http://127.0.0.1:8000");
                    }
                });
            }

            Console.WriteLine("-----------------------------------------------------------------------------------------");
            Console.ResetColor();

            try
            {
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = pyPath,
                    Arguments = spec.Arguments,
                    WorkingDirectory = rootDir,
                    UseShellExecute = false,
                    RedirectStandardOutput = false,
                    RedirectStandardError = false,
                    RedirectStandardInput = false,
                    CreateNoWindow = false
                };

                psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
                psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                foreach (KeyValuePair<string, string> kv in spec.EnvVars)
                {
                    psi.EnvironmentVariables[kv.Key] = kv.Value;
                }

                using (Process proc = new Process { StartInfo = psi })
                {
                    currentProcess = proc;
                    proc.Start();
                    proc.WaitForExit();

                    Console.ForegroundColor = proc.ExitCode == 0 ? ConsoleColor.Green : ConsoleColor.Red;
                    Console.WriteLine(string.Format("\n>>> Completed with exit code: {0}", proc.ExitCode));
                    Console.ResetColor();
                }
            }
            catch (Exception ex)
            {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine(string.Format("\n[ERROR] Failed to start process: {0}", ex.Message));
                Console.ResetColor();
            }
            finally
            {
                currentProcess = null;
            }
        }

        static LaunchSpec PromptCliOptions(CommandItem item, string rootDir)
        {
            List<CommandOption> options = CommandOptionsRegistry.GetOptions(item.Id);
            Dictionary<string, string> values = new Dictionary<string, string>();
            foreach (CommandOption opt in options)
            {
                values[opt.Key] = opt.DefaultValue ?? "";
            }

            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine(string.Format("\n=== [{0}] {1} ===", item.Id, item.Name));
            Console.ForegroundColor = ConsoleColor.DarkGray;
            Console.WriteLine(Loc.CurrentLanguage == AppLanguage.RU
                ? "  Enter = значение по умолчанию, 'q' = отмена"
                : "  Enter = default value, 'q' = cancel");

            foreach (CommandOption opt in options)
            {
                if (!opt.IsVisibleFor(values)) continue;

                if (opt.Kind == OptionKind.ModelPicker)
                {
                    string prov = "";
                    if (!string.IsNullOrEmpty(opt.ProviderOptionKey))
                        values.TryGetValue(opt.ProviderOptionKey, out prov);
                    if (string.IsNullOrEmpty(prov) || prov.Equals("none", StringComparison.OrdinalIgnoreCase))
                        continue;

                    Console.ForegroundColor = ConsoleColor.Yellow;
                    Console.WriteLine(string.Format("\n  {0} ({1}):", opt.Label, prov));
                    List<string> models = CommandOptionsRegistry.FetchModels(prov, rootDir);
                    Console.ForegroundColor = ConsoleColor.White;
                    for (int i = 0; i < models.Count; i++)
                    {
                        Console.WriteLine(string.Format("    [{0}] {1}", i + 1, models[i]));
                    }
                    Console.ForegroundColor = ConsoleColor.Gray;
                    Console.Write(Loc.CurrentLanguage == AppLanguage.RU
                        ? "  Номер или точный ID модели (Enter = по умолчанию): "
                        : "  Number or exact model ID (Enter = provider default): ");
                    string ans = (Console.ReadLine() ?? "").Trim();
                    if (ans.Equals("q", StringComparison.OrdinalIgnoreCase)) return null;
                    int idx;
                    if (int.TryParse(ans, out idx) && idx >= 1 && idx <= models.Count)
                        values[opt.Key] = models[idx - 1];
                    else
                        values[opt.Key] = ans;
                }
                else if (opt.Kind == OptionKind.Choice)
                {
                    Console.ForegroundColor = ConsoleColor.Yellow;
                    Console.WriteLine(string.Format("\n  {0}:", opt.Label));
                    int defIdx = 1;
                    Console.ForegroundColor = ConsoleColor.White;
                    for (int i = 0; i < opt.Choices.Count; i++)
                    {
                        bool isDef = opt.Choices[i].Value.Equals(opt.DefaultValue ?? "", StringComparison.OrdinalIgnoreCase);
                        if (isDef) defIdx = i + 1;
                        Console.WriteLine(string.Format("    [{0}] {1}{2}", i + 1, opt.Choices[i].Label, isDef ? " *" : ""));
                    }
                    Console.ForegroundColor = ConsoleColor.Gray;
                    Console.Write(string.Format(Loc.CurrentLanguage == AppLanguage.RU ? "  Выбор [{0}]: " : "  Choice [{0}]: ", defIdx));
                    string ans = (Console.ReadLine() ?? "").Trim();
                    if (ans.Equals("q", StringComparison.OrdinalIgnoreCase)) return null;
                    int idx;
                    if (int.TryParse(ans, out idx) && idx >= 1 && idx <= opt.Choices.Count)
                        values[opt.Key] = opt.Choices[idx - 1].Value;
                    else
                        values[opt.Key] = opt.Choices[defIdx - 1].Value;
                }
                else if (opt.Kind == OptionKind.Bool)
                {
                    bool defBool = (opt.DefaultValue ?? "").Equals("true", StringComparison.OrdinalIgnoreCase);
                    Console.ForegroundColor = ConsoleColor.Yellow;
                    Console.Write(string.Format("\n  {0} [{1}]: ", opt.Label, defBool ? "Y/n" : "y/N"));
                    string ans = (Console.ReadLine() ?? "").Trim();
                    if (ans.Equals("q", StringComparison.OrdinalIgnoreCase)) return null;
                    if (string.IsNullOrEmpty(ans)) values[opt.Key] = defBool ? "true" : "false";
                    else values[opt.Key] = (ans.StartsWith("y", StringComparison.OrdinalIgnoreCase) || ans == "1") ? "true" : "false";
                }
                else
                {
                    Console.ForegroundColor = ConsoleColor.Yellow;
                    if (!string.IsNullOrEmpty(opt.Hint))
                    {
                        Console.ForegroundColor = ConsoleColor.DarkGray;
                        Console.WriteLine("  (" + opt.Hint + ")");
                        Console.ForegroundColor = ConsoleColor.Yellow;
                    }
                    string defDisp = string.IsNullOrEmpty(opt.DefaultValue) ? "-" : opt.DefaultValue;
                    Console.Write(string.Format("\n  {0} [{1}]: ", opt.Label, defDisp));
                    string ans = (Console.ReadLine() ?? "").Trim();
                    if (ans.Equals("q", StringComparison.OrdinalIgnoreCase)) return null;
                    values[opt.Key] = string.IsNullOrEmpty(ans) ? (opt.DefaultValue ?? "") : ans;
                }
            }

            return CommandOptionsRegistry.BuildLaunch(item, values);
        }

        static void OnCancelKeyPress(object sender, ConsoleCancelEventArgs e)
        {
            if (currentProcess != null && !currentProcess.HasExited)
            {
                try
                {
                    Console.ForegroundColor = ConsoleColor.Yellow;
                    Console.WriteLine("\n[Ctrl+C] Stopping current process...");
                    Console.ResetColor();
                    currentProcess.Kill();
                    e.Cancel = true;
                }
                catch { }
            }
        }
    }
}
