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
            Console.Clear();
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
                Console.Write(string.Format(" {0}", item.Name.PadRight(34)));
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

            string pyPath = CommandRegistry.ResolvePython(selected.Env);

            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine(string.Format("\n>>> [LAUNCH]: {0}", selected.Name));
            Console.ForegroundColor = ConsoleColor.DarkGray;
            Console.WriteLine(string.Format("    Interpreter: {0}", pyPath));
            Console.WriteLine(string.Format("    Command:     {0}", selected.Command));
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
                    Arguments = selected.Command,
                    WorkingDirectory = rootDir,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = false,
                    StandardOutputEncoding = Encoding.UTF8,
                    StandardErrorEncoding = Encoding.UTF8
                };

                psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
                psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";

                using (Process proc = new Process { StartInfo = psi })
                {
                    currentProcess = proc;
                    proc.OutputDataReceived += delegate(object s, DataReceivedEventArgs e)
                    {
                        if (e.Data != null) Console.WriteLine(e.Data);
                    };
                    proc.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e)
                    {
                        if (e.Data != null)
                        {
                            Console.ForegroundColor = ConsoleColor.DarkYellow;
                            Console.WriteLine(e.Data);
                            Console.ResetColor();
                        }
                    };

                    proc.Start();
                    proc.BeginOutputReadLine();
                    proc.BeginErrorReadLine();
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
