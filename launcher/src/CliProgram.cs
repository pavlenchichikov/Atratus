using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;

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

            while (true)
            {
                RenderMenu();
                Console.ForegroundColor = ConsoleColor.White;
                Console.Write("\n Select option (or 0 to exit): ");
                string input = Console.ReadLine();

                if (string.IsNullOrWhiteSpace(input)) continue;
                input = input.Trim();

                if (input == "0" || input.Equals("exit", StringComparison.OrdinalIgnoreCase) || input.Equals("q", StringComparison.OrdinalIgnoreCase))
                {
                    Console.WriteLine("Exiting Atratus Terminal. Goodbye.");
                    break;
                }

                ExecuteChoice(input, rootDir);
                Console.ForegroundColor = ConsoleColor.DarkGray;
                Console.WriteLine("\n[Press Enter to return to menu]");
                Console.ReadLine();
            }
        }

        static void RenderMenu()
        {
            Console.Clear();
            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine("===============================================================================");
            Console.ForegroundColor = ConsoleColor.Green;
            Console.WriteLine(@"   /\                 _____ _____  _____ _____ ");
            Console.WriteLine(@"  /  \   .-'''-.     |  _  |_   _||  _  |  _  |");
            Console.WriteLine(@" /    \ /       \    | |_| | | |  | |_| | |_| |");
            Console.WriteLine(@"/  /\  \  .-. .-.^\  |  _  | | |  |  _  |  _  |");
            Console.WriteLine(@"  /__\  \(o o ) |  \ |_| |_| |_|  |_| |_|_| |_|");
            Console.WriteLine(@"       \  ^   / ");
            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine("                A T R A T U S   T E R M I N A L");
            Console.ForegroundColor = ConsoleColor.DarkGray;
            Console.WriteLine("          Multi-Model Universal RL & Quant Intelligence Hub");
            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine("===============================================================================");

            List<CommandItem> commands = CommandRegistry.GetCommands();
            string currentCategory = "";

            foreach (CommandItem item in commands)
            {
                if (item.Category != currentCategory)
                {
                    currentCategory = item.Category;
                    Console.ForegroundColor = ConsoleColor.Yellow;
                    Console.WriteLine("\n  --- " + currentCategory.ToUpper() + " ---");
                }

                Console.ForegroundColor = ConsoleColor.Green;
                Console.Write(string.Format("    [{0}]", item.Id.PadRight(4)));
                Console.ForegroundColor = ConsoleColor.White;
                Console.Write(string.Format(" {0}", item.Name.PadRight(28)));
                Console.ForegroundColor = ConsoleColor.DarkGray;
                Console.WriteLine(string.Format("- {0}", item.Description));
            }

            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine("\n===============================================================================");
            Console.ForegroundColor = ConsoleColor.DarkYellow;
            Console.WriteLine("    [0   ] Exit Terminal");
        }

        static void ExecuteChoice(string input, string rootDir)
        {
            List<CommandItem> commands = CommandRegistry.GetCommands();
            CommandItem selected = commands.Find(delegate(CommandItem c) { return c.Id.Equals(input, StringComparison.OrdinalIgnoreCase); });

            if (selected == null)
            {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine(string.Format("\n[ERROR] Unknown command code: '{0}'. Please select from menu.", input));
                return;
            }

            string pyPath = CommandRegistry.ResolvePython(selected.Env);

            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine(string.Format("\n>>> Launching: {0}", selected.Name));
            Console.ForegroundColor = ConsoleColor.DarkGray;
            Console.WriteLine(string.Format("    Interpreter: {0}", pyPath));
            Console.WriteLine(string.Format("    Command:     {0}", selected.Command));
            Console.WriteLine(string.Format("    Workspace:   {0}", rootDir));
            Console.WriteLine("-------------------------------------------------------------------------------");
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
                    e.Cancel = true; // Prevent exiting CLI launcher itself
                }
                catch { }
            }
        }
    }
}
