using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;

namespace Atratus.Launcher
{
    public class CommandItem
    {
        public string Category { get; set; }
        public string Id { get; set; }
        public string Name { get; set; }
        public string Description { get; set; }
        public string Command { get; set; }
        public bool IsService { get; set; }
        public string Env { get; set; }

        public CommandItem(string cat, string id, string name, string desc, string cmd, bool isService = false, string env = "base")
        {
            Category = cat;
            Id = id;
            Name = name;
            Description = desc;
            Command = cmd;
            IsService = isService;
            Env = env;
        }
    }

    public static class CommandRegistry
    {
        public static List<CommandItem> GetCommands()
        {
            return new List<CommandItem>
            {
                // DAILY OPERATIONS
                new CommandItem("Daily Operations", "WU", "Web UI (FastAPI)", "Start Web Interface on http://localhost:8000", "-m uvicorn webapp:app --host 0.0.0.0 --port 8000", true, "base"),
                new CommandItem("Daily Operations", "1", "Full Daily Cycle", "Run full loop: data, predict, signals, reports", "loop_cycle.py", false, "base"),
                new CommandItem("Daily Operations", "3", "Predict (Radar)", "Scan 840+ assets and generate predictions", "predict.py", false, "base"),
                new CommandItem("Daily Operations", "4", "Data Engine Update", "Fetch daily & weekly bars from Yahoo, MOEX, Binance", "data_engine.py", false, "base"),
                new CommandItem("Daily Operations", "4H", "Hourly Bars (Top-Up)", "Fetch 1H bars, reconcile predictions & log fact", "intraday_fetch.py --top-up", false, "base"),

                // RL & MODEL TRAINING
                new CommandItem("RL & Training", "RL", "Retrain Universal RL Suite", "Train Shreve-Soner DPG, Double-IQL & Snell Stopping", "train_rl.py", false, "torch_gpu"),
                new CommandItem("RL & Training", "RLS", "RL Status & Checkpoints", "Inspect RL checkpoints, model freshness & OOS metrics", "train_rl.py --status", false, "base"),
                new CommandItem("RL & Training", "5", "Train Ensemble Models", "Train primary ensemble across asset groups", "train.py", false, "base"),
                new CommandItem("RL & Training", "5C", "Train Chunked", "Train models in chunks with intermediate saves", "train.py --chunked", false, "base"),
                new CommandItem("RL & Training", "HY", "Hybrid Rank (Trees + Nets)", "Score 5-day return rank assembly", "-m core.hybrid_rank --record", false, "base"),

                // SIGNALS & TECH ANALYSIS
                new CommandItem("Signals & TA", "TA", "TA Scan Runner", "FDR-controlled technical scanner (patterns/levels)", "-m core.ta.scan_runner", false, "base"),
                new CommandItem("Signals & TA", "6", "Backtest Simulation", "Run historical portfolio and trading simulation", "backtest.py", false, "base"),
                new CommandItem("Signals & TA", "M", "Model Health Check", "Inspect prediction calibration and accuracy", "model_health.py", false, "base"),
                new CommandItem("Signals & TA", "SS", "Session Split Analyzer", "Overnight vs intraday call analysis", "session_split.py", false, "base"),

                // ANALYTICS & MACRO
                new CommandItem("Analytics & Macro", "VR", "Volatility Regime", "5-day volatility regime prediction for sizing", "-m core.vol_regime --record", false, "base"),
                new CommandItem("Analytics & Macro", "RM", "Relative Model Rank", "Beats-its-group relative model ranking", "-m core.rel_model", false, "base"),
                new CommandItem("Analytics & Macro", "ST", "Relative Strength", "Monthly group relative strength ranking", "-m core.rel_strength", false, "base"),
                new CommandItem("Analytics & Macro", "MC", "Macro Calendar", "Refresh central bank dates (CBR + FOMC)", "macro_calendar.py", false, "base"),

                // SERVICES & UTILITIES
                new CommandItem("Services & Utils", "8", "Task Scheduler", "Background automated scheduler daemon", "scheduler.py", true, "base"),
                new CommandItem("Services & Utils", "7", "Telegram Bot", "Start Telegram signal and notification bot", "telegram_bot.py", true, "base"),
                new CommandItem("Services & Utils", "9", "Database Health Check", "Check SQLite consistency in market.db", "db_check.py", false, "base")
            };
        }

        public static string ResolvePython(string envType)
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string condaRoot = @"C:\Users\User\anaconda3";

            if (envType == "torch_gpu")
            {
                string torchPy = Path.Combine(condaRoot, @"envs\torch_gpu\python.exe");
                if (File.Exists(torchPy)) return torchPy;
            }

            string condaPy = Path.Combine(condaRoot, "python.exe");
            if (File.Exists(condaPy)) return condaPy;

            return "python";
        }
    }
}
