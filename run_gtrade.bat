@echo off
title ATRATUS: GPU ACCELERATED
color 0A
set PYTHONIOENCODING=utf-8
cls
cd /d "%~dp0"

REM This menu mixes TRAINING and SERVING, so it stays on the base env until the
REM full retrain runs under jackpot_gpu: TF 2.10 cannot open the current
REM models/*.keras (Keras 3 zip), and predict would silently lose every neural
REM member. Flip to `call "%~dp0activate_env.bat"` once the retrain is done.
REM (The old line here activated "gtrade_gpu", an env that does not exist, and
REM hid the failure with 2>nul - which is why the GPU sat unused for months.)
set PY_PATH=python
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Install Python 3.10+ or run setup_gpu.bat
    pause
    exit
)

:menu
cls
echo =======================================================
echo.
echo         /\                 _____ _____  _____ _____\necho        /  \   .-'''-.     ^|  _  ^|_   _^|^|  _  ^|  _  ^|\necho       /    \ /       \    ^| ^|_^| ^| ^| ^|  ^| ^|_^| ^| ^|_^| ^|\necho      /  /\  \  .-. .-.^\   ^|  _  ^| ^| ^|  ^|  _  ^|  _  ^|\necho     /  /  \  \(o o^) ^|  ^\  ^|_^| ^|_^| ^|_^|  ^|_^| ^|_^|_^| ^|_^|\necho    /__/    \__\ ^^^   /__/       A T R A T U S\necho         \      /  ^\_/\necho          \____/          signals, levels, and the evidence for both\necho =======================================================
echo.
echo  DAILY
echo    [1] Full Cycle      [3] Predict (Radar)     [4] Data Update
echo    [WU] Web UI (FastAPI)   [4H] Hourly bars
echo.
echo  TRAINING
echo    [5] Train Models    [5C] Chunked            [5R] Chosen assets
echo    [5F] Fill in / repair champions             [T] Optuna Tune
echo    [5S] Training settings: how the ensemble combines its models
echo.
echo  SIGNALS
echo    [6] Backtest        [M] Model Health        [E] Export CSV
echo    [L] Signal Log      [H] HTML Report         [Q] Equity Curve
echo    [SG] Publish live signals to the site
echo    [LG] Live gate: which BUY/SELL the radar hides as WAIT
echo    [SB] Short gate: no new short in US/EU stocks after a broad sell-off
echo    [TS] Threshold scale: model prob (default) or calibrated prob
echo.
echo  ANALYTICS
echo    [N] News Analyzer   [D] News Digest         [R] Regime Detector
echo    [C] Correlation     [WL] Watchlist          [P] Paper Trading
echo    [W1] Top-5 90d      [W2] Top-10 90d         [W3] Top-5 180d
echo    [W4] Top-5 Kelly    [W5] Custom assets
echo    [PF] Performance    what an asset returned over a period, vs its index
echo    [MC] Macro calendar refresh CBR + FOMC dates into macro_calendar.json
echo    [ST] Relative strength: monthly ranking per group + its paper record
echo    [RM] Model rank 5..250d: beats-its-group models (US/EU/ETF/RU) + live correct/incorrect record
echo    [HY] Hybrid rank: trees + nets assembly ranks every group for 5 days + live correct/missed record
echo    [VR] Volatility regime: P(next 5 days rougher than usual) for every asset, sizing and stops
echo    [SS] Session split: overnight / intraday calls on RU, EU, US, crypto, commodities, forex + live record
echo.
echo  RESEARCH
echo    [RS] Auto-research lab (own menu)           [AN] Fundamental analyst
echo    [AL] Autonomous cycle: search, A/B, adopt   [ALS] Its stage / stop it
echo    [LC] Daily loop cycle
echo    [TA] Technical analysis: scan, summary, settings
echo    [ABC] Configure A/B: holdout, basis, floor  [ABR] Run the A/B (hours)
echo    [AG] Adopt genome   [AS] What is adopted    [AR] Revert
echo    [PA] Per-asset adoption, step by step
echo.
echo  [MORE] Policies, genome adoption, services
echo.
echo    [?] What every item here is for             [0] EXIT
echo.
echo =======================================================
set /p choice="Select: "

:dispatch
if "%choice%"=="1" goto full_run
if /i "%choice%"=="WU" goto webui_root
if "%choice%"=="3" goto predict
if "%choice%"=="4" goto data_only
if /i "%choice%"=="4H" goto intraday_topup
if "%choice%"=="5" goto train_only
if "%choice%"=="6" goto backtest
if "%choice%"=="7" goto telegram_bot
if "%choice%"=="8" goto scheduler
if "%choice%"=="9" goto db_check
if /i "%choice%"=="N" goto news
if /i "%choice%"=="D" goto digest
if /i "%choice%"=="R" goto regime
if /i "%choice%"=="C" goto corr
if /i "%choice%"=="PF" goto performance
if /i "%choice%"=="MC" goto macrocal
if /i "%choice%"=="ST" goto strength
if /i "%choice%"=="RM" goto relmodel
if /i "%choice%"=="HY" goto hybrid
if /i "%choice%"=="VR" goto volregime
if /i "%choice%"=="SS" goto sessionsplit
if /i "%choice%"=="WL" goto watchlist
if /i "%choice%"=="W1" goto whatif_top5
if /i "%choice%"=="W2" goto whatif_top10
if /i "%choice%"=="W3" goto whatif_180
if /i "%choice%"=="W4" goto whatif_kelly
if /i "%choice%"=="W5" goto whatif_custom
if /i "%choice%"=="P" goto paper
if /i "%choice%"=="M" goto model_health
if /i "%choice%"=="E" goto export
if /i "%choice%"=="SG" goto push_signals
if /i "%choice%"=="5C" goto train_chunked
if /i "%choice%"=="5R" goto train_assets
if /i "%choice%"=="5S" goto train_settings
if /i "%choice%"=="LG" goto live_gate
if /i "%choice%"=="SB" goto short_gate
if /i "%choice%"=="TS" goto thr_scale
if /i "%choice%"=="AI" goto ab_inputs
if /i "%choice%"=="5F" goto fill_champions
if /i "%choice%"=="AG" goto adopt_genome
if /i "%choice%"=="PA" goto per_asset_menu
if /i "%choice%"=="AS" goto adopt_show
if /i "%choice%"=="AR" goto adopt_revert
if /i "%choice%"=="RS" goto auto_research
if /i "%choice%"=="AN" goto analyst
if /i "%choice%"=="TA" goto ta_menu
if /i "%choice%"=="MORE" goto more_menu
if /i "%choice%"=="ALS" goto auto_loop_status
if /i "%choice%"=="AL" goto auto_loop
if /i "%choice%"=="LC" goto loop_cycle
if /i "%choice%"=="RC" goto recalibrate
if /i "%choice%"=="TP" goto timing_policy
if /i "%choice%"=="TL" goto levels_policy
if /i "%choice%"=="PS" goto policy_status
if /i "%choice%"=="TB" goto timing_stage_b
if /i "%choice%"=="TO" goto timing_online
if /i "%choice%"=="SZ" goto sizing_policy
if /i "%choice%"=="DR" goto direction_policy
if /i "%choice%"=="OS" goto out_of_sample
if /i "%choice%"=="TR" goto timing_replay
if /i "%choice%"=="ABC" goto ab_configure
if /i "%choice%"=="ABR" goto ab_run
if /i "%choice%"=="L" goto signal_log
if /i "%choice%"=="H" goto report
if /i "%choice%"=="F" goto db_fix
if /i "%choice%"=="B" goto backup
if /i "%choice%"=="I" goto install_fix
if /i "%choice%"=="Q" goto equity
if /i "%choice%"=="T" goto optuna
if "%choice%"=="?" goto help
if "%choice%"=="0" exit
goto menu

REM  The grid above has to stay one screen, so the purpose of each item lives
REM  here instead of beside it. Two pages, because a cmd window shows ~50 lines
REM  and a list that scrolls off the top explains nothing.
:help
cls
echo =======================================================
echo   WHAT EVERY MENU ITEM IS FOR            page 1 of 2
echo =======================================================
echo.
echo  DAILY
echo   [1]  Full Cycle   data update, then training, then the web UI.
echo   [3]  Predict      scores every asset from the champions on disk, prints
echo                     the radar and writes today's calls to the journal. It
echo                     ALSO scores yesterday's calls, so accuracy only ever
echo                     accrues by running this.
echo   [4]  Data Update  fetches new bars and repairs two known defects first.
echo                     Run it before [3] or [3] re-scores the same day.
echo   [WU] Web UI       the FastAPI site on port 8000: radar, asset cards,
echo                     levels, accuracy, research. The main interface.
echo   [4H] Hourly bars  tops up intraday.db, which feeds the "reaches up
echo                     today" odds on the asset card. Nothing else does.
echo.
echo  TRAINING          all of it runs in the GPU environment
echo   [5]  Train Models  one pass over every asset in one process.
echo   [5C] Chunked       the same, one fresh process per 15 assets, so RAM
echo                      stays flat and an interrupted run resumes. Use this
echo                      for a full retrain; [5] is for short runs.
echo   [5R] Chosen assets retrain a named list. For repairing a few assets.
echo   [5F] Fill/repair   works out WHICH assets are broken (no champion, or a
echo                      champion serving cannot load) and trains only those.
echo   [T]  Optuna Tune   searches CatBoost hyperparameters per asset and
echo                      writes models/optuna_params.json. Months apart.
echo.
echo  SIGNALS
echo   [6]  Backtest      replays the champions over history.
echo   [M]  Model Health  which champions are missing, stale or unreadable,
echo                      plus live accuracy by generation.
echo   [E]  Export CSV    the signals as a file.
echo   [L]  Signal Log    the journal as text.
echo   [H]  HTML Report   a performance report.
echo   [Q]  Equity Curve  what following the signals would have compounded to.
echo   [SG] Publish       pushes the signal snapshot to the public site.
echo.
echo  ANALYTICS
echo   [N]  News Analyzer   headlines per asset.
echo   [D]  News Digest     the same, summarised.
echo   [R]  Regime Detector bull/bear/volatile state of the market.
echo   [C]  Correlation     which positions would fall together.
echo   [WL] Watchlist       your own list.
echo   [P]  Paper Trading   a simulated account.
echo   [W1..W5] What-If     what a basket of the top signals would have done.
echo                        W5 asks for your own assets, days and capital.
echo   [PF] Performance     what ONE asset returned over a period, vs its index.
echo   [MC] Macro calendar  refreshes CBR and FOMC dates.
echo   [ST] Strength        each equity-like group ranked by its past 12 months
echo                        (skipping the last), top / bottom third, and how the
echo                        top third did against its group since. Monthly, not
echo                        a call on tomorrow. Also on the web page Strength.
echo                        Moscow names are ranked on the year AND cheapness
echo                        (Smart-Lab IFRS, refreshed once a month, ~20 min).
echo                        BOOK SIZE: hold the indices / US / EU book at that
echo                        share of its usual size this month (HAR range).
echo   [RM] Model rank      CatBoost probability that an asset beats its group
echo                        over 5/10/20/60/120/250 trading days (US/EU/RU stocks,
echo                        ETFs). As a model input only via an A/B:
echo                        python ab_inputs.py --inputs relm. Logged
echo                        by every data update, refit monthly; each call is
echo                        checked 20 days later: correct or not, on Strength.
echo   [HY] Hybrid rank     LightGBM + ExtraTrees + Transformer + GRU + distance to
echo                        the 52-week high rank every asset inside its group
echo                        (US, EU, RU, ETFs, indices, FX, commodities, crypto)
echo                        for the next 5 days. Runs beside the main model, never
echo                        changes it. Logged by every data update, scored 5 days
echo                        later: correct / missed, on the web page Hybrid.
echo                        Refit monthly here: [1] uses the torch_gpu env (GPU).
echo   [VR] Vol regime      LightGBM probability that an asset's next 5 days are
echo                        rougher than its usual year (AUC 0.70 in history).
echo                        Not a direction call: smaller size and a wider stop
echo                        in a rough week. Logged by every data update, refit
echo                        monthly by itself, scored 5 days later; on Risk.
echo   [SS] Session split   The same trees + nets assembly on the overnight gap and
echo                        the session move: RU BUY overnight / SELL intraday and
echo                        day, EU BUY overnight and day, US BUY overnight on calm
echo                        days, crypto BUY/SELL day, commodities BUY/SELL
echo                        overnight, forex BUY/SELL day. Every name gets a call
echo                        (strong calls starred).
echo                        RU also reads MOEX hourly bars, topped up by itself
echo                        before each day's calls; forex also reads central-bank
echo                        rates (BIS, table cb_rates), topped up the same way.
echo                        Logged by every data update,
echo                        scored the next bar; web page Sessions.
echo                        Refit monthly here: [1] uses the torch_gpu env (GPU).
echo.
pause
cls
echo =======================================================
echo   WHAT EVERY MENU ITEM IS FOR            page 2 of 2
echo =======================================================
echo.
echo  RESEARCH          looks for improvements; adopts nothing on its own
echo   [RS]  Auto-research  the search lab's own menu: mode, budget,
echo                        objective, score basis. Trains candidates into temp
echo                        dirs, never into production.
echo   [AN]  Analyst        macro & fundamental analysis formed without seeing the ensemble's,
echo                        scored against baselines. Costs money per run.
echo   [AL]  Autonomous     search, then A/B, then adopt, cycling unattended.
echo                        STOPS before the retrain and hands you the report.
echo   [ALS] Its stage      where that cycle stands, and how to stop it.
echo   [TA]  Technical analysis  scores TA signals and levels per asset; proven
echo                        ones may drive the recommendation.
echo   [LC]  Daily loop     data, predict, reconcile, plus a drift scan.
echo                        Proposals land on the /loop page for approval.
echo.
echo  POLICIES          layers on TOP of the model's direction
echo   [TP] Timing rules    when to act on a signal rather than every bar.
echo   [TB] Timing Q        a fitted-Q challenger to those rules, gated
echo                        against them rather than against the baseline.
echo   [TO] One online tick refits that Q on the newest data and keeps it only
echo                        if it stays near the rules and wins in shadow.
echo   [TL] Trade levels    fits the entry zone and stop, in ATR.
echo   [SZ] Position sizing how big, given a side something else chose.
echo   [DR] Direction rule  should the direction be followed at all. Fitted on
echo                        LIVE outcomes. Nothing serves it.
echo   [RC] Recalibrate     refits the live probability layer from verified
echo                        outcomes. Weekly is enough.
echo   [OS] Refit unscored  refits a policy on assets its gate NEVER scored,
echo                        which is a replication rather than a re-reading.
echo   [PS] Policy status   what each layer concluded AND what it was worth on
echo                        the signals production actually sent.
echo   [TR] Timing replay   was each timing decision right, hit or miss.
echo.
echo  GENOME            the feature/label recipe training uses
echo   [AG]  Adopt          puts a searched genome into production.
echo   [AS]  What is adopted prints it, exceptions included.
echo   [AR]  Revert         undoes the last adoption.
echo   [PA]  Per-asset      adopt a genome for ONE asset that failed on the
echo                        average but was measured to help that asset.
echo   [ABC] Configure A/B  picks the holdout, the basis and the floor.
echo   [ABR] Run it         trains both arms. Hours. Not during a retrain.
echo.
echo  SERVICES
echo   [7] Telegram Bot  pushes signals to a chat.
echo   [8] Scheduler     runs the daily cycle on a timer.
echo   [9] DB Audit      read-only check of market.db.
echo   [F] DB Fix        four known defects of market.db, each scans first and
echo                     changes nothing until you confirm.
echo   [B] DB Backup     copies market.db aside.
echo   [I] Install       reinstalls the dependencies from requirements.txt.
echo.
pause
goto menu

:full_run
cls
REM Mixed on purpose: data and the web UI stay on the base env, only the
REM training step moves to the GPU one. Until the migration retrain has covered
REM every asset the web UI will warn about champions it cannot read, which is
REM the correct signal rather than a silent downgrade.
python data_engine.py
cmd /c ""%~dp0run_in_env.bat" python train_hybrid.py"
goto webui_root

:webui_root
set "WU_PATH="
goto webui

:analyst_watch
set "WU_PATH=/analyst"
goto webui

:webui
cls
REM  WU_PATH is the page to land on, empty for the radar. Every entry
REM  point sets it before jumping here, INCLUDING the one that wants the
REM  root: the menu loops, so a value left over from an earlier visit would
REM  otherwise send the next [WU] to whatever page was opened last.
echo [Web UI] FastAPI on http://127.0.0.1:8000%WU_PATH%  (Ctrl+C to stop)
REM  The browser used to open on the line BEFORE uvicorn started, so the first
REM  paint was always "connection refused" and the UI read as broken. Hand the
REM  open to a detached shell that waits for the server to come up.
start "" /b cmd /c "timeout /t 4 /nobreak >nul&start http://127.0.0.1:8000%WU_PATH%"
python -m uvicorn webapp:app --port 8000
pause
goto menu

:predict
cls
if not defined GTRADE_PREDICT_JOBS set "GTRADE_PREDICT_JOBS=4"
echo Radar: scores every asset and journals the signals.
echo.
echo Assets are scored in several processes: loading an asset's networks is most
echo of the run and uses one core. Each process holds about 1.5 GB of RAM, so 4
echo suits 16 GB; 1 is the old single-process run.
echo.
set /p "GTRADE_PREDICT_JOBS=    processes [%GTRADE_PREDICT_JOBS%]: "
python predict.py
pause
goto menu

:data_only
cls
echo Fetches daily and weekly bars, and FIRST scans market.db for the two
echo known defects and repairs them - before the fetch, so this same run
echo refills the weekly rows the repair deletes. The block is printed as
echo DATA HEALTH at the top.
echo.
echo Safe to run during training: the repair half stands down on its own if
echo a chunked run has touched its files in the last 30 minutes, and says so.
echo Only the fetch runs then; do the repair from [F] afterwards.
echo.
python data_engine.py
pause
goto menu

:intraday_topup
cls
echo Hourly bars for intraday.db, which feeds the "Reaches up/down today" block
echo on the asset card. Nothing else refreshes this store: until 2026-09-13 the
echo fetcher had no entry point at all and skipped any asset that already had
echo bars, so there was a first fetch and a full re-download and nothing between.
echo.
echo This asks only for the gap. Yahoo gets a one-month window, MOEX starts from
echo the last stored date, so a run costs minutes instead of re-pulling two years
echo for each of 847 assets.
echo.
echo Safe to repeat. Bars are keyed on asset plus timestamp and replaced, so one
echo stored before it was final is healed rather than duplicated, and an asset
echo with nothing new reports "current" rather than an error.
echo.
python intraday_fetch.py --top-up
pause
goto menu

:train_only
cls
REM Training runs in the GPU environment: it is many times faster there, and the
REM weights it writes are only readable by that environment anyway.
cmd /c ""%~dp0run_in_env.bat" python train_hybrid.py"
pause
goto menu

:fill_champions
cls
echo Two different illnesses, two different cures. Pick one.
echo.
echo [1] Assets with NO champion. Nothing was ever trained for them, so every
echo     policy fit rebuilds its environment from champion probabilities,
echo     finds nothing, and skips them WITHOUT saying which names are gone.
echo     A plain run: there is no incumbent, so the first model promotes itself.
echo.
echo [2] Assets whose neural champion does not load here. They still serve, on
echo     fewer members than the registry claims, and no error says so. Repair
echo     NEEDS force-promote: without it the champion is only rewritten when the
echo     challenger wins, and on a loss the broken file survives untouched.
echo.
echo Both run through the chunked trainer: one fresh process per chunk, so RAM
echo stays flat over a long run and an interrupted pass resumes. The asset list
echo is worked out for you - nothing to paste.
echo.
echo [3] Both in ONE pass. force-promote is on, which the degraded half needs
echo     and which decides nothing for the others: train_hybrid promotes when
echo     there is no registry entry to compare against, so an asset that never
echo     had a champion is promoted with the flag or without it.
echo.
echo The list is worked out HERE, in base, and only the training is handed to
echo the GPU environment. Which champions are broken is a question about the
echo loader serving uses; asked inside the training env every Keras 3 champion
echo answers "broken" and a force-promote pass would rebuild the whole project.
echo.
set /p FC_WHICH="[1] fill in, [2] repair degraded, [3] both, Enter = cancel: "
if "%FC_WHICH%"=="" goto menu
echo.
if "%FC_WHICH%"=="1" set "FC_KIND=missing"
if "%FC_WHICH%"=="2" set "FC_KIND=degraded"
if "%FC_WHICH%"=="3" set "FC_KIND=all"
if "%FC_KIND%"=="" goto menu
echo Working out the %FC_KIND% list (opens every champion, takes a minute)...
python model_health.py --list %FC_KIND% --out _repair_list.txt
if errorlevel 1 (
  echo.
  echo The list could not be built, so nothing was trained.
  set "FC_KIND="
  pause
  goto menu
)
echo.
if "%FC_WHICH%"=="1" cmd /c ""%~dp0run_in_env.bat" python train_chunked.py --assets-file _repair_list.txt"
if not "%FC_WHICH%"=="1" cmd /c ""%~dp0run_in_env.bat" python train_chunked.py --assets-file _repair_list.txt --force-promote"
set "FC_KIND="
set "FC_WHICH="
echo.
echo Serving reads the new weights only after this finishes. Re-check with [M],
echo then refit the policies on the new assets with [OS].
pause
goto menu

:timing_replay
cls
echo Walks the baseline, the adopted Stage-A rules and the adopted Stage-B Q
echo over the held-out slice and asks of every decision whether it turned out
echo right. No money, no positions taken - the same hit-or-miss reading the
echo signal itself gets, applied to what a timing layer actually decides.
echo.
echo In a position, a hit is the bar going the way the position faces. Flat
echo while the raw signal wanted in, a hit is the skipped trade not paying.
echo Bars where nothing was chosen are not counted either way.
echo.
echo The last two columns are trades and net after cost, from the SAME
echo evaluator the ADOPT verdict was read from. Accuracy and net can point
echo different ways: holding longer pays for fewer legs.
echo.
echo Nothing is fitted and nothing is written. Slow - it rebuilds every
echo asset's scorable history first.
echo.
set /p RP_ASSETS="Assets (list or ALL), Enter = cancel: "
if "%RP_ASSETS%"=="" goto menu
set "RP_SEL=--assets "%RP_ASSETS%""
if /i "%RP_ASSETS%"=="all" set "RP_SEL="
echo.
python train_timing.py --replay %RP_SEL%
set "RP_ASSETS="
set "RP_SEL="
pause
goto menu

:out_of_sample
cls
echo An adopted rule tested again on the data that adopted it proves nothing.
echo These are the assets each policy's gate has NEVER scored, so a refit
echo restricted to them is an independent replication, not a second reading.
echo.
echo Read the fitted parameters against the adopted ones. The same shape
echo appearing on assets the first fit never saw is the evidence; a verdict on
echo its own is not, because this refits rather than transferring the rule.
echo.
python policy_status.py --unseen
echo.
echo   [1] timing Stage A   [2] sizing   [3] trade levels
echo   [4] timing Stage B, ONE pre-registered horizon (--iters 1, no
echo       multiplicity to correct - the only form in which Stage B reopens)
echo.
set /p OS_WHICH="Which, Enter = cancel: "
if "%OS_WHICH%"=="" goto menu
echo Assets: paste a list, or type ALL for every asset in the map.
echo.
echo   ALL is a REFIT, not a replication. It re-reads the data the current
echo   rule was fitted on, so its verdict is not out-of-sample evidence for
echo   anything already adopted - it is the new production fit. Use it when
echo   you mean "refit on everything there now is", and a restricted list when
echo   you mean "check the adopted rule against assets it never saw".
echo.
set /p OS_ASSETS="Assets (list or ALL), Enter = cancel: "
if "%OS_ASSETS%"=="" goto menu
set "OS_SEL=--assets "%OS_ASSETS%""
if /i "%OS_ASSETS%"=="all" set "OS_SEL="
if /i "%OS_ASSETS%"=="all" echo [OS] every asset in the map; the fitters skip any without a champion.
set /p OS_BUDGET="Search iterations (Enter = 300): "
if "%OS_BUDGET%"=="" set OS_BUDGET=300
echo.
if "%OS_WHICH%"=="1" python train_timing.py %OS_SEL% --budget %OS_BUDGET%
if "%OS_WHICH%"=="2" python train_sizing.py %OS_SEL% --budget %OS_BUDGET%
if "%OS_WHICH%"=="3" python train_levels.py %OS_SEL% --budget %OS_BUDGET%
if "%OS_WHICH%"=="4" python train_timing.py --stage b --iters 1 %OS_SEL%
set "OS_WHICH="
set "OS_ASSETS="
set "OS_SEL="
set "OS_BUDGET="
echo.
echo A gate line reading "N asset(s) dropped as unscorable" is not noise: those
echo assets had an arm with too few trades to judge and were left out of the
echo effect size on purpose.
pause
goto menu

:ab_inputs
cls
echo  A/B A NEW INPUT. The same assets are trained twice, without and with the
echo  input, and decided on the direction edge without noise days, precision
echo  weighted, floor 0.005, alpha 0.05, fixed before the run. Two trainings of
echo  N assets: about N x 10 minutes. Nothing is adopted automatically.
echo.
if not exist "%~dp0ab_inputs.py" goto ab_inputs_missing
echo    [1] FINRA short volume, US names   [2] HAR range forecast   [3] both
set "ai_i="
set /p ai_i="Input: "
set "ai_flag="
if "%ai_i%"=="1" set "ai_flag=--inputs finra"
if "%ai_i%"=="2" set "ai_flag=--inputs har"
if "%ai_i%"=="3" set "ai_flag=--inputs both"
if "%ai_flag%"=="" goto menu
set "ai_n="
set /p ai_n="How many assets, Enter = 40: "
if not "%ai_n%"=="" set "ai_flag=%ai_flag% --n %ai_n%"
set "ai_ok="
set /p ai_ok="Type YES to run: "
if /i not "%ai_ok%"=="YES" goto menu
python ab_inputs.py %ai_flag%
pause
goto menu

:ab_inputs_missing
echo  ab_inputs.py is a local experiment file and is not in this folder.
pause
goto menu

:short_gate
cls
echo  SHORT GATE. Saved in .env; the next radar run uses it. Default ON.
echo.
echo  Breadth = share of a class closing above its 200-day mean. Below 20%% the
echo  class has just sold off broadly, and on 2006-2026 the next weeks ran
echo  stronger than usual: a 20-day short in US stocks lost -3.5%% / -7.3%%
echo  (2006-15 / 2016-26) against -0.3%% / -1.2%% at other times; EU stocks and
echo  EU indices the same way. So the timing policy opens no NEW short in US
echo  stocks, EU stocks or EU indices then (STAY_OUT, "no new short after a
echo  broad sell-off"); open shorts are left alone. RUS, ETFs, commodities,
echo  crypto, forex are not gated: nothing held there. Breadth: the Today page.
echo.
findstr /b "GTRADE_SHORT_BREADTH_GATE" .env
echo.
set "sb_v="
set /p sb_v="1 = on, 0 = off, Enter = back: "
if not "%sb_v%"=="" python analyst.py brains --set "GTRADE_SHORT_BREADTH_GATE=%sb_v%"
pause
goto menu

:thr_scale
cls
echo  THRESHOLD SCALE. Saved in .env; the next radar run uses it. Default: model.
echo.
echo  The BUY/SELL thresholds were tuned, and the timing policy fitted, on the
echo  model's own probability. The calibrator stretches it, so compared on the
echo  calibrated scale they fired on 52%% of bars (journal 10-06..10-27), the
echo  extra calls at 0.502; on the model scale 13%% of bars at 0.535, same side
echo  and same accuracy where both call. The card still shows the calibrated prob.
echo.
findstr /b "GTRADE_THR_SCALE" .env
echo.
set "ts_v="
set /p ts_v="model / calibrated, Enter = back: "
if not "%ts_v%"=="" python analyst.py brains --set "GTRADE_THR_SCALE=%ts_v%"
pause
goto menu

:live_gate
cls
echo  LIVE GATE. Saved in .env; the next radar run uses it.
echo.
echo  It turns a BUY/SELL into WAIT on proven bad live accuracy. Three rules:
echo    class  asset class below 45%% with 100+ checked calls
echo    asset  one asset below 40%% with 20+ checked calls
echo    tail   probability at or beyond the edge you set, e.g. 0.85 = above 0.85
echo           or below 0.15. OFF since 2026-10-19: the calls it hid were right
echo           53.8%% against 49.6%% shown (10-09..10-17).
echo  Class and asset count only calls from the start date on; before 2026-10-09
echo  the radar scored the previous bar, so those calls do not count.
echo.
findstr /b "GTRADE_LIVE_GATE" .env
echo.
echo    [1] Gate on/off   [2] Tail edge   [3] Start date
set "lg_c="
set /p lg_c="Choose, Enter = back: "
set "lg_v="
if "%lg_c%"=="1" set /p lg_v="1 = on, 0 = off: "
if "%lg_c%"=="1" if not "%lg_v%"=="" python analyst.py brains --set "GTRADE_LIVE_GATE=%lg_v%"
if "%lg_c%"=="2" set /p lg_v="Edge, 0 = off, 0.85 = the old rule: "
if "%lg_c%"=="2" if not "%lg_v%"=="" python analyst.py brains --set "GTRADE_LIVE_GATE_TAIL=%lg_v%"
if "%lg_c%"=="3" set /p lg_v="YYYY-MM-DD, default 2026-10-09: "
if "%lg_c%"=="3" if not "%lg_v%"=="" python analyst.py brains --set "GTRADE_LIVE_GATE_SINCE=%lg_v%"
pause
goto menu

:train_settings
cls
echo  TRAINING SETTINGS. Saved in .env; every later training run uses them.
echo.
echo  How the four models' probabilities become one:
echo    [1] fixed  half CatBoost, half the mean of the three nets. Nothing is
echo               fitted. Measured 2026-09-28 on 20 assets: +1.1 pts of
echo               accuracy over the stacker, and the best ranking. Default.
echo    [2] stack  the older per-fold logistic stacker, fitted on the
echo               validation slice.
echo  Only NEW champions change: each asset is served the way it was trained,
echo  so an asset switches when it is retrained.
echo.
findstr /b "GTRADE_COMBINER=" .env
set "ts_c="
set /p ts_c="Combiner, Enter = keep: "
if "%ts_c%"=="1" python analyst.py brains --set "GTRADE_COMBINER=fixed"
if "%ts_c%"=="2" python analyst.py brains --set "GTRADE_COMBINER=stack"
pause
goto menu

:train_assets
cls
echo Retrain CHOSEN assets, in the GPU environment like all training.
echo.
echo Why: an interrupted run leaves assets whose model files are newer than
echo their champion-registry entry, because the files land per asset while the
echo registry used to land once at the end. Such an asset drops out of the
echo signals with a feature-count error; retraining rewrites both together.
echo.
echo Assets in that state right now:
python model_health.py --mismatched
echo.
set /p TR_ASSETS="Assets, comma separated, Enter = cancel: "
if "%TR_ASSETS%"=="" goto menu
echo.
REM Repairing a stale entry NEEDS force-promote. Without it a champion is only
REM rewritten when the challenger wins, and on a loss the orphaned file and the
REM entry that disagrees with it both survive untouched - the asset stays broken.
set /p TR_FORCE="Force promote? Required to repair the list above. y/N: "
set "GTRADE_ASSETS=%TR_ASSETS%"
if /i "%TR_FORCE%"=="y" set "GTRADE_FORCE_PROMOTE=1"
echo.
echo [Retrain] %TR_ASSETS%   force-promote: %TR_FORCE%
cmd /c ""%~dp0run_in_env.bat" python train_hybrid.py"
REM Clear both, or the next menu item would train only these assets, and would
REM replace every champion it touched regardless of score.
set "GTRADE_ASSETS="
set "GTRADE_FORCE_PROMOTE="
set "TR_FORCE="
pause
goto menu

:train_chunked
cls
echo Chunked trainer: one fresh process per chunk, resumable, and a champion
echo changes only if the new model beats it. Add --force-promote only to rebuild
echo a baseline or repair registry metadata.
echo.
echo Runs in the GPU environment. Serving still reads the OLD weights until this
echo finishes for every asset, so let it complete before switching predict over.
echo.
echo Force promote? Needed when the champions were fitted on a DIFFERENT
echo feature definition or on data since repaired: their recorded score was
echo measured on numbers that no longer exist, so a challenger trained on the
echo current chain loses a comparison that means nothing. Otherwise leave it off.
set "TC_FORCE=n"
set /p TC_FORCE="   force promote? y/N: "
set "TC_ARGS="
if /i "%TC_FORCE%"=="y" set "TC_ARGS=--force-promote"
REM Flat, not a parenthesized block: inside ( ) every %VAR% is expanded once
REM before the block runs, so a set /p answer would be read as its OLD value.
REM The same trap is commented at the label prompt further up this file.
set "TC_REDO=n"
if /i not "%TC_FORCE%"=="y" goto :tcgo
echo.
echo Start over as well?  _chunk_progress.txt records every asset already
echo trained, and a rerun only trains what is MISSING from it - so after a
echo feature change force-promote on its own trains nothing at all, which is
echo what the "Nothing to do" line means. Answering y moves that ledger aside.
echo It is renamed to _chunk_progress.prev.txt, not deleted.
set /p TC_REDO="   retrain every asset from scratch? y/N: "
if /i not "%TC_REDO%"=="y" goto :tcgo
if exist "%~dp0_chunk_progress.txt" move /y "%~dp0_chunk_progress.txt" "%~dp0_chunk_progress.prev.txt" >nul
echo    ledger moved aside; every asset will be retrained.
:tcgo
echo.
echo [Chunked] force-promote: %TC_FORCE%  start-over: %TC_REDO%
REM train_chunked spawns train_hybrid through sys.executable, so the whole chain
REM inherits the interpreter this line picks.
cmd /c ""%~dp0run_in_env.bat" python train_chunked.py %TC_ARGS%"
set "TC_ARGS="
set "TC_FORCE="
set "TC_REDO="
pause
goto menu

:macrocal
echo.
echo  Fetches the published schedules of the Bank of Russia and the Fed.
echo  Nothing is invented: a source that fails is named and contributes
echo  nothing, and events you added by hand are kept.
python macro_calendar.py
pause
goto menu

:performance
echo.
set /p pf_asset="Asset (e.g. SBER), Enter = back: "
if "%pf_asset%"=="" goto menu
echo.
echo  Windows: 1M,3M,6M,YTD,1Y,3Y,5Y,MAX or a plain day count like 90.
set /p pf_win="Windows, Enter = all of them: "
if "%pf_win%"=="" (python performance.py --asset "%pf_asset%") else (python performance.py --asset "%pf_asset%" --windows "%pf_win%")
pause
goto menu

:relmodel
python -m core.rel_model
pause
goto menu

:hybrid
echo.
echo   HYBRID RANK
echo   [1] Refit the models (GPU env torch_gpu if present, else this Python; monthly)
echo   [2] Log today's ranking now (the data update does it every day)
echo   [3] Show the forward record: correct / missed per group
echo   [4] Parallelism: nets trained at once (now %GTRADE_HY_NET_SLOTS%, default 4), window processes (now %GTRADE_HY_READERS%, default cores-2)
set "hy_c="
set /p hy_c="Choose, Enter = back: "
if "%hy_c%"=="" goto menu
set "HY_PY=python"
if exist "%USERPROFILE%\anaconda3\envs\torch_gpu\python.exe" set "HY_PY=%USERPROFILE%\anaconda3\envs\torch_gpu\python.exe"
if "%hy_c%"=="1" "%HY_PY%" -m core.hybrid_rank --train
if "%hy_c%"=="2" python -m core.hybrid_rank --record
if "%hy_c%"=="3" python -m core.hybrid_rank
if "%hy_c%"=="4" set /p "GTRADE_HY_NET_SLOTS=    nets at once (GPU: 3-6, CPU: 2) [%GTRADE_HY_NET_SLOTS%]: "
if "%hy_c%"=="4" set /p "GTRADE_HY_READERS=    processes cutting training windows [%GTRADE_HY_READERS%]: "
if "%hy_c%"=="4" goto hybrid
pause
goto menu

:volregime
echo.
echo   VOLATILITY REGIME
echo   [1] Refit now (also happens by itself once a month)
echo   [2] Log today's probabilities now (the data update does it every day)
echo   [3] Show the forward record: correct / missed per group
set "vr_c="
set /p vr_c="Choose, Enter = back: "
if "%vr_c%"=="" goto menu
if "%vr_c%"=="1" python -m core.vol_regime --train
if "%vr_c%"=="2" python -m core.vol_regime --record
if "%vr_c%"=="3" python -m core.vol_regime
pause
goto menu

:sessionsplit
echo.
echo   SESSION SPLIT
echo   [1] Refit the models (GPU env torch_gpu if present, else this Python; monthly)
echo   [2] Log today's calls now (the data update does it every day)
echo   [3] Show the forward record: correct / missed per market and call
set "ss_c="
set /p ss_c="Choose, Enter = back: "
if "%ss_c%"=="" goto menu
set "SS_PY=python"
if exist "%USERPROFILE%\anaconda3\envs\torch_gpu\python.exe" set "SS_PY=%USERPROFILE%\anaconda3\envs\torch_gpu\python.exe"
if "%ss_c%"=="1" "%SS_PY%" -m core.session_split --train
if "%ss_c%"=="2" python -m core.session_split --record
if "%ss_c%"=="3" python -m core.session_split
pause
goto menu

:strength
python -m core.rel_strength --record
pause
goto menu

:analyst
cls
echo  ANALYST AGENT - an opinion formed without seeing the ensemble's.
echo.
echo    [S] Score      standings against the three baselines, and the verdict
echo    [B] Backfill   fill outcomes whose horizon has elapsed
echo    [F] Fit table  refit payoff_stats.json from prediction_log
echo    [R] Run        one judgment per eligible asset  (COSTS MONEY: one LLM
echo                   call per asset, plus an earnings scan over the map)
echo    [W] Watch      start the Web UI on the analyst page
echo    [I] Intraday   the NEXT session: direction, gap, range, stand aside,
echo                   and their accuracy (run it before the session opens)
echo    [A] Auto       the scout picks the assets, then a run and a daily report
echo                   in reports\analyst_DATE.md  (COSTS MONEY)
echo    [L] Learn      write a lesson from every scored call
echo    [M] Models     which LLM each role uses: local, Ollama Cloud, Claude Code,
echo                   Anthropic, OpenAI; cloud key; GPU guard; limits; auto in loop
echo    [H] Hunt       find new RAW data sources on the web for a market; code
echo                   keeps only those that return fresh dated numbers
echo    [D] Sources    the source registry: list, switch off/on, re-check
echo    [X] Macro      today's top-down view from raw data (auto builds it too)
echo.
set "an_choice="
set /p an_choice="Choose, Enter = back: "
if /i "%an_choice%"=="I" goto analyst_intraday
if /i "%an_choice%"=="S" goto analyst_score
if /i "%an_choice%"=="B" goto analyst_backfill
if /i "%an_choice%"=="R" goto analyst_run
if /i "%an_choice%"=="F" goto analyst_fit
if /i "%an_choice%"=="W" goto analyst_watch
if /i "%an_choice%"=="M" goto analyst_models
if /i "%an_choice%"=="A" goto analyst_auto
if /i "%an_choice%"=="L" goto analyst_learn
if /i "%an_choice%"=="H" goto analyst_hunt
if /i "%an_choice%"=="D" goto analyst_sources
if /i "%an_choice%"=="X" goto analyst_macro
goto menu

:analyst_hunt
echo.
echo  The hunter brain ([M] role "hunter") searches the web for free raw data
echo  endpoints; each one is fetched and kept only if it parses as dated numbers,
echo  is fresh, and is not a ratings or forecast site.
echo    [1] all markets  [2] us  [3] ru  [4] eu  [5] crypto  [6] commodity
echo    [7] fx           [8] macro
set "hu_m="
set /p hu_m="Market, Enter = back: "
set "hu_mk="
if "%hu_m%"=="1" set "hu_mk=all"
if "%hu_m%"=="2" set "hu_mk=us"
if "%hu_m%"=="3" set "hu_mk=ru"
if "%hu_m%"=="4" set "hu_mk=eu"
if "%hu_m%"=="5" set "hu_mk=crypto"
if "%hu_m%"=="6" set "hu_mk=commodity"
if "%hu_m%"=="7" set "hu_mk=fx"
if "%hu_m%"=="8" set "hu_mk=macro"
if "%hu_mk%"=="" goto analyst
python analyst.py hunt --market %hu_mk%
pause
goto analyst

:analyst_sources
python analyst.py sources
echo.
echo    [1] switch a source off   [2] switch it back on   [3] re-check all
set "so_c="
set /p so_c="Choose, Enter = back: "
set "so_n="
if "%so_c%"=="1" set /p so_n="Source name: "
if "%so_c%"=="1" if not "%so_n%"=="" python analyst.py sources --off "%so_n%"
if "%so_c%"=="2" set /p so_n="Source name: "
if "%so_c%"=="2" if not "%so_n%"=="" python analyst.py sources --on "%so_n%"
if "%so_c%"=="3" python analyst.py sources --recheck
if not "%so_c%"=="" pause
goto analyst

:analyst_macro
python analyst.py macro
pause
goto analyst

:analyst_learn
python analyst.py learn
pause
goto analyst

:analyst_auto
echo.
echo  The scout looks at the biggest moves, your recent misses and assets not
echo  judged lately, picks a few, and the analyst judges them.
echo.
set "au_flag="
set "au_n="
set /p au_n="How many assets, Enter = the [M] setting or 5: "
if not "%au_n%"=="" set "au_flag=--max-assets %au_n%"
echo    Mode: [1] solo   [2] team.  Enter = the default mode from [M]
set "au_m="
set /p au_m="Mode: "
if "%au_m%"=="1" set "au_flag=%au_flag% --mode solo"
if "%au_m%"=="2" set "au_flag=%au_flag% --mode team"
echo    Depth: [1] brief  [2] full  [3] deep.  Enter = full for these assets
set "au_d="
set /p au_d="Depth: "
if "%au_d%"=="1" set "au_flag=%au_flag% --depth brief"
if "%au_d%"=="2" set "au_flag=%au_flag% --depth full"
if "%au_d%"=="3" set "au_flag=%au_flag% --depth deep"
echo.
set "au_ok="
set /p au_ok="Type YES to run: "
if /i not "%au_ok%"=="YES" goto analyst
python analyst.py auto %au_flag%
pause
goto analyst

:analyst_models
cls
echo  ANALYST MODELS - which LLM thinks for which role. Saved in .env.
echo  A role with nothing set uses the default; no default = GTRADE_AR_LLM.
echo.
python analyst.py brains
echo.
echo    [D] Default    one model for every role
echo    [R] Role       a model for one role
echo    [U] Unset      a role goes back to the default
echo    [K] Cloud key  OLLAMA_API_KEY for Ollama Cloud, typed hidden
echo    [P] Ping       one short call to each model, to check it answers
echo    [G] Local      every setting of local Ollama models: RAM, GPU, context,
echo                   mmap, KV cache, prompt cache, guards; numbered list
echo    [H] Hours      warn before a run longer than this many hours
echo    [N] Mode       default mode for runs: solo or team
echo    [X] Auto size  how many assets an auto run picks
echo    [O] Auto loop  run [A] Auto inside the LC loop cycle: on or off
echo    [K2] Hold      keep a long-horizon call until it resolves: on or off
echo    [C] Claude     Claude Code settings: model, calls per day, turns, timeout
echo    [F] Fallback   the brain that answers when Claude Code cannot
echo    [W] Web        web searches and page reads allowed per judgment
echo.
set "am="
set /p am="Choose, Enter = back: "
if /i "%am%"=="D" goto am_default
if /i "%am%"=="R" goto am_role
if /i "%am%"=="U" goto am_unset
if /i "%am%"=="K" goto am_key
if /i "%am%"=="P" goto am_ping
if /i "%am%"=="G" goto am_gpu
if /i "%am%"=="H" goto am_hours
if /i "%am%"=="N" goto am_mode
if /i "%am%"=="X" goto am_autosize
if /i "%am%"=="O" goto am_autoloop
if /i "%am%"=="K2" goto am_hold
if /i "%am%"=="C" goto am_claude
if /i "%am%"=="F" goto am_fallback
if /i "%am%"=="W" goto am_web
goto analyst

:am_claude
echo    Claude Code runs on your subscription, never the paid API. Each judgment
echo    is about 2-3 calls; over the daily limit the fallback brain answers.
echo    Enter keeps the current value.
call :pick_model claude-code ""
set "am_v=%gt_model%"
if not "%am_v%"=="" python analyst.py brains --set "GTRADE_ANALYST_CLAUDE_MODEL=%am_v%"
set "am_v="
set /p am_v="Calls per day (default 20): "
if not "%am_v%"=="" python analyst.py brains --set "GTRADE_ANALYST_CLAUDE_MAX_CALLS=%am_v%"
set "am_v="
set /p am_v="Turns per call, its own searches and reads (default 12): "
if not "%am_v%"=="" python analyst.py brains --set "GTRADE_ANALYST_CLAUDE_TURNS=%am_v%"
set "am_v="
set /p am_v="Seconds before a call is given up (default 600): "
if not "%am_v%"=="" python analyst.py brains --set "GTRADE_ANALYST_CLAUDE_TIMEOUT=%am_v%"
pause
goto analyst_models

:am_fallback
echo    Answers when Claude Code is over its daily limit or unavailable.
echo    Local ollama uses the GPU: during a training pick ollama-cloud.
echo    [0] none          no fallback: the run stops, the same command resumes (default)
call :am_pick
if "%am_p%"=="0" python analyst.py brains --set "GTRADE_ANALYST_FALLBACK=none"
if "%am_p%"=="0" pause
if "%am_p%"=="0" goto analyst_models
if "%am_spec%"=="" goto analyst_models
if /i "%am_prov%"=="claude-code" echo    The fallback cannot be claude-code itself.
if /i not "%am_prov%"=="claude-code" python analyst.py brains --set "GTRADE_ANALYST_FALLBACK=%am_spec%"
pause
goto analyst_models

:am_web
set "am_v="
set /p am_v="Web searches and page reads per judgment, 0 = none, Enter = 6: "
if "%am_v%"=="" set "am_v=6"
python analyst.py brains --set "GTRADE_ANALYST_WEB_CALLS=%am_v%"
pause
goto analyst_models

:pick_model
REM  %1 = provider, %2 = default id ("" = the provider's own). Sets gt_model.
python -m core.model_picker list %1
set "gt_ans="
set "gt_def=%~2"
if "%gt_def%"=="" set "gt_def=provider default"
set /p gt_ans="    Model: number or exact id, Enter = %gt_def%: "
python -m core.model_picker pick "%gt_ans%" "%TEMP%\gt_model.txt" %2
set "gt_model="
set /p gt_model=<"%TEMP%\gt_model.txt"
goto :eof

:am_pick
REM  Sets am_spec to provider:model, or leaves it empty on a blank answer.
set "am_spec="
echo    [1] ollama        local model on this machine
echo    [2] ollama-cloud  Ollama Cloud, needs the key from [K]
echo    [3] anthropic     [4] openai      (paid API)
echo    [5] claude-code   Claude Code on your subscription, no API bill
set "am_p="
set /p am_p="Provider: "
set "am_prov="
if "%am_p%"=="1" set "am_prov=ollama"
if "%am_p%"=="2" set "am_prov=ollama-cloud"
if "%am_p%"=="3" set "am_prov=anthropic"
if "%am_p%"=="4" set "am_prov=openai"
if "%am_p%"=="5" set "am_prov=claude-code"
if "%am_prov%"=="" goto :eof
if "%am_prov%"=="claude-code" goto am_pick_claude
call :pick_model %am_prov% ""
set "am_m=%gt_model%"
if "%am_m%"=="" (set "am_spec=%am_prov%") else (set "am_spec=%am_prov%:%am_m%")
goto :eof

:am_pick_claude
call :pick_model claude-code sonnet
set "am_m=%gt_model%"
if "%am_m%"=="" set "am_m=sonnet"
set "am_spec=claude-code:%am_m%"
goto :eof

:am_default
call :am_pick
if not "%am_spec%"=="" python analyst.py brains --set "default=%am_spec%"
pause
goto analyst_models

:am_role
echo    Solo run: solo.  Team run: lead macro fundamental technical news.
echo    Deep run: critic.  Also: scout memory hunter.
set "am_r="
set /p am_r="Role: "
if "%am_r%"=="" goto analyst_models
call :am_pick
if not "%am_spec%"=="" python analyst.py brains --set "%am_r%=%am_spec%"
pause
goto analyst_models

:am_unset
set "am_r="
set /p am_r="Role to reset, or default: "
if not "%am_r%"=="" python analyst.py brains --unset "%am_r%"
pause
goto analyst_models

:am_key
python analyst.py brains --cloud-key
pause
goto analyst_models

:am_ping
python analyst.py brains --ping
pause
goto analyst_models

:am_gpu
REM  One table for every local model (core/ollama_settings.py): the code reads
REM  it, this screen writes it. No per-model cases.
cls
echo  LOCAL MODELS - applies to [RS], [AN] and the loop. "-" = default in force.
echo.
python -m core.ollama_settings show
echo.
set "am_k="
set /p am_k="Number to change, Enter = back: "
if "%am_k%"=="" goto analyst_models
set "am_v="
set /p am_v="New value, Enter = back to the default: "
python -m core.ollama_settings set "%am_k%" "%am_v%"
pause
goto am_gpu

:am_mode
echo    [1] solo = one analyst   [2] team = four specialists and a lead
set "am_v="
set /p am_v="Default mode: "
if "%am_v%"=="1" python analyst.py brains --set "GTRADE_ANALYST_MODE=solo"
if "%am_v%"=="2" python analyst.py brains --set "GTRADE_ANALYST_MODE=team"
pause
goto analyst_models

:am_autosize
set "am_v="
set /p am_v="Assets per auto run, Enter = 5: "
if "%am_v%"=="" set "am_v=5"
python analyst.py brains --set "GTRADE_ANALYST_AUTO_MAX=%am_v%"
pause
goto analyst_models

:am_hold
echo    Off (default): every run re-judges long calls and records the revision,
echo    so [S] Score shows whether revising helps accuracy. On: a call stays.
set "am_v="
set /p am_v="Hold long calls, Y = on, N = off: "
if /i "%am_v%"=="Y" python analyst.py brains --set "GTRADE_ANALYST_HOLD_CALLS=1"
if /i "%am_v%"=="N" python analyst.py brains --set "GTRADE_ANALYST_HOLD_CALLS=0"
pause
goto analyst_models

:am_autoloop
echo    On = every LC loop cycle also runs the analyst auto step. It costs LLM calls.
set "am_v="
set /p am_v="Auto in loop, Y = on, N = off: "
if /i "%am_v%"=="Y" python analyst.py brains --set "GTRADE_ANALYST_AUTO=1"
if /i "%am_v%"=="N" python analyst.py brains --set "GTRADE_ANALYST_AUTO=0"
pause
goto analyst_models

:am_hours
set "am_v="
set /p am_v="Warn when a run would take more than N hours, Enter = 8: "
if "%am_v%"=="" set "am_v=8"
python analyst.py brains --set "GTRADE_ANALYST_MAX_HOURS=%am_v%"
pause
goto analyst_models

:analyst_score
python analyst.py score
pause
goto analyst

:analyst_intraday
echo.
echo    [R] Run        one judgment of the next session per asset (COSTS MONEY)
echo    [S] Score      fill finished sessions, then accuracy per question
echo    [H] History    judge past sessions to get a verdict now, then [S].
echo                   Only dates after the model's knowledge cutoff; no
echo                   news or calendar on past dates, so stand-aside is not tested
echo.
echo    Run it BEFORE the session opens: Asia-Pacific after the US close
echo    (about 23:00-00:00 MSK), MOEX before 10:00 MSK.
echo.
set "in_choice="
set /p in_choice="Choose, Enter = back: "
if /i "%in_choice%"=="S" goto analyst_intraday_score
set "in_back="
if /i "%in_choice%"=="H" goto analyst_intraday_history
if /i not "%in_choice%"=="R" goto analyst
:analyst_intraday_ask
echo.
set "in_assets="
set /p in_assets="Assets (comma-separated), Enter = intraday panel: "
echo.
echo    [1] anthropic   [2] openai   [3] ollama   [4] ollama-cloud
echo    [5] claude-code (subscription, no API bill; model: sonnet or opus)
echo    Enter = the models set in [M] Models
set "in_llm="
set /p in_llm="Model provider: "
set "in_flag="
if "%in_llm%"=="1" set "in_flag=--llm anthropic"
if "%in_llm%"=="2" set "in_flag=--llm openai"
if "%in_llm%"=="3" set "in_flag=--llm ollama"
if "%in_llm%"=="4" set "in_flag=--llm ollama-cloud"
if "%in_llm%"=="5" set "in_flag=--llm claude-code"
set "in_name="
if not "%in_flag%"=="" call :pick_model %in_flag:~6% ""
if not "%in_flag%"=="" set "in_name=%gt_model%"
if not "%in_name%"=="" set "in_flag=%in_flag% --model "%in_name%""
echo.
set "in_ok="
set /p in_ok="Type YES to run: "
if /i not "%in_ok%"=="YES" goto analyst
if "%in_assets%"=="" (python analyst.py intraday %in_flag% %in_back%) else (python analyst.py intraday --assets "%in_assets%" %in_flag% %in_back%)
pause
goto analyst

:analyst_intraday_history
REM  The date floor stays set in this window; only a rewound run reads it.
echo.
set "in_n=65"
set /p in_n="Past sessions to judge, Enter = 65: "
set "GTRADE_ANALYST_REWIND_FROM=2026-07-01"
echo    Start from the day after the model's knowledge cutoff, or it may
echo    already know what happened. Claude Opus 5.5: June 2026.
set /p GTRADE_ANALYST_REWIND_FROM="Judge dates from (YYYY-MM-DD), Enter = 2026-07-01: "
set "in_back=--back %in_n%"
goto analyst_intraday_ask

:analyst_intraday_score
python analyst.py intraday-score
pause
goto analyst

:analyst_backfill
python analyst.py backfill
pause
goto analyst

:analyst_run
echo.
echo This spends money: one LLM call per asset judged. GTRADE_ANALYST=0
echo disables the agent entirely if you would rather it never ran.
echo.
set "an_assets="
set /p an_assets="Assets (comma-separated), Enter = watchlist + earnings today: "
echo.
echo    [1] anthropic   [2] openai   [3] ollama   [4] ollama-cloud
echo    [5] claude-code (subscription, no API bill; model: sonnet or opus)
echo    Enter = the models set in [M] Models
set "an_llm="
set /p an_llm="Model provider: "
set "an_flag="
if "%an_llm%"=="1" set "an_flag=--llm anthropic"
if "%an_llm%"=="2" set "an_flag=--llm openai"
if "%an_llm%"=="3" set "an_flag=--llm ollama"
if "%an_llm%"=="4" set "an_flag=--llm ollama-cloud"
if "%an_llm%"=="5" set "an_flag=--llm claude-code"
set "an_name="
REM  An exact model id, not a nickname: it is passed through to the SDK.
REM  Showing the shape here because "opus 5" reads like a valid answer and
REM  is not one, and the run only finds out after the YES.
if not "%an_flag%"=="" call :pick_model %an_flag:~6% ""
if not "%an_flag%"=="" set "an_name=%gt_model%"
REM  QUOTED. Unquoted, a model id with a space in it reached argparse as two
REM  arguments and the run died with "unrecognized arguments" after the YES,
REM  which is the most expensive moment to find a typo.
if not "%an_name%"=="" set "an_flag=%an_flag% --model "%an_name%""
echo.
echo    Horizon = how many trading days ahead the call is for: 1 = next close,
echo    5 = a week, 20 = a month. LONG 20d means "higher in 20 trading days".
echo    Several at once, e.g. 1,5,20: one LLM call per asset per horizon.
set "an_hz="
set /p an_hz="Horizons in trading days, Enter = 1: "
if not "%an_hz%"=="" set "an_flag=%an_flag% --horizons "%an_hz%""
echo.
echo    Mode: [1] solo = one analyst   [2] team = four specialists and a lead,
echo    about five times the calls per asset. Enter = the default mode from [M].
set "an_m="
set /p an_m="Mode: "
if "%an_m%"=="2" set "an_flag=%an_flag% --mode team"
echo.
echo    Depth: [1] brief  [2] full  [3] deep = full plus a critic that argues
echo    against the verdict, one more call per asset. Enter = full for named
echo    assets, brief for a sweep.
set "an_d="
set /p an_d="Depth: "
if "%an_d%"=="1" set "an_flag=%an_flag% --depth brief"
if "%an_d%"=="2" set "an_flag=%an_flag% --depth full"
if "%an_d%"=="3" set "an_flag=%an_flag% --depth deep"
echo.
echo    Calls longer than one day are re-judged on every run and recorded as
echo    revisions, so [S] Score can compare them. Only when [M] [K2] holds them
echo    does this matter: y = replace held calls anyway.
set "an_rv="
set /p an_rv="Replace held calls? y/N: "
if /i "%an_rv%"=="y" set "an_flag=%an_flag% --revise"
echo.
set "an_ok="
set /p an_ok="Type YES to run: "
if /i not "%an_ok%"=="YES" goto analyst
if "%an_assets%"=="" (python analyst.py run %an_flag%) else (python analyst.py run --assets "%an_assets%" %an_flag%)
pause
goto analyst

:analyst_fit
echo.
echo train_payoff.py OVERWRITES payoff_stats.json on every run. If this fit
echo covers fewer assets than the last one, the fuller table is gone.
echo.
set "fit_ok="
set /p fit_ok="Type YES to refit: "
if /i not "%fit_ok%"=="YES" goto analyst
python train_payoff.py
pause
goto analyst

:auto_research
cls
echo Hands over to auto_research.bat, which has its own menu (mode, proposer,
echo budget, objective, score basis). It never touches production: candidates
echo train into temp dirs and nothing is adopted without you.
echo.
REM  setlocal so the agent's GTRADE_* choices (extra columns,
REM  objective) die with it. Without this they would leak into whatever the
REM  main menu runs next, and a later Train would silently pick them up.
setlocal
call auto_research.bat
endlocal
goto menu

:auto_loop
cls
echo =======================================================
echo   AUTONOMOUS CYCLE  (search - A/B - adopt)
echo =======================================================
echo Runs the three phases in sequence and keeps cycling until something is
echo adopted, a phase fails, or you stop it. A failed A/B is not an ending: the
echo next cycle takes the next candidate, and when none is left it searches again.
echo.
echo It STOPS before the retrain and prints the full report plus the genome.
echo Production is untouched until you run the retrain yourself.
echo.
echo Stop it later with [ALS], or from any prompt: python auto_loop.py --stop
echo Its stage is also on the /research page while it runs.
echo.
REM  setlocal so the campaign's GTRADE_* choices die with the run. The main menu
REM  stays on the base env, and a leaked score basis or label mode would be
REM  picked up by a later Train from this same window.
setlocal
REM  The GPU env must be active BEFORE python starts: auto_loop spawns every
REM  train_hybrid through sys.executable, so the whole tree inherits this
REM  interpreter and this PATH, which is where the CUDA/cuDNN DLLs live. Without
REM  it the entire night runs on the CPU and nobody notices until morning.
call "%~dp0activate_env.bat"

echo [0] Campaign. The score basis and the objective decide HOW a result is
echo     judged, so they are frozen once a campaign starts - choosing them after
echo     seeing a verdict is a search for a verdict that passes, not a
echo     measurement. That is why they are asked here and nowhere else.
echo     1 = continue the current campaign (default)
echo     2 = start a NEW one (re-freezes; the archive is kept unless the
echo         SEARCH basis itself moves)
set "NEWC=1"
set /p "NEWC=    choice [1]: "
set "NEWCFLAG="
if not "%NEWC%"=="2" goto :al_director

echo.
echo [0a] Score basis: WHICH number the objective is applied to.
echo     1 = net_auc  (default) the nets' own AUC over all folds. The basis for
echo         any neural work: a rank statistic, so it does not inherit the Score's
echo         irreproducibility on this GPU (same seed, 0.45 to 1.52 apart).
echo     2 = ens_auc  ensemble AUC as a level. Use when a change moves BOTH
echo         learners, where net_gain would reward simply damaging CatBoost.
echo     3 = net_gain ensemble AUC minus CatBoost's: what the nets add. Use when
echo         the nets are given a target other than direction.
echo     4 = raw      the ensemble Score (a backtest of discrete signals).
echo     5 = neural   ensemble Score minus a CatBoost-only run.
echo     6 = trade_t  the SAME trades the Score is built from, pooled over the
echo         folds as a t statistic. Not a proxy: the identical backtest without
echo         the two steps that carry its noise (a MAX drawdown over ~80 trades
echo         at weight 0.5, and a median of five composites). Measured 2026-09-03
echo         on ASML: four seeds moved the Score 42 percent and this 11.5.
echo     7 = ens_acc  the ensemble's fold-averaged ACCURACY: how often it is
echo         right, not how well it ranks. Same near-0.5 scale as the AUC bases,
echo         so the same adoption floor. Note the CB_Acc column in the quality
echo         report is NOT this: that one is the champion fold's, an argmax over
echo         folds, and its top quartile measured 0.6356 offline but 0.4820 live.
set "BAS=1"
set /p "BAS=    choice [1]: "
set "GTRADE_AR_SCORE_BASIS=net_auc"
if "%BAS%"=="2" set "GTRADE_AR_SCORE_BASIS=ens_auc"
if "%BAS%"=="3" set "GTRADE_AR_SCORE_BASIS=net_gain"
if "%BAS%"=="4" set "GTRADE_AR_SCORE_BASIS=raw"
if "%BAS%"=="5" set "GTRADE_AR_SCORE_BASIS=neural"
if "%BAS%"=="6" set "GTRADE_AR_SCORE_BASIS=trade_t"
if "%BAS%"=="7" set "GTRADE_AR_SCORE_BASIS=ens_acc"
REM  The SCREEN stays derived: on a net basis the CB-only screen stubs every net
REM  to a constant, so every candidate screens identically and net levers get
REM  thrown away on CatBoost's opinion. The ILLUMINATION is asked below, but only
REM  where both answers are real: on a Score basis full illumination would rank
REM  noise, because net training does not reproduce here, and auto_loop refuses
REM  that pairing - so 4, 5 and 6 keep cb and skip the question.
set "GTRADE_AR_SCREEN=0"
set "GTRADE_AR_ILLUM=full"
if "%BAS%"=="4" set "GTRADE_AR_SCREEN=1"
if "%BAS%"=="4" set "GTRADE_AR_ILLUM=cb"
if "%BAS%"=="5" set "GTRADE_AR_SCREEN=1"
if "%BAS%"=="5" set "GTRADE_AR_ILLUM=cb"
if "%BAS%"=="4" goto :illum_done
if "%BAS%"=="5" goto :illum_done

echo.
echo [0a2] Search illumination: what the ARCHIVE is scored on, i.e. which
echo     genomes ever become elites.
echo     1 = full (default) trains the tier assets with REAL nets, about 545s a
echo         genome. The only setting under which a net lever can become an
echo         elite: the basis you just picked decides what gets illuminated.
echo     2 = cb   the CatBoost-only screen, about 43s a genome, 12x cheaper.
echo         Every net member is stubbed to a constant 0.5, so every elite is a
echo         pure CatBoost pick and the basis only re-scores the final gate.
echo     Clear _qd_archive.json when you switch: Score-scale fitness never
echo     loses to AUC-scale fitness, so the two do not share an archive.
set "ILL=1"
set /p "ILL=    choice [1]: "
if "%ILL%"=="2" set "GTRADE_AR_ILLUM=cb"
:illum_done

echo.
echo [0b] Objective: how the per-asset held-out lifts reduce to ONE number.
echo     1 = mean (default)   2 = min (lift the floor)   3 = median (robust)
echo     4 = cvar (mean of the worst quarter)   5 = sharpe (consistency)
echo     6 = trimmed (no extremes)
set "OBJ=1"
set /p "OBJ=    choice [1]: "
set "GTRADE_AR_OBJECTIVE=mean"
if "%OBJ%"=="2" set "GTRADE_AR_OBJECTIVE=min"
if "%OBJ%"=="3" set "GTRADE_AR_OBJECTIVE=median"
if "%OBJ%"=="4" set "GTRADE_AR_OBJECTIVE=cvar"
if "%OBJ%"=="5" set "GTRADE_AR_OBJECTIVE=sharpe"
if "%OBJ%"=="6" set "GTRADE_AR_OBJECTIVE=trimmed_mean"
set "NEWCFLAG=--new-campaign"
echo.
echo [0c] Decision basis: WHICH number an ADOPTION is judged on. It need not be
echo     the one the search optimises. The search basis is picked for signal to
echo     noise; this one decides what counts as an improvement to production.
echo     Measured 2026-08-18: over one holdout, mean Net_AUC +0.036 while mean
echo     Score was -1.85, rank correlation -0.24. The A/B passed and the retrain
echo     it authorised kept the champion on 23 of the first 29 assets.
echo     1 = ens_acc, prediction ACCURACY (recommended, default). What
echo         champions have been promoted on since 2026-09-12, so an adoption
echo         is judged in the units the rest of the system already runs on.
echo         Named outright rather than "same as the search", because the
echo         search basis above defaults to net_auc and that is a proxy: over
echo         one holdout its rank correlation to the target was -0.24.
echo         Adoption floor 0.005.
echo     2 = raw Score, the TRADING result after costs. It is the only basis
echo         that prices what production does with a call, and it was the
echo         default until 2026-09-21. Why it is no longer: the same genome at
echo         one seed scored 0.45 to 1.52 apart on this GPU, wider than its own
echo         0.5 floor, and on 339 of 839 assets the Score is the -999 "too few
echo         trades" marker rather than a number. Pick it when the question
echo         really is about money, knowing the verdict carries that noise.
echo     3 = same as the search basis (the behaviour before this existed)
echo     4 = direction edge without noise days (Dir_Edge_Clean), the shared
echo         yardstick: accuracy on the next bar's direction over "always the
echo         validation majority". RECOMMENDED since 2026-09-29: ens_acc (1) is
echo         accuracy on each candidate's own label and cannot compare labels.
set "DEC=4"
set /p "DEC=    choice [4]: "
set "GTRADE_AR_DECISION_BASIS=dir_edge_clean"
if "%DEC%"=="1" set "GTRADE_AR_DECISION_BASIS=ens_acc"
if "%DEC%"=="2" set "GTRADE_AR_DECISION_BASIS=raw"
if "%DEC%"=="3" set "GTRADE_AR_DECISION_BASIS="
REM  Not asked, because there is one right answer. tier_neural_floor() is
REM  2 * neural_floor(), and neural_floor() is -inf on every net basis, so the
REM  tier check that refuses a genome for starving the nets never fires on the
REM  campaigns that most need it. Writing the documented default out re-arms
REM  it. It filters what reaches the gate and never changes what a result must
REM  clear there.
set "GTRADE_AR_TIER_NEURAL_MIN=-1.0"

echo.
echo [0d] Gate size: how many assets a verdict is measured over. dScore has a
echo     standard deviation near 3.74 per asset, so a gate of n resolves about
echo     2.8 * 3.74 / sqrt(n):
echo         14 -^> +2.80      40 -^> +1.66      80 -^> +1.17
echo     The one genome ever adopted, A, measured +1.63 - under the resolution
echo     of the 14 it was measured with. Both gates move together: the search's
echo     own (GTRADE_AR_HELDOUT, which decides what is even offered) and the
echo     final A/B's. The search gate GROWS, keeping every asset already in it,
echo     so earlier runs stay comparable.
echo     Cost per arm, measured 2026-08-13: 33 min at 14, so ~95 at 40.
echo     1 = 40 (recommended)   2 = 14 (as before)   3 = 80   4 = other
echo     5 = neural: the 14 assets whose stacker actually leans on the nets.
echo         Measured from the ^|coef^| shares in models/*_meta.pkl: those
echo         assets give the neural members .54-.69 of the stacker's weight,
echo         against a .17 median on the standard gate, where ADA is .05 and
echo         MSFT .08. A neural change measured on the standard gate is
echo         measured mostly where the nets barely matter. Use this to SEE a
echo         neural effect, not to adopt one: the set is biased by
echo         construction, so a winner here still has to clear a normal gate.
set "GS=1"
set /p "GS=    choice [1]: "
if "%GS%"=="5" goto gate_neural
set "GATE_N=40"
if "%GS%"=="2" set "GATE_N=14"
if "%GS%"=="3" set "GATE_N=80"
if "%GS%"=="4" set /p "GATE_N=    assets [40]: "
if "%GATE_N%"=="" set "GATE_N=40"
set "GTRADE_AB_HOLDOUT_N=%GATE_N%"
echo     building the search gate list for %GATE_N% assets...
python ab_build.py --search-gate %GATE_N% --out _search_gate.txt
if errorlevel 1 (
  echo     could not build it; leaving the search gate as it was.
) else (
  set /p GTRADE_AR_HELDOUT=<_search_gate.txt
)
goto gate_done

:gate_neural
REM The neural-diagnostic holdout lives in auto_research.heldout_assets()
REM and was reachable only by setting the variable by hand, because the
REM block above overwrote it from _search_gate.txt on every campaign start.
REM Both gates stay on the same 14 assets so the search and the A/B read
REM the same set.
set "GTRADE_AR_HELDOUT=neural"
set "GTRADE_AB_HOLDOUT_N=14"
echo     search gate: neural-diagnostic set, 14 assets, for MEASURING nets.

:gate_done
echo.
echo     New campaign: search basis %GTRADE_AR_SCORE_BASIS%, objective %GTRADE_AR_OBJECTIVE%,
echo     screen %GTRADE_AR_SCREEN% (derived from the basis), illumination %GTRADE_AR_ILLUM%.
echo     The search archive is kept: only a move of the SEARCH basis sets it aside.
:al_director

echo.
echo [1] Campaign director: who picks the axis, mode, budget and the rest each
echo     cycle. None of them can touch the score basis or the objective - those
echo     are frozen for the campaign, and only a written new-campaign request
echo     can move them.
echo     1 = off (default: the campaign in auto_loop.py is used as written)
echo     2 = LLM
echo     3 = RL bandit over cycle recipes
echo     4 = alternate: LLM on even cycles, RL on odd (the comparison run)
set "DIR=1"
set /p "DIR=    choice [1]: "
set "GTRADE_AR_DIRECTOR=0"
set "GTRADE_AR_DIRECTOR_MODE=llm"
REM Parenthesised: in cmd an unparenthesised "if cond set A & set B" runs the
REM SECOND set unconditionally, which would put every run into RL mode.
if "%DIR%"=="2" set "GTRADE_AR_DIRECTOR=1"
if "%DIR%"=="3" ( set "GTRADE_AR_DIRECTOR=1" & set "GTRADE_AR_DIRECTOR_MODE=rl" )
if "%DIR%"=="4" ( set "GTRADE_AR_DIRECTOR=1" & set "GTRADE_AR_DIRECTOR_MODE=alternate" )

echo.
echo [2] Search proposer: what suggests each candidate genome INSIDE a search.
echo     Separate from the director, which chooses what the search is about.
echo     1 = evolutionary (default, no LLM, no API key)
echo     2 = LLM-guided (adds the "llm" arm to the RL scheduler)
set "PRP=1"
set /p "PRP=    choice [1]: "
set "GTRADE_AR_PROPOSER=evolutionary"
if "%PRP%"=="2" set "GTRADE_AR_PROPOSER=llm"

echo.
echo [3] Research wiki: after each run an LLM distils the findings journal into
echo     topic pages the proposer then reads, so learning compounds across runs.
echo     1 = on (default)   2 = off
set "WK=1"
set /p "WK=    choice [1]: "
set "GTRADE_AR_WIKI=1"
if "%WK%"=="2" set "GTRADE_AR_WIKI=0"

REM  THREE consumers can need a model: the director, the search proposer and the
REM  wiki. Ask once, and ask whenever ANY of them is on. The model used to be
REM  asked for under the director alone, so a default run - director off, wiki on
REM  - still called an LLM every cycle, with the provider and model coming from
REM  .env instead of from this menu.
set "NEEDLLM=0"
REM The RL director asks no model anything, so it does not by itself need one.
if "%GTRADE_AR_DIRECTOR_MODE%"=="llm" if "%GTRADE_AR_DIRECTOR%"=="1" set "NEEDLLM=1"
if "%GTRADE_AR_DIRECTOR_MODE%"=="alternate" set "NEEDLLM=1"
if "%GTRADE_AR_PROPOSER%"=="llm" set "NEEDLLM=1"
if "%GTRADE_AR_WIKI%"=="1" set "NEEDLLM=1"
REM  Set unconditionally and never left blank: cmd's  set "VAR="  DELETES the
REM  variable, and the agent's load_dotenv then refills a MISSING key from .env,
REM  which is how a 17 GB model once got pinned on a 15.7 GB machine.
set "GTRADE_AR_LLM=ollama"
set "GTRADE_AR_LLM_MODEL=auto"
set "GTRADE_AR_LLM_BASE_URL=http://127.0.0.1:11434/v1"
set "GTRADE_AR_LLM_MAX_TOKENS=8000"
set "GTRADE_AR_LLM_TIMEOUT=3600"
if "%NEEDLLM%"=="0" goto :al_budget

echo.
echo [4] Which model serves them?
echo     1 = local Ollama (default, free, nothing leaves the machine)
echo     2 = Anthropic API (needs ANTHROPIC_API_KEY)
echo     3 = OpenAI API (needs OPENAI_API_KEY)
echo     4 = Ollama Cloud (needs OLLAMA_API_KEY from [AN] Models [K]; no load here)
set "DLM=1"
set /p "DLM=    choice [1]: "
set "dlm_p=%GTRADE_AR_LLM%"
set "dlm_d=auto"
if "%DLM%"=="2" set "GTRADE_AR_LLM=anthropic" & set "dlm_p=anthropic"
if "%DLM%"=="3" set "GTRADE_AR_LLM=openai" & set "dlm_p=openai"
if "%DLM%"=="4" set "GTRADE_AR_LLM_BASE_URL=https://ollama.com" & set "dlm_p=ollama-cloud" & set "dlm_d=gpt-oss:120b"
if "%DLM%"=="1" echo     auto = the first gemma, else the first installed.
call :pick_model %dlm_p% %dlm_d%
if not "%gt_model%"=="" set "GTRADE_AR_LLM_MODEL=%gt_model%"
echo.
echo     Seconds allowed for ONE call. A large local model on CPU needs far more
echo     than the 600s SDK default, and a timeout is not retried, so a value that
echo     is too small costs that model its whole contribution for the run.
set /p "GTRADE_AR_LLM_TIMEOUT=    timeout seconds [3600]: "
:al_budget

echo.
echo [5] Search iterations per cycle: how many NEW genomes each search phase
echo     trains and places in the archive. Nothing already in the tried registry
echo     is re-tested, so the budget only buys unseen candidates. At the campaign
echo     settings a genome costs roughly 9 minutes, so 15 is about 2 hours.
set "ALB=15"
set /p "ALB=    iterations [15]: "
echo.
echo [6] Deadline in hours. 0 = none, which is what "keep going until something
echo     is adopted" means. Any number stops it early, even mid-campaign.
set "ALH=0"
set /p "ALH=    hours [0]: "

echo.
echo ------------------------------------------------------------
if "%GTRADE_AR_DIRECTOR%"=="1" echo   director=%GTRADE_AR_DIRECTOR_MODE%   proposer=%GTRADE_AR_PROPOSER%   wiki=%GTRADE_AR_WIKI%
if not "%GTRADE_AR_DIRECTOR%"=="1" echo   director=off   proposer=%GTRADE_AR_PROPOSER%   wiki=%GTRADE_AR_WIKI%
if "%NEEDLLM%"=="1" echo   llm=%GTRADE_AR_LLM% @ %GTRADE_AR_LLM_BASE_URL%   model=%GTRADE_AR_LLM_MODEL%   timeout=%GTRADE_AR_LLM_TIMEOUT%s
if "%NEEDLLM%"=="0" echo   llm=not used by this configuration
if "%NEWC%"=="2" echo   NEW campaign: search=%GTRADE_AR_SCORE_BASIS%  decision=%GTRADE_AR_DECISION_BASIS%  objective=%GTRADE_AR_OBJECTIVE%
if not "%NEWC%"=="2" echo   campaign=continuing the frozen one (see [ALS] for what it is)
echo   budget=%ALB% per cycle   deadline=%ALH% h
echo ------------------------------------------------------------
set "GO=Y"
set /p "GO=Start? [Y/n]: "
if /i "%GO%"=="n" goto :al_done
python auto_loop.py --budget %ALB% --hours %ALH% %NEWCFLAG%
:al_done
endlocal
pause
goto menu

:auto_loop_status
cls
echo Where the autonomous cycle stands. The same stage is on the /research page.
echo.
python auto_loop.py --status
echo.
echo   [1] back (default)   [2] ask a running loop to stop after its phase
set "ALS=1"
set /p "ALS=    choice [1]: "
if "%ALS%"=="2" python auto_loop.py --stop
pause
goto menu

:loop_cycle
cls
echo Daily pipeline (data, predict, reconcile) plus a drift scan. Proposals
echo appear on the /loop page; nothing retrains without your approval.
echo.
python loop_cycle.py
pause
goto menu

:recalibrate
cls
echo Refits the global live-calibration layer from verified outcomes and
echo REPLACES models\live_calib_global.pkl. Weekly is enough. Delete that file
echo to roll back to the raw model probabilities.
echo.
python recalibrate_live.py
pause
goto menu

:policy_status
cls
echo What every policy layer concluded, and what it was worth on the signals
echo production actually sent. Two different claims, kept apart on purpose: a
echo backtest verdict is not a live reading.
echo.
echo It also writes policy_status.json, which is what the /research page shows,
echo so the page never has to read every asset's bars on a request.
echo.
set /p PS_DAYS="Reconcile the last N trading days (Enter = all): "
if "%PS_DAYS%"=="" (python policy_status.py) else (python policy_status.py --days %PS_DAYS%)
set "PS_DAYS="
pause
goto menu

:timing_stage_b
cls
echo Fits a Q challenger to the ADOPTED timing rules and gates it against them,
echo not against the baseline: the rules already beat the baseline, so beating
echo it again would prove nothing.
echo.
echo Prints the correlation between what the fit maximises and what the gate
echo reads, beside the verdict. A verdict that arrives with a flat or negative
echo correlation is a coincidence until it replicates.
echo.
set /p TB_ITERS="Q iterations, one horizon rung each (Enter = 6): "
if "%TB_ITERS%"=="" set TB_ITERS=6
echo.
echo Rounds of data collection. Round 1 logs transitions under the ADOPTED
echo rules; each later round logs them under the Q the previous round fitted,
echo and the data accumulates. The environment is a deterministic replay with
echo no market impact, so a policy that never ran can be rolled out exactly -
echo which is why the states a trained Q actually visits are in the training
echo data by round two instead of being extrapolated from the rules' states.
set /p TB_ROUNDS="Collection rounds (Enter = 3, 1 = as before): "
if "%TB_ROUNDS%"=="" set TB_ROUNDS=3
echo.
echo Double estimator: two regressors on disjoint halves of the ASSETS, one
echo picking the next action and the other valuing it. The reward here is about
echo one basis point per bar under a daily return two orders of magnitude
echo larger, so nearly every difference a plain max finds between two actions
echo is noise, and a single Q both picks and believes it.
echo   1 = double (default)   2 = single Q (reproduces pre-2026-09-05 fits)
set "TB_DQ=1"
set /p "TB_DQ=    choice [1]: "
set "TB_SINGLE="
if "%TB_DQ%"=="2" set "TB_SINGLE=--single-q"
echo.
cmd /c ""%~dp0run_in_env.bat" python train_timing.py --stage b --iters %TB_ITERS% --rounds %TB_ROUNDS% %TB_SINGLE%"
set "TB_ITERS="
set "TB_ROUNDS="
set "TB_DQ="
set "TB_SINGLE="
pause
goto menu

:timing_online
cls
echo One online tick: refit the timing Q on the newest data and accept it only
echo if it stays near the adopted rules and beats the generation in shadow.
echo.
echo The anchor is the rules, permanently, never the previous generation. Two
echo losing generations in a row halt the schedule back to the rules.
echo.
echo Self-collection: what fraction of assets have their transitions
echo generated by the CURRENT accepted Q instead of by the rules. At 0 the
echo Q only ever sees the rules trajectory plus 10%% flipped actions, so it
echo learns to correct THEIR mistakes and never the states its own policy
echo reaches. Whatever you pick, agreement is still measured against the
echo rules: only the data moves, never the trust region.
echo     The floor is 0.80 and the live generation sits at 0.811, so there
echo     is 0.011 of headroom. Raise this one step at a time and watch the
echo     agreement in the journal. A run that falls through the floor is
echo     REJECTED, which costs the tick but does not count as a rollback.
echo     1 = 0.00 off (default)   2 = 0.10   3 = 0.25   4 = other
set "TO_SHARE=1"
set /p "TO_SHARE=    choice [1]: "
set "TO_VAL=0.0"
if "%TO_SHARE%"=="2" set "TO_VAL=0.10"
if "%TO_SHARE%"=="3" set "TO_VAL=0.25"
if "%TO_SHARE%"=="4" set /p "TO_VAL=    fraction [0.10]: "
if "%TO_VAL%"=="" set "TO_VAL=0.10"
echo.
cmd /c ""%~dp0run_in_env.bat" python train_timing_online.py --self-share %TO_VAL%"
set "TO_SHARE="
set "TO_VAL="
pause
goto menu

:direction_policy
cls
echo Asks the widest question in the system: should the ensemble's direction be
echo followed at all, above a given confidence. Fitted on the earlier live days
echo and judged on the later ones, paired over assets. Following is in the
echo search space, so the incumbent can win.
echo.
echo Fitted on LIVE outcomes, not on reconstructed history, because the two
echo disagree about the sign of the relationship this rule conditions on.
echo.
echo Nothing is served. It writes direction_report.json and no serve path
echo reads it.
echo.
set /p DR_DAYS="Live days to use (Enter = 120): "
if "%DR_DAYS%"=="" set DR_DAYS=120
python train_direction.py --days %DR_DAYS%
set "DR_DAYS="
pause
goto menu

:sizing_policy
cls
echo Fits how big a position should be, given the side something else already
echo chose. Exposure is MATCHED before scoring, so a rule cannot win by simply
echo holding more: a constant size scores exactly like the unit position.
echo.
echo Nothing here reaches serving. Production sizing is Kelly plus the Taleb
echo cap and this does not touch it.
echo.
set /p SZ_BUDGET="Search iterations (Enter = 300): "
if "%SZ_BUDGET%"=="" set SZ_BUDGET=300
python train_sizing.py --budget %SZ_BUDGET%
set "SZ_BUDGET="
pause
goto menu

:levels_policy
cls
echo Fits the levels multipliers (entry zone and stop, in ATR) over the history
echo of every asset at once, and writes levels_policy.json ONLY if a held-out
echo slice agrees. Otherwise production keeps the levels it has.
echo.
echo The timing policy is frozen while this runs: it already passed its own
echo gate, and fitting both at once would hide which half earned the result.
echo.
set /p TL_BUDGET="Search iterations (Enter = 300): "
if "%TL_BUDGET%"=="" set TL_BUDGET=300
python train_levels.py --budget %TL_BUDGET%
set "TL_BUDGET="
pause
goto menu

:timing_policy
cls
echo Fits the entry-timing policy from the live track record and writes
echo timing_policy.json. It only takes effect when GTRADE_TIMING_POLICY=1.
echo.
echo The search RESTARTS around its best whenever VAL has not improved for
echo N evaluations. Without that it stalls: measured 2026-09-06, sigma
echo falls to its floor by evaluation 60 of 400 and the rest resample one point,
echo so a 400-evaluation fit returned its 6th candidate. 0 = the old behaviour.
echo.
set /p TP_BUDGET="Search iterations (Enter = 300): "
if "%TP_BUDGET%"=="" set TP_BUDGET=300
set /p TP_PATIENCE="Restart after N stale evaluations (Enter = 40, 0 = never): "
if "%TP_PATIENCE%"=="" set TP_PATIENCE=40
echo.
echo Objective: what the fit maximises AND the gate judges. They must be the
echo same number; until 2026-09-05 they were not.
echo   1 = net   (net return per BAR, floor 0.0002 - what an account accrues)
echo   2 = score (profit - 0.5 maxDD + 0.1 winrate + 2.0 Sharpe, floor 0.5;
echo       reproduces every measurement made before 2026-09-05)
set "TP_OBJ=1"
set /p "TP_OBJ=    choice [1]: "
set "TP_OBJECTIVE=net"
if "%TP_OBJ%"=="2" set "TP_OBJECTIVE=score"
echo.
echo Which policy to fit (two separate policies, never mixed):
echo   1 = radar    on the main model's probability: timing_policy.json, the
echo       radar badges and prediction_log (every fit before 2026-10-27)
echo   2 = sessions on the session-split DAY probability, fitted on its walk-
echo       forward history, one parameter set per market, search maximising
echo       the mean: timing_policy_session.json, its own log and its own strip
echo       on the Sessions page. Measured 2026-10-27 at 0.25%% a leg, held-out
echo       slice: raw signal -6.2 bp a bar, refit +1.5 (ADOPT on RU, EU, US,
echo       commodities, forex). Builds the history first if missing (GPU,
echo       about an hour); run [SS] 1 before it for the US/commodities models.
set "TP_SIG=1"
set /p "TP_SIG=    choice [1]: "
set "TP_EXTRA="
set "TP_PY="
if not "%TP_SIG%"=="2" goto tp_run
if not exist "models\session_split\oof_day_RUS.pkl" (
  echo Building the walk-forward day history first...
  set "TP_PY=python"
  if exist "%USERPROFILE%\anaconda3\envs\torch_gpu\python.exe" set "TP_PY=%USERPROFILE%\anaconda3\envs\torch_gpu\python.exe"
  call "%%TP_PY%%" -m core.session_split --oof
)
set "TP_EXTRA=--signal session --by-market --fitness mean"
:tp_run
python train_timing.py --budget %TP_BUDGET% --patience %TP_PATIENCE% --objective %TP_OBJECTIVE% %TP_EXTRA%
set "TP_BUDGET="
set "TP_PATIENCE="
set "TP_OBJ="
set "TP_OBJECTIVE="
set "TP_SIG="
set "TP_EXTRA="
pause
goto menu

:ab_configure
cls
echo.
echo  The FLOOR is the smallest effect worth adopting. It decides whether
echo  this holdout can answer at all: the assets needed grow with the
echo  SQUARE of the floor, so halving it costs four times the assets.
echo.
echo  Leave it blank for the adoption floor of the decision basis. Raise it
echo  only when the effect you are chasing is well above it - a floor picked
echo  to make a run start is a floor that answers a question nobody asked.
echo.
echo  If the run refuses on power, it prints which floors this holdout CAN
echo  resolve. Come back here and type one of them.
echo.
echo  The BASIS is the number this verdict is read in. This menu used to ask
echo  nothing and fall back to raw Score, so an A/B started here judged a
echo  campaign that searched on accuracy in Score units.
echo     1 = ens_acc, prediction ACCURACY (default). What champions have been
echo         promoted on since 2026-09-12. Adoption floor 0.005.
echo     2 = raw Score after costs. Floor 0.5, and the same genome at one seed
echo         scored 0.45 to 1.52 apart on this GPU - wider than that floor.
echo     3 = whatever the last campaign set (leave the environment alone).
echo     4 = direction edge without noise days (Dir_Edge_Clean), the shared
echo         yardstick across labels. RECOMMENDED since 2026-09-29.
set "AB_BAS=4"
set /p "AB_BAS=    choice [4]: "
set "GTRADE_AR_DECISION_BASIS=dir_edge_clean"
if "%AB_BAS%"=="1" set "GTRADE_AR_DECISION_BASIS=ens_acc"
if "%AB_BAS%"=="2" set "GTRADE_AR_DECISION_BASIS=raw"
if "%AB_BAS%"=="3" set "GTRADE_AR_DECISION_BASIS="
echo.
set "ab_floor="
set /p ab_floor="Floor, Enter = basis default: "
REM Same environment as the run below, so the picker and the measurement agree
REM about the feature space and the training cache.
if "%ab_floor%"=="" (
  cmd /c ""%~dp0run_in_env.bat" python ab_build.py"
) else (
  cmd /c ""%~dp0run_in_env.bat" python ab_build.py --floor %ab_floor%"
)
pause
goto menu

:ab_run
cls
echo This trains the holdout once per arm. On the GPU environment that is hours,
echo not the day it used to take on CPU.
echo Do not start it while a retrain is running: they compete for RAM and cores.
echo Stop the scheduler and do not run data_engine while it works - new bars
echo mid-run make the arms measure different windows.
echo.
REM Runs in a CHILD cmd so the GPU environment does not leak into this menu:
REM serving stays on the base env until the full retrain. It matters for more
REM than speed - the training cache is keyed without the environment, so a run
REM started on base python could reuse rows trained on the GPU and compare two
REM arms measured under different TensorFlow builds.
REM  The basis picked in [ABC] lives in this cmd session, so a --run started
REM  from the same menu inherits it. A window opened fresh has nothing set and
REM  would fall back to raw Score, which is how a campaign searched on accuracy
REM  got judged in Score units, so the fallback is named here instead.
if not defined GTRADE_AR_DECISION_BASIS set "GTRADE_AR_DECISION_BASIS=dir_edge_clean"
echo Deciding on basis: %GTRADE_AR_DECISION_BASIS%
echo.
cmd /c ""%~dp0run_in_env.bat" python ab_build.py --run"
pause
goto menu

:adopt_genome
cls
python adopt_genome.py
pause
goto menu

:per_asset_menu
cls
echo =======================================================
echo   PER-ASSET ADOPTION
echo =======================================================
echo.
echo  A genome that failed on the average of the holdout can still be
echo  worth keeping on the assets it was measured to help. Measured
echo  2026-09-02: a candidate at -0.30 over 40 assets was +1.20 on RTX
echo  and -3.84 on ROSN, both confirmed on fresh seeds.
echo.
echo  Run these in order. Each one says what it costs.
echo.
echo    [1] Look for per-asset differences      free, trains nothing
echo        Reads the last A/B back out of the cache and prints, per
echo        asset, its delta with its OWN error, plus how much of the
echo        spread is real difference rather than seed noise.
echo.
echo    [2] Confirm the picks on fresh seeds    hours, trains
echo        Step 1 picks the extremes, and extremes are overstated by
echo        being picked. This re-measures them under seeds the pick
echo        never saw. Shows the plan and the cost before starting.
echo.
echo    [3] Adopt ONE asset                     needs step 2's numbers
echo    [4] Retrain what changed                only the moved assets
echo    [5] Show what is adopted, exceptions included
echo    [6] Put one asset back on the global genome
echo.
echo    [0] Back
echo.
set "pa="
set /p pa="Select: "
if "%pa%"=="1" goto pa_scan
if "%pa%"=="2" goto pa_confirm
if "%pa%"=="3" goto adopt_asset
if "%pa%"=="4" goto pa_retrain
if "%pa%"=="5" goto pa_show
if "%pa%"=="6" goto adopt_asset_drop
if "%pa%"=="0" goto menu
goto per_asset_menu

:pa_scan
cls
if not exist "%~dp0ab_per_asset.py" goto pa_missing
python ab_per_asset.py
echo.
echo Read it this way: an asset is worth confirming when its delta is
echo large AGAINST ITS OWN se, not when it is merely large. The one with
echo the biggest se is the one that flipped sign on 2026-09-02.
echo.
echo The "on" column says which genome that asset's reference arm ran:
echo "own" means the delta is against ITS OWN adoption, so a negative
echo one would undo work already measured and replicated. Heed the
echo ADOPTED AFTER warning if it appears - it means the baseline is
echo older than the adoption and the gain is being counted twice.
pause
goto per_asset_menu

:pa_confirm
cls
if not exist "%~dp0ab_confirm.py" goto pa_missing
cmd /c ""%~dp0run_in_env.bat" python ab_confirm.py --dry"
echo.
set "pago="
set /p pago="Run it for real? This trains for hours (y/N): "
if /i not "%pago%"=="y" goto per_asset_menu
cmd /c ""%~dp0run_in_env.bat" python ab_confirm.py"
pause
goto per_asset_menu

:pa_retrain
cls
echo Only the assets whose genome moved are missing from the progress
echo file, so this retrains those and leaves the rest alone. Runs in the
echo GPU environment; serving reads the old weights until it finishes.
echo.
cmd /c ""%~dp0run_in_env.bat" python train_chunked.py"
pause
goto per_asset_menu

:pa_show
cls
python adopt_genome.py --show
pause
goto per_asset_menu

:pa_missing
echo That step's script is missing from this checkout. Both steps ship with
echo the project, so this means the file was deleted or moved.
pause
goto per_asset_menu

:adopt_asset
cls
echo Adopts the genome from _ab_config.json for ONE asset, on top of the global
echo adoption. Everything else stays where it is.
echo.
echo The evidence must be the REPLICATION, not the pass that selected the asset:
echo on 2026-09-02 the three assets picked out of forty kept 30 percent of what
echo that pass measured when they were re-measured on fresh seeds.
echo.
set "aga_asset="
set /p aga_asset="Asset (blank to cancel): "
if not defined aga_asset goto per_asset_menu
set "aga_ev="
set /p aga_ev="Replication evidence (blank to cancel): "
if not defined aga_ev goto per_asset_menu
python adopt_genome.py --asset %aga_asset% --evidence "%aga_ev%"
pause
goto per_asset_menu

:adopt_asset_drop
cls
echo Puts one asset back on the global genome.
echo.
set "agd_asset="
set /p agd_asset="Asset (blank to cancel): "
if not defined agd_asset goto per_asset_menu
python adopt_genome.py --drop-asset %agd_asset%
pause
goto per_asset_menu

:adopt_show
cls
python adopt_genome.py --show
pause
goto menu

:adopt_revert
cls
python adopt_genome.py --revert
pause
goto menu

:backtest
cls
python backtest.py
pause
goto menu

:telegram_bot
cls
echo [INFO] Starting bot... (Do not close this window!)
python alert_bot.py
echo.
echo [WARNING] Bot stopped. Check above for errors.
pause
goto menu

:push_signals
cls
echo [Site] Publishing the latest signals snapshot to Supabase for the landing.
echo        Needs SUPABASE_URL + SUPABASE_SERVICE_KEY in .env (service key = secret).
echo.
python push_signals.py
pause
goto menu

:scheduler
cls
python scheduler.py
pause
goto menu

:db_check
cls
python db_check.py
pause
goto menu

:news
cls
python news_analyzer.py
pause
goto menu

:digest
cls
python news_analyzer.py --digest
pause
goto menu

:regime
cls
python regime_detector.py
pause
goto menu

:corr
cls
python correlation_alert.py
pause
goto menu

:watchlist
cls
python watchlist.py
pause
goto menu

:paper
cls
python paper_trading.py
pause
goto menu

:model_health
cls
python model_health.py
echo.
echo === HOW WELL THE MODELS ACTUALLY DO ===
echo The live log is the honest answer and needs no correction: every row was
echo written before the bar it is scored against. Offline accuracy is not -
echo the champion is re-scored over the history it was fitted across.
echo.
python model_health.py --generations
pause
goto menu

:export
cls
python export_signals.py
pause
goto menu

:signal_log
cls
python signal_log.py
pause
goto menu

:report
cls
python performance_report.py
pause
goto menu

:equity
cls
python equity_curve.py
pause
goto menu

:db_fix
cls
echo Four different illnesses of market.db, four tools. Each SCANS first and
echo changes nothing until you say so.
echo.
echo NOT WHILE TRAINING OR FETCHING. These rewrite the bars a running trainer
echo is reading, and a half-repaired history is worse than an unrepaired one.
echo.
echo [1] Structural check: missing columns, broken indices, orphan tables.
echo     This is what this menu item used to do on its own.
echo [2] Aggregated daily rows. An old range=max backfill stored a whole
echo     MONTH as one daily bar - AAPL 2025-12-01 claimed a 17.1%% range where
echo     the session was 2.6%%. Rows on days the exchange was shut are deleted
echo     rather than rewritten: they are not wrong bars, they are days that
echo     never traded. The filter is RELATIVE to each asset's own median, so
echo     removing the worst rows exposes the next layer; it repeats until a
echo     scan finds nothing, which took four passes on 2026-09-08.
echo [3] Weekly tables. interval=1wk also returns the week IN PROGRESS,
echo     stamped with the day of the request, so a daily update wrote one row
echo     per day: 665 of 850 weekly tables filled with daily-spaced rows.
echo     Deletes them; run [4] Data Update afterwards to refill the weeks.
echo [4] Partial daily bars. Until 2026-09-11 a data update stored the bar of a
echo     session still in progress and never replaced it: the close was the
echo     price at fetch time. Replaces those bars from the source, removes
echo     today's unfinished ones and resets the prediction and level outcomes
echo     computed from them. Run [3] Predict afterwards to recompute them.
echo.
set "DBF=1"
set /p "DBF=    choice [1]: "
if "%DBF%"=="2" goto :dbf_agg
if "%DBF%"=="3" goto :dbf_week
if "%DBF%"=="4" goto :dbf_partial
python db_check.py --fix
pause
goto menu

:dbf_agg
python repair_aggregated_bars.py
echo.
set "DBF_GO=n"
set /p "DBF_GO=    apply the repair above? y/N: "
if /i "%DBF_GO%"=="y" python repair_aggregated_bars.py --apply
set "DBF_GO="
pause
goto menu

:dbf_week
python repair_weekly_tables.py
echo.
set "DBF_GO=n"
set /p "DBF_GO=    apply the repair above? y/N: "
if /i not "%DBF_GO%"=="y" goto :dbf_week_done
python repair_weekly_tables.py --apply
echo.
echo    Now run [4] Data Update: the weekly tables are short until the fetch
echo    refills them, and nothing trains correctly in between.
:dbf_week_done
set "DBF_GO="
pause
goto menu

:dbf_partial
python heal_partial_bars.py
echo.
set "DBF_GO=n"
set /p "DBF_GO=    apply the repair above? y/N: "
if /i not "%DBF_GO%"=="y" goto :dbf_partial_done
python heal_partial_bars.py --apply
echo.
echo    Now run [3] Predict: it recomputes the outcomes reset above.
:dbf_partial_done
set "DBF_GO="
pause
goto menu

:backup
cls
python db_backup.py
pause
goto menu

:install_fix
cls
REM  requirements.txt, not a second list written out by hand. The hand one
REM  had drifted: it pinned "numpy<2" while requirements asks for >=2.4,
REM  so running this repair DOWNGRADED numpy out of the supported range,
REM  and it named none of the three LLM providers the menus offer.
python -m pip install -r "%~dp0requirements.txt" --no-cache-dir
pause
goto menu

:optuna
cls
REM Tuning is a training-class job: it writes models/optuna_params.json, no
REM weights, so the environment is a speed choice only (6 CatBoost threads).
cmd /c ""%~dp0run_in_env.bat" python optuna_tune.py"
pause
goto menu

:whatif_top5
cls
echo [What-If] Top-5 signals, 90 days, equal weights...
python whatif_simulator.py --top 5 --days 90 --strategy equal
pause
goto menu

:whatif_top10
cls
echo [What-If] Top-10 signals, 90 days, equal weights...
python whatif_simulator.py --top 10 --days 90 --strategy equal
pause
goto menu

:whatif_180
cls
echo [What-If] Top-5 signals, 180 days, equal weights...
python whatif_simulator.py --top 5 --days 180 --strategy equal
pause
goto menu

:whatif_kelly
cls
echo [What-If] Top-5 signals, 90 days, Kelly weights...
python whatif_simulator.py --top 5 --days 90 --strategy kelly
pause
goto menu

:whatif_custom
cls
set /p WI_ASSETS="Assets, space separated (BTC ETH NVDA ...): "
set /p WI_DAYS="Days (Enter = 90): "
if "%WI_DAYS%"=="" set WI_DAYS=90
set /p WI_CAP="Capital USD (Enter = 10000): "
if "%WI_CAP%"=="" set WI_CAP=10000
echo.
echo [What-If] Assets: %WI_ASSETS% ^| Days: %WI_DAYS% ^| Capital: $%WI_CAP%
python whatif_simulator.py %WI_ASSETS% --days %WI_DAYS% --capital %WI_CAP%
pause
goto menu

:ta_menu
cls
if not defined GTRADE_TA_JOBS set "GTRADE_TA_JOBS=6"
echo =======================================================
echo   TECHNICAL ANALYSIS
echo =======================================================
echo.
echo  Daily scan: scores every TA signal and level kind on every asset (70/30
echo  split, drift and break-even after costs, Benjamini-Hochberg), and judges
echo  every chart, candle and bar pattern pooled over all assets and per class
echo  against random entries on bars of the same direction and size. Proven
echo  ones may drive the recommendation and are marked on the TA tab.
echo.
echo  Hourly scan: the same pattern test on 1-hour bars (intraday.db), for the
echo  Intraday tab. Update the hourly bars first ([4H] in the main menu).
echo.
echo  Both can also be started from the web UI (TA and Intraday tabs).
echo.
echo    [1] Run the daily scan (whole universe, about an hour)
echo    [2] Show the last daily scan's summary
echo    [3] Settings, then run the daily scan
echo    [4] Run the hourly scan (about 25 minutes)
echo    [5] Show the last hourly scan's summary
echo    [0] Back
echo.
set "ta="
set /p ta="Select: "
if "%ta%"=="1" goto ta_run
if "%ta%"=="2" goto ta_summary
if "%ta%"=="3" goto ta_settings
if "%ta%"=="4" goto ta_hourly
if "%ta%"=="5" goto ta_hourly_summary
goto menu

:ta_settings
set "GTRADE_TA_HORIZONS=1,5,20"
set /p "GTRADE_TA_HORIZONS=    horizons in bars [1,5,20]: "
set "GTRADE_TA_SPLIT=0.7"
set /p "GTRADE_TA_SPLIT=    share of history for discovery [0.7]: "
set "GTRADE_TA_ALPHA=0.05"
set /p "GTRADE_TA_ALPHA=    Benjamini-Hochberg level [0.05]: "
set "GTRADE_TA_JOBS=6"
set /p "GTRADE_TA_JOBS=    processes [6]: "
set "GTRADE_TA_MIN_N=30"
set /p "GTRADE_TA_MIN_N=    events needed in each half [30]: "
goto ta_run

:ta_run
python ta_scan.py
pause
goto ta_menu

:ta_summary
python ta_scan.py --summary
pause
goto ta_menu

:ta_hourly
python ta_scan_hourly.py
pause
goto ta_menu

:ta_hourly_summary
python ta_scan_hourly.py --summary
pause
goto ta_menu

:more_menu
cls
echo =======================================================
echo.
echo  POLICIES
echo    [TP] Timing rules   [TB] Timing: fitted-Q challenger
echo    [TL] Trade levels   [TO] Timing: one online tick
echo    [SZ] Position sizing                        [DR] Direction rule
echo    [RC] Recalibrate live probabilities         [OS] Refit on unscored
echo    [PS] How the policies did on LIVE signals   [TR] Timing replay
echo.
echo  GENOME
echo    [AG] Adopt          [AS] What is adopted    [AR] Revert
echo    [PA] Per-asset adoption, step by step
echo.
echo  SERVICES
echo    [7] Telegram Bot    [8] Scheduler           [9] DB Audit
echo    [F] DB Fix          [B] DB Backup           [I] Install/Repair
echo.
echo    Any code from the main screen works here too.
echo.
echo =======================================================
set "choice="
set /p choice="Select, Enter = back: "
if "%choice%"=="" goto menu
goto dispatch
