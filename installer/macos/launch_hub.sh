#!/usr/bin/env bash
set -u

APP_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$APP_DIR" || exit 1

LANG_FILE="$APP_DIR/.lang"
if [ -f "$LANG_FILE" ]; then
    UI_LANG="$(tr -d '[:space:]' < "$LANG_FILE")"
elif [[ "${LANG:-}" == ru* ]]; then
    UI_LANG="ru"
else
    UI_LANG="en"
fi

if [ "$UI_LANG" != "ru" ]; then
    UI_LANG="en"
fi

VENV_PY="$APP_DIR/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
    echo ""
    if [ "$UI_LANG" = "ru" ]; then
        echo "[Инициализация] Первый запуск: настраиваю изолированный Python 3.12..."
    else
        echo "[Bootstrap] First run detected: setting up isolated Python 3.12..."
    fi
    bash "$APP_DIR/installer/macos/bootstrap_env.sh" "$APP_DIR"
    rc=$?
    if [ $rc -ne 0 ]; then
        echo ""
        if [ "$UI_LANG" = "ru" ]; then
            read -r -p "Ошибка настройки окружения. Нажмите Enter для выхода..."
        else
            read -r -p "Environment setup failed. Press Enter to exit..."
        fi
        exit $rc
    fi
fi

if [ "${1:-}" != "--cli" ] && [ -f "$APP_DIR/installer/macos/hub_gui.py" ]; then
    if "$VENV_PY" -c "import tkinter" >/dev/null 2>&1; then
        nohup "$VENV_PY" "$APP_DIR/installer/macos/hub_gui.py" >/dev/null 2>&1 &
        exit 0
    fi
fi

pause_prompt() {
    echo ""
    if [ "$UI_LANG" = "ru" ]; then
        read -r -p "Нажмите Enter для возврата в меню..."
    else
        read -r -p "Press Enter to return to menu..."
    fi
}

run_py() {
    echo ""
    echo ">>> $VENV_PY $*"
    echo "------------------------------------------------------"
    PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 "$VENV_PY" "$@"
    local rc=$?
    echo "------------------------------------------------------"
    if [ "$UI_LANG" = "ru" ]; then
        echo "Код завершения: $rc"
    else
        echo "Exit code: $rc"
    fi
    return $rc
}

launch_webui() {
    echo ""
    if [ "$UI_LANG" = "ru" ]; then
        echo "Запуск веб-панели на http://127.0.0.1:8000 (Ctrl+C для остановки)..."
    else
        echo "Starting Web UI on http://127.0.0.1:8000 (press Ctrl+C to stop)..."
    fi
    (
        for _ in $(seq 1 40); do
            sleep 0.3
            if "$VENV_PY" -c "import socket; s=socket.socket(); s.settimeout(0.2); s.connect(('127.0.0.1', 8000)); s.close()" >/dev/null 2>&1; then
                open "http://127.0.0.1:8000" >/dev/null 2>&1 || true
                exit 0
            fi
        done
    ) &
    PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 "$VENV_PY" -m uvicorn webapp:app --host 127.0.0.1 --port 8000 || true
}

training_menu() {
    clear || true
    echo "======================================================"
    if [ "$UI_LANG" = "ru" ]; then
        echo " ATRATUS // ОБУЧЕНИЕ МОДЕЛЕЙ"
        echo "======================================================"
        echo "  [1] Session Split v4     (-m core.session_split --train)"
        echo "  [2] Hybrid Rank v2       (-m core.hybrid_rank --train)"
        echo "  [3] Volatility Regime v4 (-m core.vol_regime --train)"
        echo "  [4] Sniper Trade Levels  (train_levels.py)"
        echo "  [5] Session Timing 8 mkts(train_timing.py --signal session --by-market)"
        echo "  [6] Universal RL 1H      (train_rl.py)"
        echo "  [0] Назад"
        echo ""
        read -r -p "Выберите пункт: " tchoice
    else
        echo " ATRATUS // MODEL TRAINING"
        echo "======================================================"
        echo "  [1] Session Split v4     (-m core.session_split --train)"
        echo "  [2] Hybrid Rank v2       (-m core.hybrid_rank --train)"
        echo "  [3] Volatility Regime v4 (-m core.vol_regime --train)"
        echo "  [4] Sniper Trade Levels  (train_levels.py)"
        echo "  [5] Session Timing 8 mkts(train_timing.py --signal session --by-market)"
        echo "  [6] Universal RL 1H      (train_rl.py)"
        echo "  [0] Back"
        echo ""
        read -r -p "Select: " tchoice
    fi

    case "$tchoice" in
        1) run_py -m core.session_split --train; pause_prompt ;;
        2) run_py -m core.hybrid_rank --train; pause_prompt ;;
        3) run_py -m core.vol_regime --train; pause_prompt ;;
        4) run_py train_levels.py; pause_prompt ;;
        5) run_py train_timing.py --signal session --by-market; pause_prompt ;;
        6) run_py train_rl.py; pause_prompt ;;
        0|"") ;;
        *) pause_prompt ;;
    esac
}

while true; do
    clear || true
    echo "======================================================"
    echo " ATRATUS CONTROL HUB (macOS)"
    echo " Workspace: $APP_DIR"
    echo "======================================================"
    if [ "$UI_LANG" = "ru" ]; then
        echo "  [1] Запустить Web UI (http://127.0.0.1:8000)"
        echo "  [2] Полный дневной цикл (quotes -> 1H -> predict -> audit)"
        echo "  [3] Загрузить дневные котировки (data_engine.py)"
        echo "  [4] Дозагрузить 1H бары + RL сверка (intraday_fetch.py)"
        echo "  [5] Рассчитать сигналы / Радар (predict.py)"
        echo "  [6] Сверка фактов и аудит политик (performance_tracker + policy_status)"
        echo "  [7] Обучение моделей..."
        echo "  [8] Открыть папку данных в Finder"
        echo "  [9] Восстановить / обновить Python-окружение"
        echo "  [L] Язык: RU (переключить на EN)"
        echo "  [0] Выход"
        echo "======================================================"
        read -r -p "Выберите действие: " choice
    else
        echo "  [1] Launch Web Dashboard (http://127.0.0.1:8000)"
        echo "  [2] Full Daily Pipeline (quotes -> 1H -> predict -> audit)"
        echo "  [3] Fetch Daily Quotes (data_engine.py)"
        echo "  [4] Top-Up 1H Bars & Reconcile RL (intraday_fetch.py)"
        echo "  [5] Generate Signals / Radar (predict.py)"
        echo "  [6] Reconcile Outcomes & Policy Audit"
        echo "  [7] Model Training..."
        echo "  [8] Open Data Folder in Finder"
        echo "  [9] Repair / Update Python Environment"
        echo "  [L] Language: EN (switch to RU)"
        echo "  [0] Exit"
        echo "======================================================"
        read -r -p "Select action: " choice
    fi

    case "$choice" in
        1)
            launch_webui
            ;;
        2)
            run_py data_engine.py && \
            run_py intraday_fetch.py --top-up && \
            run_py predict.py && \
            run_py performance_tracker.py && \
            run_py policy_status.py
            pause_prompt
            ;;
        3)
            run_py data_engine.py
            pause_prompt
            ;;
        4)
            run_py intraday_fetch.py --top-up
            pause_prompt
            ;;
        5)
            run_py predict.py
            pause_prompt
            ;;
        6)
            run_py performance_tracker.py && run_py policy_status.py
            pause_prompt
            ;;
        7)
            training_menu
            ;;
        8)
            open "$APP_DIR"
            ;;
        9)
            bash "$APP_DIR/installer/macos/bootstrap_env.sh" "$APP_DIR"
            pause_prompt
            ;;
        L|l|lang|LANG)
            if [ "$UI_LANG" = "ru" ]; then
                UI_LANG="en"
            else
                UI_LANG="ru"
            fi
            echo "$UI_LANG" > "$LANG_FILE"
            ;;
        0|q|Q|exit|EXIT)
            exit 0
            ;;
        *)
            ;;
    esac
done
