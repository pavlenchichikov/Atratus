"""Minimalist desktop launcher for Atratus on macOS (standard library only)."""

from __future__ import annotations

import json
import math
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog, messagebox

BG_CANVAS = "#0D1117"
BG_SIDEBAR = "#10151D"
BG_CARD = "#161C26"
BG_CARD_HOVER = "#1D2532"
BG_INPUT = "#10161F"
BORDER_COL = "#263142"
BORDER_SUBTLE = "#1D2633"
TEXT_PRIMARY = "#F0F4F8"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"
ACCENT_EMERALD = "#10B981"
ACCENT_EMERALD_HOVER = "#059669"
ACCENT_INDIGO = "#6366F1"
ACCENT_INDIGO_HOVER = "#4F46E5"
ACCENT_AMBER = "#F59E0B"
ACCENT_RED = "#EF4444"
ACCENT_RED_SOFT = "#F87171"
TRACK_BG = "#222C3A"

CAT_COLORS: dict[str, str] = {
    "daily": ACCENT_EMERALD,
    "signals": "#38BDF8",
    "analytics": ACCENT_AMBER,
    "analyst": ACCENT_INDIGO,
    "rl": "#A855F7",
    "policies": "#F472B6",
    "research": "#818CF8",
    "services": "#34D399",
}


@dataclass(frozen=True)
class ActionItem:
    cat: str
    code: str
    name_en: str
    name_ru: str
    desc_en: str
    desc_ru: str
    args: tuple[str, ...]
    tag: str
    is_simple: bool = False


CATEGORIES: tuple[tuple[str, str, str], ...] = (
    ("daily", "Daily", "Главное"),
    ("signals", "Signals", "Сигналы"),
    ("analytics", "Analytics", "Аналитика"),
    ("analyst", "Analyst", "Аналитик"),
    ("rl", "Universal RL", "Universal RL"),
    ("policies", "Policies", "Политики"),
    ("research", "Research & TA", "Теханализ"),
    ("services", "Services", "Службы и БД"),
    ("advanced", "Advanced Settings", "Advanced Settings"),
    ("all", "All Actions", "Все действия"),
)

ACTIONS: tuple[ActionItem, ...] = (
    ActionItem(
        "daily",
        "SETUP",
        "First-Time Setup Wizard",
        "Мастер первичной настройки",
        "Check environment, create default configs, download market history, train core models & run first prediction.",
        "Проверка ПК, создание конфигов, загрузка истории, обучение базовых моделей и первый прогноз (с автопродолжением).",
        ("setup_wizard.py", "--profile", "lite"),
        "SETUP",
        True,
    ),
    ActionItem(
        "daily",
        "TRAIN",
        "Train / Retrain Models",
        "Обучение / переобучение моделей",
        "Train only new assets, selected tickers, a single market, or full universe (both initial and subsequent training take time).",
        "Обучить только новые активы, отдельные тикеры, один рынок или всё сразу (первичное и повторное обучение занимают время).",
        ("retrain_models.py", "--scope", "new"),
        "TRAIN",
        True,
    ),
    ActionItem(
        "daily",
        "WU",
        "Web UI (Radar)",
        "Веб-интерфейс (Radar)",
        "Interactive dashboard at http://127.0.0.1:8000 with 1,960+ assets, charts and levels.",
        "Интерактивный дашборд на http://127.0.0.1:8000: 1 960+ активов, графики и уровни.",
        ("-m", "uvicorn", "webapp:app", "--host", "127.0.0.1", "--port", "8000"),
        "WEB",
        True,
    ),
    ActionItem(
        "daily",
        "DT",
        "Desktop Window (Low RAM)",
        "Десктоп-окно (минимум ОЗУ)",
        "Native lightweight WebKit window for Atratus WebUI without full browser memory overhead.",
        "Лёгкое нативное окно WebKit для Atratus без лишней нагрузки браузера, вкладок и расширений.",
        ("desktop_app.py",),
        "APP",
        True,
    ),
    ActionItem(
        "daily",
        "2",
        "Daily Update & Forecast",
        "Обновить и прогноз",
        "Refresh daily quotes and run radar signals immediately in one click.",
        "Загрузка свежих котировок и расчёт прогнозов радара в один клик.",
        ("predict.py", "--update"),
        "DAILY",
        True,
    ),
    ActionItem(
        "daily",
        "3",
        "Predict (Radar)",
        "Радар прогнозов",
        "Score all assets against trained models and journal fresh signals.",
        "Скоринг всех активов по обученным моделям и запись сигналов в журнал.",
        ("predict.py",),
        "FAST",
    ),
    ActionItem(
        "daily",
        "4",
        "Data Engine Update",
        "Обновление котировок",
        "Fetch daily and weekly bars (Yahoo, MOEX, Binance) with integrity checks.",
        "Загрузка дневных и недельных свечей (Yahoo, MOEX, Binance) с проверкой данных.",
        ("data_engine.py",),
        "DATA",
    ),
    ActionItem(
        "daily",
        "4H",
        "Hourly Bars Top-Up",
        "Часовые бары (1H)",
        "Top up 1H bars in intraday.db for intraday execution and levels.",
        "Дозагрузка часовых свечей в intraday.db для внутридневных уровней.",
        ("intraday_fetch.py", "--top-up"),
        "DATA",
    ),
    ActionItem(
        "daily",
        "HREC",
        "Hourly Reconcile",
        "Сверка 1H прогнозов",
        "Reconcile past 1H recommendations against realized bars and compute hit rate.",
        "Сверка прошлых часовых сигналов с реальными свечами и расчёт точности.",
        ("intraday_fetch.py", "--reconcile-only"),
        "EVAL",
    ),
    ActionItem(
        "signals",
        "SS",
        "Session Split v4",
        "Сессионная модель v4",
        "Train overnight vs daytime session models across markets.",
        "Обучение моделей ночного гэпа и дневной сессии по рынкам.",
        ("-m", "core.session_split", "--train"),
        "TRAIN",
    ),
    ActionItem(
        "signals",
        "HR",
        "Hybrid Rank v2",
        "Гибридный ранг v2",
        "Train cross-sectional ranking model over sector and asset groups.",
        "Обучение кросс-секционного ранжирования по секторам и группам активов.",
        ("-m", "core.hybrid_rank", "--train"),
        "TRAIN",
    ),
    ActionItem(
        "analytics",
        "PERF",
        "Performance Tracker",
        "Статистика точности",
        "Evaluate prediction log outcomes and update accuracy metrics.",
        "Проверка исходов журнала прогнозов и обновление метрик точности.",
        ("performance_tracker.py",),
        "EVAL",
    ),
    ActionItem(
        "analytics",
        "POL",
        "Policy Status Audit",
        "Аудит политик",
        "Inspect live policy status, hit rates and gating diagnostics.",
        "Проверка состояния активных политик, винрейта и фильтров.",
        ("policy_status.py",),
        "AUDIT",
    ),
    ActionItem(
        "analyst",
        "AN",
        "Analyst Run (LLM)",
        "Запуск аналитика (LLM)",
        "Run analyst dossier evaluation with automatic domain skill playbooks.",
        "Запуск оценки активов на LLM с автоподбором доменных скиллов (playbooks).",
        ("analyst.py", "run"),
        "LLM",
        True,
    ),
    ActionItem(
        "analyst",
        "ANSK",
        "Analyst Skills (Playbooks)",
        "Скиллы аналитика (Playbooks)",
        "List installed Markdown domain playbooks in analyst_skills/.",
        "Просмотр установленных доменных скиллов из analyst_skills/.",
        ("analyst.py", "skills"),
        "CONFIG",
    ),
    ActionItem(
        "rl",
        "RL",
        "Universal RL Suite",
        "Universal RL (обучение)",
        "Train DPG, Double-IQL and 1H optimal stopping models.",
        "Обучение моделей DPG, Double-IQL и оптимальной остановки 1H.",
        ("train_rl.py",),
        "TRAIN",
    ),
    ActionItem(
        "policies",
        "LV",
        "Sniper Trade Levels",
        "Торговые уровни Sniper",
        "Train entry, stop-loss and target levels across eligible markets.",
        "Обучение уровней входа, стоп-лосса и цели по рынкам.",
        ("train_levels.py",),
        "TRAIN",
    ),
    ActionItem(
        "policies",
        "TP",
        "Session Timing (8 mkts)",
        "Тайминг сессий (8 рынков)",
        "Fit gated session timing policies by market class.",
        "Подбор политик тайминга сессий с проверкой на отложенной выборке.",
        ("train_timing.py", "--signal", "session", "--by-market"),
        "TRAIN",
    ),
    ActionItem(
        "research",
        "TA",
        "Technical Pattern Scan",
        "Скан теханализа",
        "Scan chart, harmonic and candle patterns and verify historical edge.",
        "Сканирование графических, гармонических и свечных фигур.",
        ("ta_scan.py",),
        "SCAN",
    ),
    ActionItem(
        "research",
        "VR",
        "Volatility Regime v4",
        "Режим волатильности v4",
        "Train 5-day elevated volatility regime model.",
        "Обучение модели прогноза повышенной волатильности на 5 дней.",
        ("-m", "core.vol_regime", "--train"),
        "TRAIN",
    ),
    ActionItem(
        "services",
        "LIVE",
        "Live Intraday Monitor",
        "Живой монитор (1m/1s)",
        "Stream minute/second bars with real-time execution checks.",
        "Потоковый мониторинг минутных и посекундных свечей.",
        ("live_intraday.py", "--monitor"),
        "LIVE",
    ),
    ActionItem(
        "services",
        "AL",
        "Live RL Auto-Learner (24/7)",
        "Автообучение Live RL (24/7)",
        "Fetch 1m/1s bars, reconcile TP/SL outcomes, and retrain Online RL continuously.",
        "Загрузка 1m/1s баров, сверка TP/SL и непрерывное автообучение Online RL на ошибках.",
        ("live_intraday.py", "--autolearn", "--interval", "60", "--target-precision", "85", "--limit", "180"),
        "RL",
        True,
    ),
    ActionItem(
        "services",
        "7",
        "Telegram Signal Bot",
        "Телеграм-бот сигналов",
        "Background Telegram bot delivering fresh signals, price levels and alerts.",
        "Фоновый Telegram-бот для доставки свежих сигналов, уровней цен и алертов.",
        ("alert_bot.py",),
        "SERVICE",
        True,
    ),
    ActionItem(
        "services",
        "8",
        "Task Scheduler Daemon",
        "Планировщик задач (Scheduler)",
        "Automated background scheduler running daily updates and forecasts on schedule.",
        "Фоновый планировщик для автоматического обновления данных и прогнозов по расписанию.",
        ("scheduler.py",),
        "SERVICE",
        True,
    ),
    ActionItem(
        "services",
        "ENV",
        "Repair Python Env",
        "Обновить окружение Python",
        "Run bootstrap_env.sh to verify or update packages.",
        "Запуск bootstrap_env.sh для проверки и обновления пакетов.",
        ("__BOOTSTRAP__",),
        "SETUP",
    ),
)


def rounded_rect_points(x0: float, y0: float, x1: float, y1: float, r: float) -> list[float]:
    r = max(1.0, min(r, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    return [
        x0 + r, y0,
        x1 - r, y0,
        x1, y0,
        x1, y0 + r,
        x1, y1 - r,
        x1, y1,
        x1 - r, y1,
        x0 + r, y1,
        x0, y1,
        x0, y1 - r,
        x0, y0 + r,
        x0, y0,
    ]


def draw_rounded_rect(
    canvas: tk.Canvas,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    r: float,
    fill: str,
    outline: str = "",
    width: float = 1.0,
    tags: str = "",
) -> int:
    pts = rounded_rect_points(x0, y0, x1, y1, r)
    return canvas.create_polygon(
        pts,
        smooth=True,
        splinesteps=16,
        fill=fill,
        outline=outline,
        width=width,
        tags=tags,
    )


def compute_smooth_bar_bounds(elapsed_sec: float, track_w: float, pad: float = 0.0) -> tuple[float, float]:
    """Compute smoothly oscillating indicator bar x0/x1 bounds using cosine easing."""
    usable = max(8.0, track_w - 2.0 * pad)
    bar_w = max(42.0, usable * 0.28)
    u = 0.5 - 0.5 * math.cos(elapsed_sec * 0.95 * math.pi)
    x0 = pad + u * max(0.0, usable - bar_w)
    return x0, x0 + bar_w


def is_port_listening(port: int = 8000, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def resolve_app_dir() -> Path:
    here = Path(__file__).resolve()
    # installer/macos/hub_gui.py -> project root
    if here.parent.name == "macos" and here.parent.parent.name == "installer":
        return here.parent.parent.parent
    return Path.cwd()


class RoundedButton(tk.Canvas):
    def __init__(
        self,
        parent: tk.Widget,
        text: str,
        width: int,
        height: int,
        bg_parent: str,
        fill: str,
        hover_fill: str,
        border: str,
        fg: str,
        command,
        radius: int = 9,
        font=("Helvetica", 11, "bold"),
    ) -> None:
        super().__init__(
            parent,
            width=width,
            height=height,
            bg=bg_parent,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self._text = text
        self._fill = fill
        self._hover_fill = hover_fill
        self._border = border
        self._fg = fg
        self._radius = radius
        self._font = font
        self._command = command
        self._hover = False
        self._enabled = True

        self.bind("<Enter>", lambda _e: self._set_hover(True))
        self.bind("<Leave>", lambda _e: self._set_hover(False))
        self.bind("<Button-1>", self._on_click)
        self._redraw()

    def _set_hover(self, value: bool) -> None:
        self._hover = value
        self._redraw()

    def _on_click(self, _e) -> None:
        if self._enabled and self._command is not None:
            self._command()

    def configure_style(
        self,
        text: str | None = None,
        fill: str | None = None,
        hover_fill: str | None = None,
        border: str | None = None,
        fg: str | None = None,
        enabled: bool | None = None,
    ) -> None:
        if text is not None:
            self._text = text
        if fill is not None:
            self._fill = fill
        if hover_fill is not None:
            self._hover_fill = hover_fill
        if border is not None:
            self._border = border
        if fg is not None:
            self._fg = fg
        if enabled is not None:
            self._enabled = enabled
            self.configure(cursor="hand2" if enabled else "arrow")
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        w = int(self.winfo_reqwidth())
        h = int(self.winfo_reqheight())
        if not self._enabled:
            fill, border, fg = "#181E28", BORDER_SUBTLE, TEXT_MUTED
        else:
            fill = self._hover_fill if self._hover else self._fill
            border = self._border
            fg = self._fg
        draw_rounded_rect(self, 1, 1, w - 1, h - 1, self._radius, fill=fill, outline=border, width=1.0)
        tid = self.create_text(w / 2.0, h / 2.0, text=self._text, fill=fg, font=self._font)
        bb = self.bbox(tid)
        if bb:
            self.move(tid, (w / 2.0) - (bb[0] + bb[2]) / 2.0, (h / 2.0) - (bb[1] + bb[3]) / 2.0)


@dataclass
class TaskSession:
    task_id: int
    item: ActionItem
    group: str
    proc: subprocess.Popen[str] | None = None
    is_running: bool = True
    exit_code: int = 0
    progress_pct: float | None = None
    start_time: float = 0.0
    end_time: float | None = None
    status_text: str = ""
    status_color: str = ACCENT_EMERALD
    final_pct_text: str = ""
    web_route: str = ""
    raw_lines: list[str] = field(default_factory=list)
    log_chunks: list[str] = field(default_factory=list)
    log_chars: int = 0
    tab_btn: tk.Button | None = None


class AtratusMacHub(tk.Tk):
    def __init__(self, app_dir: Path) -> None:
        super().__init__()
        self.app_dir = app_dir
        os.chdir(self.app_dir)

        self.lang_file = self.app_dir / ".lang"
        self.lang = self._load_lang()
        self.mode_file = self.app_dir / ".ui_mode"
        self.pro_mode = self._load_ui_mode()
        self.active_cat = "daily"
        self.console_open = False
        self.is_web_up = False
        self.tasks: list[TaskSession] = []
        self.active_task: TaskSession | None = None
        self._next_task_id = 1
        self._last_meta_tick = 0.0
        self.anim_after_id: str | None = None
        self.log_queue: queue.Queue[tuple[int, str]] = queue.Queue()
        self.web_check_busy = False
        self.update_available = False
        self.update_check_busy = False
        self.latest_release_tag = ""
        self.latest_release_notes = ""
        self.current_local_version = ""
        self._last_run_output = ""
        self._last_run_title = ""
        self._last_run_web_route = ""
        self._last_run_rc = 0
        self._cat_buttons: dict[str, tk.Canvas] = {}
        self._bar_segments: list[int] = []

        self.title("Atratus")
        self.geometry("1120x740")
        self.minsize(860, 560)
        self.configure(bg=BG_CANVAS)

        self._build_ui()
        self._apply_ui_mode()
        self._drain_logs()
        self._poll_webui()
        self.after(600, lambda: self._check_updates_async(False))
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _load_lang(self) -> str:
        try:
            if self.lang_file.is_file():
                val = self.lang_file.read_text(encoding="utf-8").strip().lower()
                if val in ("ru", "en"):
                    return val
        except OSError:
            pass
        return "ru" if os.environ.get("LANG", "").startswith("ru") else "en"

    def _toggle_lang(self) -> None:
        self.lang = "en" if self.lang == "ru" else "ru"
        try:
            self.lang_file.write_text(self.lang, encoding="utf-8")
        except OSError:
            pass
        self._refresh_texts()

    def _load_ui_mode(self) -> bool:
        try:
            if self.mode_file.is_file():
                val = self.mode_file.read_text(encoding="utf-8").strip().lower()
                return val in ("pro", "advanced")
        except OSError:
            pass
        return False

    def _mode_simple_label(self) -> str:
        return "Базовый" if self.lang == "ru" else "Simple"

    def _mode_adv_label(self) -> str:
        return "Расширенный" if self.lang == "ru" else "Advanced"

    def _set_ui_mode(self, pro: bool) -> None:
        if self.pro_mode == pro:
            return
        self.pro_mode = pro
        try:
            self.mode_file.write_text("pro" if self.pro_mode else "simple", encoding="utf-8")
        except OSError:
            pass
        self._apply_ui_mode()

    def _apply_ui_mode(self) -> None:
        self.btn_mode_simple.configure_style(
            text=self._mode_simple_label(),
            fill="#103E2E" if not self.pro_mode else BG_CARD,
            hover_fill="#14523C" if not self.pro_mode else BG_CARD_HOVER,
            border=ACCENT_EMERALD if not self.pro_mode else BG_CARD,
            fg=ACCENT_EMERALD if not self.pro_mode else TEXT_SECONDARY,
        )
        self.btn_mode_adv.configure_style(
            text=self._mode_adv_label(),
            fill="#312E81" if self.pro_mode else BG_CARD,
            hover_fill=ACCENT_INDIGO if self.pro_mode else BG_CARD_HOVER,
            border=ACCENT_INDIGO if self.pro_mode else BG_CARD,
            fg=TEXT_PRIMARY if self.pro_mode else TEXT_SECONDARY,
        )
        if self.pro_mode:
            if not self.sidebar.winfo_ismapped():
                self.sidebar.pack(side=tk.LEFT, fill=tk.Y, before=self.right_area)
                self.sidebar_sep.pack(side=tk.LEFT, fill=tk.Y, before=self.right_area)
            if not self.search_row.winfo_ismapped():
                self.search_row.pack(side=tk.TOP, fill=tk.X, before=self.cards_outer)
        else:
            self.active_cat = "daily"
            self.search_var.set("")
            if self.sidebar.winfo_ismapped():
                self.sidebar.pack_forget()
            if self.sidebar_sep.winfo_ismapped():
                self.sidebar_sep.pack_forget()
            if self.search_row.winfo_ismapped():
                self.search_row.pack_forget()
        self._render_cards()

    def _is_system_initialized(self) -> bool:
        return (self.app_dir / "market.db").is_file() and (
            self.app_dir / "models" / "session_split" / "meta.json"
        ).is_file()

    def _t(self, en: str, ru: str) -> str:
        return ru if self.lang == "ru" else en

    def _build_ui(self) -> None:
        # 1. Header
        header = tk.Frame(self, bg=BG_SIDEBAR, height=62)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)
        tk.Frame(self, bg=BORDER_SUBTLE, height=1).pack(side=tk.TOP, fill=tk.X)

        logo = tk.Canvas(header, width=34, height=34, bg=BG_SIDEBAR, highlightthickness=0, bd=0)
        logo.pack(side=tk.LEFT, padx=(18, 10), pady=14)
        draw_rounded_rect(logo, 1, 1, 33, 33, 9, fill="#103026", outline="#167656", width=1.0)
        # Pixel-centered glyph using actual bbox metrics
        aid = logo.create_text(17, 17, text="A", fill=ACCENT_EMERALD, font=("Helvetica", 18, "bold"))
        bb = logo.bbox(aid)
        if bb:
            logo.move(aid, 17.0 - (bb[0] + bb[2]) / 2.0, 17.0 - (bb[1] + bb[3]) / 2.0)

        brand_box = tk.Frame(header, bg=BG_SIDEBAR)
        brand_box.pack(side=tk.LEFT, pady=10)
        tk.Label(brand_box, text="Atratus", bg=BG_SIDEBAR, fg=TEXT_PRIMARY, font=("Helvetica", 15, "bold")).pack(
            anchor="w"
        )
        self.lbl_sub = tk.Label(
            brand_box,
            text=self._t("Market signals, levels & portfolio control", "Сигналы рынка, уровни и управление портфелем"),
            bg=BG_SIDEBAR,
            fg=TEXT_MUTED,
            font=("Helvetica", 10),
        )
        self.lbl_sub.pack(anchor="w")

        right_box = tk.Frame(header, bg=BG_SIDEBAR)
        right_box.pack(side=tk.RIGHT, padx=16, pady=16)

        self.web_pill = tk.Canvas(right_box, width=136, height=30, bg=BG_SIDEBAR, highlightthickness=0, bd=0)
        self.web_pill.pack(side=tk.LEFT, padx=(0, 8))
        self._draw_web_pill()

        self.btn_update = RoundedButton(
            right_box,
            self._update_btn_label(),
            154,
            30,
            BG_SIDEBAR,
            BG_CARD,
            BG_CARD_HOVER,
            BORDER_COL,
            TEXT_SECONDARY,
            lambda: self._check_updates_async(True),
            radius=8,
            font=("Helvetica", 10, "bold"),
        )
        self.btn_update.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_console = RoundedButton(
            right_box,
            self._t("Console ▸", "Лог ▸"),
            98,
            30,
            BG_SIDEBAR,
            BG_CARD,
            BG_CARD_HOVER,
            BORDER_COL,
            TEXT_SECONDARY,
            self._toggle_console,
            radius=8,
            font=("Helvetica", 10, "bold"),
        )
        self.btn_console.pack(side=tk.LEFT, padx=(0, 8))

        mode_box = tk.Frame(
            right_box,
            bg=BG_CARD,
            highlightthickness=1,
            highlightbackground=BORDER_COL,
            padx=2,
            pady=2,
        )
        mode_box.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_mode_simple = RoundedButton(
            mode_box,
            self._mode_simple_label(),
            74,
            24,
            BG_CARD,
            "#103E2E" if not self.pro_mode else BG_CARD,
            "#14523C" if not self.pro_mode else BG_CARD_HOVER,
            ACCENT_EMERALD if not self.pro_mode else BG_CARD,
            ACCENT_EMERALD if not self.pro_mode else TEXT_SECONDARY,
            lambda: self._set_ui_mode(False),
            radius=6,
            font=("Helvetica", 9, "bold"),
        )
        self.btn_mode_simple.pack(side=tk.LEFT, padx=(0, 2))

        self.btn_mode_adv = RoundedButton(
            mode_box,
            self._mode_adv_label(),
            96,
            24,
            BG_CARD,
            "#312E81" if self.pro_mode else BG_CARD,
            ACCENT_INDIGO if self.pro_mode else BG_CARD_HOVER,
            ACCENT_INDIGO if self.pro_mode else BG_CARD,
            TEXT_PRIMARY if self.pro_mode else TEXT_SECONDARY,
            lambda: self._set_ui_mode(True),
            radius=6,
            font=("Helvetica", 9, "bold"),
        )
        self.btn_mode_adv.pack(side=tk.LEFT)

        self.btn_lang = RoundedButton(
            right_box,
            "RU / EN" if self.lang == "ru" else "EN / RU",
            78,
            30,
            BG_SIDEBAR,
            BG_CARD,
            BG_CARD_HOVER,
            BORDER_COL,
            TEXT_SECONDARY,
            self._toggle_lang,
            radius=8,
            font=("Helvetica", 10, "bold"),
        )
        self.btn_lang.pack(side=tk.LEFT)

        # 2. Body container
        body = tk.Frame(self, bg=BG_CANVAS)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Sidebar
        self.sidebar = tk.Frame(body, bg=BG_SIDEBAR, width=208)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self.sidebar.pack_propagate(False)
        self.sidebar_sep = tk.Frame(body, bg=BORDER_SUBTLE, width=1)
        self.sidebar_sep.pack(side=tk.LEFT, fill=tk.Y)

        self.lbl_cat_hdr = tk.Label(
            self.sidebar,
            text=self._t("WORKSPACE", "РАЗДЕЛЫ"),
            bg=BG_SIDEBAR,
            fg=TEXT_MUTED,
            font=("Helvetica", 9, "bold"),
        )
        self.lbl_cat_hdr.pack(anchor="w", padx=18, pady=(16, 8))

        self.cat_frame = tk.Frame(self.sidebar, bg=BG_SIDEBAR)
        self.cat_frame.pack(fill=tk.BOTH, expand=True, padx=10)
        self._build_sidebar()

        # Right area: Workspace + collapsible console drawer
        self.right_area = tk.Frame(body, bg=BG_CANVAS)
        self.right_area.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        right_area = self.right_area

        # Console drawer (hidden by default)
        self.console_drawer = tk.Frame(right_area, bg="#090C11", height=210)
        self.console_drawer.pack_propagate(False)
        tk.Frame(self.console_drawer, bg=BORDER_COL, height=1).pack(side=tk.TOP, fill=tk.X)

        c_bar = tk.Frame(self.console_drawer, bg="#090C11", height=38)
        c_bar.pack(side=tk.TOP, fill=tk.X, padx=12)
        c_bar.pack_propagate(False)

        self.lbl_proc = tk.Label(
            c_bar,
            text=self._t("Ready", "Готово"),
            bg="#090C11",
            fg=TEXT_SECONDARY,
            font=("Helvetica", 10, "bold"),
        )
        self.lbl_proc.pack(side=tk.LEFT, pady=8)

        c_btns = tk.Frame(c_bar, bg="#090C11")
        c_btns.pack(side=tk.RIGHT, pady=6)

        self.btn_stop = RoundedButton(
            c_btns,
            self._t("Stop", "Стоп"),
            80,
            26,
            "#090C11",
            "#7F1D1D",
            ACCENT_RED,
            ACCENT_RED,
            "#FFFFFF",
            self._stop_proc,
            radius=6,
            font=("Helvetica", 10, "bold"),
        )
        self.btn_stop.configure_style(enabled=False)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_copy = RoundedButton(
            c_btns,
            self._t("Copy", "Копир."),
            78,
            26,
            "#090C11",
            BG_CARD,
            BG_CARD_HOVER,
            BORDER_COL,
            TEXT_SECONDARY,
            self._copy_log,
            radius=6,
            font=("Helvetica", 10),
        )
        self.btn_copy.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_clear = RoundedButton(
            c_btns,
            self._t("Clear", "Очистить"),
            84,
            26,
            "#090C11",
            BG_CARD,
            BG_CARD_HOVER,
            BORDER_COL,
            TEXT_SECONDARY,
            self._clear_log,
            radius=6,
            font=("Helvetica", 10),
        )
        self.btn_clear.pack(side=tk.LEFT)

        self.task_tabs_bar = tk.Frame(self.console_drawer, bg="#0D121C", height=30)
        self.task_tabs_bar.pack_propagate(False)

        self.txt_log = tk.Text(
            self.console_drawer,
            bg="#090C11",
            fg="#CBD5E1",
            insertbackground=TEXT_PRIMARY,
            font=("Menlo", 11),
            relief=tk.FLAT,
            bd=0,
            padx=12,
            pady=6,
            wrap=tk.WORD,
        )
        self.txt_log.pack(fill=tk.BOTH, expand=True)

        # Workspace
        self.ws = tk.Frame(right_area, bg=BG_CANVAS, padx=22, pady=18)
        self.ws.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Hero Card
        self.hero_wrap = tk.Frame(self.ws, bg=BG_CARD, highlightbackground=BORDER_COL, highlightthickness=1)
        self.hero_wrap.pack(side=tk.TOP, fill=tk.X)

        hero_top = tk.Frame(self.hero_wrap, bg=BG_CARD, padx=18, pady=14)
        hero_top.pack(side=tk.TOP, fill=tk.X)

        hero_txt = tk.Frame(hero_top, bg=BG_CARD)
        hero_txt.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.lbl_hero_title = tk.Label(
            hero_txt,
            text=self._t("Quick Start", "Быстрый старт"),
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Helvetica", 14, "bold"),
        )
        self.lbl_hero_title.pack(anchor="w")
        self.lbl_hero_sub = tk.Label(
            hero_txt,
            text=self._t(
                "Open the dashboard in your browser or run a one-click daily refresh.",
                "Откройте дашборд в браузере или выполните ежедневное обновление в 1 клик.",
            ),
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=("Helvetica", 10),
        )
        self.lbl_hero_sub.pack(anchor="w", pady=(2, 0))

        hero_btns = tk.Frame(hero_top, bg=BG_CARD)
        hero_btns.pack(side=tk.RIGHT)
        self.btn_hero_web = RoundedButton(
            hero_btns,
            self._t("Launch WebUI", "Запустить WebUI"),
            152,
            36,
            BG_CARD,
            ACCENT_EMERALD,
            ACCENT_EMERALD_HOVER,
            ACCENT_EMERALD,
            "#06140E",
            self._trigger_webui,
            radius=9,
            font=("Helvetica", 11, "bold"),
        )
        self.btn_hero_web.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_hero_daily = RoundedButton(
            hero_btns,
            self._t("Daily Update & Forecast", "Обновить и прогноз"),
            188,
            36,
            BG_CARD,
            ACCENT_INDIGO,
            ACCENT_INDIGO_HOVER,
            ACCENT_INDIGO,
            "#FFFFFF",
            lambda: self._run_code("2"),
            radius=9,
            font=("Helvetica", 11, "bold"),
        )
        self.btn_hero_daily.pack(side=tk.LEFT)

        hero_bot = tk.Frame(self.hero_wrap, bg=BG_CARD, padx=18, pady=10)
        hero_bot.pack(side=tk.TOP, fill=tk.X)
        self.lbl_hero_status = tk.Label(
            hero_bot,
            text=self._t("Ready", "Готово"),
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Helvetica", 10),
            width=36,
            anchor="w",
        )
        self.lbl_hero_status.pack(side=tk.LEFT)

        self.progress_canvas = tk.Canvas(hero_bot, height=8, bg=BG_CARD, highlightthickness=0, bd=0)
        self.progress_canvas.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 8))
        self.progress_canvas.bind("<Configure>", lambda _e: self._draw_progress_frame())

        self.lbl_hero_pct = tk.Label(
            hero_bot,
            text="",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=("Menlo", 10, "bold"),
            width=12,
            anchor="e",
        )
        self.lbl_hero_pct.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_hero_stop = RoundedButton(
            hero_bot,
            self._t("Stop", "Стоп"),
            74,
            24,
            BG_CARD,
            "#7F1D1D",
            ACCENT_RED,
            ACCENT_RED,
            "#FFFFFF",
            self._stop_proc,
            radius=6,
            font=("Helvetica", 9, "bold"),
        )
        self.btn_hero_tasks = RoundedButton(
            hero_bot,
            self._t("2 tasks", "Задач: 2"),
            84,
            24,
            BG_CARD,
            "#1E293B",
            BG_CARD_HOVER,
            ACCENT_INDIGO,
            "#A5B4FC",
            lambda: self._toggle_console() if not self.console_open else None,
            radius=6,
            font=("Helvetica", 9, "bold"),
        )
        self.btn_hero_result = RoundedButton(
            hero_bot,
            self._t("View Result", "Результат"),
            102,
            24,
            BG_CARD,
            "#1E293B",
            BG_CARD_HOVER,
            ACCENT_EMERALD,
            ACCENT_EMERALD,
            self._show_last_result_dialog,
            radius=6,
            font=("Helvetica", 9, "bold"),
        )
        self.btn_hero_web_route = RoundedButton(
            hero_bot,
            self._t("Open WebUI", "В WebUI"),
            96,
            24,
            BG_CARD,
            "#262A52",
            ACCENT_INDIGO,
            ACCENT_INDIGO,
            "#FFFFFF",
            lambda: self._open_web_route(self._last_run_web_route),
            radius=6,
            font=("Helvetica", 9, "bold"),
        )

        # Search box
        self.search_row = tk.Frame(self.ws, bg=BG_CANVAS, pady=12)
        self.search_row.pack(side=tk.TOP, fill=tk.X)
        s_box = tk.Frame(self.search_row, bg=BG_INPUT, highlightbackground=BORDER_COL, highlightthickness=1)
        s_box.pack(side=tk.LEFT)
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *_a: self._render_cards())
        self.entry_search = tk.Entry(
            s_box,
            textvariable=self.search_var,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            insertbackground=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=("Helvetica", 11),
            width=34,
        )
        self.entry_search.pack(padx=10, pady=6)

        # Scrollable cards canvas
        self.cards_outer = tk.Frame(self.ws, bg=BG_CANVAS)
        self.cards_outer.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        cards_outer = self.cards_outer
        self.cards_canvas = tk.Canvas(cards_outer, bg=BG_CANVAS, highlightthickness=0, bd=0)
        self.cards_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb = tk.Scrollbar(cards_outer, orient=tk.VERTICAL, command=self.cards_canvas.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.cards_canvas.configure(yscrollcommand=sb.set)

        self.cards_inner = tk.Frame(self.cards_canvas, bg=BG_CANVAS)
        self.cards_win = self.cards_canvas.create_window((0, 0), window=self.cards_inner, anchor="nw")
        self.cards_inner.bind("<Configure>", lambda _e: self.cards_canvas.configure(scrollregion=self.cards_canvas.bbox("all")))
        self.cards_canvas.bind("<Configure>", self._on_cards_resize)

    def _on_cards_resize(self, event) -> None:
        self.cards_canvas.itemconfigure(self.cards_win, width=event.width)
        self._render_cards()

    def _draw_web_pill(self) -> None:
        c = self.web_pill
        c.delete("all")
        pill_bg = "#0F2A22" if self.is_web_up else "#181F2A"
        pill_bd = "#186248" if self.is_web_up else BORDER_COL
        dot = ACCENT_EMERALD if self.is_web_up else TEXT_MUTED
        txt = self._t("WebUI Online", "WebUI запущен") if self.is_web_up else self._t("WebUI Offline", "WebUI остановлен")
        fg = ACCENT_EMERALD if self.is_web_up else TEXT_SECONDARY
        draw_rounded_rect(c, 1, 1, 135, 29, 14, fill=pill_bg, outline=pill_bd, width=1.0)
        c.create_oval(13, 11, 21, 19, fill=dot, outline="")
        c.create_text(28, 15, text=txt, fill=fg, anchor="w", font=("Helvetica", 10, "bold"))

    def _build_sidebar(self) -> None:
        for child in self.cat_frame.winfo_children():
            child.destroy()
        self._cat_buttons.clear()
        for cid, en, ru in CATEGORIES:
            lbl = ru if self.lang == "ru" else en
            b = tk.Canvas(self.cat_frame, width=188, height=36, bg=BG_SIDEBAR, highlightthickness=0, bd=0, cursor="hand2")
            b.pack(pady=2)
            self._draw_cat_btn(b, cid, lbl, hovered=False)
            b.bind("<Enter>", lambda _e, w=b, i=cid, t=lbl: self._draw_cat_btn(w, i, t, True))
            b.bind("<Leave>", lambda _e, w=b, i=cid, t=lbl: self._draw_cat_btn(w, i, t, False))
            b.bind("<Button-1>", lambda _e, i=cid: self._select_cat(i))
            self._cat_buttons[cid] = b

    def _draw_cat_btn(self, w: tk.Canvas, cid: str, label: str, hovered: bool) -> None:
        w.delete("all")
        active = cid == self.active_cat
        fill = "#1A2432" if active else ("#151C27" if hovered else BG_SIDEBAR)
        draw_rounded_rect(w, 0, 0, 187, 35, 8, fill=fill, outline="")
        if active:
            w.create_rectangle(3, 8, 6, 27, fill=ACCENT_EMERALD, outline="")
        fg = TEXT_PRIMARY if (active or hovered) else TEXT_SECONDARY
        weight = "bold" if active else "normal"
        w.create_text(16, 18, text=label, fill=fg, anchor="w", font=("Helvetica", 11, weight))

    def _select_cat(self, cid: str) -> None:
        self.active_cat = cid
        self.search_var.set("")
        for k, en, ru in CATEGORIES:
            self._draw_cat_btn(self._cat_buttons[k], k, ru if self.lang == "ru" else en, False)
        self._render_cards()

    def _render_cards(self) -> None:
        for child in self.cards_inner.winfo_children():
            child.destroy()
        q = self.search_var.get().strip().lower() if self.pro_mode else ""
        if self.pro_mode and self.active_cat == "advanced" and not q:
            self._render_advanced_settings()
            return
        items = []
        for a in ACTIONS:
            if not self.pro_mode:
                if a.is_simple:
                    items.append(a)
                continue
            name = a.name_ru if self.lang == "ru" else a.name_en
            desc = a.desc_ru if self.lang == "ru" else a.desc_en
            if q:
                if q in a.code.lower() or q in name.lower() or q in desc.lower():
                    items.append(a)
            elif self.active_cat == "all" or a.cat == self.active_cat:
                items.append(a)

        cols = 2 if self.cards_canvas.winfo_width() >= 680 else 1
        for col in range(cols):
            self.cards_inner.grid_columnconfigure(col, weight=1, uniform="cards")

        row_offset = 0
        if not q and not self._is_system_initialized():
            banner = tk.Frame(
                self.cards_inner,
                bg="#18221C",
                highlightbackground=ACCENT_EMERALD,
                highlightthickness=1,
                padx=14,
                pady=12,
            )
            banner.grid(row=0, column=0, columnspan=cols, sticky="ew", pady=(0, 10))
            b_left = tk.Frame(banner, bg="#18221C")
            b_left.pack(side=tk.LEFT, fill=tk.X, expand=True)
            tk.Label(
                b_left,
                text=self._t(
                    "First-Time Setup — Atratus Needs Initialization",
                    "Первичная настройка Atratus — требуется инициализация",
                ),
                bg="#18221C",
                fg=ACCENT_EMERALD,
                font=("Helvetica", 12, "bold"),
            ).pack(anchor="w")
            tk.Label(
                b_left,
                text=self._t(
                    "market.db or core models are not created yet. Run the guided wizard to download history and train models.",
                    "База market.db или базовые модели ещё не созданы. Запустите мастер, чтобы скачать историю и обучить модели.",
                ),
                bg="#18221C",
                fg=TEXT_SECONDARY,
                font=("Helvetica", 10),
            ).pack(anchor="w", pady=(2, 0))
            RoundedButton(
                banner,
                self._t("Start Setup Wizard →", "Запустить мастер →"),
                168,
                34,
                "#18221C",
                ACCENT_EMERALD,
                ACCENT_EMERALD_HOVER,
                ACCENT_EMERALD,
                "#06140E",
                lambda: self._run_code("SETUP"),
                radius=8,
                font=("Helvetica", 10, "bold"),
            ).pack(side=tk.RIGHT, padx=(10, 0))
            row_offset = 1

        for idx, item in enumerate(items):
            r, c = divmod(idx, cols)
            r += row_offset
            card = tk.Frame(
                self.cards_inner,
                bg=BG_CARD,
                highlightbackground=BORDER_COL,
                highlightthickness=1,
                padx=14,
                pady=12,
                cursor="hand2",
            )
            card.grid(row=r, column=c, sticky="nsew", padx=(0, 10 if c == 0 and cols == 2 else 0), pady=(0, 10))
            accent = CAT_COLORS.get(item.cat, ACCENT_EMERALD)

            top = tk.Frame(card, bg=BG_CARD)
            top.pack(fill=tk.X)
            badge = tk.Label(
                top,
                text=item.code,
                bg="#1C2636",
                fg=accent,
                font=("Menlo", 10, "bold"),
                padx=7,
                pady=2,
            )
            badge.pack(side=tk.LEFT)
            title = tk.Label(
                top,
                text=item.name_ru if self.lang == "ru" else item.name_en,
                bg=BG_CARD,
                fg=TEXT_PRIMARY,
                font=("Helvetica", 11, "bold"),
                padx=8,
            )
            title.pack(side=tk.LEFT, fill=tk.X, expand=True)
            tag = tk.Label(
                top,
                text=item.tag,
                bg="#1E2938",
                fg=TEXT_SECONDARY,
                font=("Helvetica", 9, "bold"),
                padx=6,
                pady=2,
            )
            tag.pack(side=tk.RIGHT)

            desc = tk.Label(
                card,
                text=item.desc_ru if self.lang == "ru" else item.desc_en,
                bg=BG_CARD,
                fg=TEXT_SECONDARY,
                font=("Helvetica", 10),
                justify=tk.LEFT,
                anchor="w",
                wraplength=310,
            )
            desc.pack(fill=tk.X, pady=(8, 0))

            for w in (card, top, badge, title, tag, desc):
                w.bind("<Button-1>", lambda _e, it=item: self._on_card_click(it))
                w.bind("<Enter>", lambda _e, f=card, t=top, d=desc, l=title: self._hover_card(f, t, d, l, True))
                w.bind("<Leave>", lambda _e, f=card, t=top, d=desc, l=title: self._hover_card(f, t, d, l, False))

    def _on_card_click(self, item: ActionItem) -> None:
        if item.code == "TRAIN":
            self._open_train_dialog(item)
            return
        self._launch_action(item)

    def _open_train_dialog(self, item: ActionItem) -> None:
        win = tk.Toplevel(self)
        win.title(self._t("Train / Retrain Models", "Обучение и переобучение моделей"))
        win.geometry("560x430")
        win.resizable(False, False)
        win.configure(bg=BG_CANVAS)
        win.grab_set()

        hdr = tk.Frame(win, bg=BG_CARD, padx=18, pady=12)
        hdr.pack(side=tk.TOP, fill=tk.X)
        tk.Label(
            hdr,
            text=self._t("Model Training & Selective Retraining", "Обучение и выборочное переобучение моделей"),
            bg=BG_CARD, fg=TEXT_PRIMARY, font=("Helvetica", 13, "bold"),
        ).pack(anchor="w")

        warn = tk.Frame(win, bg="#2A2010", highlightbackground=ACCENT_AMBER, highlightthickness=1, padx=12, pady=10)
        warn.pack(side=tk.TOP, fill=tk.X, padx=18, pady=(12, 8))
        tk.Label(
            warn,
            text=self._t(
                "Note: Both initial model training and subsequent periodic retraining take noticeable time (faster on GPU, slower on CPU). Pick New Assets, Per-Asset, or Single Market to avoid retraining everything.",
                "Важно: как первичное обучение, так и последующее переобучение занимают значительное время. Выберите «Новые», «Поактивно» или «Один рынок», чтобы не переучивать все модели.",
            ),
            bg="#2A2010", fg="#FDE68A", font=("Helvetica", 10), justify=tk.LEFT, wraplength=490,
        ).pack(anchor="w")

        body = tk.Frame(win, bg=BG_CANVAS, padx=18, pady=8)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        scope_var = tk.StringVar(value="new")
        assets_var = tk.StringVar(value="SBER,NVDA,BTC")
        mkt_var = tk.StringVar(value="RUS")

        scopes = [
            ("new", self._t("Only New Assets (fast incremental)", "Только новые активы (быстро)")),
            ("assets", self._t("Per-Asset (selected tickers)", "Поактивно (указать тикеры)")),
            ("market", self._t("Single Market (Session Split + Timing)", "Один рынок (Session Split + Timing)")),
            ("core", self._t("Core Retrain (setup_wizard lite --force)", "Базовое переобучение (lite --force)")),
            ("full", self._t("Full Retrain (all models + 1H RL, slow)", "Полное переобучение (все модели + 1H RL, долго)")),
            ("status", self._t("Check DB Coverage & ETA (--status)", "Проверить покрытие БД и время (--status)")),
        ]
        for val, lbl in scopes:
            tk.Radiobutton(
                body, text=lbl, value=val, variable=scope_var,
                bg=BG_CANVAS, fg=TEXT_PRIMARY, selectcolor=BG_CARD,
                activebackground=BG_CANVAS, activeforeground=TEXT_PRIMARY,
                font=("Helvetica", 10), anchor="w", command=lambda: _sync_fields(),
            ).pack(fill=tk.X, pady=2)

        row_assets = tk.Frame(body, bg=BG_CANVAS)
        tk.Label(row_assets, text=self._t("Tickers (CSV):", "Тикеры (через запятую):"), bg=BG_CANVAS, fg=TEXT_SECONDARY, font=("Helvetica", 10)).pack(side=tk.LEFT, padx=(0, 8))
        tk.Entry(row_assets, textvariable=assets_var, bg=BG_INPUT, fg=TEXT_PRIMARY, insertbackground=TEXT_PRIMARY, relief=tk.FLAT, font=("Menlo", 11), width=28).pack(side=tk.LEFT)

        row_mkt = tk.Frame(body, bg=BG_CANVAS)
        tk.Label(row_mkt, text=self._t("Market:", "Рынок:"), bg=BG_CANVAS, fg=TEXT_SECONDARY, font=("Helvetica", 10)).pack(side=tk.LEFT, padx=(0, 8))
        om = tk.OptionMenu(row_mkt, mkt_var, "RUS", "US", "EU", "CRYPTO", "COMMOD", "FOREX", "INDICES", "ETFS")
        om.configure(bg=BG_INPUT, fg=TEXT_PRIMARY, highlightthickness=1, highlightbackground=BORDER_COL, relief=tk.FLAT)
        om.pack(side=tk.LEFT)

        def _sync_fields() -> None:
            row_assets.pack_forget()
            row_mkt.pack_forget()
            sc = scope_var.get()
            if sc == "assets":
                row_assets.pack(fill=tk.X, pady=(8, 2))
            elif sc == "market":
                row_mkt.pack(fill=tk.X, pady=(8, 2))

        _sync_fields()

        ftr = tk.Frame(win, bg=BG_CARD, padx=18, pady=12)
        ftr.pack(side=tk.BOTTOM, fill=tk.X)

        def _start() -> None:
            sc = scope_var.get()
            if sc == "status":
                args = ("retrain_models.py", "--status")
            else:
                args_list = ["retrain_models.py", "--scope", sc, "--lang", self.lang]
                if sc == "assets":
                    raw = assets_var.get().strip()
                    if not raw:
                        messagebox.showwarning(self._t("Tickers required", "Нужны тикеры"), self._t("Enter at least one ticker.", "Укажите хотя бы один тикер."), parent=win)
                        return
                    args_list.extend(["--assets", raw])
                elif sc == "market":
                    args_list.extend(["--market", mkt_var.get()])
                args = tuple(args_list)
            win.destroy()
            dyn = ActionItem(item.cat, item.code, item.name_en, item.name_ru, item.desc_en, item.desc_ru, args, item.tag, item.is_simple)
            self._launch_action(dyn)

        RoundedButton(ftr, self._t("Start", "Запустить"), 128, 32, BG_CARD, ACCENT_EMERALD, ACCENT_EMERALD_HOVER, ACCENT_EMERALD, "#06140E", _start, radius=8, font=("Helvetica", 10, "bold")).pack(side=tk.RIGHT, padx=(8, 0))
        RoundedButton(ftr, self._t("Cancel", "Отмена"), 96, 32, BG_CARD, "#1E293B", BG_CARD_HOVER, BORDER_COL, TEXT_SECONDARY, win.destroy, radius=8, font=("Helvetica", 10)).pack(side=tk.RIGHT)

    def _adv_read_json(self, rel_path: Path) -> dict:
        try:
            if rel_path.exists():
                data = json.loads(rel_path.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
        except Exception:
            pass
        return {}

    def _adv_read_env(self) -> dict[str, str]:
        env_path = self.app_dir / ".env"
        out: dict[str, str] = {}
        if not env_path.exists():
            return out
        try:
            for raw in env_path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
        except Exception:
            pass
        return out

    def _adv_write_env(self, updates: dict[str, str]) -> None:
        env_path = self.app_dir / ".env"
        lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
        written: set[str] = set()
        for idx, raw in enumerate(lines):
            s = raw.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k = s.split("=", 1)[0].strip()
            if k in updates:
                lines[idx] = f"{k}={updates[k]}"
                written.add(k)
        for k, v in updates.items():
            if k not in written:
                lines.append(f"{k}={v}")
        env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _render_advanced_settings(self) -> None:
        self.cards_inner.grid_columnconfigure(0, weight=1, uniform="")
        self._adv_session = self._adv_read_json(self.app_dir / "timing_policy_session.json")
        self._adv_dpg = self._adv_read_json(self.app_dir / "models" / "rl" / "dpg_universal_meta.json")
        self._adv_iql = self._adv_read_json(self.app_dir / "models" / "rl" / "iql_universal_meta.json")
        self._adv_env = self._adv_read_env()
        self._adv_mkt = getattr(self, "_adv_mkt", "RUS")
        self._adv_vars: dict[str, tk.Variable] = {}
        self._adv_secret_entries: list[tk.Entry] = []

        def make_card(title_en: str, title_ru: str, sub_en: str, sub_ru: str) -> tk.Frame:
            card = tk.Frame(
                self.cards_inner,
                bg=BG_CARD,
                highlightbackground=BORDER_COL,
                highlightthickness=1,
                padx=16,
                pady=12,
            )
            card.pack(fill=tk.X, pady=(0, 12))
            tk.Label(
                card,
                text=self._t(title_en, title_ru),
                bg=BG_CARD,
                fg=TEXT_PRIMARY,
                font=("Helvetica", 12, "bold"),
                anchor="w",
            ).pack(fill=tk.X)
            tk.Label(
                card,
                text=self._t(sub_en, sub_ru),
                bg=BG_CARD,
                fg=TEXT_SECONDARY,
                font=("Helvetica", 10),
                justify=tk.LEFT,
                anchor="w",
                wraplength=680,
            ).pack(fill=tk.X, pady=(3, 10))
            return card

        def add_entry(parent: tk.Frame, key: str, lbl_en: str, lbl_ru: str, val: str, help_en: str, help_ru: str, secret: bool = False) -> None:
            row = tk.Frame(parent, bg=BG_CARD)
            row.pack(fill=tk.X, pady=(0, 8))
            top = tk.Frame(row, bg=BG_CARD)
            top.pack(fill=tk.X)
            tk.Label(top, text=self._t(lbl_en, lbl_ru), bg=BG_CARD, fg=TEXT_PRIMARY, font=("Helvetica", 10, "bold"), anchor="w").pack(side=tk.LEFT)
            var = tk.StringVar(value=str(val))
            self._adv_vars[key] = var
            ent = tk.Entry(
                top,
                textvariable=var,
                bg=BG_INPUT,
                fg=TEXT_PRIMARY,
                insertbackground=TEXT_PRIMARY,
                relief=tk.FLAT,
                highlightbackground=BORDER_COL,
                highlightthickness=1,
                font=("Menlo", 10),
                width=26,
                show="*" if secret else "",
            )
            ent.pack(side=tk.RIGHT)
            if secret:
                self._adv_secret_entries.append(ent)
            tk.Label(
                row,
                text=self._t(help_en, help_ru),
                bg=BG_CARD,
                fg=TEXT_MUTED,
                font=("Helvetica", 9),
                justify=tk.LEFT,
                anchor="w",
                wraplength=680,
            ).pack(fill=tk.X, pady=(2, 0))

        def add_option(parent: tk.Frame, key: str, lbl_en: str, lbl_ru: str, choices: list[str], val: str, help_en: str, help_ru: str, on_change=None) -> None:
            row = tk.Frame(parent, bg=BG_CARD)
            row.pack(fill=tk.X, pady=(0, 8))
            top = tk.Frame(row, bg=BG_CARD)
            top.pack(fill=tk.X)
            tk.Label(top, text=self._t(lbl_en, lbl_ru), bg=BG_CARD, fg=TEXT_PRIMARY, font=("Helvetica", 10, "bold"), anchor="w").pack(side=tk.LEFT)
            var = tk.StringVar(value=val if val in choices else choices[0])
            self._adv_vars[key] = var
            if on_change is not None:
                var.trace_add("write", lambda *_a: on_change(var.get()))
            om = tk.OptionMenu(top, var, *choices)
            om.configure(bg=BG_INPUT, fg=TEXT_PRIMARY, activebackground=BG_CARD_HOVER, activeforeground=TEXT_PRIMARY, highlightthickness=1, highlightbackground=BORDER_COL, relief=tk.FLAT, font=("Helvetica", 10))
            om["menu"].configure(bg=BG_INPUT, fg=TEXT_PRIMARY)
            om.pack(side=tk.RIGHT)
            tk.Label(
                row,
                text=self._t(help_en, help_ru),
                bg=BG_CARD,
                fg=TEXT_MUTED,
                font=("Helvetica", 9),
                justify=tk.LEFT,
                anchor="w",
                wraplength=680,
            ).pack(fill=tk.X, pady=(2, 0))

        # Header & Presets
        hdr = make_card(
            "Advanced Settings — Calibration & Feeds",
            "Advanced Settings — Калибровка и источники данных",
            "Fine-tune Live RL target precision, Universal RL, Session Policy, and Real-Time MOEX feeds. Every setting includes an explanation.",
            "Настройка целевой точности Live RL, Universal RL, Session Policy и real-time источников MOEX. Для каждого параметра дано пояснение.",
        )
        btn_bar = tk.Frame(hdr, bg=BG_CARD)
        btn_bar.pack(fill=tk.X, pady=(0, 6))
        self._adv_status_lbl = tk.Label(hdr, text=self._t("Loaded configs from disk.", "Конфигурации загружены с диска."), bg=BG_CARD, fg=TEXT_SECONDARY, font=("Helvetica", 9), anchor="w")
        self._adv_status_lbl.pack(fill=tk.X)

        def make_btn(text: str, bg: str, fg: str, cmd) -> None:
            tk.Button(
                btn_bar,
                text=text,
                command=cmd,
                bg=bg,
                fg=fg,
                activebackground=bg,
                activeforeground=fg,
                relief=tk.FLAT,
                padx=10,
                pady=5,
                font=("Helvetica", 9, "bold"),
                cursor="hand2",
            ).pack(side=tk.LEFT, padx=(0, 6))

        def get_mkt_dict(mkt: str) -> dict:
            bm = self._adv_session.setdefault("by_market", {})
            return bm.setdefault(mkt, {})

        def sync_mkt() -> None:
            m = get_mkt_dict(self._adv_mkt)
            for k, lo, hi in (
                ("entry_margin", 0.0, 0.52),
                ("entry_margin_short", 0.0, 0.52),
                ("min_z_edge", 0.0, 3.0),
                ("take_profit_atr", 0.0, 3.0),
                ("min_tp_ret", 0.0, 0.05),
                ("trail_atr", 1.0, 10.0),
                ("flip_margin", 0.20, 0.52),
            ):
                if f"sp_{k}" in self._adv_vars:
                    try:
                        m[k] = round(max(lo, min(hi, float(str(self._adv_vars[f"sp_{k}"].get()).replace(",", ".")))), 6)
                    except ValueError:
                        pass
            for k, lo, hi in (("max_hold_days", 1, 60), ("cooldown_days", 0, 10), ("max_open_per_side", 0, 300), ("mkt_trend_ma", 0, 2)):
                if f"sp_{k}" in self._adv_vars:
                    try:
                        m[k] = max(lo, min(hi, round(float(str(self._adv_vars[f"sp_{k}"].get()).replace(",", ".")))))
                    except ValueError:
                        pass

        def populate_mkt(mkt: str) -> None:
            m = get_mkt_dict(mkt)
            defaults = {
                "entry_margin": 0.08, "entry_margin_short": 0.16, "min_z_edge": 0.75,
                "take_profit_atr": 0.55, "min_tp_ret": 0.0012 if mkt == "FOREX" else 0.0056,
                "trail_atr": 3.8, "flip_margin": 0.52, "max_hold_days": 15,
                "cooldown_days": 0, "max_open_per_side": 36, "mkt_trend_ma": 1,
            }
            for k, dv in defaults.items():
                if f"sp_{k}" in self._adv_vars:
                    self._adv_vars[f"sp_{k}"].set(str(m.get(k, dv)))

        def apply_preset(name: str) -> None:
            if name == "precision":
                self._adv_vars["live_tp"].set("90")
                self._adv_vars["dpg_ec"].set("0.32")
                self._adv_vars["dpg_tp"].set("0.48")
                self._adv_vars["dpg_mh"].set("14")
                self._adv_vars["iql_md"].set("0.009")
                presets = {
                    "RUS": (0.08, 0.06, 0.60, 0.45, 0.0056, 3.8, 0.52, 15, 0, 92, 1),
                    "CRYPTO": (0.34, 0.08, 0.55, 0.48, 0.0056, 3.8, 0.52, 14, 0, 40, 1),
                    "COMMOD": (0.14, 0.08, 0.52, 0.50, 0.0056, 3.8, 0.52, 15, 0, 28, 1),
                    "US": (0.43, 0.36, 1.45, 0.56, 0.0056, 3.8, 0.52, 15, 1, 60, 2),
                    "EU": (0.00, 0.42, 1.32, 0.64, 0.0056, 3.5, 0.52, 14, 1, 36, 0),
                    "FOREX": (0.00, 0.38, 1.25, 0.48, 0.0012, 3.6, 0.52, 14, 1, 28, 0),
                    "ETFS": (0.18, 0.38, 1.20, 0.58, 0.0056, 3.8, 0.52, 15, 1, 36, 0),
                }
            elif name == "balanced":
                self._adv_vars["live_tp"].set("85")
                self._adv_vars["dpg_ec"].set("0.32")
                self._adv_vars["dpg_tp"].set("0.52")
                self._adv_vars["dpg_mh"].set("15")
                self._adv_vars["iql_md"].set("0.0075")
                presets = {
                    "RUS": (0.06, 0.06, 0.55, 0.50, 0.0056, 3.8, 0.52, 15, 0, 92, 1),
                    "CRYPTO": (0.30, 0.08, 0.50, 0.52, 0.0056, 3.8, 0.52, 14, 0, 40, 1),
                    "COMMOD": (0.12, 0.08, 0.50, 0.55, 0.0056, 3.8, 0.52, 15, 0, 28, 1),
                    "US": (0.38, 0.34, 1.30, 0.58, 0.0056, 3.8, 0.52, 15, 1, 64, 2),
                }
            else:
                self._adv_vars["live_tp"].set("80")
                self._adv_vars["dpg_ec"].set("0.28")
                self._adv_vars["dpg_tp"].set("0.45")
                self._adv_vars["dpg_mh"].set("12")
                self._adv_vars["iql_md"].set("0.006")
                presets = {
                    "RUS": (0.02, 0.04, 0.45, 0.42, 0.0056, 3.8, 0.52, 14, 0, 110, 1),
                    "CRYPTO": (0.25, 0.05, 0.45, 0.45, 0.0056, 3.8, 0.52, 12, 0, 48, 1),
                    "COMMOD": (0.10, 0.06, 0.45, 0.46, 0.0056, 3.8, 0.52, 14, 0, 32, 1),
                    "US": (0.34, 0.30, 1.15, 0.52, 0.0056, 3.8, 0.52, 14, 0, 72, 1),
                }
            for mk, vals in presets.items():
                md = get_mkt_dict(mk)
                md.update({
                    "entry_margin": vals[0], "entry_margin_short": vals[1], "min_z_edge": vals[2],
                    "take_profit_atr": vals[3], "min_tp_ret": vals[4], "trail_atr": vals[5],
                    "flip_margin": vals[6], "exit_hysteresis": vals[6],
                    "exit_z_floor": -1.0 if vals[6] >= 0.50 else -0.6,
                    "max_hold_days": vals[7], "cooldown_days": vals[8],
                    "max_open_per_side": vals[9], "mkt_trend_ma": vals[10],
                })
            populate_mkt(self._adv_mkt)
            self._adv_status_lbl.configure(
                text=self._t("Preset loaded (click Save to write to disk).", "Пресет загружен (нажмите «Сохранить» для записи)."),
                fg=ACCENT_AMBER,
            )

        def save_all(rebuild: bool) -> None:
            try:
                sync_mkt()
                self._adv_dpg["entry_center"] = round(max(0.10, min(0.80, float(self._adv_vars["dpg_ec"].get().replace(",", ".")))), 4)
                self._adv_dpg["tp_atr_mult"] = round(max(0.10, min(3.0, float(self._adv_vars["dpg_tp"].get().replace(",", ".")))), 4)
                self._adv_dpg["max_hold"] = max(2, min(60, round(float(self._adv_vars["dpg_mh"].get().replace(",", ".")))))
                self._adv_iql["margin_delta"] = round(max(0.0001, min(0.05, float(self._adv_vars["iql_md"].get().replace(",", ".")))), 6)

                (self.app_dir / "timing_policy_session.json").write_text(json.dumps(self._adv_session, indent=2) + "\n", encoding="utf-8")
                rl_dir = self.app_dir / "models" / "rl"
                rl_dir.mkdir(parents=True, exist_ok=True)
                (rl_dir / "dpg_universal_meta.json").write_text(json.dumps(self._adv_dpg, indent=2) + "\n", encoding="utf-8")
                (rl_dir / "iql_universal_meta.json").write_text(json.dumps(self._adv_iql, indent=2) + "\n", encoding="utf-8")

                self._adv_write_env({
                    "LIVE_RL_TARGET_PRECISION": str(self._adv_vars["live_tp"].get()).strip() or "90",
                    "MOEX_LIVE_PROVIDER": str(self._adv_vars["env_prov"].get()).strip() or "auto",
                    "FINAM_API_SECRET": str(self._adv_vars["env_finam"].get()).strip(),
                    "TINVEST_TOKEN": str(self._adv_vars["env_tinvest"].get()).strip(),
                    "ALOR_REFRESH_TOKEN": str(self._adv_vars["env_alor"].get()).strip(),
                    "BCS_REFRESH_TOKEN": str(self._adv_vars["env_bcs"].get()).strip(),
                    "MOEX_API_KEY": str(self._adv_vars["env_apim"].get()).strip(),
                    "GTRADE_LIVE_TG_ALERTS": "1" if self._adv_vars["env_tg"].get() else "0",
                    "ATRATUS_LOW_RAM": "1" if self._adv_vars["env_lowram"].get() else "0",
                })
                msg = self._t("Settings saved cleanly to disk.", "Настройки успешно сохранены на диск.")
                self._adv_status_lbl.configure(text=msg, fg=ACCENT_EMERALD)
                self.lbl_hero_status.configure(text=msg, fg=ACCENT_EMERALD)
                if rebuild:
                    self._launch_action(ActionItem(
                        "policies", "REBUILD",
                        "Rebuild Session Timing Log", "Пересборка лога Session Policy",
                        "Replay session_timing_log with updated parameters.",
                        "Пересборка session_timing_log с обновлёнными параметрами.",
                        ("-c", "from core import session_timing as st, dashboard; st.rebuild_log(); dashboard.cache_clear(); print('[OK] Session Policy log rebuilt.')"),
                        "POLICY",
                    ))
            except Exception as exc:
                self._adv_status_lbl.configure(text=self._t("Save failed: ", "Ошибка сохранения: ") + str(exc), fg=ACCENT_RED_SOFT)

        make_btn(self._t("Save Settings", "Сохранить"), ACCENT_EMERALD, "#061C16", lambda: save_all(False))
        make_btn(self._t("Save & Rebuild Log", "Сохранить и пересчитать логи"), ACCENT_INDIGO, "#FFFFFF", lambda: save_all(True))
        make_btn(self._t("Precision 80%+", "Точность 80%+"), "#1E293B", TEXT_PRIMARY, lambda: apply_preset("precision"))
        make_btn(self._t("Balanced", "Баланс"), "#1E293B", TEXT_PRIMARY, lambda: apply_preset("balanced"))
        make_btn(self._t("High-Volume", "Макс. объём"), "#1E293B", TEXT_PRIMARY, lambda: apply_preset("volume"))
        make_btn(self._t("Reset", "Сброс"), "#3B1F1F", "#FCA5A5", lambda: apply_preset("precision"))

        # 1. Live RL & Universal RL
        rl_c = make_card(
            "1. Live RL & Universal RL Calibration",
            "1. Калибровка Live RL и Universal RL",
            "Controls Live RL target precision for [AL]/[LIVE] and entry/harvest thresholds for DPG & Double-IQL.",
            "Управляет целевой точностью Live RL для [AL]/[LIVE] и порогами входа/фиксации DPG и Double-IQL.",
        )
        add_option(
            rl_c, "live_tp",
            "Live RL Target Precision (%)", "Целевая точность Live RL (%)",
            ["75", "80", "85", "90", "95"],
            self._adv_env.get("LIVE_RL_TARGET_PRECISION", "90"),
            "Target precision passed via --target-precision when launching Live RL Auto-Learner [AL] or Monitor [LIVE].",
            "Целевая точность (--target-precision), передаваемая при запуске автообучения Live RL [AL] и монитора [LIVE].",
        )
        add_entry(
            rl_c, "dpg_ec", "DPG Entry Center (entry_center)", "Порог входа DPG (entry_center)",
            str(self._adv_dpg.get("entry_center", 0.32)),
            "Minimum DPG band center strength to enter (0.25–0.45). Higher = stricter filter, fewer but cleaner trades.",
            "Минимальная сила сигнала DPG для входа (0.25–0.45). Выше значение — строже отбор, ниже — больше сигналов.",
        )
        add_entry(
            rl_c, "dpg_tp", "DPG Take-Profit ATR (tp_atr_mult)", "Тейк-профит DPG в ATR (tp_atr_mult)",
            str(self._adv_dpg.get("tp_atr_mult", 0.48)),
            "Profit harvest target in daily ATR units (0.40–0.85). Lower harvests gains faster and increases win rate.",
            "Цель фиксации прибыли в долях дневного ATR (0.40–0.85). Меньше значение — быстрее фиксация профита и выше Win Rate.",
        )
        add_entry(
            rl_c, "dpg_mh", "DPG Max Hold Days (max_hold)", "Макс. удержание DPG, дней (max_hold)",
            str(self._adv_dpg.get("max_hold", 14)),
            "Maximum holding duration in trading days before forced exit (5–28).",
            "Максимальное число торговых дней удержания позиции DPG до принудительного закрытия (5–28).",
        )
        add_entry(
            rl_c, "iql_md", "Double-IQL Margin Delta (margin_delta)", "Порог перевеса Double-IQL (margin_delta)",
            str(self._adv_iql.get("margin_delta", 0.009)),
            "Minimum Q-value advantage for Double-IQL (0.004–0.015). Directly balances RL Strong accuracy vs trade volume.",
            "Минимальный перевес Q-значения Double-IQL (0.004–0.015). Напрямую регулирует баланс точности RL Strong и объёма сделок.",
        )

        # 2. Session Policy
        sp_c = make_card(
            "2. Session Policy Calibration (timing_policy_session.json)",
            "2. Калибровка Session Policy (timing_policy_session.json)",
            "Per-market entry/exit rules driving Session Policy Win Rate and Stage-A anchor for Universal RL.",
            "Порыночные правила входа/выхода, формирующие Session Policy Win Rate и якорь Stage-A для Universal RL.",
        )

        def on_mkt_switch(new_mkt: str) -> None:
            if new_mkt == self._adv_mkt:
                return
            sync_mkt()
            self._adv_mkt = new_mkt
            populate_mkt(new_mkt)

        add_option(
            sp_c, "sp_mkt", "Market", "Рынок",
            ["RUS", "US", "CRYPTO", "COMMOD", "EU", "FOREX", "ETFS", "INDICES"],
            self._adv_mkt,
            "Select which market's rules to edit below.",
            "Выберите рынок для редактирования параметров ниже.",
            on_change=on_mkt_switch,
        )
        add_entry(sp_c, "sp_entry_margin", "Long Entry Margin (entry_margin)", "Порог входа LONG (entry_margin)", "0.08",
                  "Required quantile edge above 0.50 for LONG (0.00–0.52; 0.52 disables LONG).",
                  "Запас ранга q выше 0.50 для входа в LONG (0.00–0.52; 0.52 отключает LONG).")
        add_entry(sp_c, "sp_entry_margin_short", "Short Entry Margin (entry_margin_short)", "Порог входа SHORT (entry_margin_short)", "0.06",
                  "Required quantile edge below 0.50 for SHORT (0.00–0.52; 0.52 disables SHORT).",
                  "Запас ранга q ниже 0.50 для входа в SHORT (0.00–0.52; 0.52 отключает SHORT).")
        add_entry(sp_c, "sp_min_z_edge", "Min Z-Score Conviction (min_z_edge)", "Мин. уверенность Z-Score (min_z_edge)", "0.60",
                  "Minimum cross-sectional z-score required to enter (0.0–2.5).",
                  "Минимальный cross-sectional z-score уверенности сигнала (0.0–2.5).")
        add_entry(sp_c, "sp_take_profit_atr", "Take-Profit Target ATR (take_profit_atr)", "Цель тейк-профита в ATR (take_profit_atr)", "0.45",
                  "Profit harvest target in 14-day ATR multiples (0.35–1.50).",
                  "Цель фиксации прибыли в долях 14-дневного ATR (0.35–1.50).")
        add_entry(sp_c, "sp_min_tp_ret", "Min Take-Profit Floor (min_tp_ret)", "Мин. порог тейка выше комиссии (min_tp_ret)", "0.0056",
                  "Minimum gross profit before take-profit fires (0.0056 = 56 bp, 0.0012 = 12 bp FX). Prevents sub-commission exits.",
                  "Минимальный валовый профит для тейка (0.0056 = 56 bp, 0.0012 = 12 bp для Forex). Исключает выход в минус из-за комиссии.")
        add_entry(sp_c, "sp_trail_atr", "Trailing Stop ATR (trail_atr)", "Трейлинг-стоп в ATR (trail_atr)", "3.8",
                  "Protective drawdown limit from peak profit in ATR units (2.0–6.0).",
                  "Защитный трейлинг-стоп от пика прибыли в единицах ATR (2.0–6.0).")
        add_entry(sp_c, "sp_flip_margin", "Flip Exit Margin (flip_margin)", "Порог выхода по развороту (flip_margin)", "0.52",
                  "Opposite-rank threshold for flip exit (0.52 disables noisy 1-bar flip churn).",
                  "Порог противоположного сигнала для закрытия (0.52 отключает убыточный 1-барный «пинг-понг»).")
        add_entry(sp_c, "sp_max_hold_days", "Max Hold Days (max_hold_days)", "Макс. удержание, дней (max_hold_days)", "15",
                  "Maximum trade duration in days (5–22).",
                  "Максимальная длительность сделки в днях (5–22).")
        add_entry(sp_c, "sp_cooldown_days", "Cooldown Days (cooldown_days)", "Пауза после закрытия (cooldown_days)", "0",
                  "Days to wait after an exit before re-entering (0 = immediate slot recycling).",
                  "Дней паузы после закрытия сделки перед повторным входом (0 = сразу).")
        add_entry(sp_c, "sp_max_open_per_side", "Max Open Per Side (max_open_per_side)", "Лимит позиций на сторону (max_open_per_side)", "92",
                  "Max concurrent LONG or SHORT positions on this market (0 = unlimited).",
                  "Максимум одновременно открытых LONG или SHORT позиций на рынке (0 = без лимита).")
        add_option(sp_c, "sp_mkt_trend_ma", "Market Trend Filter (mkt_trend_ma)", "Фильтр тренда рынка (mkt_trend_ma)",
                   ["0", "1", "2"], "1",
                   "0 = disabled, 1 = market MA50 trend guard, 2 = market MA200 trend guard.",
                   "0 = выкл, 1 = фильтр тренда рынка по MA50, 2 = фильтр по MA200.")
        populate_mkt(self._adv_mkt)

        # 3. Live Feeds & .env
        env_c = make_card(
            "3. Real-Time MOEX Feeds & System (.env)",
            "3. Real-Time источники MOEX и система (.env)",
            "Configure free read-only broker tokens or paid MOEX AlgoPack API key for zero-delay MOEX quotes, plus Telegram and Low-RAM switches.",
            "Настройка бесплатных read-only токенов брокеров или платного ключа MOEX AlgoPack для данных без задержки 15 мин, а также Telegram и режима ОЗУ.",
        )
        add_option(env_c, "env_prov", "MOEX Live Provider (MOEX_LIVE_PROVIDER)", "Провайдер MOEX Live (MOEX_LIVE_PROVIDER)",
                   ["auto", "finam", "tinvest", "alor", "bcs", "moex_apim", "moex_iss"],
                   self._adv_env.get("MOEX_LIVE_PROVIDER", "auto"),
                   "auto tries configured tokens in order with automatic failover; moex_iss uses 15-min delayed public feed.",
                   "auto использует первый заполненный токен с авто-фолбэком; moex_iss — публичный фид с задержкой 15 мин.")
        add_entry(env_c, "env_finam", "Finam Trade API Secret (FINAM_API_SECRET)", "Секретный ключ Финам (FINAM_API_SECRET)",
                  self._adv_env.get("FINAM_API_SECRET", ""),
                  "Free read-only API secret from tradeapi.finam.ru (1m, 1s OFI, L1 order book).",
                  "Бесплатный read-only ключ из личного кабинета Финам (tradeapi.finam.ru).", secret=True)
        add_entry(env_c, "env_tinvest", "T-Invest Read-Only Token (TINVEST_TOKEN)", "Токен Т-Инвестиций (TINVEST_TOKEN)",
                  self._adv_env.get("TINVEST_TOKEN", ""),
                  "Free read-only token from T-Investments Settings -> T-Invest API Tokens.",
                  "Бесплатный read-only токен из веб-кабинета Т-Инвестиций -> Настройки -> Токены API.", secret=True)
        add_entry(env_c, "env_alor", "Alor Refresh Token (ALOR_REFRESH_TOKEN)", "Refresh-токен Алор (ALOR_REFRESH_TOKEN)",
                  self._adv_env.get("ALOR_REFRESH_TOKEN", ""),
                  "Free read-only Refresh Token from alor.dev developer portal.",
                  "Бесплатный read-only Refresh Token с портала разработчиков alor.dev.", secret=True)
        add_entry(env_c, "env_bcs", "BCS Refresh Token (BCS_REFRESH_TOKEN)", "Refresh-токен БКС (BCS_REFRESH_TOKEN)",
                  self._adv_env.get("BCS_REFRESH_TOKEN", ""),
                  "Free trade-api-read refresh token from BCS World of Investments web cabinet.",
                  "Бесплатный refresh-токен trade-api-read из веб-кабинета БКС Мир Инвестиций.", secret=True)
        add_entry(env_c, "env_apim", "MOEX ISS / AlgoPack Key (MOEX_API_KEY)", "Платный ключ MOEX AlgoPack (MOEX_API_KEY)",
                  self._adv_env.get("MOEX_API_KEY", ""),
                  "Optional paid Bearer API key for apim.moex.com (includes real-time full-board L1 & IMOEX).",
                  "Опциональный платный Bearer ключ для apim.moex.com (включает real-time TQBR и IMOEX).", secret=True)

        show_var = tk.BooleanVar(value=False)

        def toggle_secrets() -> None:
            ch = "" if show_var.get() else "*"
            for e in self._adv_secret_entries:
                e.configure(show=ch)

        tk.Checkbutton(
            env_c,
            text=self._t("Show token values", "Показать значения токенов"),
            variable=show_var,
            command=toggle_secrets,
            bg=BG_CARD, fg=TEXT_SECONDARY, selectcolor=BG_INPUT,
            activebackground=BG_CARD, activeforeground=TEXT_PRIMARY, anchor="w",
        ).pack(fill=tk.X, pady=(0, 6))

        tg_var = tk.BooleanVar(value=self._adv_env.get("GTRADE_LIVE_TG_ALERTS", "0") == "1")
        self._adv_vars["env_tg"] = tg_var
        tk.Checkbutton(
            env_c,
            text=self._t("Enable automatic Live RL push alerts in Telegram bot (GTRADE_LIVE_TG_ALERTS=1)",
                         "Включить автоматическую рассылку Live RL сигналов в Telegram-боте (GTRADE_LIVE_TG_ALERTS=1)"),
            variable=tg_var,
            bg=BG_CARD, fg=TEXT_PRIMARY, selectcolor=BG_INPUT,
            activebackground=BG_CARD, activeforeground=TEXT_PRIMARY, anchor="w",
        ).pack(fill=tk.X, pady=(0, 4))

        lr_var = tk.BooleanVar(value=self._adv_env.get("ATRATUS_LOW_RAM", "0") == "1")
        self._adv_vars["env_lowram"] = lr_var
        tk.Checkbutton(
            env_c,
            text=self._t("Low-RAM mode for WebUI / Desktop (ATRATUS_LOW_RAM=1)",
                         "Режим экономии ОЗУ для WebUI / Desktop (ATRATUS_LOW_RAM=1)"),
            variable=lr_var,
            bg=BG_CARD, fg=TEXT_PRIMARY, selectcolor=BG_INPUT,
            activebackground=BG_CARD, activeforeground=TEXT_PRIMARY, anchor="w",
        ).pack(fill=tk.X, pady=(0, 4))

    def _hover_card(self, card, top, desc, title, on: bool) -> None:
        bg = BG_CARD_HOVER if on else BG_CARD
        card.configure(bg=bg, highlightbackground="#475569" if on else BORDER_COL)
        top.configure(bg=bg)
        desc.configure(bg=bg)
        title.configure(bg=bg)

    def _toggle_console(self) -> None:
        self.console_open = not self.console_open
        if self.console_open:
            self.console_drawer.pack(side=tk.BOTTOM, fill=tk.X)
        else:
            self.console_drawer.pack_forget()
        self.btn_console.configure_style(
            text=self._t("Console ▾" if self.console_open else "Console ▸", "Лог ▾" if self.console_open else "Лог ▸"),
            fill="#1E293B" if self.console_open else BG_CARD,
            border=ACCENT_INDIGO if self.console_open else BORDER_COL,
            fg=TEXT_PRIMARY if self.console_open else TEXT_SECONDARY,
        )

    def _refresh_texts(self) -> None:
        self.lbl_sub.configure(
            text=self._t("Market signals, levels & portfolio control", "Сигналы рынка, уровни и управление портфелем")
        )
        self.lbl_cat_hdr.configure(text=self._t("WORKSPACE", "РАЗДЕЛЫ"))
        self.lbl_hero_title.configure(text=self._t("Quick Start", "Быстрый старт"))
        self.lbl_hero_sub.configure(
            text=self._t(
                "Open the dashboard in your browser or run a one-click daily refresh.",
                "Откройте дашборд в браузере или выполните ежедневное обновление в 1 клик.",
            )
        )
        self.btn_lang.configure_style(text="RU / EN" if self.lang == "ru" else "EN / RU")
        self.btn_mode_simple.configure_style(text=self._mode_simple_label())
        self.btn_mode_adv.configure_style(text=self._mode_adv_label())
        self._style_update_btn()
        self.btn_console.configure_style(
            text=self._t("Console ▾" if self.console_open else "Console ▸", "Лог ▾" if self.console_open else "Лог ▸")
        )
        self.btn_hero_daily.configure_style(text=self._t("Daily Update & Forecast", "Обновить и прогноз"))
        self.btn_hero_web.configure_style(
            text=self._t("Open WebUI", "Открыть WebUI") if self.is_web_up else self._t("Launch WebUI", "Запустить WebUI")
        )
        self.btn_stop.configure_style(text=self._t("Stop", "Стоп"))
        self.btn_hero_stop.configure_style(text=self._t("Stop", "Стоп"))
        self.btn_hero_result.configure_style(text=self._t("View Result", "Результат"))
        self.btn_hero_web_route.configure_style(text=self._t("Open WebUI", "В WebUI"))
        self.btn_copy.configure_style(text=self._t("Copy", "Копир."))
        self.btn_clear.configure_style(text=self._t("Clear", "Очистить"))
        if not (self.active_task and self.active_task.is_running):
            self.lbl_hero_status.configure(text=self._t("Ready", "Готово"))
            self.lbl_proc.configure(text=self._t("Ready", "Готово"))
        self._update_hero_tasks_badge()
        self._refresh_task_tabs()
        self._draw_web_pill()
        self._build_sidebar()
        self._render_cards()

    def _draw_progress_frame(self) -> None:
        c = self.progress_canvas
        w = float(c.winfo_width())
        h = float(c.winfo_height())
        if w < 10 or h < 4:
            return
        c.delete("all")
        draw_rounded_rect(c, 0.5, 0.5, w - 0.5, h - 0.5, h / 2.0, fill=TRACK_BG, outline="")
        t = self.active_task
        running = bool(t and t.is_running)
        pct = t.progress_pct if t is not None else None
        if not running and pct is None:
            return
        start_t = t.start_time if t is not None else time.monotonic()
        if pct is not None:
            frac = max(0.02, min(1.0, pct / 100.0))
            fill_w = max(h, (w - 2.0) * frac)
            draw_rounded_rect(c, 1.0, 1.0, 1.0 + fill_w, h - 1.0, (h - 2.0) / 2.0, fill=ACCENT_EMERALD, outline="")
            if running and fill_w > 24.0:
                st = ((time.monotonic() - start_t) * 0.75) % 1.0
                sheen_w = max(18.0, fill_w * 0.22)
                sx0 = max(1.0, 1.0 + st * fill_w - sheen_w * 0.5)
                sx1 = min(1.0 + fill_w, sx0 + sheen_w)
                if sx1 - sx0 > 3.0:
                    draw_rounded_rect(c, sx0, 1.0, sx1, h - 1.0, (h - 2.0) / 2.0, fill="#34D399", outline="")
            return
        elapsed = time.monotonic() - start_t
        x0, x1 = compute_smooth_bar_bounds(elapsed, w, pad=1.0)
        mid = (x0 + x1) / 2.0
        half = max(1.0, (x1 - x0) / 2.0)
        draw_rounded_rect(c, x0, 1.0, x1, h - 1.0, (h - 2.0) / 2.0, fill="#991B1B", outline="")
        draw_rounded_rect(c, mid - half * 0.72, 1.0, mid + half * 0.72, h - 1.0, (h - 2.0) / 2.0, fill=ACCENT_RED, outline="")
        draw_rounded_rect(c, mid - half * 0.34, 1.0, mid + half * 0.34, h - 1.0, (h - 2.0) / 2.0, fill=ACCENT_RED_SOFT, outline="")

    def _format_elapsed(self, session: TaskSession | None = None) -> str:
        t = session or self.active_task
        if t is None or t.start_time <= 0:
            return "00:00"
        end = time.monotonic() if t.is_running else (t.end_time or time.monotonic())
        secs = max(0, int(end - t.start_time))
        h, rem = divmod(secs, 3600)
        m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    def _update_pct_label(self) -> None:
        t = self.active_task
        if not (t and t.is_running):
            return
        el = self._format_elapsed(t)
        if t.progress_pct is not None:
            pct_int = round(max(0.0, min(100.0, t.progress_pct)))
            self.lbl_hero_pct.configure(text=f"{pct_int}% · {el}", fg=ACCENT_EMERALD)
        else:
            self.lbl_hero_pct.configure(text=el, fg=TEXT_SECONDARY)

    def _parse_progress_line(self, session: TaskSession, raw_line: str) -> None:
        if not session.is_running:
            return
        clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw_line).strip()
        if len(clean) < 2:
            return
        pm = re.search(r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*%", clean)
        if pm:
            val = float(pm.group(1))
            if 0.0 <= val <= 100.0:
                session.progress_pct = val
                if self.active_task is session:
                    self._update_pct_label()
        else:
            fm = re.search(
                r"(?:\[|\(|\b(?:step|epoch|iter|bar|batch|trial|stage|asset|assets|item|done)\s*)(\d{1,6})\s*/\s*(\d{1,6})(?:\]|\)|\b)",
                clean,
                re.IGNORECASE,
            )
            if fm:
                done, total = int(fm.group(1)), int(fm.group(2))
                if total >= 2 and 0 <= done <= total:
                    session.progress_pct = 100.0 * done / total
                    if self.active_task is session:
                        self._update_pct_label()
        summary = " ".join(clean.split())
        if len(summary) >= 4 and not summary.startswith(("---", "===")):
            if len(summary) > 48:
                summary = summary[:45] + "..."
            name = session.item.name_ru if self.lang == "ru" else session.item.name_en
            session.status_text = f"{name} · {summary}" if name else summary
            if self.active_task is session:
                self.lbl_hero_status.configure(text=session.status_text)

    def _count_running(self) -> int:
        return sum(1 for t in self.tasks if t.is_running)

    def _tick_progress(self) -> None:
        if self._count_running() == 0:
            self.anim_after_id = None
            self._draw_progress_frame()
            return
        if self.active_task and self.active_task.is_running:
            self._draw_progress_frame()
        now = time.monotonic()
        if now - self._last_meta_tick >= 0.5:
            self._last_meta_tick = now
            self._update_pct_label()
            self._refresh_task_tabs()
        self.anim_after_id = self.after(16, self._tick_progress)

    def _ensure_progress_timer(self) -> None:
        if self.anim_after_id is None and self._count_running() > 0:
            self._tick_progress()

    @staticmethod
    def _classify_task_group(item: ActionItem, cmd: list[str]) -> str:
        code = (item.code or "").upper()
        joined = " ".join(cmd).lower()
        if code in ("WU", "DT"):
            return "ui_service"
        if code in ("ANR", "ANA", "ANI", "ANX", "ANH"):
            if any(p in joined for p in ("--llm ollama-cloud", "--llm claude", "--llm openai")):
                return "read"
            return "local_llm"
        if code in ("TR", "TRAIN", "RL", "HYB", "SS", "VR", "TA", "TAH", "TP", "TL", "AR", "OPT", "BT", "WFO", "ML", "CAL", "RC", "OS") or "train_" in joined or "retrain_models.py" in joined:
            return "gpu_train"
        if code in ("2", "3", "4", "4H", "AL", "DF", "REPAIR", "SELF_UPDATE"):
            return "db_write"
        return "read"

    def _find_conflicting_task(self, item: ActionItem, group: str) -> TaskSession | None:
        code = (item.code or "").upper()
        if group in ("ui_service", "read"):
            return None
        for t in self.tasks:
            if not t.is_running:
                continue
            tcode = (t.item.code or "").upper()
            if code == "SELF_UPDATE" or tcode == "SELF_UPDATE":
                return t
            if group == "local_llm" and t.group in ("local_llm", "gpu_train"):
                return t
            if group == "gpu_train" and t.group in ("gpu_train", "local_llm"):
                return t
            if group == "db_write" and t.group == "db_write" and (
                tcode == code or (tcode in ("2", "4") and code in ("2", "4"))
            ):
                return t
        return None

    def _update_hero_tasks_badge(self) -> None:
        running = self._count_running()
        show = running > 1 or (running == 1 and (self.active_task is None or not self.active_task.is_running))
        if show:
            self.btn_hero_tasks.configure_style(text=self._t(f"{running} running", f"Активно: {running}"))
            if not self.btn_hero_tasks.winfo_ismapped():
                self.btn_hero_tasks.pack(side=tk.RIGHT, padx=(6, 0))
        else:
            self.btn_hero_tasks.pack_forget()

    def _add_task_tab(self, session: TaskSession) -> None:
        btn = tk.Button(
            self.task_tabs_bar,
            text=session.item.code,
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            activebackground=BG_CARD_HOVER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            bd=1,
            highlightthickness=1,
            highlightbackground=BORDER_COL,
            font=("Helvetica", 9, "bold"),
            padx=8,
            pady=1,
            cursor="hand2",
            command=lambda s=session: self._select_task(s),
        )
        btn.bind("<Button-2>", lambda _e, s=session: self._remove_finished_task(s))
        btn.bind("<Button-3>", lambda _e, s=session: self._remove_finished_task(s))
        btn.pack(side=tk.LEFT, padx=(4, 2), pady=3)
        session.tab_btn = btn
        if not self.task_tabs_bar.winfo_ismapped():
            self.task_tabs_bar.pack(side=tk.TOP, fill=tk.X, before=self.txt_log)
        self._refresh_task_tabs()

    def _remove_finished_task(self, session: TaskSession) -> None:
        if session.is_running:
            return
        if session in self.tasks:
            self.tasks.remove(session)
        if session.tab_btn is not None:
            session.tab_btn.destroy()
            session.tab_btn = None
        if not self.tasks:
            self.task_tabs_bar.pack_forget()
        if self.active_task is session:
            nxt = self.tasks[-1] if self.tasks else None
            if nxt is not None:
                self._select_task(nxt)
            else:
                self.active_task = None
                self.txt_log.delete("1.0", tk.END)
                self._sync_hero_to_active_task()
        self._update_hero_tasks_badge()

    def _refresh_task_tabs(self) -> None:
        for t in self.tasks:
            if t.tab_btn is None:
                continue
            mark = "●" if t.is_running else ("✓" if t.exit_code == 0 else "✗")
            short_id = t.item.code or f"#{t.task_id}"
            label = f"{mark} {short_id} {self._format_elapsed(t)}" if t.is_running else f"{mark} {short_id}"
            is_sel = t is self.active_task
            bg = "#1E293B" if is_sel else "#0F172A"
            fg = (ACCENT_EMERALD if is_sel else "#6EE7B7") if t.is_running else ((TEXT_PRIMARY if is_sel else TEXT_SECONDARY) if t.exit_code == 0 else ACCENT_RED)
            t.tab_btn.configure(text=label, bg=bg, fg=fg, highlightbackground=ACCENT_INDIGO if is_sel else BORDER_COL)

    def _select_task(self, session: TaskSession) -> None:
        self.active_task = session
        self.txt_log.delete("1.0", tk.END)
        if session.log_chunks:
            self.txt_log.insert(tk.END, "".join(session.log_chunks))
            self.txt_log.see(tk.END)
        self._last_run_output = "".join(session.raw_lines).strip()
        self._last_run_title = session.item.name_ru if self.lang == "ru" else session.item.name_en
        self._last_run_rc = session.exit_code
        self._last_run_web_route = session.web_route
        self._sync_hero_to_active_task()
        self._refresh_task_tabs()

    def _sync_hero_to_active_task(self) -> None:
        t = self.active_task
        self.btn_hero_result.pack_forget()
        self.btn_hero_web_route.pack_forget()
        if t is None:
            self.btn_stop.configure_style(enabled=False)
            self.btn_hero_stop.pack_forget()
            self.lbl_hero_status.configure(text=self._t("Ready", "Готово"), fg=TEXT_MUTED)
            self.lbl_proc.configure(text=self._t("Ready", "Готово"), fg=TEXT_SECONDARY)
            self.lbl_hero_pct.configure(text="", fg=TEXT_SECONDARY)
            self._draw_progress_frame()
            return
        name = t.item.name_ru if self.lang == "ru" else t.item.name_en
        if t.is_running:
            msg = self._t(f"Running: {name}...", f"Выполняется: {name}...")
            self.lbl_hero_status.configure(text=t.status_text or msg, fg=ACCENT_EMERALD)
            self.lbl_proc.configure(text=msg, fg=ACCENT_EMERALD)
            self.btn_stop.configure_style(enabled=True)
            if not self.btn_hero_stop.winfo_ismapped():
                self.btn_hero_stop.pack(side=tk.RIGHT)
            self._update_pct_label()
        else:
            self.btn_stop.configure_style(enabled=False)
            self.btn_hero_stop.pack_forget()
            self.lbl_hero_status.configure(text=t.status_text, fg=t.status_color)
            self.lbl_proc.configure(text=t.status_text, fg=t.status_color)
            self.lbl_hero_pct.configure(text=t.final_pct_text, fg=t.status_color)
            self._last_run_output = "".join(t.raw_lines).strip()
            self._last_run_title = name
            self._last_run_rc = t.exit_code
            self._last_run_web_route = t.web_route
            if self._last_run_web_route:
                self.btn_hero_web_route.pack(side=tk.RIGHT, padx=(6, 0))
            if self._last_run_output:
                self.btn_hero_result.pack(side=tk.RIGHT, padx=(6, 0))
        self._draw_progress_frame()

    def _trigger_webui(self) -> None:
        if is_port_listening(8000):
            webbrowser.open("http://127.0.0.1:8000")
            return
        self._run_code("WU")

    def _run_code(self, code: str) -> None:
        for item in ACTIONS:
            if item.code == code:
                self._launch_action(item)
                return

    def _python_exe(self) -> str:
        venv_py = self.app_dir / ".venv" / "bin" / "python"
        return str(venv_py) if venv_py.exists() else sys.executable

    def _launch_action(self, item: ActionItem) -> None:
        if item.code == "WU" and is_port_listening(8000):
            webbrowser.open("http://127.0.0.1:8000")
            return

        if item.args == ("__BOOTSTRAP__",):
            cmd = ["bash", str(self.app_dir / "installer" / "macos" / "bootstrap_env.sh"), str(self.app_dir)]
        else:
            args_list = list(item.args)
            if item.code in ("AL", "LIVE"):
                tp_val = self._adv_read_env().get("LIVE_RL_TARGET_PRECISION", "90")
                if "--target-precision" in args_list:
                    idx_tp = args_list.index("--target-precision")
                    if idx_tp + 1 < len(args_list):
                        args_list[idx_tp + 1] = tp_val
                else:
                    args_list.extend(["--target-precision", tp_val])
            cmd = [self._python_exe(), *args_list]

        grp = self._classify_task_group(item, cmd)
        conflict = self._find_conflicting_task(item, grp)
        if conflict is not None:
            cname = conflict.item.name_ru if self.lang == "ru" else conflict.item.name_en
            nname = item.name_ru if self.lang == "ru" else item.name_en
            ok = messagebox.askyesno(
                self._t("Process Active", "Процесс уже активен"),
                self._t(
                    f"A conflicting task is running: {cname}\n\nStop it and start \"{nname}\"? (Other parallel tasks will keep running.)",
                    f"Сейчас выполняется конфликтующая задача: {cname}\n\nОстановить её и запустить «{nname}»? (Остальные параллельные задачи продолжат работу.)",
                ),
            )
            if not ok:
                return
            self._stop_task(conflict)

        while len(self.tasks) >= 12:
            oldest = next((t for t in self.tasks if not t.is_running and t is not self.active_task), None)
            if oldest is not None:
                self._remove_finished_task(oldest)
            else:
                break

        name = item.name_ru if self.lang == "ru" else item.name_en
        session = TaskSession(
            task_id=self._next_task_id,
            item=item,
            group=grp,
            is_running=True,
            start_time=time.monotonic(),
            status_text=self._t(f"Running: {name}...", f"Выполняется: {name}..."),
            status_color=ACCENT_EMERALD,
            web_route=self._web_route_for_code(item.code),
        )
        self._next_task_id += 1
        self.tasks.append(session)

        keep_focus = grp == "ui_service" and self.active_task is not None and self.active_task.is_running
        self._add_task_tab(session)
        if not keep_focus:
            self._select_task(session)
        self._update_hero_tasks_badge()
        self._ensure_progress_timer()
        self.log_queue.put((session.task_id, f"\n>>> {' '.join(cmd)}\n"))

        if item.code == "WU":
            threading.Thread(target=self._wait_and_open_browser, daemon=True).start()

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            session.proc = subprocess.Popen(
                cmd,
                cwd=str(self.app_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
        except OSError as exc:
            self.log_queue.put((session.task_id, f"[ERROR] {exc}\n"))
            self._finish_proc(session, -1)
            if self.active_task is session and not self.console_open:
                self._toggle_console()
            return

        threading.Thread(target=self._read_proc_output, args=(session,), daemon=True).start()

    def _wait_and_open_browser(self) -> None:
        for _ in range(40):
            time.sleep(0.3)
            if is_port_listening(8000):
                webbrowser.open("http://127.0.0.1:8000")
                return

    def _read_proc_output(self, session: TaskSession) -> None:
        proc = session.proc
        if proc is None:
            return
        if proc.stdout is not None:
            for line in proc.stdout:
                self.log_queue.put((session.task_id, line))
                if len(session.raw_lines) < 5000:
                    clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line).replace("\r", "")
                    session.raw_lines.append(clean)
        rc = proc.wait()
        self.after(0, lambda s=session, code=rc: self._finish_proc(s, code))

    def _finish_proc(self, session: TaskSession, rc: int) -> None:
        if not session.is_running:
            return
        session.is_running = False
        session.exit_code = rc
        session.end_time = time.monotonic()
        session.progress_pct = 100.0 if rc == 0 else None
        session.final_pct_text = "100%" if rc == 0 else ""
        name = session.item.name_ru if self.lang == "ru" else session.item.name_en
        if rc == 0:
            session.status_text = self._t(f"Done: {name}", f"Готово: {name}")
            session.status_color = ACCENT_EMERALD
        else:
            session.status_text = self._t(f"Exited ({rc}): {name}", f"Завершено ({rc}): {name}")
            session.status_color = ACCENT_AMBER
        self.log_queue.put((session.task_id, f"--- {session.status_text} ---\n"))

        if self._count_running() == 0 and self.anim_after_id is not None:
            try:
                self.after_cancel(self.anim_after_id)
            except tk.TclError:
                pass
            self.anim_after_id = None

        if session.group == "ui_service" and rc == 0:
            self._remove_finished_task(session)
            return

        if self.active_task is session:
            self._sync_hero_to_active_task()
        self._refresh_task_tabs()
        self._update_hero_tasks_badge()

        if session.item.code == "SELF_UPDATE" and rc == 0:
            self._handle_self_update_completed()
        elif rc != 0 and self.active_task is session:
            if not self.console_open:
                self._toggle_console()
        elif self._is_report_code(session.item.code) and self.active_task is session and session.raw_lines:
            self._show_last_result_dialog()

    @staticmethod
    def _web_route_for_code(code: str) -> str:
        routes = {
            "N": "/news",
            "H": "/performance",
            "L": "/levels",
            "R": "/risk",
            "C": "/correlations",
            "P": "/portfolio",
            "D": "/market",
            "RL": "/rl",
            "RLS": "/rl",
            "TRAIN": "/models",
            "AN": "/analyst",
            "ANB": "/analyst",
            "ANF": "/analyst",
            "ANR": "/analyst",
            "ANA": "/analyst",
            "SS": "/sessions",
            "HY": "/hybrid",
            "HR": "/hybrid",
            "RM": "/strength",
            "4H": "/intraday",
            "HREC": "/intraday",
            "LIVE": "/live",
            "AL": "/live",
            "2": "/",
            "3": "/",
        }
        return routes.get((code or "").upper(), "")

    @staticmethod
    def _is_report_code(code: str) -> bool:
        return (code or "").upper() in {
            "N", "H", "L", "Q", "R", "C", "WL", "D", "CONF",
            "ANR", "ANA", "HREC", "VR", "MC", "ST", "W5", "PF", "RM", "HY", "HR",
            "PS", "TR", "OS",
        }

    def _open_web_route(self, route: str) -> None:
        r = route if route.startswith("/") else f"/{route or ''}"
        url = f"http://127.0.0.1:8000{r}"
        if is_port_listening(8000):
            webbrowser.open(url)
            return
        wu = next((a for a in ACTIONS if a.code == "WU"), None)
        if wu is not None:
            self._launch_action(wu)

            def _wait_open() -> None:
                for _ in range(40):
                    time.sleep(0.3)
                    if is_port_listening(8000):
                        webbrowser.open(url)
                        return

            threading.Thread(target=_wait_open, daemon=True).start()

    def _show_last_result_dialog(self) -> None:
        if not self._last_run_output:
            if not self.console_open:
                self._toggle_console()
            return
        win = tk.Toplevel(self)
        win.title(self._t(f"Result: {self._last_run_title}", f"Результат: {self._last_run_title}"))
        win.geometry("860x600")
        win.minsize(580, 400)
        win.configure(bg=BG_CANVAS)

        hdr = tk.Frame(win, bg=BG_CARD, padx=16, pady=10)
        hdr.pack(side=tk.TOP, fill=tk.X)
        tk.Label(hdr, text=self._last_run_title, bg=BG_CARD, fg=TEXT_PRIMARY, font=("Helvetica", 13, "bold")).pack(
            anchor="w"
        )
        st_txt = (
            self._t("Completed successfully", "Выполнено успешно")
            if self._last_run_rc == 0
            else self._t(f"Exited with code {self._last_run_rc}", f"Завершено с кодом {self._last_run_rc}")
        )
        tk.Label(
            hdr,
            text=st_txt,
            bg=BG_CARD,
            fg=ACCENT_EMERALD if self._last_run_rc == 0 else ACCENT_AMBER,
            font=("Helvetica", 10, "bold"),
        ).pack(anchor="w")

        ftr = tk.Frame(win, bg=BG_CARD, padx=16, pady=10)
        ftr.pack(side=tk.BOTTOM, fill=tk.X)

        def _copy() -> None:
            win.clipboard_clear()
            win.clipboard_append(self._last_run_output)

        def _save() -> None:
            path = filedialog.asksaveasfilename(
                parent=win,
                defaultextension=".txt",
                filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
                initialfile=f"{re.sub(r'[^A-Za-z0-9_-]+', '_', self._last_run_title)}.txt",
            )
            if path:
                Path(path).write_text(self._last_run_output, encoding="utf-8")

        RoundedButton(
            ftr, self._t("Copy", "Копировать"), 106, 30, BG_CARD, "#1E293B", BG_CARD_HOVER, BORDER_COL, TEXT_PRIMARY, _copy, radius=7
        ).pack(side=tk.LEFT, padx=(0, 8))
        RoundedButton(
            ftr, self._t("Save .txt", "Сохранить .txt"), 118, 30, BG_CARD, "#1E293B", BG_CARD_HOVER, BORDER_COL, TEXT_PRIMARY, _save, radius=7
        ).pack(side=tk.LEFT, padx=(0, 8))
        if self._last_run_web_route:
            RoundedButton(
                ftr,
                self._t(f"Open in WebUI ({self._last_run_web_route})", f"Открыть в WebUI ({self._last_run_web_route})"),
                200,
                30,
                BG_CARD,
                ACCENT_INDIGO,
                ACCENT_INDIGO_HOVER,
                ACCENT_INDIGO,
                "#FFFFFF",
                lambda: self._open_web_route(self._last_run_web_route),
                radius=7,
            ).pack(side=tk.LEFT, padx=(0, 8))
        RoundedButton(
            ftr, self._t("Close", "Закрыть"), 96, 30, BG_CARD, ACCENT_EMERALD, ACCENT_EMERALD_HOVER, ACCENT_EMERALD, "#06140E", win.destroy, radius=7
        ).pack(side=tk.RIGHT)

        body = tk.Frame(win, bg=BG_CANVAS, padx=12, pady=12)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        txt = tk.Text(
            body,
            bg="#090C11",
            fg="#E2E8F0",
            font=("Menlo", 11),
            relief=tk.FLAT,
            wrap=tk.WORD,
            padx=10,
            pady=10,
        )
        sb = tk.Scrollbar(body, orient=tk.VERTICAL, command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        txt.insert("1.0", self._last_run_output)
        txt.configure(state=tk.DISABLED)
        txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

    def _update_btn_label(self) -> str:
        if self.update_available:
            return self._t("Update available!", "Доступно обновление!")
        return self._t("Updates", "Обновление")

    def _style_update_btn(self) -> None:
        if self.update_available:
            self.btn_update.configure_style(
                text=self._update_btn_label(),
                fill="#103E2E",
                hover_fill="#14523C",
                border=ACCENT_EMERALD,
                fg=ACCENT_EMERALD,
            )
        else:
            self.btn_update.configure_style(
                text=self._update_btn_label(),
                fill=BG_CARD,
                hover_fill=BG_CARD_HOVER,
                border=BORDER_COL,
                fg=TEXT_SECONDARY,
            )

    def _check_updates_async(self, interactive: bool) -> None:
        if self.update_check_busy:
            return
        self.update_check_busy = True
        if interactive:
            self.btn_update.configure_style(text=self._t("Checking...", "Проверка..."))

        def _worker() -> None:
            info: dict = {}
            err = ""
            try:
                py = self._python_exe()
                res = subprocess.run(
                    [py, "-m", "core.updater", "--check"],
                    cwd=str(self.app_dir),
                    capture_output=True,
                    text=True,
                    timeout=12,
                    check=False,
                )
                out = (res.stdout or "").strip()
                if out:
                    info = json.loads(out)
                    err = str(info.get("error") or "")
                elif res.stderr:
                    err = res.stderr.strip()
            except Exception as exc:
                err = str(exc)

            def _apply() -> None:
                self.update_check_busy = False
                if info:
                    self.current_local_version = str(info.get("current_version") or self.current_local_version)
                    self.latest_release_tag = str(info.get("tag") or self.latest_release_tag)
                    self.latest_release_notes = str(info.get("notes") or "")
                    self.update_available = bool(info.get("update_available"))
                self._style_update_btn()
                if not interactive:
                    return
                if err:
                    messagebox.showwarning(
                        self._t("Atratus Updates", "Обновление Atratus"),
                        self._t(f"Failed to check for updates:\n{err}", f"Не удалось проверить обновления:\n{err}"),
                    )
                    return
                preview = self.latest_release_notes[:450] + ("..." if len(self.latest_release_notes) > 450 else "")
                cur_v = self.current_local_version or "1.8.0"
                tag = self.latest_release_tag or f"v{cur_v}"
                if self.update_available:
                    msg = self._t(
                        f"A new Atratus release is available: {tag} (installed: v{cur_v}).\n\n{preview}\n\n"
                        "Download and install now? (Your .env, databases, and models will be preserved.)",
                        f"Доступна новая версия Atratus: {tag} (установлена v{cur_v}).\n\n{preview}\n\n"
                        "Скачать и установить обновление сейчас? (Ваши .env, базы данных и модели сохранятся.)",
                    )
                else:
                    msg = self._t(
                        f"You are on the latest release v{cur_v} (latest tag: {tag}).\n\nSync latest files from main anyway?",
                        f"Установлена актуальная версия v{cur_v} (последний релиз: {tag}).\n\nВсё равно синхронизировать файлы с main?",
                    )
                if messagebox.askyesno(self._t("Atratus Updates", "Обновление Atratus"), msg):
                    self._start_self_update()

            self.after(0, _apply)

        threading.Thread(target=_worker, daemon=True).start()

    def _start_self_update(self) -> None:
        if self._count_running() > 0:
            messagebox.showinfo(
                self._t("Atratus Updates", "Обновление Atratus"),
                self._t("Please stop all currently running tasks first.", "Сначала остановите все активные задачи."),
            )
            return
        if not self.console_open:
            self._toggle_console()
        upd = ActionItem(
            "advanced",
            "SELF_UPDATE",
            "Atratus Self-Update",
            "Обновление Atratus",
            "Download and apply the latest Atratus release.",
            "Загрузка и установка обновления Atratus.",
            ("-m", "core.updater", "--apply"),
            "UPD",
        )
        self._launch_action(upd)

    def _handle_self_update_completed(self) -> None:
        self.update_available = False
        self._style_update_btn()
        ok = messagebox.askyesno(
            self._t("Update Complete", "Обновление завершено"),
            self._t(
                "Atratus has been updated! Restart the macOS launcher now to load the new version?",
                "Atratus успешно обновлён! Перезапустить macOS-лаунчер сейчас для загрузки новой версии?",
            ),
        )
        if ok:
            self.destroy()
            os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve())])

    def _stop_proc(self) -> None:
        if self.active_task is not None and self.active_task.is_running:
            self._stop_task(self.active_task)

    def _stop_task(self, session: TaskSession) -> None:
        if not session.is_running:
            return
        if session.proc and session.proc.poll() is None:
            try:
                session.proc.terminate()
            except OSError:
                pass
        session.is_running = False
        session.exit_code = -1
        session.end_time = time.monotonic()
        session.progress_pct = None
        session.final_pct_text = ""
        name = session.item.name_ru if self.lang == "ru" else session.item.name_en
        session.status_text = self._t(f"Stopped: {name}", f"Остановлено: {name}")
        session.status_color = TEXT_MUTED
        if self._count_running() == 0 and self.anim_after_id is not None:
            try:
                self.after_cancel(self.anim_after_id)
            except tk.TclError:
                pass
            self.anim_after_id = None
        if self.active_task is session:
            self._sync_hero_to_active_task()
        self._refresh_task_tabs()
        self._update_hero_tasks_badge()

    def _find_task(self, task_id: int) -> TaskSession | None:
        for t in self.tasks:
            if t.task_id == task_id:
                return t
        return None

    def _drain_logs(self) -> None:
        try:
            while True:
                task_id, chunk = self.log_queue.get_nowait()
                session = self._find_task(task_id)
                if session is None:
                    continue
                session.log_chunks.append(chunk)
                session.log_chars += len(chunk)
                if session.log_chars > 260000:
                    while session.log_chunks and session.log_chars > 180000:
                        session.log_chars -= len(session.log_chunks.pop(0))
                if self.active_task is session:
                    self.txt_log.insert(tk.END, chunk)
                    self.txt_log.see(tk.END)
                for seg in chunk.replace("\r", "\n").split("\n"):
                    if seg.strip():
                        self._parse_progress_line(session, seg)
        except queue.Empty:
            pass
        self.after(80, self._drain_logs)

    def _copy_log(self) -> None:
        txt = self.txt_log.get("1.0", tk.END).strip()
        if txt:
            self.clipboard_clear()
            self.clipboard_append(txt)
            self.lbl_hero_status.configure(text=self._t("Log copied", "Лог скопирован"), fg=TEXT_SECONDARY)

    def _clear_log(self) -> None:
        self.txt_log.delete("1.0", tk.END)
        if self.active_task is not None:
            self.active_task.log_chunks.clear()
            self.active_task.log_chars = 0

    def _poll_webui(self) -> None:
        if not self.web_check_busy:
            self.web_check_busy = True

            def _check() -> None:
                up = is_port_listening(8000)

                def _apply() -> None:
                    self.web_check_busy = False
                    if up != self.is_web_up:
                        self.is_web_up = up
                        self._draw_web_pill()
                        self.btn_hero_web.configure_style(
                            text=self._t("Open WebUI", "Открыть WebUI")
                            if up
                            else self._t("Launch WebUI", "Запустить WebUI")
                        )

                self.after(0, _apply)

            threading.Thread(target=_check, daemon=True).start()
        self.after(2500, self._poll_webui)

    def _on_close(self) -> None:
        if self.anim_after_id is not None:
            try:
                self.after_cancel(self.anim_after_id)
            except tk.TclError:
                pass
            self.anim_after_id = None
        for t in self.tasks:
            if t.is_running and t.proc and t.proc.poll() is None:
                try:
                    t.proc.terminate()
                except OSError:
                    pass
        self.destroy()


def main() -> int:
    app = AtratusMacHub(resolve_app_dir())
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
