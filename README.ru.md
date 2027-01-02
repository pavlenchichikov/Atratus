# Atratus

![Atratus](assets/atratus-banner.svg)

[![CI](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml/badge.svg)](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey.svg)](LICENSE)
![МГТУ им. Баумана: Защита на отлично](https://img.shields.io/badge/%D0%9C%D0%93%D0%A2%D0%A3%20%D0%B8%D0%BC.%20%D0%91%D0%B0%D1%83%D0%BC%D0%B0%D0%BD%D0%B0-%D0%97%D0%B0%D1%89%D0%B8%D1%82%D0%B0%20%D0%BD%D0%B0%20%D0%BE%D1%82%D0%BB%D0%B8%D1%87%D0%BD%D0%BE-004B87.svg)

[English](README.md) | [**Русский**](README.ru.md) | [Français](README.fr.md) | [Deutsch](README.de.md)

**Мультиактивный количественный движок торговых сигналов и политик исполнения.** Охватывает **1 969 проверенных инструментов в 38 рыночных группах и 22 секторах** (405 инструментов MOEX, включая 63 вечных фьючерса FORTS и 31 выпуск ОФЗ/индекса; акции США, Европы и Азии/LatAm, ADR, криптовалюты, форекс-кроссы и экзотику, сырьё, мировые индексы, фьючерсы CME 23/5, ставки, волатильность и широкие/облигационные/тематические/плечевые ETF) с кросс-секционными сессионными моделями, статистически проверенным теханализом, обучением с подкреплением с непрерывным действием, прогнозом режима волатильности, контролем хвостовых рисков и двуязычным (EN/RU) веб-интерфейсом на FastAPI. Только сигналы и риск-аналитика — исполнение сделок остаётся ручным.

> **Отказ от ответственности.** Atratus — исследовательский и образовательный проект. Его выводы представляют собой статистические оценки моделей и **не являются финансовой консультацией или рекомендацией к покупке/продаже ценных бумаг**. Операции на финансовых рынках связаны с высоким риском потери капитала. Подробнее в разделе [Лицензия и отказ от ответственности](#лицензия-и-отказ-от-ответственности).

[![Скачать установщик для Windows](https://img.shields.io/badge/Download-Windows%20Installer%20(.exe)-0078D4?logo=windows&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus-Setup.exe)
[![Скачать для macOS](https://img.shields.io/badge/Download-macOS%20(.dmg)-111111?logo=apple&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus-macOS.dmg)

---

## Содержание

- [Архитектура](#архитектура)
- [Веб-интерфейс и десктоп-окно](#веб-интерфейс-и-десктоп-окно)
- [Скриншоты](#скриншоты)
- [Быстрый старт](#быстрый-старт)
- [Ежедневный пайплайн и обучение](#ежедневный-пайплайн-и-обучение)
- [Конфигурация](#конфигурация)
- [Структура проекта](#структура-проекта)
- [Тесты и качество кода](#тесты-и-качество-кода)
- [Лицензия и отказ от ответственности](#лицензия-и-отказ-от-ответственности)

---

## Архитектура

Atratus разделяет прогнозирование направления, фильтрацию сделок, тайминг входа и управление размером позиции, чтобы каждый слой валидировался независимо на отложенной выборке и сверялся с фактическими результатами в SQLite (`market.db`, `intraday.db`).

- **Session Split v4 и политика тайминга (`core/session_split.py`, `core/session_timing.py`, `core/timing_policy.py`, `train_timing.py`)**
  Основной движок радара (`~20–25 с` на всю вселенную). Разделяет дневное движение на ночной гэп (`overnight`), внутридневную сессию (`intraday`) и полный день (`day`) по **8 рынкам** (`US`, `EU`, `RUS`, `FOREX`, `CRYPTO`, `COMMOD`, `INDICES`, `ETFS`) на базе ансамбля из 5 древесных голов (`LightGBM`, `ExtraTrees`, `LGBM-Huber`, `CatBoostClassifier`, `CatBoost-Huber` + валютная carry-модель на ставках BIS для `FOREX`) и нейросетей PyTorch (`Transformer` + `GRU`), с причинными фильтрами волатильности/z-score и правилами `ENTER / HOLD / EXIT / STAY_OUT` (`timing_policy_session.json`).
- **Режим волатильности v4 и прогноз диапазона (`core/vol_regime.py`)**
  98 причинных HAR-CJ-признаков (бистепенная вариация, разложение скачков, дисперсии Паркинсона, Роджерса–Сатчелла, Гармана–Класса, Янга–Чжана, EWMA, VIX и кросс-секционное состояние группы/рынка) в глобальном ансамбле `LightGBM + CatBoost + Huber` плюс 8 групповых моделей (`grp_<G>.txt`) с откалиброванными порогами (`<= 0.22` спокойно / `>= 0.78` турбулентно), совместно с HAR-оценкой дневного диапазона для управления стопами и размером позиции.
- **Торговые уровни Sniper (`train_levels.py`, `core/levels.py`)**
  Преобразует активные сигналы `BUY` / `SELL` в ATR-зоны входа, трейлинг/безубыточные стопы, цели тейк-профита и размер позиции, ограниченный риском до стопа (`levels_policy.json`). Уровни отображаются на `/levels`, `/radar`, `/today`, `/intraday` и `/asset/{name}` с живой сверкой по факту в `level_log`.
- **Universal Reinforcement Learning (`train_rl.py`, `core/timing_dpg.py`, `core/timing_iql.py`, `core/intraday_exec_rl.py`, `core/rl_recommendations.py`, `core/hourly_tracker.py`)**
  Объединяет три кросс-рыночные 1H-политики по всей вселенной активов: непрерывные полосы бездействия Шрива–Сонера (DPG), офлайн-оценки преимущества и сайзинга Double-IQL и оптимальную остановку Снелла на конечном горизонте (`EXECUTE NOW` / `WAIT PULLBACK`) с почасовой сверкой в `hourly_recommendations_log`.
- **Живой Live-монитор и Online RL на ошибках (`live_intraday.py`, `core/live_trading.py`, `core/live_rl_online.py`)**
  Поток `1m` и `1s` баров + котировки L1 (Binance, MOEX, Yahoo) с VWAP `±1σ`, Order Flow Imbalance (OFI), защитой спреда, дедупликацией дублирующихся сигналов по активу/направлению, самостабилизирующимся порогом точности Online RL и панелью **активных сделок и выходов** (`+ Track`) до **300 активных активов** (`8–32` настраиваемых параллельных потока загрузки). Включает барьерную сверку TP/SL, покрытие ликвидного ядра, 20-минутные причинные бакеты, логирование контекстного бандита и автономное обучение Online RL на собственных ошибках (`--autolearn` 24/7 и быстрый `--bootstrap-rl` через 1m Experience Replay).
- **Деривативы, вечные фьючерсы и опционы (`core/derivatives_engine.py`, `core/options_engine.py`)**
  Мониторинг вечных фьючерсов MOEX FORTS (`USDRUBF`, `EURRUBF`, `CNYRUBF`, `IMOEXF`, `GLDRUBF`, `BTCUSDF`, фьючерсы на акции США), фандинга и базиса Binance USDT-M, кривой доходности и DV01 ОФЗ (`TQOB`) и спредов StatArb на страницах `/derivatives` и `/options`.
- **Аналитик и доменные скиллы (`analyst.py`, `core/analyst/`, `analyst_skills/`)**
  Структурированная оценка досье активов (одиночный или командный режим) с поддержкой модульных Markdown-скиллов (playbooks) в `analyst_skills/<slug>/SKILL.md` (`moex-equities`, `us-earnings`, `crypto-perps`, `macro-rate-day`, `tail-risk-veto` и любые пользовательские чек-листы). Автоматически подключает до 2 релевантных скиллов по рынку и триггерам событий/волатильности (чистый текст без исполнения кода; глобальный выключатель `GTRADE_ANALYST_SKILLS=0`), управляется через CLI (`analyst.py skills`), WebUI (`/analyst`) и десктоп-лаунчер (`ANR` / `ANSK`).
- **Движок конфлюэнции (`core/confluence_engine.py`)**
  Объединяет Session Split, Session Timing, Hybrid Rank, Volatility Regime и 1H RL-исполнение в высокоуверенные синергетические сигналы для дашборда.
- **Теханализ с контролем BH-FDR (`ta_scan.py`, `ta_scan_hourly.py`, `core/ta/`)**
  Проверяет графические паттерны, свечные формации, уровни поддержки/сопротивления и трендовые правила через отложенную OOS-валидацию и поправку Бенджамини–Хохберга (FDR). В живые сигналы попадают только статистически подтверждённые правила (`ta_signal_stats`, `ta_signal_log`).
- **Кросс-секционные и фундаментальные модели (`core/hybrid_rank.py`, `core/rel_model.py`, `core/guru.py`, `guru_tracker.py`)**
  5-дневный внутригрупповой стек **Hybrid Rank v2** (`LightGBM`, `ExtraTrees`, `LGBM-Huber`, `CatBoost-Huber` + ансамбль `Transformer`/`GRU` по 8 группам), многогоризонтный классификатор **Model Rank** (`CatBoost` на `5–250` дней) с 12-месячным фактором **Relative Strength** (HAR-масштабирование волатильности) и 60-дневный фундаментальный скоринг **Guru Council** по 4 школам (`Линч` — GARP, `Баффетт` — качество бизнеса, `Грэм` — запас прочности, `Мангер` — фильтр рисков и вето).
- **Риск-менеджмент, секторы и корреляции (`risk_manager.py`, `portfolio.py`, `sector_rotation.py`, `correlation_alert.py`)**
  Ограниченный Келли-сайзинг, лимиты просадки, причинный **фильтр хвостового риска Талеба** (уменьшение размера выше `0.70`, блокировка новых входов выше `0.85`), хронологическая тепловая карта секторов (выравнивание по пятницам) и кросс-ассет матрица корреляций (`20d / 60d / 120d`) с индикатором системного стресса `mean(|r|)` и алертами сдвига режимов.
- **Аудит политик и сверка (`core/research_audit.py`, `policy_status.py`)**
  Сравнивает OOS-метрики с живыми результатами по Sniper Levels, проверенному TA, 1H Universal RL и Session Timing с нижними границами Уилсона (95%), атрибуцией конфлюэнции, проверкой калибровки и 60-дневным карантином дрейфа.

---

## Веб-интерфейс и десктоп-окно

Запуск FastAPI-панели (читает предрасчитанные таблицы SQLite с TTL/mtime и SWR HTML-кэшированием, поддерживает темы **Тёмная / Светлая / Система**, режимы **Базовый / Профи**, строгую локализацию **EN / RU** с корректными датами и кнопку **Выход** для корректной остановки сервера):

```bash
# Обычный WebUI в браузере
uvicorn webapp:app --host 127.0.0.1 --port 8000

# Лёгкое нативное десктоп-окно (минимум ОЗУ, WebView2 на Windows / WebKit на macOS)
# Само определяет Python-окружение проекта и работает параллельно на порту 8000
python desktop_app.py
```

| Раздел | Маршруты | Назначение |
| --- | --- | --- |
| **Живые сигналы** | `/`, `/radar`, `/today`, `/live`, `/asset/{name}` | Радар сигналов с активными уровнями, лист действий на день (`Entry / Stop / Target + R:R`), живой `1m/1s` Live RL монитор (до 300 потоков и 32 воркеров, маркеры бандита на графике, отправка в Telegram), карточки активов, вероятности внутридневного хода |
| **Исполнение и политики** | `/levels`, `/rl`, `/derivatives`, `/options`, `/ta`, `/intraday`, `/sessions` | Торговые уровни + живая сверка `level_log`, 1H Universal RL (DPG/IQL/Snell), вечные фьючерсы MOEX/Binance, кривая ОФЗ и StatArb, BH-FDR TA-сканер, почасовой журнал фактов, session split |
| **Портфель и риск** | `/portfolio`, `/risk`, `/whatif`, `/performance` | Открытые позиции, диверсификация и тепловая нагрузка секторов, мониторинг риска Талеба, симулятор What-If, кривые точности |
| **Кросс-секция и макро** | `/market`, `/sectors`, `/strength`, `/hybrid`, `/correlations`, `/guru`, `/news` | Рыночный режим, ширина рынка, хронологическая карта секторов, относительная сила, Hybrid Rank, корреляции `20d/60d/120d` и сдвиги, Совет Гуру, параллельный RSS-дайджест |
| **Диагностика и аудит** | `/research`, `/analyst`, `/models`, `/experience`, `/setup` | Аудит живых и OOS-политик, журнал аналитика и управление скиллами, состояние моделей, архив экспериментов, мастер первичной настройки |

Все экраны имеют соответствующие JSON-эндпоинты `/api/...`, автообновление, предзагрузку вкладок при наведении и быструю навигацию по `Ctrl/Cmd + K`. Страница `/live` открывается мгновенно из локального кэша доски (`_live_board_cache.json`) и подгружает живые котировки асинхронно в фоне.

---

## Скриншоты

<details>
<summary>Показать скриншоты WebUI (9 экранов: Радар, Live RL, План на день, Карточка актива, Universal RL, Уровни Sniper, Секторы, Точность, Мастер настройки)</summary>

<br>

**Радар сигналов (`/radar`)** — рыночный режим, сентимент, ширина рынка, точность сессий и лучшие возможности:

![Signal radar](assets/screenshot-radar.png)

**Живой Live RL монитор (`/live`)** — потоки 1m и 1s, VWAP, OFI, субчасовой скоринг Снелла и журнал живых сделок:

![Live intraday monitor](assets/screenshot-live.png)

**Лист действий на день (`/today`)** — приоритетные сигналы с уровнями входа, стопа, цели и R:R:

![Today action sheet](assets/screenshot-today.png)

**Карточка актива (`/asset/AAPL`)** — направление политики тайминга, калькулятор позиции, HAR-диапазон, RL и теханализ:

![Per-asset detail](assets/screenshot-asset.png)

**1H Universal RL (`/rl`)** — кросс-рыночный консенсус Stateful DPG, Offline Double-IQL и Intraday 1H Stopping:

![Universal RL](assets/screenshot-rl.png)

**Торговые уровни Sniper (`/levels`)** — ATR-зоны входа, трейлинг-стопы, цели тейк-профита и сверка `level_log`:

![Sniper price levels](assets/screenshot-levels.png)

**Тепловая карта секторов (`/sectors`)** — хронологическая недельная ротация секторов (выравнивание по пятницам):

![Sector heatmap](assets/screenshot-sectors.png)

**Точность и статистика (`/performance`)** — кривые реализованной точности и аудит истории прогнозов:

![Performance and accuracy](assets/screenshot-signals.png)

**Мастер первичной настройки (`/setup`)** — проверка GPU/диска, профили Lite/Full/Live, чеклист этапов и живой лог:

![First-time setup wizard](assets/screenshot-setup.png)

</details>

---

## Быстрый старт

### Требования

- Python `3.10+` (рекомендуется `3.12`; CUDA GPU опционально для обучения нейросетей и RL)
- Лаунчеры для Windows (`run_gtrade.bat` работает сразу после клонирования; `AtratusHub.exe` и `AtratusCli.exe` собираются локально через `launcher\build.bat`) или любая POSIX-оболочка

### Установка

```bash
git clone https://github.com/pavlenchichikov/Atratus.git
cd Atratus
# Опционально — CPU-версия PyTorch перед requirements (для машин без CUDA 13.2):
# pip install "torch>=2.5,<3" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env
```

### Первичная настройка и выборочное переобучение моделей

> **Важно о времени обучения:** как **первичная тренировка моделей**, так и **последующее периодическое переобучение** являются ресурсоёмкими и **занимают значительное время** (базовый профиль `lite`: ориентировочно ~15–30 мин на CUDA GPU / ~40–90 мин на CPU; полный профиль `full`: ~45–120+ мин на GPU / ~2–4+ ч на CPU — зависит от железа, диска и сети). Чтобы не переучивать все 1 969 инструментов заново, используйте быстрое **выборочное или поактивное обучение** (`--scope new`, `--scope assets`, `--scope market`).

Веса обученных моделей (`models/`) и базы SQLite (`market.db`, `intraday.db`) не входят в репозиторий и десктопные установщики. Для первого запуска используйте встроенный **Мастер первичной настройки (`setup_wizard.py`)** — он проверяет окружение (Python, пакеты, CUDA GPU/CPU, место на диске), автоматически создаёт `.env` и базовые JSON-конфиги, скачивает историю, обучает модели и запускает первый расчёт радара одной командой. Прогресс сохраняется в `_setup_state.json`, поэтому при обрыве связи или закрытии окна мастер продолжает с последнего незавершённого шага:

```bash
# Проверить окружение (Python, GPU/CPU, диск) и текущий статус готовности
python setup_wizard.py --check

# Вариант A — Быстрый старт (Lite, ~15–30 мин GPU / ~40–90 мин CPU): история, Session Split v4, Vol Regime, Sniper Levels и первый прогноз
python setup_wizard.py --profile lite

# Вариант B — Полная установка (Full, ~45–120+ мин GPU / ~2–4+ ч CPU): все модели, 1H-бары, OOF-калибровка, Hybrid Rank, Session Timing и 1H Universal RL
python setup_wizard.py --profile full

# Вариант C — Только Live RL (~5 мин): быстрый старт для 24/7 монитора /live (1m/1s)
python setup_wizard.py --profile live

# Выборочное и поактивное переобучение (без полного пересчёта всех 1 969 активов)
python retrain_models.py --status                       # Покрытие БД и оценка времени (GPU/CPU)
python retrain_models.py --scope new                    # Загрузить и откалибровать только новые активы
python retrain_models.py --scope assets --assets SBER,GMKN,NVDA,BTC
python retrain_models.py --scope market --market RUS    # Переобучить Session Split + OOF + Timing по одному рынку
```

Те же режимы доступны в графическом интерфейсе:
- **Windows (`AtratusHub.exe` / `AtratusCli.exe`) и macOS (`Atratus.app` / `.dmg`)**: карточка **`[SETUP]` Мастер первичной настройки** для первого запуска и новая кнопка **`[TRAIN]` Обучение / переобучение моделей** в *Главных операциях* (выбор: *Только новые*, *Поактивно*, *Один рынок*, *Базовое*, *Полное* или *Статус покрытия и оценка времени*).
- **Веб-интерфейс (`/setup`, `/models`, `/asset/{name}`)**: страница `/setup` для первичного запуска, панель **Обучение и выборочное переобучение моделей** на `/models` с живым логом, а также кнопка **Train / Calibrate asset** прямо в карточке любого актива (`/asset/{name}`).

<details>
<summary>Ручная пошаговая настройка (для продвинутых пользователей)</summary>

```bash
# 1. Первичная загрузка всех дневных/недельных котировок и мультигодовых источников
#    (при пустой БД data_engine.py автоматически делает полный мультигодовой бэкфилл)
python data_engine.py
python intraday_fetch.py --new

# Опционально: принудительный глубокий бэкфилл при обновлении уже существующей БД
# python macro_stress_fetch.py --range 15y
# python cftc_pro_fetch.py --since 2010-01-01
# python crypto_ofi_fetch.py --days 2500
# python crypto_perp_fetch.py --days 90
# python moex_micro_fetch.py
# python finra_fetch.py --days 750
# python event_calendar_fetch.py

# 2. Первичное обучение моделей и политик (выполняется один раз до первого predict)
python -m core.session_split --train
python -m core.session_split --oof
python -m core.hybrid_rank --train
python -m core.vol_regime --train
python train_levels.py
python train_timing.py --signal session --by-market
python train_rl.py
```

</details>

### Ежедневный запуск

```bash
# 1. Обновление котировок, ширины рынка, FINRA, MOEX macro/micro, CBOE/кредита, CFTC/ЕЦБ, Binance OFI/perps и календаря событий
python data_engine.py

# 2. Дозагрузка 1H-баров и сверка почасовых RL-рекомендаций
python intraday_fetch.py --top-up

# 3. Расчёт калиброванных сигналов, торговых уровней и RL-консенсуса
python predict.py

# 4. Сверка фактических исходов и обновление снимка аудита политик
python performance_tracker.py
python policy_status.py

# 5. Запуск веб-панели (в браузере или лёгком десктоп-окне)
uvicorn webapp:app --host 127.0.0.1 --port 8000
# или:
python desktop_app.py
```

В Windows можно установить Atratus как обычное приложение через **`Atratus-Setup.exe`** со страницы [GitHub Releases](https://github.com/pavlenchichikov/Atratus/releases/latest) (устанавливается в `%LOCALAPPDATA%\Atratus` с изолированным Python 3.12 `.venv` и выбором CPU/CUDA), собрать установщик локально через `installer\build_installer.bat`, либо запускать `run_gtrade.bat` и **`AtratusHub.exe`** (десктоп-лаунчер с 2-сегментным переключателем **Базовый / Расширенный**, упрощённым главным экраном из 5 ключевых карточек включая Setup, WebUI, Десктоп-окно, Обновление и Запуск аналитика с выбором доменного скилла, прогресс-баром `0–100%`, автообучением Live RL 24/7 и авто-остановкой WebUI при закрытии) / **`AtratusCli.exe`** (сборка через `launcher\build.bat`).

На macOS откройте **`Atratus-macOS.dmg`** со страницы [GitHub Releases](https://github.com/pavlenchichikov/Atratus/releases/latest) и перетащите `Atratus.app` в `Applications` (изолированный Python 3.12 `.venv` и данные хранятся в `~/Library/Application Support/Atratus`; включает аналогичный macOS Control Hub с переключателем **Базовый / Расширенный**, карточками аналитика и скиллов, прогресс-баром, десктоп-окном и Live RL; локальная сборка — `bash installer/macos/build_dmg.sh`). Для неподписанной сборки при первом запуске снимите карантин: `xattr -dr com.apple.quarantine /Applications/Atratus.app`.

---

## Ежедневный пайплайн и обучение

| Команда | Назначение |
| --- | --- |
| `python retrain_models.py --scope new\|assets\|market\|core\|full` | Оркестратор выборочного и поактивного обучения/переобучения (`--status` показывает покрытие БД и оценку времени без переучивания всех 1 969 активов) |
| `python data_engine.py [--assets CSV] [--new-only] [--fast]` | Инкрементальное обновление котировок Yahoo Finance, MOEX ISS и Binance + макро/микро и календарь событий (`--new-only` / `--fast` для быстрого добавления активов) |
| `python intraday_fetch.py --top-up` | Дозагрузка 1H OHLCV в `intraday.db` + почасовая сверка RL (`--reconcile-only` только для сверки) |
| `python predict.py` | Скоринг всей вселенной, фильтрация live-gate, торговые уровни и RL-консенсус |
| `python performance_tracker.py` | Сверка `prediction_log`, `level_log`, `recommendation_log` и TA-сигналов |
| `python ta_scan.py` / `python ta_scan_hourly.py` | Валидация технических паттернов, уровней и трендов через Stage-2 BH-FDR |
| `python guru_report.py` / `python guru_tracker.py` | Фундаментальный скоринг (Lynch, Buffett, Graham, Munger) и 60-дневная сверка |
| `python -m core.session_split --train [--market RUS,US]` | Ежемесячное переобучение кросс-секционных моделей Session Split v4 по 8 рынкам (или выбранным через `--market`) |
| `python -m core.hybrid_rank --train` | Ежемесячное переобучение 5-дневного стека Hybrid Rank v2 (деревья + Transformer/GRU) |
| `python -m core.vol_regime --train` | Ежемесячное переобучение 5-дневной модели Volatility Regime v4 (`LightGBM + CatBoost + Huber` + 8 групповых моделей) |
| `python train_levels.py` | Подбор и OOS-проверка параметров Sniper ATR-уровней входа/стопа/тейка |
| `python train_timing.py --signal session --by-market` | Обучение и проверка сессионных политик тайминга по 8 рынкам (`timing_policy_session.json`) |
| `python train_rl.py` | Обучение кросс-рыночных RL-политик DPG, Double-IQL и 1H Snell |
| `python live_intraday.py --monitor --telegram` | Живой поток `1m/1s` котировок с вердиктами исполнения и отправкой текстовых сигналов в Telegram |
| `python live_intraday.py --autolearn --telegram` | Автономный 24/7 цикл обновления `1m/1s` фидов, сверки TP/SL, дообучения Online RL на ошибках и рассылки в Telegram |
| `python live_intraday.py --bootstrap-rl` | Ускоренное векторизованное обучение Online RL через 1m Experience Replay |
| `python analyst.py run [--skill <slug>]` | Оценка досье активов аналитиком (автоподбор доменных скиллов или явный `--skill`) |
| `python analyst.py skills [--enable/--disable <slug>]` | Просмотр, включение и отключение доменных скиллов в `analyst_skills/` |
| `python desktop_app.py` | Запуск Atratus в лёгком нативном окне (минимум ОЗУ, автоопределение Python-окружения) |
| `python policy_status.py` | Формирование `policy_status.json` (сравнение OOS и живых результатов) |
| `python backtest.py` | Отложенная оценка портфеля и активов (PnL, Sharpe, Brier, alpha) |
| `python db_check.py` / `python model_health.py` | Read-only проверка целостности SQLite и покрытия моделей |
| `python alert_bot.py` / `python scheduler.py` | Telegram-бот (`/top`, `/live [рынок]`, `/livealert [on\|off]`, `/signal`, `/risk`, `/digest`) и фоновый планировщик пайплайна |

---

## Конфигурация

- `.env` — локальные секреты (токен и chat ID Telegram, опциональный `SOCKS5_PROXY`; см. `.env.example`, не коммитится).
- `config.py` — вселенная активов (`FULL_ASSET_MAP`, `ASSET_TYPES`, `SECTOR_MAP`), источники данных и базовые пороги.
- `timing_policy_session.json` — активные правила и пороги сессионной политики тайминга по 8 рынкам.
- `models/session_split/research_config.json` — конфигурация причинных фильтров и порогов для Session Split.
- `levels_policy.json` — параметры Sniper-уровней и список квалифицированных активов.
- `auto_trader_config.json` — параметры бумажной / what-if симуляции торговли (создаётся из `auto_trader_config.example.json`).

Основные переменные окружения:

| Переменная | Описание |
| --- | --- |
| `GTRADE_ASSETS=BTC,ETH,NVDA` | Ограничить обучение или прогноз выбранным списком тикеров |
| `GTRADE_TIMING_POLICY=1` | Включить слой тайминг-политики (`GTRADE_TIMING_STAGE=a|b|shadow`) |
| `GTRADE_LEVELS_OBJECTIVE` | Целевая функция оптимизации уровней (`sniper80`, `equity`, `rate`) |
| `GTRADE_LIVE_TG_ALERTS=1` | Включить автоматическую рассылку Live RL сигналов в `alert_bot.py` (также переключается командой `/livealert on\|off`) |
| `ATRATUS_PYTHON` | Опциональный явный путь к интерпретатору Python для `desktop_app.py` |
| `SOCKS5_PROXY` / `GTRADE_PROXY_MODE` | Опциональный прокси (`auto`, `on`, `off`) с прямым фолбэком |
| `MOEX_LIVE_PROVIDER` | Выбор real-time источника MOEX: `auto` (по умолчанию: `moex_apim` → `tinvest` → `finam` → `alor` → `bcs` → `moex_iss`) или явно `moex_apim` \| `tinvest` \| `finam` \| `alor` \| `bcs` \| `moex_iss` |

<details>
<summary><b>Инструкция: подключение real-time источников MOEX для Live-торговли (без задержки 15 мин)</b></summary>

По умолчанию публичный **MOEX ISS** отдаёт данные с задержкой 15 минут. Чтобы получать минутные свечи (`1m`), секундную ленту сделок (`1s` + OFI) и реальный стакан L1 (`bid`/`ask`/спред) по акциям Мосбиржи (`TQBR`) в реальном времени без установки сторонних SDK, достаточно подключить **любой один** бесплатный read-only токен брокера или платный API-ключ MOEX ISS / AlgoPack:

| Источник | Переменная в `.env` | Real-time данные | Где получить токен / API-ключ |
| --- | --- | --- | --- |
| **MOEX ISS / AlgoPack (платный)** | `MOEX_API_KEY` | `1m`, `1s` (OFI), L1 по всей бирже + `IMOEX` | MOEX AlgoPack / DataShop (`apim.moex.com`) → API-ключ (`Authorization: Bearer`) |
| **T-Invest API (Т-Банк)** | `TINVEST_TOKEN` | `1m`, `1s` (OFI), стакан L1 | Веб-кабинет Т-Инвестиций → *Настройки → Токены T-Invest API* (**только чтение**) |
| **Finam Trade API (Финам)** | `FINAM_API_SECRET` | `1m`, `1s` (OFI), стакан L1 | Личный кабинет Финам (`tradeapi.finam.ru`) → *Токены API* (read-only secret) |
| **Alor OpenAPI (Алор)** | `ALOR_REFRESH_TOKEN` | `1m`, `1s` (OFI), стакан L1 | Портал разработчиков Алор (`alor.dev` / личный кабинет) → *Refresh Token* (только чтение) |
| **BCS Trade API (БКС)** | `BCS_REFRESH_TOKEN` | `1m`, котировки L1 (`bid`/`ask`/`last`) | Веб-кабинет БКС Мир Инвестиций → *Токены API* (refresh-токен `trade-api-read`) |
| **MOEX ISS (по умолчанию)** | *(не требуется)* | `1m`, `1s`, L1 (задержка 15 мин) | Работает сразу без токенов и используется автоматически как фолбэк |

**Как подключить:**

1. Выпустите бесплатный токен с правами **только чтение** у любого из брокеров выше (права на выставление заявок не нужны).
2. Скопируйте `.env.example` в `.env` (если файла `.env` ещё нет) и добавьте токен:

```env
MOEX_LIVE_PROVIDER=auto
# MOEX_API_KEY=ваш_платный_api_ключ_moex_algopack
TINVEST_TOKEN=t.ваш_токен_только_чтение
# FINAM_API_SECRET=ваш_ключ_финам
# ALOR_REFRESH_TOKEN=ваш_refresh_токен_алор
# BCS_REFRESH_TOKEN=ваш_refresh_токен_бкс
```

3. Перезапустите WebUI (`webapp.py`) или десктоп-приложение (`desktop_app.py`).
4. В режиме `auto` Atratus использует настроенные провайдеры по приоритету (`moex_apim` → `tinvest` → `finam` → `alor` → `bcs` → `moex_iss`) с автоматическим переключением при сбое. Чтобы закрепить конкретный источник, укажите `MOEX_LIVE_PROVIDER=finam` (или `moex_apim`/`tinvest`/`alor`/`bcs`).

</details>

---

## Структура проекта

```text
data_engine.py          Загрузка дневных/недельных котировок (Yahoo, MOEX, Binance) -> market.db
intraday_fetch.py       Загрузка 1H-баров и почасовая сверка RL -> intraday.db
predict.py              Инференс по всей вселенной, live-gate и логирование сигналов
performance_tracker.py  Сверка фактических исходов по дневным, уровневым, TA и 1H журналам
policy_status.py        Сравнение бэктеста и живой статистики политик (CLI)
webapp.py               Веб-панель FastAPI и JSON API (EN/RU, светлая/тёмная/системная темы)
desktop_app.py          Лёгкое нативное десктоп-окно (pywebview WebView2/WebKit + фолбэк --app)
live_intraday.py        Сборщик 1m/1s фидов, консольный монитор, --autolearn и --bootstrap-rl
train_levels.py         Оптимизация и OOS-валидация Sniper-уровней
train_timing.py         Обучение сессионных и тайминг-политик
train_rl.py             Обучение Universal RL (DPG, IQL, 1H Snell)
ta_scan.py              Дневной TA-сканер с контролем Stage-2 BH-FDR
ta_scan_hourly.py       Почасовой TA-сканер
backtest.py             Отложенная оценка (PnL, Sharpe, просадка, Brier, alpha)
risk_manager.py         Келли-сайзинг, лимиты убытков и фильтр хвостового риска Талеба
portfolio.py            Портфельная аналитика и секторная нагрузка
sector_rotation.py      Недельные доходности секторов (по пятницам) и моментум ротации
correlation_alert.py    Кросс-ассет матрица корреляций, индекс стресса и алерты сдвигов
guru_report.py          Фундаментальный скоринг (Lynch, Buffett, Graham, Munger)
guru_tracker.py         60-дневный трек-рекорд и калибровка Совета Гуру
alert_bot.py            Почасовые уведомления в Telegram
scheduler.py            Фоновый планировщик загрузки, прогнозов и проверок
analyst.py              CLI аналитика (`run`, `skills`, `score`, `intraday`, `macro`, `brains`)
analyst_skills/         Модульные Markdown-скиллы (`<slug>/SKILL.md`) с чек-листами по рынкам и событиям
run_gtrade.bat          Интерактивный bat-лаунчер для Windows
core/                   Общая квантовая библиотека (features, session_split, vol_regime, confluence_engine, levels, ta, rl_recommendations, live_trading, live_rl_online, hourly_tracker, dashboard, ...)
templates/              Jinja2-шаблоны веб-интерфейса FastAPI
launcher/               Исходники нативных Windows-лаунчеров (AtratusHub.exe, AtratusCli.exe)
installer/              Установщики Windows (Inno Setup 6) и macOS (.dmg / Atratus.app) + bootstrap Python
tests/                  Набор модульных и интеграционных тестов pytest
```

---

## Тесты и качество кода

```bash
ruff check .
pytest -q
```

---

## Академический контекст

Разработан и защищён на оценку **«отлично»** в **МГТУ им. Н.Э. Баумана** как прикладной научно-исследовательский и инженерный проект в области количественного анализа финансовых рынков.

---

## Лицензия и отказ от ответственности

Проект распространяется по лицензии **PolyForm Noncommercial License 1.0.0** — свободное использование, модификация и распространение в некоммерческих целях (личные исследования, обучение, некоммерческие организации). Для коммерческого использования требуется отдельная лицензия. См. [`LICENSE`](LICENSE).

Atratus предоставляется **исключительно в исследовательских и образовательных целях**. Никакая часть этого репозитория не является инвестиционной, финансовой, юридической или налоговой рекомендацией и не представляет собой предложение к покупке или продаже каких-либо финансовых инструментов. Прошлые или смоделированные результаты не гарантируют будущей доходности. Программное обеспечение предоставляется «как есть», без каких-либо гарантий; пользователь несёт полную ответственность за любые решения, принятые на основе его вывода.
