# Atratus

![Atratus](assets/atratus-banner.svg)

[![CI](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml/badge.svg)](https://github.com/pavlenchichikov/Atratus/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey.svg)](LICENSE)

[English](README.md) | [**Русский**](README.ru.md) | [Français](README.fr.md) | [Deutsch](README.de.md)

**Мультиактивный количественный движок торговых сигналов и политик исполнения.** Охватывает **846 инструментов в 35 рыночных группах и 21 секторе** (акции США, Европы и России, криптовалюты, форекс, сырьё, мировые индексы, ставки, волатильность и ETF) с кросс-секционными сессионными моделями, статистически проверенным теханализом, обучением с подкреплением с непрерывным действием, прогнозом режима волатильности, контролем хвостовых рисков и двуязычным (EN/RU) веб-интерфейсом на FastAPI. Только сигналы и риск-аналитика — исполнение сделок остаётся ручным.

> **Отказ от ответственности.** Atratus — исследовательский и образовательный проект. Его выводы представляют собой статистические оценки моделей и **не являются финансовой консультацией или рекомендацией к покупке/продаже ценных бумаг**. Операции на финансовых рынках связаны с высоким риском потери капитала. Подробнее в разделе [Лицензия и отказ от ответственности](#лицензия-и-отказ-от-ответственности).

[![Скачать установщик для Windows](https://img.shields.io/badge/Download-Windows%20Installer%20(.exe)-0078D4?logo=windows&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus-Setup.exe)
[![Скачать для macOS](https://img.shields.io/badge/Download-macOS%20(.dmg)-111111?logo=apple&logoColor=white&style=for-the-badge)](https://github.com/pavlenchichikov/Atratus/releases/latest/download/Atratus-macOS.dmg)

---

## Содержание

- [Архитектура](#архитектура)
- [Веб-интерфейс](#веб-интерфейс)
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

## Веб-интерфейс

Запуск FastAPI-панели (читает предрасчитанные таблицы SQLite с TTL/mtime и SWR HTML-кэшированием, поддерживает мгновенное переключение **EN / RU**):

```bash
uvicorn webapp:app --host 0.0.0.0 --port 8000
```

| Раздел | Маршруты | Назначение |
| --- | --- | --- |
| **Живые сигналы** | `/`, `/radar`, `/today`, `/asset/{name}` | Радар сигналов с активными уровнями, лист действий на день (`Entry / Stop / Target + R:R`), карточки активов, вероятности внутридневного хода |
| **Исполнение и политики** | `/levels`, `/rl`, `/ta`, `/intraday`, `/sessions` | Торговые уровни + живая сверка `level_log`, 1H Universal RL (DPG/IQL/Snell), BH-FDR TA-сканер, почасовой журнал фактов, session split |
| **Портфель и риск** | `/portfolio`, `/risk`, `/whatif`, `/performance` | Открытые позиции, диверсификация и тепловая нагрузка секторов, мониторинг риска Талеба, симулятор What-If, кривые точности |
| **Кросс-секция и макро** | `/market`, `/sectors`, `/strength`, `/hybrid`, `/correlations`, `/guru`, `/news` | Рыночный режим, ширина рынка, хронологическая карта секторов, относительная сила, Hybrid Rank, корреляции `20d/60d/120d` и сдвиги, Совет Гуру, параллельный RSS-дайджест |
| **Диагностика и аудит** | `/research`, `/models`, `/experience` | Аудит живых и OOS-политик, матрица конфлюэнции, карантин дрейфа, состояние моделей, архив экспериментов |

Все экраны имеют соответствующие JSON-эндпоинты `/api/...`, автообновление и быструю навигацию по `Ctrl/Cmd + K`.

---

## Скриншоты

**Радар сигналов** — рыночный режим, ширина рынка и сигналы с максимальной уверенностью:

![Signal radar](assets/screenshot-radar.png)

**Карточка актива** — свечной график, консенсус моделей, настроенные пороги и торговые уровни:

![Per-asset detail](assets/screenshot-asset.png)

**История сигналов на цене** — реализованные сигналы BUY / SELL на графике котировок:

![Signals on the price](assets/screenshot-signals.png)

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

### Первичная настройка (загрузка истории и обучение моделей)

Веса обученных моделей (`models/`) и базы SQLite (`market.db`, `intraday.db`) не входят в репозиторий и десктопные установщики. Перед первым запуском `predict.py` нужно один раз скачать полную историю по всем источникам данных (дневные/недельные котировки, ширина рынка, `FINRA US+ETF`, `MOEX macro/TQBR`, кривая `CBOE/кредит/ликвидность`, `CFTC Disagg/TFF + ЕЦБ`, `Binance OFI/perps`, календарь событий/дивидендов и 1H-бары) и обучить базовые модели (эти шаги также доступны из меню `AtratusHub.exe` на Windows или macOS Control Hub):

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

# 5. Запуск веб-панели
uvicorn webapp:app --host 127.0.0.1 --port 8000
```

В Windows можно установить Atratus как обычное приложение через **`Atratus-Setup.exe`** со страницы [GitHub Releases](https://github.com/pavlenchichikov/Atratus/releases/latest) (устанавливается в `%LOCALAPPDATA%\Atratus` с изолированным Python 3.12 `.venv` и выбором CPU/CUDA), собрать установщик локально через `installer\build_installer.bat`, либо запускать `run_gtrade.bat` и **`AtratusHub.exe`** / **`AtratusCli.exe`** (сборка через `launcher\build.bat`).

На macOS откройте **`Atratus-macOS.dmg`** со страницы [GitHub Releases](https://github.com/pavlenchichikov/Atratus/releases/latest) и перетащите `Atratus.app` в `Applications` (изолированный Python 3.12 `.venv` и данные хранятся в `~/Library/Application Support/Atratus`; локальная сборка — `bash installer/macos/build_dmg.sh`). Для неподписанной сборки при первом запуске снимите карантин: `xattr -dr com.apple.quarantine /Applications/Atratus.app`.

---

## Ежедневный пайплайн и обучение

| Команда | Назначение |
| --- | --- |
| `python data_engine.py` | Инкрементальное обновление котировок Yahoo Finance, MOEX ISS и Binance + ширина рынка, FINRA US+ETF, MOEX macro/micro, CBOE/кредитный стресс, CFTC Disagg/TFF + ЕЦБ, Binance OFI/perps и календарь событий (при первом запуске автоматически качает полную историю) |
| `python intraday_fetch.py --top-up` | Дозагрузка 1H OHLCV в `intraday.db` + почасовая сверка RL (`--reconcile-only` только для сверки) |
| `python predict.py` | Скоринг всей вселенной, фильтрация live-gate, торговые уровни и RL-консенсус |
| `python performance_tracker.py` | Сверка `prediction_log`, `level_log`, `recommendation_log` и TA-сигналов |
| `python ta_scan.py` / `python ta_scan_hourly.py` | Валидация технических паттернов, уровней и трендов через Stage-2 BH-FDR |
| `python guru_report.py` / `python guru_tracker.py` | Фундаментальный скоринг (Lynch, Buffett, Graham, Munger) и 60-дневная сверка |
| `python -m core.session_split --train` | Ежемесячное переобучение кросс-секционных моделей Session Split v4 по 8 рынкам |
| `python -m core.hybrid_rank --train` | Ежемесячное переобучение 5-дневного стека Hybrid Rank v2 (деревья + Transformer/GRU) |
| `python -m core.vol_regime --train` | Ежемесячное переобучение 5-дневной модели Volatility Regime v4 (`LightGBM + CatBoost + Huber` + 8 групповых моделей) |
| `python train_levels.py` | Подбор и OOS-проверка параметров Sniper ATR-уровней входа/стопа/тейка |
| `python train_timing.py --signal session --by-market` | Обучение и проверка сессионных политик тайминга по 8 рынкам (`timing_policy_session.json`) |
| `python train_rl.py` | Обучение кросс-рыночных RL-политик DPG, Double-IQL и 1H Snell |
| `python policy_status.py` | Формирование `policy_status.json` (сравнение OOS и живых результатов) |
| `python backtest.py` | Отложенная оценка портфеля и активов (PnL, Sharpe, Brier, alpha) |
| `python db_check.py` / `python model_health.py` | Read-only проверка целостности SQLite и покрытия моделей |
| `python alert_bot.py` / `python scheduler.py` | Почасовые Telegram-уведомления и фоновый планировщик пайплайна |
| `python push_signals.py` | Публикация свежих снимков в Supabase для веба и Android-клиента |

---

## Конфигурация

- `.env` — локальные секреты (токен и chat ID Telegram, опциональный `SOCKS5_PROXY`, ключи Supabase; см. `.env.example`, не коммитится).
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
| `SOCKS5_PROXY` / `GTRADE_PROXY_MODE` | Опциональный прокси (`auto`, `on`, `off`) с прямым фолбэком |

---

## Структура проекта

```text
data_engine.py          Загрузка дневных/недельных котировок (Yahoo, MOEX, Binance) -> market.db
intraday_fetch.py       Загрузка 1H-баров и почасовая сверка RL -> intraday.db
predict.py              Инференс по всей вселенной, live-gate и логирование сигналов
performance_tracker.py  Сверка фактических исходов по дневным, уровневым, TA и 1H журналам
policy_status.py        Сравнение бэктеста и живой статистики политик (CLI)
webapp.py               Веб-панель FastAPI и JSON API (EN/RU)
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
push_signals.py         Публикация снимков в Supabase (веб + Android APK)
scheduler.py            Фоновый планировщик загрузки, прогнозов и проверок
run_gtrade.bat          Интерактивный bat-лаунчер для Windows
core/                   Общая квантовая библиотека (features, session_split, vol_regime, confluence_engine, levels, ta, rl_recommendations, hourly_tracker, dashboard, ...)
templates/              Jinja2-шаблоны веб-интерфейса FastAPI
launcher/               Исходники нативных Windows-лаунчеров (AtratusHub.exe, AtratusCli.exe)
installer/              Установщики Windows (Inno Setup 6) и macOS (.dmg / Atratus.app) + bootstrap Python
supabase/               SQL-схема для синхронизации веба и мобильного клиента
tests/                  Набор модульных и интеграционных тестов pytest
```

---

## Тесты и качество кода

```bash
ruff check .
pytest -q
```

---

## Лицензия и отказ от ответственности

Проект распространяется по лицензии **PolyForm Noncommercial License 1.0.0** — свободное использование, модификация и распространение в некоммерческих целях (личные исследования, обучение, некоммерческие организации). Для коммерческого использования требуется отдельная лицензия. См. [`LICENSE`](LICENSE).

Atratus предоставляется **исключительно в исследовательских и образовательных целях**. Никакая часть этого репозитория не является инвестиционной, финансовой, юридической или налоговой рекомендацией и не представляет собой предложение к покупке или продаже каких-либо финансовых инструментов. Прошлые или смоделированные результаты не гарантируют будущей доходности. Программное обеспечение предоставляется «как есть», без каких-либо гарантий; пользователь несёт полную ответственность за любые решения, принятые на основе его вывода.
