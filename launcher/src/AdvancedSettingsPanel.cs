using System;
using System.Collections;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Globalization;
using System.IO;
using System.Text;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace Atratus.Launcher
{
    public class AdvancedSettingsPanel : Panel
    {
        private readonly string rootDir;
        private readonly Action<string> onRunRebuildLog;
        private readonly Action<string> onStatusMessage;

        private readonly Color BgCanvas = Color.FromArgb(13, 17, 23);
        private readonly Color BgCard = Color.FromArgb(20, 26, 36);
        private readonly Color BgInput = Color.FromArgb(12, 16, 22);
        private readonly Color BorderCol = Color.FromArgb(35, 45, 62);
        private readonly Color TextPrimary = Color.FromArgb(241, 245, 249);
        private readonly Color TextSecondary = Color.FromArgb(148, 163, 184);
        private readonly Color TextMuted = Color.FromArgb(100, 116, 139);
        private readonly Color AccentEmerald = Color.FromArgb(16, 185, 129);
        private readonly Color AccentIndigo = Color.FromArgb(99, 102, 241);
        private readonly Color AccentAmber = Color.FromArgb(245, 158, 11);

        private readonly JavaScriptSerializer jsonSer = new JavaScriptSerializer();

        // Loaded JSON objects in memory so untouched keys are preserved
        private Dictionary<string, object> sessionBlob = new Dictionary<string, object>();
        private Dictionary<string, object> dpgMeta = new Dictionary<string, object>();
        private Dictionary<string, object> iqlMeta = new Dictionary<string, object>();
        private Dictionary<string, string> envValues = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        private string selectedMarket = "RUS";
        private bool suppressMarketChange = false;
        private bool showSecrets = false;

        private FlowLayoutPanel scrollHost;
        private Label lblSaveStatus;

        // Universal RL inputs
        private TextBox txtDpgEntryCenter;
        private TextBox txtDpgTpAtr;
        private TextBox txtDpgMaxHold;
        private TextBox txtIqlMarginDelta;

        // Session Policy inputs
        private ComboBox cmbMarket;
        private TextBox txtSpEntryLong;
        private TextBox txtSpEntryShort;
        private TextBox txtSpMinZ;
        private TextBox txtSpTpAtr;
        private TextBox txtSpMinTpRet;
        private TextBox txtSpTrailAtr;
        private TextBox txtSpFlipMargin;
        private TextBox txtSpMaxHold;
        private TextBox txtSpCooldown;
        private TextBox txtSpMaxOpen;
        private ComboBox cmbSpMktTrend;

        // Live Feeds & System (.env) inputs
        private ComboBox cmbMoexProvider;
        private TextBox txtFinamSecret;
        private TextBox txtTinvestToken;
        private TextBox txtAlorToken;
        private TextBox txtBcsToken;
        private TextBox txtMoexApiKey;
        private CheckBox chkShowSecrets;
        private CheckBox chkTgLiveAlerts;
        private CheckBox chkLowRam;

        public AdvancedSettingsPanel(string rootDir, Action<string> onRunRebuildLog, Action<string> onStatusMessage)
        {
            this.rootDir = rootDir;
            this.onRunRebuildLog = onRunRebuildLog;
            this.onStatusMessage = onStatusMessage;
            this.Dock = DockStyle.Fill;
            this.BackColor = BgCanvas;
            this.Padding = new Padding(0, 8, 0, 8);
            this.DoubleBuffered = true;

            LoadAllConfigs();
            BuildUi();
        }

        public void RefreshLanguage()
        {
            SyncCurrentMarketToBlob();
            BuildUi();
        }

        public void ReloadFromDisk()
        {
            LoadAllConfigs();
            BuildUi();
        }

        private bool IsRu()
        {
            return Loc.CurrentLanguage == AppLanguage.RU;
        }

        private string T(string en, string ru)
        {
            return IsRu() ? ru : en;
        }

        private void BuildUi()
        {
            this.SuspendLayout();
            this.Controls.Clear();

            scrollHost = new FlowLayoutPanel
            {
                Dock = DockStyle.Fill,
                FlowDirection = FlowDirection.TopDown,
                WrapContents = false,
                AutoScroll = true,
                BackColor = BgCanvas,
                Padding = new Padding(0, 0, 12, 24)
            };
            scrollHost.Resize += delegate { ResizeSections(); };

            // 1. Header & Presets Bar
            Panel headerCard = CreateSectionCard(
                T("Advanced Settings — Calibration & Feeds", "Advanced Settings — Калибровка и источники данных"),
                T("Fine-tune Universal RL, Session Policy, and Real-Time MOEX feed parameters. Every parameter includes a short explanation. Click Save to apply changes.",
                  "Точная настройка параметров Universal RL, Session Policy и real-time источников MOEX. Для каждого параметра дано пояснение. Нажмите «Сохранить» для применения."));

            FlowLayoutPanel actionRow = new FlowLayoutPanel
            {
                AutoSize = true,
                WrapContents = true,
                BackColor = BgCard,
                Margin = new Padding(0, 6, 0, 4)
            };

            Button btnSave = MakeActionBtn(T("Save Settings", "Сохранить"), AccentEmerald, Color.FromArgb(6, 28, 22));
            btnSave.Click += delegate { SaveAll(false); };

            Button btnSaveRebuild = MakeActionBtn(T("Save & Rebuild Session Log", "Сохранить и пересчитать логи"), AccentIndigo, Color.White);
            btnSaveRebuild.Click += delegate { SaveAll(true); };

            Button btnPresetPrec = MakeActionBtn(T("Preset: Precision 80%+", "Пресет: Точность 80%+"), Color.FromArgb(30, 41, 59), TextPrimary);
            btnPresetPrec.Click += delegate { ApplyPreset("precision"); };

            Button btnPresetBal = MakeActionBtn(T("Preset: Balanced", "Пресет: Баланс"), Color.FromArgb(30, 41, 59), TextPrimary);
            btnPresetBal.Click += delegate { ApplyPreset("balanced"); };

            Button btnPresetVol = MakeActionBtn(T("Preset: High-Volume", "Пресет: Макс. объём"), Color.FromArgb(30, 41, 59), TextPrimary);
            btnPresetVol.Click += delegate { ApplyPreset("volume"); };

            Button btnReset = MakeActionBtn(T("Reset to Optimal", "Сбросить к оптимальным"), Color.FromArgb(55, 32, 32), Color.FromArgb(252, 165, 165));
            btnReset.Click += delegate { ApplyPreset("precision"); };

            actionRow.Controls.Add(btnSave);
            actionRow.Controls.Add(btnSaveRebuild);
            actionRow.Controls.Add(btnPresetPrec);
            actionRow.Controls.Add(btnPresetBal);
            actionRow.Controls.Add(btnPresetVol);
            actionRow.Controls.Add(btnReset);
            headerCard.Controls.Add(actionRow);

            lblSaveStatus = new Label
            {
                Text = T("Loaded configs from disk.", "Конфигурации загружены с диска."),
                ForeColor = TextSecondary,
                Font = new Font("Segoe UI", 8.5f, FontStyle.Regular),
                AutoSize = true,
                Margin = new Padding(2, 6, 0, 2),
                BackColor = BgCard
            };
            headerCard.Controls.Add(lblSaveStatus);
            scrollHost.Controls.Add(headerCard);

            // 2. Universal RL Section
            Panel rlCard = CreateSectionCard(
                T("1. Universal RL Calibration (RL Accuracy Strong)", "1. Калибровка Universal RL (RL Accuracy Strong)"),
                T("Controls entry strictness and profit harvesting for DPG and Double-IQL (models/rl/dpg_universal_meta.json & iql_universal_meta.json).",
                  "Управляет строгостью входа и фиксацией прибыли для DPG и Double-IQL (models/rl/dpg_universal_meta.json и iql_universal_meta.json)."));

            txtDpgEntryCenter = AddFieldRow(rlCard,
                T("DPG Entry Center (entry_center)", "Порог входа DPG (entry_center)"),
                GetNumStr(dpgMeta, "entry_center", "0.32"),
                T("Minimum DPG band center strength to open a swing position (0.25–0.45). Higher = stricter filter, fewer but cleaner signals.",
                  "Минимальная сила сигнала DPG для входа (0.25–0.45). Выше значение — строже отбор и меньше сделок, ниже — больше сигналов."));

            txtDpgTpAtr = AddFieldRow(rlCard,
                T("DPG Take-Profit ATR (tp_atr_mult)", "Тейк-профит DPG в ATR (tp_atr_mult)"),
                GetNumStr(dpgMeta, "tp_atr_mult", "0.48"),
                T("Target profit in daily ATR units before harvesting (0.40–0.85). Lower harvests gains faster and raises win rate.",
                  "Цель фиксации прибыли в долях дневного ATR (0.40–0.85). Меньше значение — быстрее фиксация профита и выше Win Rate."));

            txtDpgMaxHold = AddFieldRow(rlCard,
                T("DPG Max Hold Days (max_hold)", "Макс. удержание DPG, дней (max_hold)"),
                GetNumStr(dpgMeta, "max_hold", "14"),
                T("Maximum holding duration in trading days before forced exit (5–28). Prevents stale positions from decaying.",
                  "Максимальное число торговых дней удержания позиции DPG до принудительного закрытия (5–28)."));

            txtIqlMarginDelta = AddFieldRow(rlCard,
                T("Double-IQL Margin Delta (margin_delta)", "Порог перевеса Double-IQL (margin_delta)"),
                GetNumStr(iqlMeta, "margin_delta", "0.009"),
                T("Minimum Q-value advantage required for Double-IQL to override the anchor policy (0.004–0.015). Higher = higher RL Strong accuracy.",
                  "Минимальный перевес Q-значения Double-IQL над базовой политикой (0.004–0.015). Напрямую регулирует баланс точности RL Strong и объёма сделок."));

            scrollHost.Controls.Add(rlCard);

            // 3. Session Policy Section
            Panel spCard = CreateSectionCard(
                T("2. Session Policy Calibration (timing_policy_session.json)", "2. Калибровка Session Policy (timing_policy_session.json)"),
                T("Per-market entry/exit rules driving Session Policy Win Rate and serving as the Stage-A anchor for Universal RL. Select a market below to edit.",
                  "Порыночные правила входа/выхода, формирующие Session Policy Win Rate и якорь Stage-A для Universal RL. Выберите рынок для настройки."));

            Panel mktRow = new Panel
            {
                Size = new Size(760, 36),
                BackColor = BgCard,
                Margin = new Padding(0, 2, 0, 8)
            };
            Label lblMkt = new Label
            {
                Text = T("Market:", "Рынок:"),
                ForeColor = TextPrimary,
                Font = new Font("Segoe UI", 9.25f, FontStyle.Bold),
                Location = new Point(0, 7),
                AutoSize = true,
                BackColor = BgCard
            };
            cmbMarket = new ComboBox
            {
                DropDownStyle = ComboBoxStyle.DropDownList,
                Location = new Point(82, 4),
                Width = 170,
                BackColor = BgInput,
                ForeColor = TextPrimary,
                FlatStyle = FlatStyle.Flat,
                Font = new Font("Segoe UI", 9.25f, FontStyle.Bold)
            };
            string[] mkts = new string[] { "RUS", "US", "CRYPTO", "COMMOD", "EU", "FOREX", "ETFS", "INDICES" };
            foreach (string m in mkts) cmbMarket.Items.Add(m);
            int idxM = Array.IndexOf(mkts, selectedMarket);
            cmbMarket.SelectedIndex = idxM >= 0 ? idxM : 0;
            cmbMarket.SelectedIndexChanged += delegate
            {
                if (suppressMarketChange) return;
                SyncCurrentMarketToBlob();
                selectedMarket = cmbMarket.SelectedItem != null ? cmbMarket.SelectedItem.ToString() : "RUS";
                PopulateMarketFields();
            };
            mktRow.Controls.Add(lblMkt);
            mktRow.Controls.Add(cmbMarket);
            spCard.Controls.Add(mktRow);

            txtSpEntryLong = AddFieldRow(spCard,
                T("Long Entry Margin (entry_margin)", "Порог входа LONG (entry_margin)"),
                "0.08",
                T("Required quantile edge above 0.50 to enter LONG (0.00–0.52). Set 0.52 to disable LONG on this market.",
                  "Запас ранга q выше 0.50 для входа в LONG (0.00–0.52). Значение 0.52 полностью отключает LONG на этом рынке."));

            txtSpEntryShort = AddFieldRow(spCard,
                T("Short Entry Margin (entry_margin_short)", "Порог входа SHORT (entry_margin_short)"),
                "0.06",
                T("Required quantile edge below 0.50 to enter SHORT (0.00–0.52). Set 0.52 to disable SHORT on this market.",
                  "Запас ранга q ниже 0.50 для входа в SHORT (0.00–0.52). Значение 0.52 полностью отключает SHORT на этом рынке."));

            txtSpMinZ = AddFieldRow(spCard,
                T("Min Z-Score Conviction (min_z_edge)", "Мин. уверенность Z-Score (min_z_edge)"),
                "0.6",
                T("Minimum cross-sectional z-score required to enter (0.0–2.5). Higher = fewer trades, stronger tail conviction.",
                  "Минимальный cross-sectional z-score для входа (0.0–2.5). Выше значение — меньше сделок, выше отбор по хвостам распределения."));

            txtSpTpAtr = AddFieldRow(spCard,
                T("Take-Profit Target ATR (take_profit_atr)", "Цель тейк-профита в ATR (take_profit_atr)"),
                "0.45",
                T("Profit harvest target in 14-day ATR multiples (0.35–1.50). Lower values recycle winning slots faster.",
                  "Цель фиксации прибыли в долях 14-дневного ATR (0.35–1.50). Меньше значение — быстрее фиксация профита и выше оборачиваемость."));

            txtSpMinTpRet = AddFieldRow(spCard,
                T("Min Take-Profit Floor (min_tp_ret)", "Мин. порог тейка выше комиссии (min_tp_ret)"),
                "0.0056",
                T("Minimum gross return before take-profit can fire (0.0056 = 56 bp for equities/crypto, 0.0012 = 12 bp for Forex). Prevents sub-commission exits.",
                  "Минимальный валовый профит для срабатывания тейка (0.0056 = 56 bp для акций/крипты, 0.0012 = 12 bp для Forex). Исключает выход в минус из-за комиссии."));

            txtSpTrailAtr = AddFieldRow(spCard,
                T("Trailing Stop ATR (trail_atr)", "Трейлинг-стоп в ATR (trail_atr)"),
                "3.8",
                T("Protective drawdown limit from peak profit in ATR units (2.0–6.0).",
                  "Защитный трейлинг-стоп от пика прибыли в единицах ATR (2.0–6.0)."));

            txtSpFlipMargin = AddFieldRow(spCard,
                T("Flip Exit Margin (flip_margin)", "Порог выхода по развороту (flip_margin)"),
                "0.52",
                T("Opposite-rank margin required to force-close on flip (0.20–0.52). 0.52 disables noisy 1-bar flip churn.",
                  "Порог противоположного сигнала для принудительного закрытия (0.20–0.52). Значение 0.52 отключает убыточный 1-барный «пинг-понг»."));

            txtSpMaxHold = AddFieldRow(spCard,
                T("Max Hold Days (max_hold_days)", "Макс. удержание, дней (max_hold_days)"),
                "15",
                T("Maximum trade duration in days (5–22).",
                  "Максимальная длительность удержания сделки в днях (5–22)."));

            txtSpCooldown = AddFieldRow(spCard,
                T("Cooldown Days (cooldown_days)", "Пауза после закрытия (cooldown_days)"),
                "0",
                T("Days to wait after an exit before re-entering the same asset (0–3). 0 allows immediate slot recycling.",
                  "Количество дней паузы после закрытия сделки перед повторным входом (0–3). 0 позволяет сразу занимать освободившийся слот."));

            txtSpMaxOpen = AddFieldRow(spCard,
                T("Max Open Per Side (max_open_per_side)", "Лимит позиций на сторону (max_open_per_side)"),
                "92",
                T("Maximum concurrent open LONG or SHORT positions on this market (0 = unlimited).",
                  "Максимум одновременно открытых LONG или SHORT позиций на этом рынке (0 = без лимита)."));

            cmbSpMktTrend = AddComboRow(spCard,
                T("Market Trend Filter (mkt_trend_ma)", "Фильтр тренда рынка (mkt_trend_ma)"),
                new string[] { "0", "1", "2" },
                new string[]
                {
                    T("0 — Disabled", "0 — Выключен"),
                    T("1 — Market above/below MA50", "1 — Индекс рынка выше/ниже MA50"),
                    T("2 — Market above/below MA200", "2 — Индекс рынка выше/ниже MA200")
                },
                T("Blocks counter-trend entries when the broad market index is on the opposite side of its moving average.",
                  "Блокирует контртрендовые входы, когда индекс всего рынка находится по другую сторону скользящей средней."));

            PopulateMarketFields();
            scrollHost.Controls.Add(spCard);

            // 4. Live Feeds & System (.env) Section
            Panel envCard = CreateSectionCard(
                T("3. Real-Time MOEX Feeds & System (.env)", "3. Real-Time источники MOEX и система (.env)"),
                T("Configure zero-delay MOEX broker tokens (free read-only) or paid MOEX AlgoPack API key, Telegram alerts, and low-RAM mode. Stored locally in .env (never committed).",
                  "Настройка бесплатных read-only токенов брокеров или платного ключа MOEX AlgoPack для данных без 15-мин задержки, Telegram-алертов и режима низкой памяти. Хранится локально в .env."));

            cmbMoexProvider = AddComboRow(envCard,
                T("MOEX Live Provider (MOEX_LIVE_PROVIDER)", "Провайдер MOEX Live (MOEX_LIVE_PROVIDER)"),
                new string[] { "auto", "finam", "tinvest", "alor", "bcs", "moex_apim", "moex_iss" },
                new string[]
                {
                    T("auto — First configured token with automatic failover", "auto — Первый настроенный токен с авто-фолбэком"),
                    "finam — Finam Trade API (free read-only)",
                    "tinvest — T-Invest API / T-Bank (free read-only)",
                    "alor — Alor OpenAPI (free read-only)",
                    "bcs — BCS Trade API (free read-only)",
                    "moex_apim — MOEX ISS / AlgoPack (paid API key)",
                    T("moex_iss — Public MOEX ISS (15-min delay, no token)", "moex_iss — Публичный MOEX ISS (задержка 15 мин)")
                },
                T("Select which real-time provider feeds 1m/1s bars and L1 order books for MOEX equities. Restart WebUI/Desktop after changing.",
                  "Выбор источника real-time данных (1m/1s и стакан L1) для акций Мосбиржи. После смены перезапустите WebUI или Desktop."));
            SelectComboValue(cmbMoexProvider, GetEnv("MOEX_LIVE_PROVIDER", "auto"));

            txtFinamSecret = AddFieldRow(envCard,
                T("Finam Trade API Secret (FINAM_API_SECRET)", "Секретный ключ Финам (FINAM_API_SECRET)"),
                GetEnv("FINAM_API_SECRET", ""),
                T("Free read-only API secret from tradeapi.finam.ru. Provides real-time 1m candles, 1s trades (OFI), and L1 order book.",
                  "Бесплатный read-only ключ из личного кабинета Финам (tradeapi.finam.ru). Отдаёт 1m, 1s (OFI) и стакан L1 без задержки."),
                true);

            txtTinvestToken = AddFieldRow(envCard,
                T("T-Invest Read-Only Token (TINVEST_TOKEN)", "Токен Т-Инвестиций (TINVEST_TOKEN)"),
                GetEnv("TINVEST_TOKEN", ""),
                T("Free read-only token from T-Investments Settings -> T-Invest API Tokens.",
                  "Бесплатный токен только для чтения из веб-кабинета Т-Инвестиций -> Настройки -> Токены T-Invest API."),
                true);

            txtAlorToken = AddFieldRow(envCard,
                T("Alor Refresh Token (ALOR_REFRESH_TOKEN)", "Refresh-токен Алор (ALOR_REFRESH_TOKEN)"),
                GetEnv("ALOR_REFRESH_TOKEN", ""),
                T("Free read-only Refresh Token from alor.dev developer portal.",
                  "Бесплатный read-only Refresh Token с портала разработчиков alor.dev."),
                true);

            txtBcsToken = AddFieldRow(envCard,
                T("BCS Refresh Token (BCS_REFRESH_TOKEN)", "Refresh-токен БКС (BCS_REFRESH_TOKEN)"),
                GetEnv("BCS_REFRESH_TOKEN", ""),
                T("Free trade-api-read refresh token from BCS World of Investments web cabinet.",
                  "Бесплатный refresh-токен trade-api-read из веб-кабинета БКС Мир Инвестиций."),
                true);

            txtMoexApiKey = AddFieldRow(envCard,
                T("MOEX ISS / AlgoPack Key (MOEX_API_KEY)", "Платный ключ MOEX AlgoPack (MOEX_API_KEY)"),
                GetEnv("MOEX_API_KEY", ""),
                T("Optional paid Bearer API key for apim.moex.com (includes real-time full-board L1 snapshot & IMOEX).",
                  "Опциональный платный Bearer API-ключ для apim.moex.com (включает real-time снимок всей доски TQBR и IMOEX)."),
                true);

            chkShowSecrets = new CheckBox
            {
                Text = T("Show token values", "Показать значения токенов"),
                Checked = showSecrets,
                ForeColor = TextSecondary,
                BackColor = BgCard,
                AutoSize = true,
                Font = new Font("Segoe UI", 8.5f, FontStyle.Regular),
                Margin = new Padding(0, 2, 0, 10)
            };
            chkShowSecrets.CheckedChanged += delegate
            {
                showSecrets = chkShowSecrets.Checked;
                char mask = showSecrets ? '\0' : '*';
                txtFinamSecret.PasswordChar = mask;
                txtTinvestToken.PasswordChar = mask;
                txtAlorToken.PasswordChar = mask;
                txtBcsToken.PasswordChar = mask;
                txtMoexApiKey.PasswordChar = mask;
            };
            envCard.Controls.Add(chkShowSecrets);

            chkTgLiveAlerts = new CheckBox
            {
                Text = T("Enable automatic Live RL push alerts in Telegram bot (GTRADE_LIVE_TG_ALERTS=1)",
                         "Включить автоматическую рассылку Live RL сигналов в Telegram-боте (GTRADE_LIVE_TG_ALERTS=1)"),
                Checked = GetEnv("GTRADE_LIVE_TG_ALERTS", "0") == "1",
                ForeColor = TextPrimary,
                BackColor = BgCard,
                AutoSize = true,
                Font = new Font("Segoe UI", 9.0f, FontStyle.Regular),
                Margin = new Padding(0, 4, 0, 6)
            };
            envCard.Controls.Add(chkTgLiveAlerts);

            chkLowRam = new CheckBox
            {
                Text = T("Low-RAM mode for WebUI / Desktop (ATRATUS_LOW_RAM=1 — skips heavy background tab pre-warming)",
                         "Режим экономии ОЗУ для WebUI / Desktop (ATRATUS_LOW_RAM=1 — отключает фоновый прогрев тяжёлых вкладок)"),
                Checked = GetEnv("ATRATUS_LOW_RAM", "0") == "1",
                ForeColor = TextPrimary,
                BackColor = BgCard,
                AutoSize = true,
                Font = new Font("Segoe UI", 9.0f, FontStyle.Regular),
                Margin = new Padding(0, 2, 0, 6)
            };
            envCard.Controls.Add(chkLowRam);

            scrollHost.Controls.Add(envCard);

            this.Controls.Add(scrollHost);
            ResizeSections();
            this.ResumeLayout();
        }

        private Panel CreateSectionCard(string title, string subtitle)
        {
            FlowLayoutPanel card = new FlowLayoutPanel
            {
                FlowDirection = FlowDirection.TopDown,
                WrapContents = false,
                AutoSize = true,
                AutoSizeMode = AutoSizeMode.GrowAndShrink,
                BackColor = BgCard,
                Padding = new Padding(18, 14, 18, 14),
                Margin = new Padding(0, 0, 0, 14)
            };
            card.Paint += delegate(object s, PaintEventArgs e)
            {
                Control c = (Control)s;
                using (Pen p = new Pen(BorderCol, 1))
                {
                    e.Graphics.DrawRectangle(p, 0, 0, c.Width - 1, c.Height - 1);
                }
            };

            Label lblT = new Label
            {
                Text = title,
                ForeColor = TextPrimary,
                Font = new Font("Segoe UI", 10.75f, FontStyle.Bold),
                AutoSize = true,
                BackColor = BgCard,
                Margin = new Padding(0, 0, 0, 3)
            };
            Label lblS = new Label
            {
                Text = subtitle,
                ForeColor = TextSecondary,
                Font = new Font("Segoe UI", 8.5f, FontStyle.Regular),
                MaximumSize = new Size(760, 0),
                AutoSize = true,
                BackColor = BgCard,
                Margin = new Padding(0, 0, 0, 10),
                Tag = "wrap"
            };
            card.Controls.Add(lblT);
            card.Controls.Add(lblS);
            return card;
        }

        private TextBox AddFieldRow(Panel card, string label, string initialValue, string helpText, bool isSecret = false)
        {
            Panel row = new Panel
            {
                Size = new Size(760, 56),
                BackColor = BgCard,
                Margin = new Padding(0, 0, 0, 6),
                Tag = "fieldrow"
            };

            Label lbl = new Label
            {
                Text = label,
                ForeColor = TextPrimary,
                Font = new Font("Segoe UI", 9.0f, FontStyle.Bold),
                Location = new Point(0, 2),
                Size = new Size(420, 20),
                BackColor = BgCard
            };

            TextBox tb = new TextBox
            {
                Text = initialValue ?? "",
                Location = new Point(430, 0),
                Size = new Size(260, 24),
                BackColor = BgInput,
                ForeColor = TextPrimary,
                BorderStyle = BorderStyle.FixedSingle,
                Font = new Font("Consolas", 9.25f, FontStyle.Regular),
                PasswordChar = (isSecret && !showSecrets) ? '*' : '\0'
            };

            Label help = new Label
            {
                Text = helpText,
                ForeColor = TextMuted,
                Font = new Font("Segoe UI", 8.15f, FontStyle.Regular),
                Location = new Point(0, 24),
                Size = new Size(740, 30),
                BackColor = BgCard,
                Tag = "help"
            };

            row.Controls.Add(lbl);
            row.Controls.Add(tb);
            row.Controls.Add(help);
            card.Controls.Add(row);
            return tb;
        }

        private ComboBox AddComboRow(Panel card, string label, string[] values, string[] displayLabels, string helpText)
        {
            Panel row = new Panel
            {
                Size = new Size(760, 56),
                BackColor = BgCard,
                Margin = new Padding(0, 0, 0, 6),
                Tag = "fieldrow"
            };

            Label lbl = new Label
            {
                Text = label,
                ForeColor = TextPrimary,
                Font = new Font("Segoe UI", 9.0f, FontStyle.Bold),
                Location = new Point(0, 3),
                Size = new Size(340, 20),
                BackColor = BgCard
            };

            ComboBox cb = new ComboBox
            {
                DropDownStyle = ComboBoxStyle.DropDownList,
                Location = new Point(350, 0),
                Size = new Size(380, 24),
                BackColor = BgInput,
                ForeColor = TextPrimary,
                FlatStyle = FlatStyle.Flat,
                Font = new Font("Segoe UI", 8.75f, FontStyle.Regular)
            };
            for (int i = 0; i < values.Length; i++)
            {
                cb.Items.Add(new ComboItem(values[i], displayLabels[i]));
            }
            if (cb.Items.Count > 0) cb.SelectedIndex = 0;

            Label help = new Label
            {
                Text = helpText,
                ForeColor = TextMuted,
                Font = new Font("Segoe UI", 8.15f, FontStyle.Regular),
                Location = new Point(0, 26),
                Size = new Size(740, 30),
                BackColor = BgCard,
                Tag = "help"
            };

            row.Controls.Add(lbl);
            row.Controls.Add(cb);
            row.Controls.Add(help);
            card.Controls.Add(row);
            return cb;
        }

        private Button MakeActionBtn(string text, Color bg, Color fg)
        {
            Button btn = new Button
            {
                Text = text,
                AutoSize = true,
                Height = 32,
                Padding = new Padding(10, 0, 10, 0),
                Margin = new Padding(0, 0, 8, 6),
                FlatStyle = FlatStyle.Flat,
                BackColor = bg,
                ForeColor = fg,
                Font = new Font("Segoe UI", 8.5f, FontStyle.Bold),
                Cursor = Cursors.Hand
            };
            btn.FlatAppearance.BorderColor = BorderCol;
            btn.FlatAppearance.BorderSize = 1;
            return btn;
        }

        private void ResizeSections()
        {
            if (scrollHost == null) return;
            int w = Math.Max(680, scrollHost.ClientSize.Width - SystemInformation.VerticalScrollBarWidth - 16);
            scrollHost.SuspendLayout();
            foreach (Control card in scrollHost.Controls)
            {
                card.Width = w;
                int innerW = Math.Max(620, w - 40);
                foreach (Control child in card.Controls)
                {
                    if ((string)child.Tag == "wrap")
                    {
                        child.MaximumSize = new Size(innerW, 0);
                    }
                    else if ((string)child.Tag == "fieldrow")
                    {
                        child.Width = innerW;
                        foreach (Control sub in child.Controls)
                        {
                            if ((string)sub.Tag == "help")
                                sub.Width = innerW - 4;
                        }
                    }
                }
            }
            scrollHost.ResumeLayout();
        }

        // --- Config Load / Populate / Save ---

        private void LoadAllConfigs()
        {
            sessionBlob = ReadJsonDict(Path.Combine(rootDir, "timing_policy_session.json"));
            dpgMeta = ReadJsonDict(Path.Combine(rootDir, "models", "rl", "dpg_universal_meta.json"));
            iqlMeta = ReadJsonDict(Path.Combine(rootDir, "models", "rl", "iql_universal_meta.json"));
            envValues = ReadEnvFile(Path.Combine(rootDir, ".env"));
        }

        private Dictionary<string, object> GetMarketDict(string mkt)
        {
            Dictionary<string, object> byMkt = null;
            if (sessionBlob.ContainsKey("by_market") && sessionBlob["by_market"] is Dictionary<string, object>)
                byMkt = (Dictionary<string, object>)sessionBlob["by_market"];
            else
            {
                byMkt = new Dictionary<string, object>();
                sessionBlob["by_market"] = byMkt;
            }
            if (!byMkt.ContainsKey(mkt) || !(byMkt[mkt] is Dictionary<string, object>))
                byMkt[mkt] = new Dictionary<string, object>();
            return (Dictionary<string, object>)byMkt[mkt];
        }

        private void PopulateMarketFields()
        {
            if (txtSpEntryLong == null) return;
            Dictionary<string, object> m = GetMarketDict(selectedMarket);
            txtSpEntryLong.Text = GetNumStr(m, "entry_margin", "0.08");
            txtSpEntryShort.Text = GetNumStr(m, "entry_margin_short", "0.16");
            txtSpMinZ.Text = GetNumStr(m, "min_z_edge", "0.75");
            txtSpTpAtr.Text = GetNumStr(m, "take_profit_atr", "0.55");
            txtSpMinTpRet.Text = GetNumStr(m, "min_tp_ret", selectedMarket == "FOREX" ? "0.0012" : "0.0056");
            txtSpTrailAtr.Text = GetNumStr(m, "trail_atr", "3.8");
            txtSpFlipMargin.Text = GetNumStr(m, "flip_margin", "0.52");
            txtSpMaxHold.Text = GetNumStr(m, "max_hold_days", "15");
            txtSpCooldown.Text = GetNumStr(m, "cooldown_days", "0");
            txtSpMaxOpen.Text = GetNumStr(m, "max_open_per_side", "36");
            SelectComboValue(cmbSpMktTrend, GetNumStr(m, "mkt_trend_ma", "1"));
        }

        private void SyncCurrentMarketToBlob()
        {
            if (txtSpEntryLong == null) return;
            Dictionary<string, object> m = GetMarketDict(selectedMarket);
            SetDouble(m, "entry_margin", txtSpEntryLong.Text, 0.0, 0.52);
            SetDouble(m, "entry_margin_short", txtSpEntryShort.Text, 0.0, 0.52);
            SetDouble(m, "min_z_edge", txtSpMinZ.Text, 0.0, 3.0);
            SetDouble(m, "take_profit_atr", txtSpTpAtr.Text, 0.0, 3.0);
            SetDouble(m, "min_tp_ret", txtSpMinTpRet.Text, 0.0, 0.05);
            SetDouble(m, "trail_atr", txtSpTrailAtr.Text, 1.0, 10.0);
            SetDouble(m, "flip_margin", txtSpFlipMargin.Text, 0.20, 0.52);
            SetInt(m, "max_hold_days", txtSpMaxHold.Text, 1, 60);
            SetInt(m, "cooldown_days", txtSpCooldown.Text, 0, 10);
            SetInt(m, "max_open_per_side", txtSpMaxOpen.Text, 0, 300);
            string mtm = GetComboValue(cmbSpMktTrend, "0");
            SetInt(m, "mkt_trend_ma", mtm, 0, 2);
        }

        private void ApplyPreset(string preset)
        {
            if (preset == "precision")
            {
                txtDpgEntryCenter.Text = "0.32";
                txtDpgTpAtr.Text = "0.48";
                txtDpgMaxHold.Text = "14";
                txtIqlMarginDelta.Text = "0.009";
                SetPresetMarket("RUS", 0.08, 0.06, 0.60, 0.45, 0.0056, 3.8, 0.52, 15, 0, 92, 1);
                SetPresetMarket("CRYPTO", 0.34, 0.08, 0.55, 0.48, 0.0056, 3.8, 0.52, 14, 0, 40, 1);
                SetPresetMarket("COMMOD", 0.14, 0.08, 0.52, 0.50, 0.0056, 3.8, 0.52, 15, 0, 28, 1);
                SetPresetMarket("US", 0.43, 0.36, 1.45, 0.56, 0.0056, 3.8, 0.52, 15, 1, 60, 2);
                SetPresetMarket("EU", 0.00, 0.42, 1.32, 0.64, 0.0056, 3.5, 0.52, 14, 1, 36, 0);
                SetPresetMarket("FOREX", 0.00, 0.38, 1.25, 0.48, 0.0012, 3.6, 0.52, 14, 1, 28, 0);
                SetPresetMarket("ETFS", 0.18, 0.38, 1.20, 0.58, 0.0056, 3.8, 0.52, 15, 1, 36, 0);
            }
            else if (preset == "balanced")
            {
                txtDpgEntryCenter.Text = "0.32";
                txtDpgTpAtr.Text = "0.52";
                txtDpgMaxHold.Text = "15";
                txtIqlMarginDelta.Text = "0.0075";
                SetPresetMarket("RUS", 0.06, 0.06, 0.55, 0.50, 0.0056, 3.8, 0.52, 15, 0, 92, 1);
                SetPresetMarket("CRYPTO", 0.30, 0.08, 0.50, 0.52, 0.0056, 3.8, 0.52, 14, 0, 40, 1);
                SetPresetMarket("COMMOD", 0.12, 0.08, 0.50, 0.55, 0.0056, 3.8, 0.52, 15, 0, 28, 1);
                SetPresetMarket("US", 0.38, 0.34, 1.30, 0.58, 0.0056, 3.8, 0.52, 15, 1, 64, 2);
            }
            else if (preset == "volume")
            {
                txtDpgEntryCenter.Text = "0.28";
                txtDpgTpAtr.Text = "0.45";
                txtDpgMaxHold.Text = "12";
                txtIqlMarginDelta.Text = "0.006";
                SetPresetMarket("RUS", 0.02, 0.04, 0.45, 0.42, 0.0056, 3.8, 0.52, 14, 0, 110, 1);
                SetPresetMarket("CRYPTO", 0.25, 0.05, 0.45, 0.45, 0.0056, 3.8, 0.52, 12, 0, 48, 1);
                SetPresetMarket("COMMOD", 0.10, 0.06, 0.45, 0.46, 0.0056, 3.8, 0.52, 14, 0, 32, 1);
                SetPresetMarket("US", 0.34, 0.30, 1.15, 0.52, 0.0056, 3.8, 0.52, 14, 0, 72, 1);
            }
            PopulateMarketFields();
            string msg = T("Preset loaded (click Save to write to disk).", "Пресет загружен (нажмите «Сохранить» для записи на диск).");
            lblSaveStatus.ForeColor = AccentAmber;
            lblSaveStatus.Text = msg;
        }

        private void SetPresetMarket(string mkt, double eL, double eS, double mz, double tpA, double minTp,
                                     double trA, double flM, int mh, int cd, int maxO, int mtm)
        {
            Dictionary<string, object> m = GetMarketDict(mkt);
            m["entry_margin"] = eL;
            m["entry_margin_short"] = eS;
            m["min_z_edge"] = mz;
            m["take_profit_atr"] = tpA;
            m["min_tp_ret"] = minTp;
            m["trail_atr"] = trA;
            m["flip_margin"] = flM;
            m["exit_hysteresis"] = flM;
            m["exit_z_floor"] = flM >= 0.50 ? -1.0 : -0.6;
            m["max_hold_days"] = mh;
            m["cooldown_days"] = cd;
            m["max_open_per_side"] = maxO;
            m["mkt_trend_ma"] = mtm;
        }

        private void SaveAll(bool rebuildSessionLog)
        {
            try
            {
                SyncCurrentMarketToBlob();

                // Update Universal RL metas
                SetDouble(dpgMeta, "entry_center", txtDpgEntryCenter.Text, 0.10, 0.80);
                SetDouble(dpgMeta, "tp_atr_mult", txtDpgTpAtr.Text, 0.10, 3.0);
                SetInt(dpgMeta, "max_hold", txtDpgMaxHold.Text, 2, 60);
                SetDouble(iqlMeta, "margin_delta", txtIqlMarginDelta.Text, 0.0001, 0.05);

                WriteJsonDict(Path.Combine(rootDir, "timing_policy_session.json"), sessionBlob);
                WriteJsonDict(Path.Combine(rootDir, "models", "rl", "dpg_universal_meta.json"), dpgMeta);
                WriteJsonDict(Path.Combine(rootDir, "models", "rl", "iql_universal_meta.json"), iqlMeta);

                // Update .env cleanly preserving existing comments & untouched keys
                Dictionary<string, string> envUpdates = new Dictionary<string, string>();
                envUpdates["MOEX_LIVE_PROVIDER"] = GetComboValue(cmbMoexProvider, "auto");
                envUpdates["FINAM_API_SECRET"] = txtFinamSecret.Text.Trim();
                envUpdates["TINVEST_TOKEN"] = txtTinvestToken.Text.Trim();
                envUpdates["ALOR_REFRESH_TOKEN"] = txtAlorToken.Text.Trim();
                envUpdates["BCS_REFRESH_TOKEN"] = txtBcsToken.Text.Trim();
                envUpdates["MOEX_API_KEY"] = txtMoexApiKey.Text.Trim();
                envUpdates["GTRADE_LIVE_TG_ALERTS"] = chkTgLiveAlerts.Checked ? "1" : "0";
                envUpdates["ATRATUS_LOW_RAM"] = chkLowRam.Checked ? "1" : "0";
                UpdateEnvFile(Path.Combine(rootDir, ".env"), envUpdates);

                string okMsg = T("Settings saved cleanly to disk.", "Настройки успешно сохранены на диск.");
                lblSaveStatus.ForeColor = AccentEmerald;
                lblSaveStatus.Text = okMsg;
                if (onStatusMessage != null) onStatusMessage(okMsg);

                if (rebuildSessionLog && onRunRebuildLog != null)
                {
                    onRunRebuildLog("-c \"from core import session_timing as st, dashboard; st.rebuild_log(); dashboard.cache_clear(); print('[OK] Session Policy log rebuilt and cache cleared.')\"");
                }
            }
            catch (Exception ex)
            {
                lblSaveStatus.ForeColor = Color.FromArgb(248, 113, 113);
                lblSaveStatus.Text = T("Save failed: ", "Ошибка сохранения: ") + ex.Message;
            }
        }

        // --- JSON & .env Helpers ---

        private Dictionary<string, object> ReadJsonDict(string path)
        {
            try
            {
                if (!File.Exists(path)) return new Dictionary<string, object>();
                string raw = File.ReadAllText(path, Encoding.UTF8);
                object obj = jsonSer.DeserializeObject(raw);
                Dictionary<string, object> d = obj as Dictionary<string, object>;
                return d ?? new Dictionary<string, object>();
            }
            catch
            {
                return new Dictionary<string, object>();
            }
        }

        private void WriteJsonDict(string path, Dictionary<string, object> dict)
        {
            string dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir)) Directory.CreateDirectory(dir);
            string compact = jsonSer.Serialize(dict);
            string pretty = PrettyPrintJson(compact);
            File.WriteAllText(path, pretty + "\n", new UTF8Encoding(false));
        }

        private static string PrettyPrintJson(string json)
        {
            StringBuilder sb = new StringBuilder(json.Length * 2);
            bool inStr = false;
            int indent = 0;
            for (int i = 0; i < json.Length; i++)
            {
                char ch = json[i];
                if (ch == '"' && (i == 0 || json[i - 1] != '\\'))
                {
                    inStr = !inStr;
                    sb.Append(ch);
                    continue;
                }
                if (inStr)
                {
                    sb.Append(ch);
                    continue;
                }
                if (ch == '{' || ch == '[')
                {
                    sb.Append(ch);
                    sb.Append('\n');
                    indent++;
                    sb.Append(new string(' ', indent * 2));
                }
                else if (ch == '}' || ch == ']')
                {
                    sb.Append('\n');
                    indent = Math.Max(0, indent - 1);
                    sb.Append(new string(' ', indent * 2));
                    sb.Append(ch);
                }
                else if (ch == ',')
                {
                    sb.Append(",\n");
                    sb.Append(new string(' ', indent * 2));
                }
                else if (ch == ':')
                {
                    sb.Append(": ");
                }
                else if (!char.IsWhiteSpace(ch))
                {
                    sb.Append(ch);
                }
            }
            return sb.ToString();
        }

        private static Dictionary<string, string> ReadEnvFile(string path)
        {
            Dictionary<string, string> map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            if (!File.Exists(path)) return map;
            try
            {
                string[] lines = File.ReadAllLines(path, Encoding.UTF8);
                foreach (string raw in lines)
                {
                    string line = raw.Trim();
                    if (string.IsNullOrEmpty(line) || line.StartsWith("#")) continue;
                    int eq = line.IndexOf('=');
                    if (eq <= 0) continue;
                    string k = line.Substring(0, eq).Trim();
                    string v = line.Substring(eq + 1).Trim();
                    map[k] = v;
                }
            }
            catch { }
            return map;
        }

        private static void UpdateEnvFile(string path, Dictionary<string, string> updates)
        {
            List<string> lines = File.Exists(path)
                ? new List<string>(File.ReadAllLines(path, Encoding.UTF8))
                : new List<string>();
            HashSet<string> written = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            for (int i = 0; i < lines.Count; i++)
            {
                string trimmed = lines[i].Trim();
                if (string.IsNullOrEmpty(trimmed) || trimmed.StartsWith("#")) continue;
                int eq = trimmed.IndexOf('=');
                if (eq <= 0) continue;
                string key = trimmed.Substring(0, eq).Trim();
                if (updates.ContainsKey(key))
                {
                    lines[i] = key + "=" + updates[key];
                    written.Add(key);
                }
            }

            foreach (KeyValuePair<string, string> kv in updates)
            {
                if (!written.Contains(kv.Key))
                {
                    lines.Add(kv.Key + "=" + kv.Value);
                }
            }
            File.WriteAllLines(path, lines.ToArray(), new UTF8Encoding(false));
        }

        private string GetEnv(string key, string fallback)
        {
            string val;
            if (envValues.TryGetValue(key, out val) && !string.IsNullOrEmpty(val))
                return val;
            return fallback;
        }

        private static string GetNumStr(Dictionary<string, object> dict, string key, string fallback)
        {
            if (dict == null || !dict.ContainsKey(key) || dict[key] == null) return fallback;
            object v = dict[key];
            if (v is double) return ((double)v).ToString("0.######", CultureInfo.InvariantCulture);
            if (v is decimal) return ((decimal)v).ToString("0.######", CultureInfo.InvariantCulture);
            if (v is int || v is long) return Convert.ToString(v, CultureInfo.InvariantCulture);
            return Convert.ToString(v, CultureInfo.InvariantCulture);
        }

        private static void SetDouble(Dictionary<string, object> dict, string key, string raw, double minV, double maxV)
        {
            double val;
            if (double.TryParse((raw ?? "").Trim().Replace(',', '.'), NumberStyles.Float, CultureInfo.InvariantCulture, out val))
            {
                val = Math.Max(minV, Math.Min(maxV, val));
                dict[key] = Math.Round(val, 6);
            }
        }

        private static void SetInt(Dictionary<string, object> dict, string key, string raw, int minV, int maxV)
        {
            double val;
            if (double.TryParse((raw ?? "").Trim().Replace(',', '.'), NumberStyles.Float, CultureInfo.InvariantCulture, out val))
            {
                int iv = (int)Math.Round(val);
                dict[key] = Math.Max(minV, Math.Min(maxV, iv));
            }
        }

        private static void SelectComboValue(ComboBox cb, string value)
        {
            if (cb == null) return;
            for (int i = 0; i < cb.Items.Count; i++)
            {
                ComboItem ci = cb.Items[i] as ComboItem;
                if (ci != null && string.Equals(ci.Value, value, StringComparison.OrdinalIgnoreCase))
                {
                    cb.SelectedIndex = i;
                    return;
                }
            }
        }

        private static string GetComboValue(ComboBox cb, string fallback)
        {
            if (cb == null || cb.SelectedItem == null) return fallback;
            ComboItem ci = cb.SelectedItem as ComboItem;
            return ci != null ? ci.Value : cb.SelectedItem.ToString();
        }

        private class ComboItem
        {
            public string Value;
            public string Label;
            public ComboItem(string v, string l) { Value = v; Label = l; }
            public override string ToString() { return Label; }
        }
    }
}
