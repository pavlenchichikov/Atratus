using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace Atratus.Launcher
{
    public class HubForm : Form
    {
        private Panel topPanel;
        private Panel headerBrandPanel;
        private Panel topRightPanel;
        private Panel categorySidebar;
        private FlowLayoutPanel categoryListPanel;
        private Panel middlePanel;
        private FlowLayoutPanel cardsContainer;
        private Panel rightTerminalPanel;
        private Panel terminalToolbar;
        private Panel termBtnContainer;
        private TextBox txtSearch;
        private Label lblTitle;
        private Label lblSuiteTag;
        private Label lblSubtitle;
        private Label lblCatHeader;
        private Label lblWebStatus;
        private Label lblTermPrompt;
        private Label lblProcStatus;
        private Button btnOpenBrowser;
        private Button btnLang;
        private Button btnStop;
        private Button btnClear;
        private Button btnCopy;
        private RichTextBox txtLog;
        private StatusStrip statusStrip;
        private ToolStripStatusLabel lblFooterStatus;

        private Process currentProc = null;
        private System.Windows.Forms.Timer statusTimer;
        private string rootDir;
        private string activeCategory = "daily";
        private List<Button> categoryButtons = new List<Button>();

        private int currentLineStart = 0;
        private Color currentColor = Color.FromArgb(205, 215, 228);
        private static readonly System.Text.RegularExpressions.Regex AnsiRegex =
            new System.Text.RegularExpressions.Regex(@"\x1B\[([0-9;]*)([A-Za-z])", System.Text.RegularExpressions.RegexOptions.Compiled);

        public HubForm()
        {
            this.rootDir = AppDomain.CurrentDomain.BaseDirectory;
            Directory.SetCurrentDirectory(this.rootDir);

            // Prevent WinForms font scaling calculation errors on 125%/150% DPI
            this.AutoScaleMode = AutoScaleMode.None;
            this.DoubleBuffered = true;

            InitializeComponents();
            SetupTimer();
        }

        private void InitializeComponents()
        {
            this.Text = "ATRATUS QUANTUM CONTROL HUB // EXECUTIVE SUITE";
            this.Size = new Size(1420, 900);
            this.MinimumSize = new Size(1180, 740);
            this.StartPosition = FormStartPosition.CenterScreen;
            this.BackColor = Color.FromArgb(8, 11, 17);
            this.ForeColor = Color.FromArgb(240, 246, 252);
            this.Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);

            try
            {
                string iconPath = Path.Combine(this.rootDir, "launcher", "app.ico");
                if (File.Exists(iconPath))
                {
                    this.Icon = new Icon(iconPath);
                }
                else
                {
                    this.Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
                }
            }
            catch { }

            // =========================================================================
            // 1. TOP HEADER PANEL (Dock Top, Height 86px)
            // =========================================================================
            topPanel = new Panel
            {
                Dock = DockStyle.Top,
                Height = 86,
                BackColor = Color.FromArgb(12, 16, 25)
            };

            // Paint bottom accent divider line (Amber Quant Gold)
            topPanel.Paint += delegate(object sender, PaintEventArgs e)
            {
                using (Pen p = new Pen(Color.FromArgb(227, 162, 58), 2))
                {
                    e.Graphics.DrawLine(p, 0, topPanel.Height - 1, topPanel.Width, topPanel.Height - 1);
                }
            };

            // Right controls container (Dock Right, Fixed Width 610)
            topRightPanel = new Panel
            {
                Dock = DockStyle.Right,
                Width = 610,
                BackColor = Color.FromArgb(12, 16, 25)
            };

            lblWebStatus = new Label
            {
                Text = Loc.WebUiChecking,
                Font = new Font("Segoe UI", 8.5f, FontStyle.Bold),
                ForeColor = Color.FromArgb(227, 162, 58),
                Location = new Point(10, 24),
                Size = new Size(210, 38),
                TextAlign = ContentAlignment.MiddleRight,
                AutoSize = false,
                AutoEllipsis = true
            };

            btnLang = new Button
            {
                Text = Loc.LangToggleBtn,
                Font = new Font("Segoe UI", 9f, FontStyle.Bold),
                BackColor = Color.FromArgb(18, 25, 38),
                ForeColor = Color.FromArgb(0, 212, 255),
                FlatStyle = FlatStyle.Flat,
                Size = new Size(115, 38),
                Location = new Point(230, 24),
                Cursor = Cursors.Hand
            };
            btnLang.FlatAppearance.BorderSize = 1;
            btnLang.FlatAppearance.BorderColor = Color.FromArgb(36, 50, 74);
            btnLang.MouseEnter += delegate
            {
                btnLang.FlatAppearance.BorderColor = Color.FromArgb(227, 162, 58);
                btnLang.ForeColor = Color.FromArgb(227, 162, 58);
                btnLang.BackColor = Color.FromArgb(26, 36, 54);
            };
            btnLang.MouseLeave += delegate
            {
                btnLang.FlatAppearance.BorderColor = Color.FromArgb(36, 50, 74);
                btnLang.ForeColor = Color.FromArgb(0, 212, 255);
                btnLang.BackColor = Color.FromArgb(18, 25, 38);
            };
            btnLang.Click += delegate
            {
                Loc.ToggleLanguage();
                RefreshUiLanguage();
            };

            btnOpenBrowser = new Button
            {
                Text = Loc.OpenBrowserBtn,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
                BackColor = Color.FromArgb(16, 75, 48),
                ForeColor = Color.FromArgb(0, 255, 163),
                FlatStyle = FlatStyle.Flat,
                Size = new Size(235, 38),
                Location = new Point(355, 24),
                Cursor = Cursors.Hand
            };
            btnOpenBrowser.FlatAppearance.BorderSize = 1;
            btnOpenBrowser.FlatAppearance.BorderColor = Color.FromArgb(0, 255, 163);
            btnOpenBrowser.MouseEnter += delegate
            {
                if (IsPortListening(8000))
                {
                    btnOpenBrowser.BackColor = Color.FromArgb(24, 105, 68);
                    btnOpenBrowser.FlatAppearance.BorderColor = Color.FromArgb(50, 255, 185);
                }
                else
                {
                    btnOpenBrowser.BackColor = Color.FromArgb(28, 40, 58);
                    btnOpenBrowser.FlatAppearance.BorderColor = Color.FromArgb(0, 212, 255);
                    btnOpenBrowser.ForeColor = Color.FromArgb(235, 245, 255);
                }
            };
            btnOpenBrowser.MouseLeave += delegate
            {
                if (IsPortListening(8000))
                {
                    btnOpenBrowser.BackColor = Color.FromArgb(16, 75, 48);
                    btnOpenBrowser.FlatAppearance.BorderColor = Color.FromArgb(0, 255, 163);
                    btnOpenBrowser.ForeColor = Color.FromArgb(0, 255, 163);
                }
                else
                {
                    btnOpenBrowser.BackColor = Color.FromArgb(20, 28, 40);
                    btnOpenBrowser.FlatAppearance.BorderColor = Color.FromArgb(36, 48, 70);
                    btnOpenBrowser.ForeColor = Color.FromArgb(160, 175, 195);
                }
            };
            btnOpenBrowser.Click += delegate
            {
                TriggerWebUiAction();
            };

            topRightPanel.Controls.Add(lblWebStatus);
            topRightPanel.Controls.Add(btnLang);
            topRightPanel.Controls.Add(btnOpenBrowser);

            // Left brand area container (Dock Fill so it expands cleanly)
            headerBrandPanel = new Panel
            {
                Dock = DockStyle.Fill,
                BackColor = Color.FromArgb(12, 16, 25)
            };

            // Left: Monogram Tile [A]
            Panel monogram = new Panel
            {
                Size = new Size(42, 42),
                Location = new Point(18, 22),
                BackColor = Color.FromArgb(12, 28, 22),
                Cursor = Cursors.Default
            };
            monogram.Paint += delegate(object s, PaintEventArgs e)
            {
                e.Graphics.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.AntiAlias;
                using (Pen pen = new Pen(Color.FromArgb(0, 255, 163), 1.5f))
                {
                    e.Graphics.DrawRectangle(pen, 1, 1, 39, 39);
                }
                using (Font f = new Font("Consolas", 20f, FontStyle.Bold))
                using (Brush b = new SolidBrush(Color.FromArgb(0, 255, 163)))
                {
                    StringFormat sf = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center };
                    e.Graphics.DrawString("A", f, b, new RectangleF(0, 0, 42, 42), sf);
                }
            };

            // Brand Titles
            lblTitle = new Label
            {
                Text = "ATRATUS",
                Font = new Font("Segoe UI", 15f, FontStyle.Bold),
                ForeColor = Color.FromArgb(240, 246, 252),
                AutoSize = true,
                Location = new Point(70, 14)
            };

            lblSuiteTag = new Label
            {
                Text = "QUANTUM CONTROL HUB // EXECUTIVE SUITE",
                Font = new Font("Segoe UI", 8f, FontStyle.Bold),
                ForeColor = Color.FromArgb(0, 212, 255), // Cyan
                AutoSize = true,
                Location = new Point(175, 20)
            };

            lblSubtitle = new Label
            {
                Text = Loc.AppSubtitle,
                Font = new Font("Segoe UI", 8.5f, FontStyle.Regular),
                ForeColor = Color.FromArgb(122, 138, 160),
                Location = new Point(72, 45),
                Size = new Size(500, 22),
                AutoSize = false,
                AutoEllipsis = true
            };

            headerBrandPanel.Controls.Add(monogram);
            headerBrandPanel.Controls.Add(lblTitle);
            headerBrandPanel.Controls.Add(lblSuiteTag);
            headerBrandPanel.Controls.Add(lblSubtitle);

            // Keep header labels positioned without overlapping on window resize
            headerBrandPanel.Resize += delegate
            {
                lblSuiteTag.Location = new Point(lblTitle.Right + 12, 20);
                int availableSubWidth = Math.Max(200, headerBrandPanel.Width - 80);
                lblSubtitle.Width = availableSubWidth;
            };

            topPanel.Controls.Add(headerBrandPanel);
            topPanel.Controls.Add(topRightPanel);

            // =========================================================================
            // 2. CATEGORY SIDEBAR (Dock Left, Width 240px)
            // =========================================================================
            categorySidebar = new Panel
            {
                Dock = DockStyle.Left,
                Width = 240,
                BackColor = Color.FromArgb(9, 12, 19),
                Padding = new Padding(10, 10, 10, 10)
            };
            categorySidebar.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(Color.FromArgb(24, 32, 48), 1))
                {
                    e.Graphics.DrawLine(p, categorySidebar.Width - 1, 0, categorySidebar.Width - 1, categorySidebar.Height);
                }
            };

            lblCatHeader = new Label
            {
                Text = Loc.SectionHeader,
                Font = new Font("Segoe UI", 8.5f, FontStyle.Bold),
                ForeColor = Color.FromArgb(0, 212, 255),
                Dock = DockStyle.Top,
                Height = 36,
                TextAlign = ContentAlignment.MiddleLeft,
                Padding = new Padding(4, 0, 0, 0)
            };

            categoryListPanel = new FlowLayoutPanel
            {
                Dock = DockStyle.Fill,
                FlowDirection = FlowDirection.TopDown,
                WrapContents = false,
                AutoScroll = true,
                BackColor = Color.FromArgb(9, 12, 19),
                Padding = new Padding(0, 4, 0, 4)
            };

            categorySidebar.Controls.Add(categoryListPanel);
            categorySidebar.Controls.Add(lblCatHeader);

            BuildCategorySidebar();

            // =========================================================================
            // 3. MIDDLE PANEL: COMMAND CARDS (Dock Left, Width 510px)
            // =========================================================================
            middlePanel = new Panel
            {
                Dock = DockStyle.Left,
                Width = 510,
                BackColor = Color.FromArgb(11, 15, 23),
                Padding = new Padding(12)
            };
            middlePanel.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(Color.FromArgb(24, 32, 48), 1))
                {
                    e.Graphics.DrawLine(p, middlePanel.Width - 1, 0, middlePanel.Width - 1, middlePanel.Height);
                }
            };

            // Styled search box wrapper
            Panel searchPanel = new Panel
            {
                Dock = DockStyle.Top,
                Height = 52,
                Padding = new Padding(2, 2, 2, 10),
                BackColor = Color.FromArgb(11, 15, 23)
            };

            Panel searchWrapper = new Panel
            {
                Dock = DockStyle.Fill,
                BackColor = Color.FromArgb(18, 24, 36),
                Padding = new Padding(8, 6, 8, 6)
            };
            searchWrapper.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(Color.FromArgb(32, 44, 66), 1))
                {
                    e.Graphics.DrawRectangle(p, 0, 0, searchWrapper.Width - 1, searchWrapper.Height - 1);
                }
            };

            Label lblSearchIcon = new Label
            {
                Text = ">",
                Font = new Font("Consolas", 10.5f, FontStyle.Bold),
                ForeColor = Color.FromArgb(0, 212, 255),
                Size = new Size(24, 22),
                Dock = DockStyle.Left,
                TextAlign = ContentAlignment.MiddleCenter
            };

            txtSearch = new TextBox
            {
                Dock = DockStyle.Fill,
                BackColor = Color.FromArgb(18, 24, 36),
                ForeColor = Color.FromArgb(240, 246, 252),
                Font = new Font("Segoe UI", 10.5f, FontStyle.Regular),
                BorderStyle = BorderStyle.None
            };
            txtSearch.KeyDown += delegate(object sender, KeyEventArgs e)
            {
                if (e.KeyCode == Keys.Enter || e.KeyCode == Keys.Escape)
                {
                    e.SuppressKeyPress = true;
                    e.Handled = true;
                }
            };
            txtSearch.TextChanged += delegate
            {
                string query = txtSearch.Text.Trim();
                if (!string.IsNullOrEmpty(query))
                {
                    RenderCards("", query);
                }
                else
                {
                    RenderCards(activeCategory, "");
                }
            };

            searchWrapper.Controls.Add(txtSearch);
            searchWrapper.Controls.Add(lblSearchIcon);
            searchPanel.Controls.Add(searchWrapper);

            cardsContainer = new FlowLayoutPanel
            {
                Dock = DockStyle.Fill,
                FlowDirection = FlowDirection.TopDown,
                WrapContents = false,
                AutoScroll = true,
                BackColor = Color.FromArgb(11, 15, 23),
                Padding = new Padding(2, 6, 4, 12)
            };

            middlePanel.Controls.Add(cardsContainer);
            middlePanel.Controls.Add(searchPanel);

            // =========================================================================
            // 4. RIGHT PANEL: LIVE EXECUTION TERMINAL (Dock Fill)
            // =========================================================================
            rightTerminalPanel = new Panel
            {
                Dock = DockStyle.Fill,
                BackColor = Color.FromArgb(6, 8, 12),
                Padding = new Padding(12)
            };

            terminalToolbar = new Panel
            {
                Dock = DockStyle.Top,
                Height = 48,
                BackColor = Color.FromArgb(12, 16, 25),
                Padding = new Padding(12, 6, 12, 6)
            };
            terminalToolbar.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(Color.FromArgb(24, 32, 48), 1))
                {
                    e.Graphics.DrawLine(p, 0, terminalToolbar.Height - 1, terminalToolbar.Width, terminalToolbar.Height - 1);
                }
            };

            // Industrial quant prompt label (Clean engineering style, NO Apple circles)
            lblTermPrompt = new Label
            {
                Text = "CONSOLE //",
                Font = new Font("Segoe UI", 8.5f, FontStyle.Bold),
                ForeColor = Color.FromArgb(0, 212, 255),
                Location = new Point(14, 15),
                Size = new Size(82, 20),
                TextAlign = ContentAlignment.MiddleLeft,
                AutoSize = false
            };

            lblProcStatus = new Label
            {
                Text = Loc.StatusIdle,
                Font = new Font("Segoe UI", 9f, FontStyle.Bold),
                ForeColor = Color.FromArgb(122, 138, 160),
                Location = new Point(102, 14),
                Size = new Size(200, 22),
                TextAlign = ContentAlignment.MiddleLeft,
                AutoSize = false,
                AutoEllipsis = true
            };

            // Dedicated right container for terminal buttons
            termBtnContainer = new Panel
            {
                Dock = DockStyle.Right,
                Width = 356,
                BackColor = Color.FromArgb(12, 16, 25)
            };

            btnStop = new Button
            {
                Text = Loc.BtnStop,
                Font = new Font("Segoe UI", 9f, FontStyle.Bold),
                BackColor = Color.FromArgb(60, 25, 30),
                ForeColor = Color.FromArgb(180, 190, 205),
                FlatStyle = FlatStyle.Flat,
                Size = new Size(110, 32),
                Location = new Point(4, 8),
                Cursor = Cursors.Hand,
                Enabled = false
            };
            btnStop.FlatAppearance.BorderSize = 1;
            btnStop.FlatAppearance.BorderColor = Color.FromArgb(80, 35, 40);
            btnStop.MouseEnter += delegate
            {
                if (btnStop.Enabled)
                {
                    btnStop.BackColor = Color.FromArgb(215, 45, 50);
                    btnStop.FlatAppearance.BorderColor = Color.FromArgb(255, 90, 95);
                }
            };
            btnStop.MouseLeave += delegate
            {
                if (btnStop.Enabled)
                {
                    btnStop.BackColor = Color.FromArgb(170, 35, 40);
                    btnStop.FlatAppearance.BorderColor = Color.FromArgb(210, 45, 50);
                }
                else
                {
                    btnStop.BackColor = Color.FromArgb(60, 25, 30);
                    btnStop.FlatAppearance.BorderColor = Color.FromArgb(80, 35, 40);
                }
            };
            btnStop.Click += delegate { StopCurrentProcess(); };

            btnCopy = new Button
            {
                Text = Loc.BtnCopy,
                Font = new Font("Segoe UI", 9f, FontStyle.Regular),
                BackColor = Color.FromArgb(18, 24, 36),
                ForeColor = Color.FromArgb(200, 215, 235),
                FlatStyle = FlatStyle.Flat,
                Size = new Size(110, 32),
                Location = new Point(122, 8),
                Cursor = Cursors.Hand
            };
            btnCopy.FlatAppearance.BorderSize = 1;
            btnCopy.FlatAppearance.BorderColor = Color.FromArgb(34, 46, 68);
            btnCopy.MouseEnter += delegate
            {
                btnCopy.BackColor = Color.FromArgb(28, 38, 56);
                btnCopy.FlatAppearance.BorderColor = Color.FromArgb(0, 212, 255);
                btnCopy.ForeColor = Color.FromArgb(0, 212, 255);
            };
            btnCopy.MouseLeave += delegate
            {
                btnCopy.BackColor = Color.FromArgb(18, 24, 36);
                btnCopy.FlatAppearance.BorderColor = Color.FromArgb(34, 46, 68);
                btnCopy.ForeColor = Color.FromArgb(200, 215, 235);
            };
            btnCopy.Click += delegate
            {
                if (!string.IsNullOrEmpty(txtLog.Text))
                {
                    Clipboard.SetText(txtLog.Text);
                    string msg = Loc.CurrentLanguage == AppLanguage.RU ? "Лог скопирован в буфер обмена!" : "Terminal log copied to clipboard!";
                    MessageBox.Show(msg, "ATRATUS", MessageBoxButtons.OK, MessageBoxIcon.None);
                }
            };

            btnClear = new Button
            {
                Text = Loc.BtnClear,
                Font = new Font("Segoe UI", 9f, FontStyle.Regular),
                BackColor = Color.FromArgb(18, 24, 36),
                ForeColor = Color.FromArgb(200, 215, 235),
                FlatStyle = FlatStyle.Flat,
                Size = new Size(110, 32),
                Location = new Point(240, 8),
                Cursor = Cursors.Hand
            };
            btnClear.FlatAppearance.BorderSize = 1;
            btnClear.FlatAppearance.BorderColor = Color.FromArgb(34, 46, 68);
            btnClear.MouseEnter += delegate
            {
                btnClear.BackColor = Color.FromArgb(28, 38, 56);
                btnClear.FlatAppearance.BorderColor = Color.FromArgb(0, 212, 255);
                btnClear.ForeColor = Color.FromArgb(0, 212, 255);
            };
            btnClear.MouseLeave += delegate
            {
                btnClear.BackColor = Color.FromArgb(18, 24, 36);
                btnClear.FlatAppearance.BorderColor = Color.FromArgb(34, 46, 68);
                btnClear.ForeColor = Color.FromArgb(200, 215, 235);
            };
            btnClear.Click += delegate
            {
                txtLog.Clear();
                currentLineStart = 0;
                currentColor = Color.FromArgb(205, 215, 228);
            };

            termBtnContainer.Controls.Add(btnStop);
            termBtnContainer.Controls.Add(btnCopy);
            termBtnContainer.Controls.Add(btnClear);

            terminalToolbar.Controls.Add(lblTermPrompt);
            terminalToolbar.Controls.Add(lblProcStatus);
            terminalToolbar.Controls.Add(termBtnContainer);

            // Dynamically adjust lblProcStatus width so it NEVER collides with buttons
            terminalToolbar.Resize += delegate
            {
                int avail = terminalToolbar.Width - termBtnContainer.Width - 114;
                lblProcStatus.Width = Math.Max(80, avail);
            };

            txtLog = new RichTextBox
            {
                Dock = DockStyle.Fill,
                BackColor = Color.FromArgb(6, 8, 12),
                ForeColor = Color.FromArgb(205, 215, 228),
                Font = new Font("Consolas", 10f, FontStyle.Regular),
                BorderStyle = BorderStyle.None,
                ReadOnly = false,
                DetectUrls = true
            };

            txtLog.KeyDown += delegate(object sender, KeyEventArgs e)
            {
                if (e.Control && (e.KeyCode == Keys.C || e.KeyCode == Keys.A)) return;
                if (e.KeyCode == Keys.Up || e.KeyCode == Keys.Down ||
                    e.KeyCode == Keys.Left || e.KeyCode == Keys.Right ||
                    e.KeyCode == Keys.PageUp || e.KeyCode == Keys.PageDown ||
                    e.KeyCode == Keys.Home || e.KeyCode == Keys.End) return;

                e.SuppressKeyPress = true;
                e.Handled = true;
            };

            txtLog.KeyPress += delegate(object sender, KeyPressEventArgs e)
            {
                e.Handled = true;
            };

            ContextMenuStrip logMenu = new ContextMenuStrip();
            ToolStripMenuItem menuCopy = new ToolStripMenuItem(Loc.CurrentLanguage == AppLanguage.RU ? "Копировать" : "Copy");
            menuCopy.Click += delegate { if (!string.IsNullOrEmpty(txtLog.SelectedText)) Clipboard.SetText(txtLog.SelectedText); };
            ToolStripMenuItem menuSelectAll = new ToolStripMenuItem(Loc.CurrentLanguage == AppLanguage.RU ? "Выделить всё" : "Select All");
            menuSelectAll.Click += delegate { txtLog.SelectAll(); };
            ToolStripMenuItem menuClear = new ToolStripMenuItem(Loc.CurrentLanguage == AppLanguage.RU ? "Очистить" : "Clear");
            menuClear.Click += delegate { txtLog.Clear(); currentLineStart = 0; };
            logMenu.Items.Add(menuCopy);
            logMenu.Items.Add(menuSelectAll);
            logMenu.Items.Add(new ToolStripSeparator());
            logMenu.Items.Add(menuClear);
            txtLog.ContextMenuStrip = logMenu;

            rightTerminalPanel.Controls.Add(txtLog);
            rightTerminalPanel.Controls.Add(terminalToolbar);

            // =========================================================================
            // 5. BOTTOM STATUS STRIP
            // =========================================================================
            statusStrip = new StatusStrip
            {
                BackColor = Color.FromArgb(8, 11, 17),
                ForeColor = Color.FromArgb(110, 125, 145)
            };
            statusStrip.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(Color.FromArgb(24, 32, 48), 1))
                {
                    e.Graphics.DrawLine(p, 0, 0, statusStrip.Width, 0);
                }
            };
            lblFooterStatus = new ToolStripStatusLabel
            {
                Text = Loc.ReadyStatus(this.rootDir)
            };
            statusStrip.Items.Add(lblFooterStatus);

            // =========================================================================
            // 6. FORM CONTROL ADDITION IN PROPER DOCK ORDER:
            // Order: Fill (Right), Left 2 (Middle), Left 1 (Sidebar), Bottom (Status), Top (Header)
            // =========================================================================
            this.Controls.Add(rightTerminalPanel);
            this.Controls.Add(middlePanel);
            this.Controls.Add(categorySidebar);
            this.Controls.Add(statusStrip);
            this.Controls.Add(topPanel);

            RenderCards(activeCategory, "");
            AppendWelcomeLog();
        }

        private void RefreshUiLanguage()
        {
            lblTitle.Text = "ATRATUS";
            lblSuiteTag.Text = "QUANTUM CONTROL HUB // EXECUTIVE SUITE";
            lblSubtitle.Text = Loc.AppSubtitle;
            lblCatHeader.Text = Loc.SectionHeader;
            btnLang.Text = Loc.LangToggleBtn;
            btnStop.Text = Loc.BtnStop;
            btnCopy.Text = Loc.BtnCopy;
            btnClear.Text = Loc.BtnClear;
            lblFooterStatus.Text = Loc.ReadyStatus(this.rootDir);

            lblSuiteTag.Location = new Point(lblTitle.Right + 12, 20);

            CheckWebUIStatus();
            BuildCategorySidebar();
            RenderCards(activeCategory, txtSearch.Text.Trim());
        }

        private void BuildCategorySidebar()
        {
            categoryListPanel.SuspendLayout();
            categoryListPanel.Controls.Clear();
            categoryButtons.Clear();

            var categories = new[]
            {
                new { Id = "daily",     En = "Daily Operations",  Ru = "Главные операции" },
                new { Id = "signals",   En = "Signals & Radar",   Ru = "Сигналы и Радар" },
                new { Id = "analytics", En = "Analytics & News",  Ru = "Аналитика и Рынок" },
                new { Id = "analyst",   En = "Analyst (LLM)",     Ru = "Аналитик (LLM)" },
                new { Id = "rl",        En = "Universal RL",      Ru = "Universal RL" },
                new { Id = "policies",  En = "Trading Policies",  Ru = "Политики торговли" },
                new { Id = "research",  En = "Research & TA",     Ru = "Research и Теханализ" },
                new { Id = "services",  En = "Services & DB",     Ru = "Базы и Службы" },
                new { Id = "all",       En = "All Operations",    Ru = "Все операции" }
            };

            foreach (var cat in categories)
            {
                string catId = cat.Id;
                string catTitle = Loc.CurrentLanguage == AppLanguage.RU ? cat.Ru : cat.En;

                Button catBtn = new Button
                {
                    Text = "  " + catTitle,
                    Size = new Size(218, 44),
                    Margin = new Padding(0, 0, 0, 4),
                    FlatStyle = FlatStyle.Flat,
                    BackColor = (catId == activeCategory) ? Color.FromArgb(18, 25, 38) : Color.FromArgb(9, 12, 19),
                    ForeColor = (catId == activeCategory) ? Color.FromArgb(0, 255, 163) : Color.FromArgb(140, 155, 175),
                    Font = (catId == activeCategory) ? new Font("Segoe UI", 9.5f, FontStyle.Bold) : new Font("Segoe UI", 9.5f, FontStyle.Regular),
                    TextAlign = ContentAlignment.MiddleLeft,
                    Cursor = Cursors.Hand,
                    Tag = catId
                };
                catBtn.FlatAppearance.BorderSize = 0;

                catBtn.Paint += delegate(object s, PaintEventArgs e)
                {
                    Button b = (Button)s;
                    string bId = (string)b.Tag;
                    if (bId == activeCategory)
                    {
                        using (Brush brush = new SolidBrush(Color.FromArgb(0, 255, 163)))
                        {
                            e.Graphics.FillRectangle(brush, 0, 4, 3, b.Height - 8);
                        }
                    }
                };

                catBtn.MouseEnter += delegate
                {
                    if ((string)catBtn.Tag != activeCategory)
                    {
                        catBtn.BackColor = Color.FromArgb(16, 22, 34);
                        catBtn.ForeColor = Color.FromArgb(235, 242, 252);
                    }
                };
                catBtn.MouseLeave += delegate
                {
                    string bId = (string)catBtn.Tag;
                    if (bId != activeCategory)
                    {
                        catBtn.BackColor = Color.FromArgb(9, 12, 19);
                        catBtn.ForeColor = Color.FromArgb(140, 155, 175);
                    }
                    else
                    {
                        catBtn.BackColor = Color.FromArgb(18, 25, 38);
                        catBtn.ForeColor = Color.FromArgb(0, 255, 163);
                    }
                };

                string capturedId = catId;
                catBtn.Click += delegate
                {
                    activeCategory = capturedId;
                    txtSearch.Text = "";
                    HighlightCategoryButton(capturedId);
                    RenderCards(activeCategory, "");
                };

                categoryButtons.Add(catBtn);
                categoryListPanel.Controls.Add(catBtn);
            }

            categoryListPanel.ResumeLayout();
        }

        private void HighlightCategoryButton(string activeId)
        {
            foreach (Button b in categoryButtons)
            {
                string bId = (string)b.Tag;
                if (bId == activeId)
                {
                    b.BackColor = Color.FromArgb(18, 25, 38);
                    b.ForeColor = Color.FromArgb(0, 255, 163);
                    b.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);
                }
                else
                {
                    b.BackColor = Color.FromArgb(9, 12, 19);
                    b.ForeColor = Color.FromArgb(140, 155, 175);
                    b.Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);
                }
                b.Invalidate();
            }
        }

        private void RenderCards(string category, string searchFilter)
        {
            cardsContainer.SuspendLayout();
            cardsContainer.Controls.Clear();

            List<CommandItem> all = CommandRegistry.GetCommands();
            List<CommandItem> filtered = new List<CommandItem>();

            foreach (CommandItem item in all)
            {
                if (!string.IsNullOrEmpty(searchFilter))
                {
                    bool match = item.Id.IndexOf(searchFilter, StringComparison.OrdinalIgnoreCase) >= 0 ||
                                 item.Name.IndexOf(searchFilter, StringComparison.OrdinalIgnoreCase) >= 0 ||
                                 item.Description.IndexOf(searchFilter, StringComparison.OrdinalIgnoreCase) >= 0 ||
                                 item.CategoryTitle.IndexOf(searchFilter, StringComparison.OrdinalIgnoreCase) >= 0;
                    if (match) filtered.Add(item);
                }
                else
                {
                    if (category == "all" || item.Category.Equals(category, StringComparison.OrdinalIgnoreCase))
                    {
                        filtered.Add(item);
                    }
                }
            }

            foreach (CommandItem item in filtered)
            {
                Panel card = CreateCommandCard(item);
                cardsContainer.Controls.Add(card);
            }

            cardsContainer.ResumeLayout();
        }

        private Panel CreateCommandCard(CommandItem item)
        {
            Panel card = new Panel
            {
                Size = new Size(476, 98),
                Margin = new Padding(0, 0, 0, 8),
                BackColor = Color.FromArgb(14, 18, 28),
                Cursor = Cursors.Hand,
                Padding = new Padding(10)
            };

            Color badgeBg = Color.FromArgb(18, 25, 38);
            Color badgeFg = Color.FromArgb(0, 212, 255);
            Color badgeBorder = Color.FromArgb(32, 45, 68);

            if (item.Category == "daily")
            {
                badgeBg = Color.FromArgb(10, 36, 24);
                badgeFg = Color.FromArgb(0, 255, 163);
                badgeBorder = Color.FromArgb(19, 75, 50);
            }
            else if (item.Category == "rl")
            {
                badgeBg = Color.FromArgb(34, 16, 51);
                badgeFg = Color.FromArgb(210, 150, 255);
                badgeBorder = Color.FromArgb(72, 32, 110);
            }
            else if (item.Category == "signals")
            {
                badgeBg = Color.FromArgb(11, 32, 52);
                badgeFg = Color.FromArgb(0, 212, 255);
                badgeBorder = Color.FromArgb(23, 67, 110);
            }
            else if (item.Category == "analytics")
            {
                badgeBg = Color.FromArgb(38, 24, 5);
                badgeFg = Color.FromArgb(255, 170, 0);
                badgeBorder = Color.FromArgb(82, 54, 14);
            }
            else if (item.Category == "analyst")
            {
                badgeBg = Color.FromArgb(14, 34, 48);
                badgeFg = Color.FromArgb(100, 220, 255);
                badgeBorder = Color.FromArgb(28, 72, 102);
            }
            else if (item.Category == "policies")
            {
                badgeBg = Color.FromArgb(40, 20, 32);
                badgeFg = Color.FromArgb(255, 130, 190);
                badgeBorder = Color.FromArgb(88, 40, 68);
            }
            else if (item.Category == "research")
            {
                badgeBg = Color.FromArgb(31, 20, 47);
                badgeFg = Color.FromArgb(176, 136, 255);
                badgeBorder = Color.FromArgb(66, 42, 99);
            }
            else if (item.Category == "services")
            {
                badgeBg = Color.FromArgb(16, 32, 24);
                badgeFg = Color.FromArgb(128, 224, 176);
                badgeBorder = Color.FromArgb(33, 67, 50);
            }

            // Badge with Short Code
            Label lblBadge = new Label
            {
                Text = item.Id,
                Font = new Font("Consolas", 11f, FontStyle.Bold),
                BackColor = badgeBg,
                ForeColor = badgeFg,
                TextAlign = ContentAlignment.MiddleCenter,
                Size = new Size(52, 38),
                Location = new Point(12, 16)
            };
            Color capturedBorder = badgeBorder;
            lblBadge.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(capturedBorder, 1))
                {
                    e.Graphics.DrawRectangle(p, 0, 0, lblBadge.Width - 1, lblBadge.Height - 1);
                }
            };

            // Tag Pill (Top Right, fixed bounds)
            bool hasOpts = CommandOptionsRegistry.HasOptions(item.Id);
            Label lblTag = new Label
            {
                Text = hasOpts ? (item.Tag + " \u25BE") : item.Tag,
                Font = new Font("Segoe UI", 7.5f, FontStyle.Bold),
                ForeColor = hasOpts ? Color.FromArgb(0, 212, 255) : Color.FromArgb(139, 152, 173),
                BackColor = hasOpts ? Color.FromArgb(18, 34, 52) : Color.FromArgb(24, 32, 48),
                TextAlign = ContentAlignment.MiddleCenter,
                Size = new Size(64, 20),
                Location = new Point(card.Width - 76, 14)
            };

            // Title (Top row: y=14..36, Width strictly bounded to prevent collision with lblTag)
            Label lblName = new Label
            {
                Text = item.Name,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
                ForeColor = Color.FromArgb(240, 246, 252),
                Location = new Point(74, 14),
                Size = new Size(card.Width - 152, 22),
                AutoSize = false,
                AutoEllipsis = true
            };

            // Description (Bottom row: starts at y=40, height 48, never overlaps lblName)
            Label lblDesc = new Label
            {
                Text = item.Description,
                Font = new Font("Segoe UI", 8.25f, FontStyle.Regular),
                ForeColor = Color.FromArgb(135, 148, 168),
                Location = new Point(74, 40),
                Size = new Size(card.Width - 86, 48),
                AutoSize = false,
                AutoEllipsis = true
            };

            card.Controls.Add(lblBadge);
            card.Controls.Add(lblName);
            card.Controls.Add(lblTag);
            card.Controls.Add(lblDesc);

            bool isCardHovered = false;
            card.Paint += delegate(object s, PaintEventArgs e)
            {
                Color bColor = isCardHovered ? Color.FromArgb(0, 255, 163) : Color.FromArgb(28, 38, 56);
                using (Pen p = new Pen(bColor, 1))
                {
                    e.Graphics.DrawRectangle(p, 0, 0, card.Width - 1, card.Height - 1);
                }
                if (isCardHovered)
                {
                    using (Brush b = new SolidBrush(Color.FromArgb(0, 255, 163)))
                    {
                        e.Graphics.FillRectangle(b, 0, 0, 3, card.Height);
                    }
                }
            };

            // Universal hover updater checking exact client bounds
            // Guarantees highlight turns OFF immediately whenever cursor moves outside the card
            Action updateHoverState = delegate
            {
                Point mousePos = card.PointToClient(Control.MousePosition);
                bool inside = card.ClientRectangle.Contains(mousePos);
                if (inside != isCardHovered)
                {
                    isCardHovered = inside;
                    card.BackColor = inside ? Color.FromArgb(20, 28, 44) : Color.FromArgb(14, 18, 28);
                    lblName.ForeColor = inside ? Color.FromArgb(0, 255, 163) : Color.FromArgb(240, 246, 252);
                    lblDesc.ForeColor = inside ? Color.FromArgb(205, 218, 238) : Color.FromArgb(135, 148, 168);
                    card.Invalidate();
                }
            };

            card.MouseEnter += delegate { updateHoverState(); };
            card.MouseLeave += delegate { updateHoverState(); };
            lblBadge.MouseEnter += delegate { updateHoverState(); };
            lblBadge.MouseLeave += delegate { updateHoverState(); };
            lblName.MouseEnter += delegate { updateHoverState(); };
            lblName.MouseLeave += delegate { updateHoverState(); };
            lblDesc.MouseEnter += delegate { updateHoverState(); };
            lblDesc.MouseLeave += delegate { updateHoverState(); };
            lblTag.MouseEnter += delegate { updateHoverState(); };
            lblTag.MouseLeave += delegate { updateHoverState(); };

            CommandItem captured = item;
            EventHandler onClick = delegate { LaunchCommand(captured); };
            card.Click += onClick;
            lblBadge.Click += onClick;
            lblName.Click += onClick;
            lblDesc.Click += onClick;
            lblTag.Click += onClick;

            return card;
        }

        private void LaunchCommand(CommandItem item)
        {
            if (item.Id.Equals("WU", StringComparison.OrdinalIgnoreCase) && IsPortListening(8000))
            {
                AppendLog("    [WebUI] Server is already active on http://127.0.0.1:8000. Opening browser...\n", Color.FromArgb(0, 255, 163));
                Loc.OpenBrowser("http://127.0.0.1:8000");
                return;
            }

            LaunchSpec spec = new LaunchSpec(item.Command, item.Env);
            if (CommandOptionsRegistry.HasOptions(item.Id))
            {
                List<CommandOption> opts = CommandOptionsRegistry.GetOptions(item.Id);
                using (OptionsDialog dlg = new OptionsDialog(item, opts, this.rootDir))
                {
                    if (dlg.ShowDialog(this) != DialogResult.OK || dlg.ResultSpec == null)
                    {
                        return;
                    }
                    spec = dlg.ResultSpec;
                }
            }

            if (currentProc != null && !currentProc.HasExited)
            {
                DialogResult dr = MessageBox.Show(
                    Loc.ProcessBusyPrompt(lblProcStatus.Text),
                    Loc.ProcessBusyTitle, MessageBoxButtons.YesNo, MessageBoxIcon.Question);

                if (dr == DialogResult.Yes)
                {
                    StopCurrentProcess();
                }
                else
                {
                    return;
                }
            }

            string pyPath = CommandRegistry.ResolvePython(spec.Env);
            AppendLog(Loc.StatusStart(item.Name, spec.Arguments, pyPath), Color.FromArgb(0, 255, 163));
            if (spec.EnvVars.Count > 0)
            {
                foreach (KeyValuePair<string, string> kv in spec.EnvVars)
                {
                    AppendLog(string.Format("    ENV: {0}={1}\n", kv.Key, kv.Value), Color.FromArgb(0, 212, 255));
                }
            }

            lblProcStatus.Text = Loc.StatusRunning(item.Id, item.Name);
            lblProcStatus.ForeColor = Color.FromArgb(0, 255, 163);
            btnStop.Enabled = true;
            btnStop.BackColor = Color.FromArgb(170, 35, 40);
            btnStop.FlatAppearance.BorderColor = Color.FromArgb(210, 45, 50);
            btnStop.ForeColor = Color.White;

            if (item.Id.Equals("WU", StringComparison.OrdinalIgnoreCase))
            {
                AppendLog(Loc.WebUiAutoPrompt, Color.FromArgb(0, 212, 255));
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

            try
            {
                currentLineStart = txtLog.TextLength;
                currentColor = Color.FromArgb(205, 215, 228);

                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = pyPath,
                    Arguments = spec.Arguments,
                    WorkingDirectory = this.rootDir,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true,
                    StandardOutputEncoding = Encoding.UTF8,
                    StandardErrorEncoding = Encoding.UTF8
                };

                psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
                psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                foreach (KeyValuePair<string, string> kv in spec.EnvVars)
                {
                    psi.EnvironmentVariables[kv.Key] = kv.Value;
                }

                currentProc = new Process { StartInfo = psi };
                currentProc.EnableRaisingEvents = true;

                currentProc.Exited += delegate
                {
                    this.BeginInvoke(new Action(delegate
                    {
                        currentLineStart = txtLog.TextLength;
                        AppendLog("\n" + Loc.StatusFinished(item.Name, currentProc != null ? currentProc.ExitCode : 0), Color.FromArgb(0, 212, 255));
                        lblProcStatus.Text = Loc.StatusIdle;
                        lblProcStatus.ForeColor = Color.FromArgb(122, 138, 160);
                        btnStop.Enabled = false;
                        btnStop.BackColor = Color.FromArgb(60, 25, 30);
                        btnStop.FlatAppearance.BorderColor = Color.FromArgb(80, 35, 40);
                        btnStop.ForeColor = Color.FromArgb(180, 190, 205);
                    }));
                };

                currentProc.Start();

                Thread outThread = new Thread(new ThreadStart(delegate
                {
                    try
                    {
                        using (StreamReader reader = currentProc.StandardOutput)
                        {
                            char[] buf = new char[512];
                            int n;
                            while ((n = reader.Read(buf, 0, buf.Length)) > 0)
                            {
                                string text = new string(buf, 0, n);
                                if (!this.IsDisposed && this.IsHandleCreated)
                                {
                                    this.BeginInvoke(new Action(delegate { AppendStreamingChunk(text, false); }));
                                }
                            }
                        }
                    }
                    catch { }
                }));
                outThread.IsBackground = true;
                outThread.Name = "AtratusStdOutStream";
                outThread.Start();

                Thread errThread = new Thread(new ThreadStart(delegate
                {
                    try
                    {
                        using (StreamReader reader = currentProc.StandardError)
                        {
                            char[] buf = new char[512];
                            int n;
                            while ((n = reader.Read(buf, 0, buf.Length)) > 0)
                            {
                                string text = new string(buf, 0, n);
                                if (!this.IsDisposed && this.IsHandleCreated)
                                {
                                    this.BeginInvoke(new Action(delegate { AppendStreamingChunk(text, true); }));
                                }
                            }
                        }
                    }
                    catch { }
                }));
                errThread.IsBackground = true;
                errThread.Name = "AtratusStdErrStream";
                errThread.Start();
            }
            catch (Exception ex)
            {
                string errPrefix = Loc.CurrentLanguage == AppLanguage.RU ? "[ОШИБКА] Не удалось запустить процесс: " : "[ERROR] Failed to start process: ";
                AppendLog(errPrefix + ex.Message + "\n", Color.FromArgb(255, 75, 101));
                lblProcStatus.Text = Loc.CurrentLanguage == AppLanguage.RU ? "Статус: Ошибка запуска" : "Status: Launch Error";
                lblProcStatus.ForeColor = Color.FromArgb(255, 75, 101);
                btnStop.Enabled = false;
                btnStop.BackColor = Color.FromArgb(60, 25, 30);
                btnStop.FlatAppearance.BorderColor = Color.FromArgb(80, 35, 40);
                btnStop.ForeColor = Color.FromArgb(180, 190, 205);
            }
        }

        private void StopCurrentProcess()
        {
            if (currentProc != null && !currentProc.HasExited)
            {
                try
                {
                    string stopMsg = Loc.CurrentLanguage == AppLanguage.RU ? "\n[СТОП] Принудительная остановка процесса...\n" : "\n[STOP] Terminating active process...\n";
                    AppendLog(stopMsg, Color.FromArgb(255, 75, 101));
                    currentProc.Kill();
                    currentProc.WaitForExit(1000);
                }
                catch { }
                finally
                {
                    currentProc = null;
                    lblProcStatus.Text = Loc.StatusIdle;
                    lblProcStatus.ForeColor = Color.FromArgb(122, 138, 160);
                    btnStop.Enabled = false;
                    btnStop.BackColor = Color.FromArgb(60, 25, 30);
                    btnStop.FlatAppearance.BorderColor = Color.FromArgb(80, 35, 40);
                    btnStop.ForeColor = Color.FromArgb(180, 190, 205);
                }
            }
        }

        private void AppendLog(string text, Color col)
        {
            if (string.IsNullOrEmpty(text)) return;
            text = text.Replace("\a", "").Replace("\x07", "");
            txtLog.SelectionStart = txtLog.TextLength;
            txtLog.SelectionLength = 0;
            txtLog.SelectionColor = col;
            txtLog.AppendText(text);
            currentLineStart = txtLog.TextLength;
            txtLog.ScrollToCaret();
        }

        private void AppendStreamingChunk(string text, bool isStderr)
        {
            if (string.IsNullOrEmpty(text) || this.IsDisposed || !this.IsHandleCreated) return;

            text = text.Replace("\a", "").Replace("\x07", "");
            if (text.Length == 0) return;

            int i = 0;
            while (i < text.Length)
            {
                if (text[i] == '\r')
                {
                    if (i + 1 < text.Length && text[i + 1] == '\n')
                    {
                        AppendTextInternal("\n", currentColor);
                        currentLineStart = txtLog.TextLength;
                        i += 2;
                        continue;
                    }
                    if (txtLog.TextLength > currentLineStart)
                    {
                        txtLog.Select(currentLineStart, txtLog.TextLength - currentLineStart);
                        txtLog.SelectedText = "";
                    }
                    i++;
                    continue;
                }
                if (text[i] == '\n')
                {
                    AppendTextInternal("\n", currentColor);
                    currentLineStart = txtLog.TextLength;
                    i++;
                    continue;
                }

                int nextCr = text.IndexOfAny(new char[] { '\r', '\n' }, i);
                int segLen = (nextCr >= 0) ? (nextCr - i) : (text.Length - i);
                string segment = text.Substring(i, segLen);
                i += segLen;

                RenderSegmentWithAnsi(segment, isStderr);
            }

            if (txtLog.TextLength > 300000)
            {
                txtLog.Select(0, 100000);
                txtLog.SelectedText = "";
                currentLineStart = Math.Max(0, currentLineStart - 100000);
            }

            txtLog.SelectionStart = txtLog.TextLength;
            txtLog.SelectionLength = 0;
            txtLog.ScrollToCaret();
        }

        private void RenderSegmentWithAnsi(string segment, bool isStderr)
        {
            System.Text.RegularExpressions.MatchCollection matches = AnsiRegex.Matches(segment);
            if (matches.Count == 0)
            {
                Color col = PickColorForLog(segment, isStderr);
                AppendTextInternal(segment, col);
                return;
            }

            int lastIdx = 0;
            foreach (System.Text.RegularExpressions.Match m in matches)
            {
                if (m.Index > lastIdx)
                {
                    string plain = segment.Substring(lastIdx, m.Index - lastIdx);
                    AppendTextInternal(plain, currentColor);
                }

                string code = m.Groups[1].Value;
                string command = m.Groups[2].Value;

                if (command == "m")
                {
                    ApplyAnsiColor(code, isStderr);
                }
                else if (command == "K")
                {
                    if (txtLog.TextLength > currentLineStart)
                    {
                        txtLog.Select(currentLineStart, txtLog.TextLength - currentLineStart);
                        txtLog.SelectedText = "";
                    }
                }

                lastIdx = m.Index + m.Length;
            }

            if (lastIdx < segment.Length)
            {
                string remaining = segment.Substring(lastIdx);
                AppendTextInternal(remaining, currentColor);
            }
        }

        private void ApplyAnsiColor(string code, bool isStderr)
        {
            if (string.IsNullOrEmpty(code) || code == "0")
            {
                currentColor = Color.FromArgb(205, 215, 228);
                return;
            }

            string[] parts = code.Split(';');
            foreach (string p in parts)
            {
                int val;
                if (int.TryParse(p, out val))
                {
                    switch (val)
                    {
                        case 0:
                            currentColor = Color.FromArgb(205, 215, 228);
                            break;
                        case 31:
                        case 91:
                            currentColor = Color.FromArgb(255, 75, 101);
                            break;
                        case 32:
                        case 92:
                            currentColor = Color.FromArgb(0, 255, 163);
                            break;
                        case 33:
                        case 93:
                            currentColor = Color.FromArgb(227, 162, 58);
                            break;
                        case 34:
                        case 94:
                            currentColor = Color.FromArgb(56, 139, 253);
                            break;
                        case 35:
                        case 95:
                            currentColor = Color.FromArgb(218, 112, 214);
                            break;
                        case 36:
                        case 96:
                            currentColor = Color.FromArgb(0, 212, 255);
                            break;
                        case 37:
                        case 97:
                            currentColor = Color.FromArgb(240, 246, 252);
                            break;
                        case 90:
                            currentColor = Color.FromArgb(122, 138, 160);
                            break;
                    }
                }
            }
        }

        private Color PickColorForLog(string segment, bool isStderr)
        {
            string trimmed = segment.TrimStart();
            if (trimmed.StartsWith("INFO:", StringComparison.OrdinalIgnoreCase))
                return Color.FromArgb(0, 255, 163);
            if (trimmed.StartsWith("WARNING:", StringComparison.OrdinalIgnoreCase))
                return Color.FromArgb(227, 162, 58);
            if (trimmed.StartsWith("ERROR:", StringComparison.OrdinalIgnoreCase) || trimmed.StartsWith("CRITICAL:", StringComparison.OrdinalIgnoreCase) || trimmed.StartsWith("Traceback", StringComparison.OrdinalIgnoreCase))
                return Color.FromArgb(255, 75, 101);
            if (segment.Contains(" 200 OK") || segment.Contains(" 304 Not Modified"))
                return Color.FromArgb(0, 255, 163);
            if (segment.Contains(" 404 Not Found") || segment.Contains(" 400 Bad Request"))
                return Color.FromArgb(227, 162, 58);
            if (segment.Contains(" 500 Internal Server Error"))
                return Color.FromArgb(255, 75, 101);
            if (segment.Contains("http://") || segment.Contains("https://"))
                return Color.FromArgb(0, 212, 255);

            return Color.FromArgb(205, 215, 228);
        }

        private void AppendTextInternal(string text, Color col)
        {
            if (string.IsNullOrEmpty(text)) return;
            text = text.Replace("\a", "").Replace("\x07", "");
            txtLog.SelectionStart = txtLog.TextLength;
            txtLog.SelectionLength = 0;
            txtLog.SelectionColor = col;
            txtLog.AppendText(text);
        }

        private void AppendWelcomeLog()
        {
            AppendLog("===========================================================================\n", Color.FromArgb(0, 255, 163));
            AppendLog(" ATRATUS QUANTUM CONTROL HUB // EXECUTIVE SUITE v2.4\n", Color.FromArgb(0, 255, 163));
            AppendLog(" UNIVERSAL QUANTITATIVE SYSTEM & REINFORCEMENT LEARNING ENGINES\n", Color.FromArgb(0, 212, 255));
            AppendLog("===========================================================================\n", Color.FromArgb(0, 255, 163));
            AppendLog("• Select an operation from the sidebar or filter commands with the search bar.\n", Color.FromArgb(205, 215, 228));
            AppendLog("• To launch the realtime web interface, click [WU] Web UI or the green button.\n", Color.FromArgb(205, 215, 228));
            AppendLog("• For model training, explore 'RL & Training' -> [RL] or [5C].\n", Color.FromArgb(205, 215, 228));
            AppendLog("• Toggle language (EN/RU) anytime using the 'Lang' button above.\n", Color.FromArgb(0, 212, 255));
            AppendLog("---------------------------------------------------------------------------\n\n", Color.FromArgb(32, 44, 66));
        }

        private void SetupTimer()
        {
            statusTimer = new System.Windows.Forms.Timer();
            statusTimer.Interval = 2500;
            statusTimer.Tick += delegate { CheckWebUIStatus(); };
            statusTimer.Start();
            CheckWebUIStatus();
        }

        private void TriggerWebUiAction()
        {
            if (IsPortListening(8000))
            {
                Loc.OpenBrowser("http://127.0.0.1:8000");
                AppendLog("    [Browser] Opening http://127.0.0.1:8000 in your browser...\n", Color.FromArgb(0, 212, 255));
            }
            else
            {
                CommandItem wu = CommandRegistry.Find("WU");
                if (wu != null)
                {
                    LaunchCommand(wu);
                }
                else
                {
                    Loc.OpenBrowser("http://127.0.0.1:8000");
                }
            }
        }

        private bool IsPortListening(int port)
        {
            try
            {
                using (TcpClient tcp = new TcpClient())
                {
                    IAsyncResult ar = tcp.BeginConnect("127.0.0.1", port, null, null);
                    bool success = ar.AsyncWaitHandle.WaitOne(300);
                    if (success && tcp.Connected)
                    {
                        tcp.EndConnect(ar);
                        return true;
                    }
                }
            }
            catch { }
            return false;
        }

        private void CheckWebUIStatus()
        {
            bool isUp = IsPortListening(8000);

            if (isUp)
            {
                lblWebStatus.Text = Loc.WebUiOnline;
                lblWebStatus.ForeColor = Color.FromArgb(0, 255, 163);
                btnOpenBrowser.Text = Loc.CurrentLanguage == AppLanguage.RU ? "ОТКРЫТЬ WEB UI" : "OPEN WEB UI";
                btnOpenBrowser.BackColor = Color.FromArgb(16, 75, 48);
                btnOpenBrowser.ForeColor = Color.FromArgb(0, 255, 163);
                btnOpenBrowser.FlatAppearance.BorderColor = Color.FromArgb(0, 255, 163);
                btnOpenBrowser.FlatAppearance.BorderSize = 1;
            }
            else
            {
                lblWebStatus.Text = Loc.WebUiOffline;
                lblWebStatus.ForeColor = Color.FromArgb(122, 138, 160);
                btnOpenBrowser.Text = Loc.CurrentLanguage == AppLanguage.RU ? "ЗАПУСТИТЬ WEB UI" : "LAUNCH WEB UI";
                btnOpenBrowser.BackColor = Color.FromArgb(20, 28, 40);
                btnOpenBrowser.ForeColor = Color.FromArgb(160, 175, 195);
                btnOpenBrowser.FlatAppearance.BorderColor = Color.FromArgb(36, 48, 70);
                btnOpenBrowser.FlatAppearance.BorderSize = 1;
            }
        }
    }
}
