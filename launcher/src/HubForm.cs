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
        private Panel categorySidebar;
        private FlowLayoutPanel categoryListPanel;
        private Panel middlePanel;
        private FlowLayoutPanel cardsContainer;
        private Panel rightTerminalPanel;
        private TextBox txtSearch;
        private Label lblTitle;
        private Label lblSubtitle;
        private Label lblCatHeader;
        private Label lblWebStatus;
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
            this.Text = "ATRATUS CONTROL HUB - Universal Quantitative Platform";
            this.Size = new Size(1380, 880);
            this.MinimumSize = new Size(1150, 720);
            this.StartPosition = FormStartPosition.CenterScreen;
            this.BackColor = Color.FromArgb(13, 17, 23);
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
            // 1. TOP HEADER PANEL (Dock Top, Height 84px)
            // =========================================================================
            topPanel = new Panel
            {
                Dock = DockStyle.Top,
                Height = 84,
                BackColor = Color.FromArgb(22, 27, 34),
                Padding = new Padding(20, 10, 20, 10)
            };

            // Left brand titles
            lblTitle = new Label
            {
                Text = Loc.AppTitle,
                Font = new Font("Segoe UI", 16f, FontStyle.Bold),
                ForeColor = Color.FromArgb(46, 224, 166),
                AutoSize = true,
                Location = new Point(18, 14)
            };

            lblSubtitle = new Label
            {
                Text = Loc.AppSubtitle,
                Font = new Font("Segoe UI", 9f, FontStyle.Regular),
                ForeColor = Color.FromArgb(139, 148, 158),
                AutoSize = true,
                Location = new Point(20, 48)
            };

            topPanel.Controls.Add(lblTitle);
            topPanel.Controls.Add(lblSubtitle);

            // Right controls container
            Panel topRightPanel = new Panel
            {
                Dock = DockStyle.Right,
                Width = 560,
                BackColor = Color.FromArgb(22, 27, 34)
            };

            lblWebStatus = new Label
            {
                Text = Loc.WebUiChecking,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
                ForeColor = Color.FromArgb(210, 153, 34),
                AutoSize = true,
                Location = new Point(10, 28)
            };

            btnLang = new Button
            {
                Text = Loc.LangToggleBtn,
                Font = new Font("Segoe UI", 9f, FontStyle.Bold),
                BackColor = Color.FromArgb(33, 38, 45),
                ForeColor = Color.FromArgb(88, 166, 255),
                FlatStyle = FlatStyle.Flat,
                Size = new Size(110, 38),
                Location = new Point(205, 20),
                Cursor = Cursors.Hand
            };
            btnLang.FlatAppearance.BorderSize = 1;
            btnLang.FlatAppearance.BorderColor = Color.FromArgb(48, 54, 61);
            btnLang.Click += delegate
            {
                Loc.ToggleLanguage();
                RefreshUiLanguage();
            };

            btnOpenBrowser = new Button
            {
                Text = Loc.OpenBrowserBtn,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
                BackColor = Color.FromArgb(35, 134, 54),
                ForeColor = Color.White,
                FlatStyle = FlatStyle.Flat,
                Size = new Size(225, 38),
                Location = new Point(325, 20),
                Cursor = Cursors.Hand
            };
            btnOpenBrowser.FlatAppearance.BorderSize = 0;
            btnOpenBrowser.Click += delegate
            {
                TriggerWebUiAction();
            };

            topRightPanel.Controls.Add(lblWebStatus);
            topRightPanel.Controls.Add(btnLang);
            topRightPanel.Controls.Add(btnOpenBrowser);
            topPanel.Controls.Add(topRightPanel);

            // =========================================================================
            // 2. CATEGORY SIDEBAR (Dock Left, Width 230px)
            // =========================================================================
            categorySidebar = new Panel
            {
                Dock = DockStyle.Left,
                Width = 230,
                BackColor = Color.FromArgb(13, 17, 23),
                Padding = new Padding(10, 10, 10, 10)
            };

            lblCatHeader = new Label
            {
                Text = Loc.SectionHeader,
                Font = new Font("Segoe UI", 8.5f, FontStyle.Bold),
                ForeColor = Color.FromArgb(88, 166, 255),
                Dock = DockStyle.Top,
                Height = 32,
                TextAlign = ContentAlignment.MiddleLeft
            };

            categoryListPanel = new FlowLayoutPanel
            {
                Dock = DockStyle.Fill,
                FlowDirection = FlowDirection.TopDown,
                WrapContents = false,
                AutoScroll = true,
                BackColor = Color.FromArgb(13, 17, 23),
                Padding = new Padding(0, 4, 0, 4)
            };

            // Order: Fill added FIRST, Top added SECOND so Top docks cleanly above Fill
            categorySidebar.Controls.Add(categoryListPanel);
            categorySidebar.Controls.Add(lblCatHeader);

            BuildCategorySidebar();

            // =========================================================================
            // 3. MIDDLE PANEL: COMMAND CARDS (Dock Left, Width 490px)
            // =========================================================================
            middlePanel = new Panel
            {
                Dock = DockStyle.Left,
                Width = 490,
                BackColor = Color.FromArgb(18, 22, 28),
                Padding = new Padding(12)
            };

            Panel searchPanel = new Panel
            {
                Dock = DockStyle.Top,
                Height = 50,
                Padding = new Padding(2, 2, 2, 8)
            };

            txtSearch = new TextBox
            {
                Dock = DockStyle.Fill,
                BackColor = Color.FromArgb(28, 33, 40),
                ForeColor = Color.FromArgb(240, 246, 252),
                Font = new Font("Segoe UI", 11f, FontStyle.Regular),
                BorderStyle = BorderStyle.FixedSingle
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
            searchPanel.Controls.Add(txtSearch);

            cardsContainer = new FlowLayoutPanel
            {
                Dock = DockStyle.Fill,
                FlowDirection = FlowDirection.TopDown,
                WrapContents = false,
                AutoScroll = true,
                BackColor = Color.FromArgb(18, 22, 28),
                Padding = new Padding(2, 6, 4, 12)
            };

            // Order: Fill added FIRST, Top added SECOND so Search docks cleanly above Cards
            middlePanel.Controls.Add(cardsContainer);
            middlePanel.Controls.Add(searchPanel);

            // =========================================================================
            // 4. RIGHT PANEL: LIVE EXECUTION TERMINAL (Dock Fill)
            // =========================================================================
            rightTerminalPanel = new Panel
            {
                Dock = DockStyle.Fill,
                BackColor = Color.FromArgb(9, 13, 19),
                Padding = new Padding(12)
            };

            Panel terminalToolbar = new Panel
            {
                Dock = DockStyle.Top,
                Height = 46,
                BackColor = Color.FromArgb(18, 22, 28),
                Padding = new Padding(10, 6, 10, 6)
            };

            lblProcStatus = new Label
            {
                Text = Loc.StatusIdle,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
                ForeColor = Color.FromArgb(139, 148, 158),
                AutoSize = true,
                Location = new Point(10, 12)
            };

            btnStop = new Button
            {
                Text = Loc.BtnStop,
                Font = new Font("Segoe UI", 9f, FontStyle.Bold),
                BackColor = Color.FromArgb(218, 54, 51),
                ForeColor = Color.White,
                FlatStyle = FlatStyle.Flat,
                Size = new Size(120, 30),
                Anchor = AnchorStyles.Top | AnchorStyles.Right,
                Location = new Point(terminalToolbar.Width - 375, 7),
                Cursor = Cursors.Hand,
                Enabled = false
            };
            btnStop.FlatAppearance.BorderSize = 0;
            btnStop.Click += delegate { StopCurrentProcess(); };

            btnCopy = new Button
            {
                Text = Loc.BtnCopy,
                Font = new Font("Segoe UI", 9f, FontStyle.Regular),
                BackColor = Color.FromArgb(33, 38, 45),
                ForeColor = Color.FromArgb(240, 246, 252),
                FlatStyle = FlatStyle.Flat,
                Size = new Size(115, 30),
                Anchor = AnchorStyles.Top | AnchorStyles.Right,
                Location = new Point(terminalToolbar.Width - 245, 7),
                Cursor = Cursors.Hand
            };
            btnCopy.FlatAppearance.BorderSize = 1;
            btnCopy.FlatAppearance.BorderColor = Color.FromArgb(48, 54, 61);
            btnCopy.Click += delegate
            {
                if (!string.IsNullOrEmpty(txtLog.Text))
                {
                    Clipboard.SetText(txtLog.Text);
                    string msg = Loc.CurrentLanguage == AppLanguage.RU ? "Лог скопирован в буфер обмена!" : "Terminal log copied to clipboard!";
                    MessageBox.Show(msg, "ATRATUS", MessageBoxButtons.OK, MessageBoxIcon.Information);
                }
            };

            btnClear = new Button
            {
                Text = Loc.BtnClear,
                Font = new Font("Segoe UI", 9f, FontStyle.Regular),
                BackColor = Color.FromArgb(33, 38, 45),
                ForeColor = Color.FromArgb(240, 246, 252),
                FlatStyle = FlatStyle.Flat,
                Size = new Size(105, 30),
                Anchor = AnchorStyles.Top | AnchorStyles.Right,
                Location = new Point(terminalToolbar.Width - 120, 7),
                Cursor = Cursors.Hand
            };
            btnClear.FlatAppearance.BorderSize = 1;
            btnClear.FlatAppearance.BorderColor = Color.FromArgb(48, 54, 61);
            btnClear.Click += delegate { txtLog.Clear(); };

            terminalToolbar.Controls.Add(lblProcStatus);
            terminalToolbar.Controls.Add(btnStop);
            terminalToolbar.Controls.Add(btnCopy);
            terminalToolbar.Controls.Add(btnClear);

            txtLog = new RichTextBox
            {
                Dock = DockStyle.Fill,
                BackColor = Color.FromArgb(9, 13, 19),
                ForeColor = Color.FromArgb(240, 246, 252),
                Font = new Font("Consolas", 10f, FontStyle.Regular),
                BorderStyle = BorderStyle.None,
                ReadOnly = true,
                DetectUrls = true
            };

            // Order: Fill added FIRST, Top added SECOND so Toolbar docks cleanly above Log
            rightTerminalPanel.Controls.Add(txtLog);
            rightTerminalPanel.Controls.Add(terminalToolbar);

            // =========================================================================
            // 5. BOTTOM STATUS STRIP
            // =========================================================================
            statusStrip = new StatusStrip
            {
                BackColor = Color.FromArgb(22, 27, 34),
                ForeColor = Color.FromArgb(139, 148, 158)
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
            lblTitle.Text = Loc.AppTitle;
            lblSubtitle.Text = Loc.AppSubtitle;
            lblCatHeader.Text = Loc.SectionHeader;
            btnOpenBrowser.Text = Loc.OpenBrowserBtn;
            btnLang.Text = Loc.LangToggleBtn;
            btnStop.Text = Loc.BtnStop;
            btnCopy.Text = Loc.BtnCopy;
            btnClear.Text = Loc.BtnClear;
            lblFooterStatus.Text = Loc.ReadyStatus(this.rootDir);

            if (currentProc == null || currentProc.HasExited)
            {
                lblProcStatus.Text = Loc.StatusIdle;
            }

            BuildCategorySidebar();
            RenderCards(activeCategory, txtSearch.Text.Trim());
        }

        private void BuildCategorySidebar()
        {
            categoryListPanel.SuspendLayout();
            categoryListPanel.Controls.Clear();
            categoryButtons.Clear();

            string[][] cats = (Loc.CurrentLanguage == AppLanguage.RU)
                ? new string[][]
                {
                    new string[] { "daily", "⚡ Главные операции" },
                    new string[] { "rl", "🧠 RL и Обучение" },
                    new string[] { "signals", "📊 Сигналы и Бэктест" },
                    new string[] { "analytics", "📈 Аналитика и Рынки" },
                    new string[] { "research", "🔬 Исследования (Lab)" },
                    new string[] { "policies", "⚙️ Политики торговли" },
                    new string[] { "services", "🛠️ Сервисы и База" },
                    new string[] { "all", "★ Все команды (Все)" }
                }
                : new string[][]
                {
                    new string[] { "daily", "⚡ Daily Operations" },
                    new string[] { "rl", "🧠 RL & Training" },
                    new string[] { "signals", "📊 Signals & Backtest" },
                    new string[] { "analytics", "📈 Market Analytics" },
                    new string[] { "research", "🔬 Research & Lab" },
                    new string[] { "policies", "⚙️ Trading Policies" },
                    new string[] { "services", "🛠️ Services & DB" },
                    new string[] { "all", "★ All Commands (All)" }
                };

            foreach (string[] cat in cats)
            {
                string catId = cat[0];
                string catTitle = cat[1];

                Button catBtn = new Button
                {
                    Text = "  " + catTitle,
                    Size = new Size(205, 42),
                    Margin = new Padding(0, 0, 0, 5),
                    FlatStyle = FlatStyle.Flat,
                    BackColor = (catId == activeCategory) ? Color.FromArgb(33, 38, 45) : Color.FromArgb(13, 17, 23),
                    ForeColor = (catId == activeCategory) ? Color.FromArgb(46, 224, 166) : Color.FromArgb(201, 209, 217),
                    Font = (catId == activeCategory) ? new Font("Segoe UI", 9.5f, FontStyle.Bold) : new Font("Segoe UI", 9.5f, FontStyle.Regular),
                    TextAlign = ContentAlignment.MiddleLeft,
                    Cursor = Cursors.Hand,
                    Tag = catId
                };
                catBtn.FlatAppearance.BorderSize = 0;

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
                    b.BackColor = Color.FromArgb(33, 38, 45);
                    b.ForeColor = Color.FromArgb(46, 224, 166);
                    b.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);
                }
                else
                {
                    b.BackColor = Color.FromArgb(13, 17, 23);
                    b.ForeColor = Color.FromArgb(201, 209, 217);
                    b.Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);
                }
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
                Size = new Size(454, 92),
                Margin = new Padding(0, 0, 0, 8),
                BackColor = Color.FromArgb(22, 27, 34),
                Cursor = Cursors.Hand,
                Padding = new Padding(10)
            };

            Color badgeBg = Color.FromArgb(33, 38, 45);
            Color badgeFg = Color.FromArgb(88, 166, 255);

            if (item.Category == "daily") { badgeBg = Color.FromArgb(14, 44, 30); badgeFg = Color.FromArgb(46, 224, 166); }
            else if (item.Category == "rl") { badgeBg = Color.FromArgb(40, 20, 60); badgeFg = Color.FromArgb(210, 150, 255); }
            else if (item.Category == "signals") { badgeBg = Color.FromArgb(15, 35, 60); badgeFg = Color.FromArgb(100, 190, 255); }
            else if (item.Category == "analytics") { badgeBg = Color.FromArgb(50, 35, 10); badgeFg = Color.FromArgb(240, 180, 50); }
            else if (item.Category == "research") { badgeBg = Color.FromArgb(40, 30, 55); badgeFg = Color.FromArgb(190, 140, 255); }
            else if (item.Category == "services") { badgeBg = Color.FromArgb(25, 30, 35); badgeFg = Color.FromArgb(140, 210, 170); }

            // Badge with Short Code
            Label lblBadge = new Label
            {
                Text = item.Id,
                Font = new Font("Consolas", 10.5f, FontStyle.Bold),
                BackColor = badgeBg,
                ForeColor = badgeFg,
                TextAlign = ContentAlignment.MiddleCenter,
                Size = new Size(52, 34),
                Location = new Point(10, 12)
            };

            // Tag Pill (Top Right)
            Label lblTag = new Label
            {
                Text = item.Tag,
                Font = new Font("Segoe UI", 7.5f, FontStyle.Bold),
                ForeColor = Color.FromArgb(139, 148, 158),
                BackColor = Color.FromArgb(30, 36, 44),
                TextAlign = ContentAlignment.MiddleCenter,
                Size = new Size(54, 20),
                Location = new Point(card.Width - 64, 10)
            };

            // Title (Top row: Height 22, AutoEllipsis ensures single-line fit with zero wrapping into description)
            Label lblName = new Label
            {
                Text = item.Name,
                Font = new Font("Segoe UI", 10f, FontStyle.Bold),
                ForeColor = Color.FromArgb(240, 246, 252),
                Location = new Point(70, 10),
                Size = new Size(card.Width - 140, 22),
                AutoEllipsis = true
            };

            // Description (Bottom row: starts at y=38, giving clean 6px margin below title)
            Label lblDesc = new Label
            {
                Text = item.Description,
                Font = new Font("Segoe UI", 8.5f, FontStyle.Regular),
                ForeColor = Color.FromArgb(139, 148, 158),
                Location = new Point(70, 38),
                Size = new Size(card.Width - 84, 46),
                AutoEllipsis = true
            };

            card.Controls.Add(lblBadge);
            card.Controls.Add(lblName);
            card.Controls.Add(lblTag);
            card.Controls.Add(lblDesc);

            Action setHover = delegate
            {
                card.BackColor = Color.FromArgb(33, 38, 45);
                lblName.ForeColor = Color.FromArgb(46, 224, 166);
            };
            Action setLeave = delegate
            {
                card.BackColor = Color.FromArgb(22, 27, 34);
                lblName.ForeColor = Color.FromArgb(240, 246, 252);
            };

            card.MouseEnter += delegate { setHover(); };
            card.MouseLeave += delegate { setLeave(); };
            lblBadge.MouseEnter += delegate { setHover(); };
            lblName.MouseEnter += delegate { setHover(); };
            lblDesc.MouseEnter += delegate { setHover(); };
            lblTag.MouseEnter += delegate { setHover(); };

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

            string pyPath = CommandRegistry.ResolvePython(item.Env);
            AppendLog(Loc.StatusStart(item.Name, item.Command, pyPath), Color.FromArgb(46, 224, 166));

            lblProcStatus.Text = Loc.StatusRunning(item.Id, item.Name);
            lblProcStatus.ForeColor = Color.FromArgb(46, 224, 166);
            btnStop.Enabled = true;

            if (item.Id.Equals("WU", StringComparison.OrdinalIgnoreCase))
            {
                AppendLog(Loc.WebUiAutoPrompt, Color.FromArgb(88, 166, 255));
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
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = pyPath,
                    Arguments = item.Command,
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

                currentProc = new Process { StartInfo = psi };
                currentProc.EnableRaisingEvents = true;

                currentProc.OutputDataReceived += delegate(object s, DataReceivedEventArgs e)
                {
                    if (e.Data != null)
                    {
                        this.BeginInvoke(new Action(delegate { AppendLog(e.Data + "\n", Color.FromArgb(240, 246, 252)); }));
                    }
                };

                currentProc.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e)
                {
                    if (e.Data != null)
                    {
                        this.BeginInvoke(new Action(delegate { AppendLog(e.Data + "\n", Color.FromArgb(210, 153, 34)); }));
                    }
                };

                currentProc.Exited += delegate
                {
                    this.BeginInvoke(new Action(delegate
                    {
                        AppendLog(Loc.StatusFinished(item.Name, currentProc != null ? currentProc.ExitCode : 0), Color.FromArgb(88, 166, 255));
                        lblProcStatus.Text = Loc.StatusIdle;
                        lblProcStatus.ForeColor = Color.FromArgb(139, 148, 158);
                        btnStop.Enabled = false;
                    }));
                };

                currentProc.Start();
                currentProc.BeginOutputReadLine();
                currentProc.BeginErrorReadLine();
            }
            catch (Exception ex)
            {
                string errPrefix = Loc.CurrentLanguage == AppLanguage.RU ? "[ОШИБКА] Не удалось запустить процесс: " : "[ERROR] Failed to start process: ";
                AppendLog(errPrefix + ex.Message + "\n", Color.FromArgb(248, 81, 73));
                lblProcStatus.Text = Loc.CurrentLanguage == AppLanguage.RU ? "● Статус: Ошибка запуска" : "● Status: Launch Error";
                lblProcStatus.ForeColor = Color.FromArgb(248, 81, 73);
                btnStop.Enabled = false;
            }
        }

        private void StopCurrentProcess()
        {
            if (currentProc != null && !currentProc.HasExited)
            {
                try
                {
                    string stopMsg = Loc.CurrentLanguage == AppLanguage.RU ? "\n[СТОП] Принудительная остановка процесса...\n" : "\n[STOP] Terminating active process...\n";
                    AppendLog(stopMsg, Color.FromArgb(248, 81, 73));
                    currentProc.Kill();
                    currentProc.WaitForExit(1000);
                }
                catch { }
                finally
                {
                    currentProc = null;
                    lblProcStatus.Text = Loc.StatusIdle;
                    lblProcStatus.ForeColor = Color.FromArgb(139, 148, 158);
                    btnStop.Enabled = false;
                }
            }
        }

        private void AppendLog(string text, Color col)
        {
            txtLog.SelectionStart = txtLog.TextLength;
            txtLog.SelectionLength = 0;
            txtLog.SelectionColor = col;
            txtLog.AppendText(text);
            txtLog.ScrollToCaret();
        }

        private void AppendWelcomeLog()
        {
            AppendLog("===========================================================================\n", Color.FromArgb(46, 224, 166));
            AppendLog(" ATRATUS QUANTUM CONTROL HUB // CONTROL DASHBOARD\n", Color.FromArgb(46, 224, 166));
            AppendLog("===========================================================================\n", Color.FromArgb(46, 224, 166));
            AppendLog("• Select an operation from the sidebar or use the search bar above.\n", Color.FromArgb(201, 209, 217));
            AppendLog("• To launch the web interface, click [WU] Web UI or the green button above.\n", Color.FromArgb(201, 209, 217));
            AppendLog("• For model training, explore '🧠 RL & Training' -> [RL] or [5C].\n", Color.FromArgb(201, 209, 217));
            AppendLog("• Toggle language (EN/RU) anytime using the '🌐 Lang: EN' button.\n", Color.FromArgb(88, 166, 255));
            AppendLog("---------------------------------------------------------------------------\n\n", Color.FromArgb(48, 54, 61));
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
                AppendLog("    [Browser] Opening http://127.0.0.1:8000 in your browser...\n", Color.FromArgb(88, 166, 255));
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
                lblWebStatus.ForeColor = Color.FromArgb(63, 185, 80);
                btnOpenBrowser.BackColor = Color.FromArgb(35, 134, 54);
            }
            else
            {
                lblWebStatus.Text = Loc.WebUiOffline;
                lblWebStatus.ForeColor = Color.FromArgb(139, 148, 158);
                btnOpenBrowser.BackColor = Color.FromArgb(40, 70, 50);
            }
        }
    }
}
