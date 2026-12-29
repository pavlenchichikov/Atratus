using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace Atratus.Launcher
{
    public class SmoothPanel : Panel
    {
        public SmoothPanel()
        {
            this.SetStyle(
                ControlStyles.AllPaintingInWmPaint |
                ControlStyles.UserPaint |
                ControlStyles.OptimizedDoubleBuffer |
                ControlStyles.ResizeRedraw,
                true);
            this.DoubleBuffered = true;
            this.UpdateStyles();
        }
    }

    public class HubForm : Form
    {
        // Minimalist obsidian & slate palette
        private static readonly Color BgCanvas = Color.FromArgb(13, 17, 23);
        private static readonly Color BgSidebar = Color.FromArgb(16, 21, 29);
        private static readonly Color BgCard = Color.FromArgb(22, 28, 38);
        private static readonly Color BgCardHover = Color.FromArgb(29, 37, 50);
        private static readonly Color BgInput = Color.FromArgb(16, 22, 31);
        private static readonly Color BorderCol = Color.FromArgb(38, 49, 66);
        private static readonly Color BorderSubtle = Color.FromArgb(29, 38, 51);
        private static readonly Color TextPrimary = Color.FromArgb(240, 244, 248);
        private static readonly Color TextSecondary = Color.FromArgb(148, 163, 184);
        private static readonly Color TextMuted = Color.FromArgb(100, 116, 139);
        private static readonly Color AccentEmerald = Color.FromArgb(16, 185, 129);
        private static readonly Color AccentEmeraldHover = Color.FromArgb(5, 150, 105);
        private static readonly Color AccentIndigo = Color.FromArgb(99, 102, 241);
        private static readonly Color AccentIndigoHover = Color.FromArgb(79, 70, 229);
        private static readonly Color AccentAmber = Color.FromArgb(245, 158, 11);
        private static readonly Color AccentRed = Color.FromArgb(239, 68, 68);

        private Panel topPanel;
        private Panel topRightPanel;
        private Panel sidebarPanel;
        private FlowLayoutPanel categoryListPanel;
        private Panel workspacePanel;
        private SmoothPanel heroCard;
        private SmoothPanel heroProgressTrack;
        private Panel cardsToolbar;
        private FlowLayoutPanel cardsContainer;
        private AdvancedSettingsPanel advancedSettingsPanel;
        private Panel consoleDrawer;
        private Panel consoleToolbar;
        private FlowLayoutPanel taskTabsBar;
        private SmoothPanel searchWrapper;

        private TextBox txtSearch;
        private Label lblTitle;
        private Label lblSubtitle;
        private Label lblCatHeader;
        private Label lblHeroTitle;
        private Label lblHeroSub;
        private Label lblHeroStatus;
        private Label lblHeroPct;
        private Label lblWebPill;
        private Label lblProcStatus;

        private Button btnHeroWebUi;
        private Button btnHeroDaily;
        private Button btnHeroStop;
        private Button btnHeroTasks;
        private Button btnHeroResult;
        private Button btnHeroOpenWeb;
        private Button btnUpdate;
        private Button btnLang;
        private Panel modeSwitchPanel;
        private Button btnModeSimple;
        private Button btnModeAdvanced;
        private ToolTip uiToolTip;
        private Button btnToggleConsole;
        private Button btnStop;
        private Button btnCopy;
        private Button btnClear;

        private RichTextBox txtLog;
        private StatusStrip statusStrip;
        private ToolStripStatusLabel lblFooterStatus;

        private enum TaskResourceGroup
        {
            UiService,
            Read,
            LocalLlm,
            GpuTrain,
            DbWrite
        }

        private class LogChunk
        {
            public string Text;
            public Color Color;
            public LogChunk(string text, Color color)
            {
                Text = text;
                Color = color;
            }
        }

        private class TaskSession
        {
            public int TaskId;
            public CommandItem Item;
            public LaunchSpec Spec;
            public TaskResourceGroup Group;
            public Process Proc;
            public bool IsRunning;
            public int ExitCode;
            public double ProgressPercent = -1.0;
            public string StatusText = "";
            public Color StatusColor = Color.FromArgb(148, 163, 184);
            public string FinalPctText = "";
            public string WebRoute = "";
            public Stopwatch Watch = new Stopwatch();
            public StringBuilder RawOutput = new StringBuilder();
            public List<LogChunk> Chunks = new List<LogChunk>();
            public int ChunksCharCount = 0;
            public int LineStartChunkIdx = 0;
            public Color CurrentColor = Color.FromArgb(203, 213, 225);
            public Button TabButton;
        }

        private readonly List<TaskSession> tasks = new List<TaskSession>();
        private TaskSession activeTask = null;
        private int nextTaskId = 1;
        private System.Windows.Forms.Timer statusTimer;
        private System.Windows.Forms.Timer progressTimer;
        private int webCheckInFlight = 0;
        private bool webStatusInitialized = false;
        private bool isWebUp = false;
        private bool consoleOpen = false;
        private bool updateAvailable = false;
        private bool updateCheckInFlight = false;
        private string latestReleaseTag = "";
        private string latestReleaseNotes = "";
        private string currentLocalVersion = "";
        private string lastRunOutput = "";
        private string lastRunTitle = "";
        private string lastRunWebRoute = "";
        private int lastRunExitCode = 0;
        private long lastMetaTickMs = 0;
        private readonly Stopwatch uiClock = Stopwatch.StartNew();
        private static readonly System.Text.RegularExpressions.Regex PctRegex =
            new System.Text.RegularExpressions.Regex(@"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*%", System.Text.RegularExpressions.RegexOptions.Compiled);
        private static readonly System.Text.RegularExpressions.Regex FracRegex =
            new System.Text.RegularExpressions.Regex(@"(?:\[|\(|\b(?:step|epoch|iter|bar|batch|trial|stage|asset|assets|item|done)\s*)(\d{1,6})\s*/\s*(\d{1,6})(?:\]|\)|\b)", System.Text.RegularExpressions.RegexOptions.Compiled | System.Text.RegularExpressions.RegexOptions.IgnoreCase);
        private string rootDir;
        private string activeCategory = "daily";
        private List<Button> categoryButtons = new List<Button>();

        private int currentLineStart = 0;
        private Color currentColor = Color.FromArgb(203, 213, 225);
        private static readonly System.Text.RegularExpressions.Regex AnsiRegex =
            new System.Text.RegularExpressions.Regex(@"\x1B\[([0-9;]*)([A-Za-z])", System.Text.RegularExpressions.RegexOptions.Compiled);

        public HubForm()
        {
            this.rootDir = AppDomain.CurrentDomain.BaseDirectory;
            Directory.SetCurrentDirectory(this.rootDir);

            this.AutoScaleMode = AutoScaleMode.None;
            this.DoubleBuffered = true;

            InitializeComponents();
            SetupTimers();
            CheckForUpdatesAsync(false);
        }

        private static GraphicsPath CreateRoundedRect(Rectangle r, int radius)
        {
            return CreateRoundedRectF(new RectangleF(r.X, r.Y, r.Width, r.Height), radius);
        }

        private static GraphicsPath CreateRoundedRectF(RectangleF r, float radius)
        {
            GraphicsPath path = new GraphicsPath();
            float d = Math.Max(1f, radius * 2f);
            if (d > r.Width) d = r.Width;
            if (d > r.Height) d = r.Height;
            path.AddArc(r.X, r.Y, d, d, 180, 90);
            path.AddArc(r.Right - d, r.Y, d, d, 270, 90);
            path.AddArc(r.Right - d, r.Bottom - d, d, d, 0, 90);
            path.AddArc(r.X, r.Bottom - d, d, d, 90, 90);
            path.CloseFigure();
            return path;
        }

        private static void PaintRoundedSurface(Graphics g, Control c, Color parentBg, Color fill, Color border, int radius, float borderWidth)
        {
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (SolidBrush clear = new SolidBrush(parentBg))
            {
                g.FillRectangle(clear, c.ClientRectangle);
            }
            Rectangle rect = new Rectangle(0, 0, Math.Max(1, c.Width - 1), Math.Max(1, c.Height - 1));
            using (GraphicsPath gp = CreateRoundedRect(rect, radius))
            using (SolidBrush br = new SolidBrush(fill))
            {
                g.FillPath(br, gp);
                if (borderWidth > 0 && border.A > 0)
                {
                    using (Pen pen = new Pen(border, borderWidth))
                    {
                        g.DrawPath(pen, gp);
                    }
                }
            }
        }

        private Button CreatePillButton(string text, int w, int h, Color parentBg, Func<Color> bgFn, Func<Color> hoverBgFn, Func<Color> borderFn, Func<Color> fgFn, int radius, Font font)
        {
            Button btn = new Button
            {
                Text = text,
                Size = new Size(w, h),
                FlatStyle = FlatStyle.Flat,
                Cursor = Cursors.Hand,
                Font = font,
                BackColor = parentBg,
                ForeColor = fgFn()
            };
            btn.FlatAppearance.BorderSize = 0;
            btn.FlatAppearance.MouseDownBackColor = Color.Transparent;
            btn.FlatAppearance.MouseOverBackColor = Color.Transparent;

            bool hover = false;
            btn.MouseEnter += delegate { hover = true; btn.Invalidate(); };
            btn.MouseLeave += delegate { hover = false; btn.Invalidate(); };
            btn.EnabledChanged += delegate { btn.Invalidate(); };
            btn.Paint += delegate(object s, PaintEventArgs e)
            {
                e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
                e.Graphics.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
                Color bg = btn.Enabled ? (hover ? hoverBgFn() : bgFn()) : Color.FromArgb(24, 30, 40);
                Color bd = btn.Enabled ? borderFn() : BorderSubtle;
                Color fg = btn.Enabled ? fgFn() : TextMuted;
                PaintRoundedSurface(e.Graphics, btn, parentBg, bg, bd, radius, 1f);
                Rectangle rect = new Rectangle(0, 0, btn.Width, btn.Height);
                TextRenderer.DrawText(e.Graphics, btn.Text, btn.Font, rect, fg,
                    TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis);
            };
            return btn;
        }

        private void InitializeComponents()
        {
            this.Text = "Atratus";
            this.Size = new Size(1160, 760);
            this.MinimumSize = new Size(880, 580);
            this.StartPosition = FormStartPosition.CenterScreen;
            this.BackColor = BgCanvas;
            this.ForeColor = TextPrimary;
            this.Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);

            try
            {
                string iconPath = Path.Combine(this.rootDir, "launcher", "app.ico");
                if (File.Exists(iconPath))
                    this.Icon = new Icon(iconPath);
                else
                    this.Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            }
            catch { }

            // 1. Sleek Top Header (62px)
            topPanel = new Panel
            {
                Dock = DockStyle.Top,
                Height = 62,
                BackColor = BgSidebar
            };
            topPanel.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(BorderSubtle, 1))
                {
                    e.Graphics.DrawLine(p, 0, topPanel.Height - 1, topPanel.Width, topPanel.Height - 1);
                }
            };

            SmoothPanel logoMark = new SmoothPanel
            {
                Size = new Size(34, 34),
                Location = new Point(18, 14),
                BackColor = BgSidebar
            };
            logoMark.Paint += delegate(object s, PaintEventArgs e)
            {
                e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
                e.Graphics.PixelOffsetMode = PixelOffsetMode.HighQuality;
                e.Graphics.TextRenderingHint = TextRenderingHint.AntiAliasGridFit;
                PaintRoundedSurface(e.Graphics, logoMark, BgSidebar,
                    Color.FromArgb(16, 48, 38), Color.FromArgb(22, 118, 86), 9, 1f);

                using (GraphicsPath gp = new GraphicsPath())
                using (FontFamily ff = new FontFamily("Segoe UI"))
                using (StringFormat sf = new StringFormat(StringFormat.GenericTypographic))
                using (SolidBrush br = new SolidBrush(AccentEmerald))
                {
                    gp.AddString("A", ff, (int)FontStyle.Bold, 21f, PointF.Empty, sf);
                    RectangleF gb = gp.GetBounds();
                    float dx = (logoMark.Width / 2f) - (gb.X + gb.Width / 2f);
                    float dy = (logoMark.Height / 2f) - (gb.Y + gb.Height / 2f);
                    using (Matrix mx = new Matrix())
                    {
                        mx.Translate(dx, dy);
                        gp.Transform(mx);
                    }
                    e.Graphics.FillPath(br, gp);
                }
            };

            lblTitle = new Label
            {
                Text = Loc.AppTitle,
                Font = new Font("Segoe UI", 13.5f, FontStyle.Bold),
                ForeColor = TextPrimary,
                AutoSize = true,
                Location = new Point(62, 11),
                BackColor = BgSidebar
            };

            lblSubtitle = new Label
            {
                Text = Loc.AppSubtitle,
                Font = new Font("Segoe UI", 8.25f, FontStyle.Regular),
                ForeColor = TextMuted,
                Location = new Point(63, 35),
                Size = new Size(420, 18),
                AutoSize = false,
                AutoEllipsis = true,
                BackColor = BgSidebar
            };

            topRightPanel = new Panel
            {
                Dock = DockStyle.Right,
                Width = 716,
                BackColor = BgSidebar
            };

            lblWebPill = new Label
            {
                Text = Loc.WebUiChecking,
                Font = new Font("Segoe UI", 8.25f, FontStyle.Bold),
                ForeColor = AccentAmber,
                Size = new Size(136, 30),
                Location = new Point(10, 16),
                TextAlign = ContentAlignment.MiddleCenter,
                BackColor = BgSidebar
            };
            lblWebPill.Paint += delegate(object s, PaintEventArgs e)
            {
                e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
                e.Graphics.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
                Color dotCol = isWebUp ? AccentEmerald : TextMuted;
                Color pillBg = isWebUp ? Color.FromArgb(15, 42, 34) : Color.FromArgb(24, 31, 42);
                Color pillBd = isWebUp ? Color.FromArgb(24, 98, 72) : BorderCol;
                PaintRoundedSurface(e.Graphics, lblWebPill, BgSidebar, pillBg, pillBd, 15, 1f);
                using (SolidBrush db = new SolidBrush(dotCol))
                {
                    e.Graphics.FillEllipse(db, 14, 11, 8, 8);
                }
                TextRenderer.DrawText(e.Graphics, lblWebPill.Text, lblWebPill.Font,
                    new Rectangle(26, 0, lblWebPill.Width - 32, lblWebPill.Height),
                    isWebUp ? AccentEmerald : TextSecondary,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis);
            };

            btnUpdate = CreatePillButton(
                GetUpdateButtonLabel(), 154, 30, BgSidebar,
                () => updateAvailable ? Color.FromArgb(16, 62, 46) : BgCard,
                () => updateAvailable ? Color.FromArgb(20, 82, 60) : BgCardHover,
                () => updateAvailable ? AccentEmerald : BorderCol,
                () => updateAvailable ? AccentEmerald : TextSecondary,
                8, new Font("Segoe UI", 8.25f, FontStyle.Bold));
            btnUpdate.Location = new Point(154, 16);
            btnUpdate.Click += delegate { CheckForUpdatesAsync(true); };

            btnToggleConsole = CreatePillButton(
                Loc.ConsoleToggleBtn(consoleOpen), 104, 30, BgSidebar,
                () => consoleOpen ? Color.FromArgb(30, 41, 59) : BgCard,
                () => BgCardHover,
                () => consoleOpen ? AccentIndigo : BorderCol,
                () => consoleOpen ? TextPrimary : TextSecondary,
                8, new Font("Segoe UI", 8.5f, FontStyle.Bold));
            btnToggleConsole.Location = new Point(316, 16);
            btnToggleConsole.Click += delegate { ToggleConsoleDrawer(); };

            uiToolTip = new ToolTip { InitialDelay = 300, AutoPopDelay = 6000 };
            UpdateUpdateButtonTooltip();

            modeSwitchPanel = new Panel
            {
                Size = new Size(190, 30),
                Location = new Point(428, 16),
                BackColor = BgSidebar
            };
            modeSwitchPanel.Paint += delegate(object s, PaintEventArgs e)
            {
                e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
                PaintRoundedSurface(e.Graphics, modeSwitchPanel, BgSidebar, BgCard, BorderCol, 9, 1f);
            };

            btnModeSimple = CreatePillButton(
                Loc.ModeSimpleLabel, 82, 24, BgCard,
                () => !Loc.IsProMode ? Color.FromArgb(16, 62, 46) : BgCard,
                () => !Loc.IsProMode ? Color.FromArgb(20, 82, 60) : BgCardHover,
                () => !Loc.IsProMode ? AccentEmerald : Color.Transparent,
                () => !Loc.IsProMode ? AccentEmerald : TextSecondary,
                6, new Font("Segoe UI", 8.0f, FontStyle.Bold));
            btnModeSimple.Location = new Point(3, 3);
            btnModeSimple.Click += delegate
            {
                if (Loc.IsProMode)
                {
                    Loc.SetUiMode(false);
                    ApplyUiMode();
                }
            };

            btnModeAdvanced = CreatePillButton(
                Loc.ModeAdvancedLabel, 100, 24, BgCard,
                () => Loc.IsProMode ? Color.FromArgb(49, 46, 129) : BgCard,
                () => Loc.IsProMode ? AccentIndigo : BgCardHover,
                () => Loc.IsProMode ? AccentIndigo : Color.Transparent,
                () => Loc.IsProMode ? TextPrimary : TextSecondary,
                6, new Font("Segoe UI", 8.0f, FontStyle.Bold));
            btnModeAdvanced.Location = new Point(87, 3);
            btnModeAdvanced.Click += delegate
            {
                if (!Loc.IsProMode)
                {
                    Loc.SetUiMode(true);
                    ApplyUiMode();
                }
            };

            modeSwitchPanel.Controls.Add(btnModeSimple);
            modeSwitchPanel.Controls.Add(btnModeAdvanced);
            UpdateModeTooltips();

            btnLang = CreatePillButton(
                Loc.LangToggleBtn, 82, 30, BgSidebar,
                () => BgCard, () => BgCardHover, () => BorderCol, () => TextSecondary,
                8, new Font("Segoe UI", 8.25f, FontStyle.Bold));
            btnLang.Location = new Point(626, 16);
            btnLang.Click += delegate
            {
                Loc.ToggleLanguage();
                RefreshUiLanguage();
            };

            topRightPanel.Controls.Add(lblWebPill);
            topRightPanel.Controls.Add(btnUpdate);
            topRightPanel.Controls.Add(btnToggleConsole);
            topRightPanel.Controls.Add(modeSwitchPanel);
            topRightPanel.Controls.Add(btnLang);

            topPanel.Controls.Add(logoMark);
            topPanel.Controls.Add(lblTitle);
            topPanel.Controls.Add(lblSubtitle);
            topPanel.Controls.Add(topRightPanel);

            // 2. Refined Left Sidebar (216px)
            sidebarPanel = new Panel
            {
                Dock = DockStyle.Left,
                Width = 216,
                BackColor = BgSidebar,
                Padding = new Padding(12, 14, 12, 12)
            };
            sidebarPanel.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(BorderSubtle, 1))
                {
                    e.Graphics.DrawLine(p, sidebarPanel.Width - 1, 0, sidebarPanel.Width - 1, sidebarPanel.Height);
                }
            };

            lblCatHeader = new Label
            {
                Text = Loc.SectionHeader,
                Font = new Font("Segoe UI", 7.5f, FontStyle.Bold),
                ForeColor = TextMuted,
                Dock = DockStyle.Top,
                Height = 28,
                TextAlign = ContentAlignment.MiddleLeft,
                Padding = new Padding(10, 0, 0, 0),
                BackColor = BgSidebar
            };

            categoryListPanel = new FlowLayoutPanel
            {
                Dock = DockStyle.Fill,
                FlowDirection = FlowDirection.TopDown,
                WrapContents = false,
                AutoScroll = true,
                BackColor = BgSidebar,
                Padding = new Padding(0, 4, 0, 4)
            };

            sidebarPanel.Controls.Add(categoryListPanel);
            sidebarPanel.Controls.Add(lblCatHeader);
            BuildCategorySidebar();

            // 3. Collapsible Bottom Console Drawer (hidden by default for clean consumer UX)
            consoleDrawer = new Panel
            {
                Dock = DockStyle.Bottom,
                Height = 220,
                BackColor = Color.FromArgb(9, 12, 17),
                Visible = false,
                Padding = new Padding(14, 0, 14, 10)
            };
            consoleDrawer.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(BorderCol, 1))
                {
                    e.Graphics.DrawLine(p, 0, 0, consoleDrawer.Width, 0);
                }
            };

            consoleToolbar = new Panel
            {
                Dock = DockStyle.Top,
                Height = 40,
                BackColor = Color.FromArgb(9, 12, 17)
            };

            lblProcStatus = new Label
            {
                Text = Loc.StatusIdle,
                Font = new Font("Segoe UI", 8.75f, FontStyle.Bold),
                ForeColor = TextSecondary,
                Location = new Point(2, 10),
                Size = new Size(340, 20),
                AutoSize = false,
                AutoEllipsis = true,
                BackColor = Color.FromArgb(9, 12, 17)
            };

            Panel cBtns = new Panel
            {
                Dock = DockStyle.Right,
                Width = 300,
                BackColor = Color.FromArgb(9, 12, 17)
            };
            btnStop = CreatePillButton(
                Loc.BtnStop, 98, 26, Color.FromArgb(9, 12, 17),
                () => Color.FromArgb(127, 29, 29), () => AccentRed,
                () => AccentRed, () => Color.White, 6, new Font("Segoe UI", 8.25f, FontStyle.Bold));
            btnStop.Location = new Point(4, 7);
            btnStop.Enabled = false;
            btnStop.Click += delegate { StopCurrentProcess(); };

            btnCopy = CreatePillButton(
                Loc.BtnCopy, 96, 26, Color.FromArgb(9, 12, 17),
                () => BgCard, () => BgCardHover, () => BorderCol, () => TextSecondary,
                6, new Font("Segoe UI", 8.25f, FontStyle.Regular));
            btnCopy.Location = new Point(108, 7);
            btnCopy.Click += delegate
            {
                if (!string.IsNullOrEmpty(txtLog.Text))
                {
                    Clipboard.SetText(txtLog.Text);
                    lblHeroStatus.Text = Loc.CurrentLanguage == AppLanguage.RU ? "Лог скопирован" : "Log copied";
                }
            };

            btnClear = CreatePillButton(
                Loc.BtnClear, 84, 26, Color.FromArgb(9, 12, 17),
                () => BgCard, () => BgCardHover, () => BorderCol, () => TextSecondary,
                6, new Font("Segoe UI", 8.25f, FontStyle.Regular));
            btnClear.Location = new Point(210, 7);
            btnClear.Click += delegate
            {
                txtLog.Clear();
                currentLineStart = 0;
                currentColor = Color.FromArgb(203, 213, 225);
                if (activeTask != null)
                {
                    activeTask.Chunks.Clear();
                    activeTask.ChunksCharCount = 0;
                    activeTask.LineStartChunkIdx = 0;
                }
            };

            cBtns.Controls.Add(btnStop);
            cBtns.Controls.Add(btnCopy);
            cBtns.Controls.Add(btnClear);

            consoleToolbar.Controls.Add(lblProcStatus);
            consoleToolbar.Controls.Add(cBtns);
            consoleToolbar.Resize += delegate
            {
                lblProcStatus.Width = Math.Max(100, consoleToolbar.Width - cBtns.Width - 16);
            };

            taskTabsBar = new FlowLayoutPanel
            {
                Dock = DockStyle.Top,
                Height = 32,
                BackColor = Color.FromArgb(13, 18, 28),
                FlowDirection = FlowDirection.LeftToRight,
                WrapContents = false,
                AutoScroll = false,
                Padding = new Padding(4, 3, 4, 2),
                Visible = false
            };

            txtLog = new RichTextBox
            {
                Dock = DockStyle.Fill,
                BackColor = Color.FromArgb(9, 12, 17),
                ForeColor = Color.FromArgb(203, 213, 225),
                Font = new Font("Consolas", 9.5f, FontStyle.Regular),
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
            txtLog.KeyPress += delegate(object sender, KeyPressEventArgs e) { e.Handled = true; };

            consoleDrawer.Controls.Add(txtLog);
            consoleDrawer.Controls.Add(taskTabsBar);
            consoleDrawer.Controls.Add(consoleToolbar);

            // 4. Main Workspace Panel (Hero Quick-Start + Search + Responsive 2-col Card Grid)
            workspacePanel = new Panel
            {
                Dock = DockStyle.Fill,
                BackColor = BgCanvas,
                Padding = new Padding(22, 18, 22, 12)
            };

            // Hero Quick-Start Card
            heroCard = new SmoothPanel
            {
                Dock = DockStyle.Top,
                Height = 114,
                BackColor = BgCanvas
            };
            heroCard.Paint += delegate(object s, PaintEventArgs e)
            {
                PaintRoundedSurface(e.Graphics, heroCard, BgCanvas, BgCard, BorderCol, 12, 1f);
            };

            lblHeroTitle = new Label
            {
                Text = Loc.CurrentLanguage == AppLanguage.RU ? "Быстрый старт" : "Quick Start",
                Font = new Font("Segoe UI", 12.5f, FontStyle.Bold),
                ForeColor = TextPrimary,
                BackColor = BgCard,
                Location = new Point(22, 16),
                AutoSize = true
            };

            lblHeroSub = new Label
            {
                Text = Loc.HeroReadySubtitle,
                Font = new Font("Segoe UI", 9f, FontStyle.Regular),
                ForeColor = TextSecondary,
                BackColor = BgCard,
                Location = new Point(22, 42),
                Size = new Size(420, 20),
                AutoSize = false,
                AutoEllipsis = true
            };

            btnHeroWebUi = CreatePillButton(
                Loc.LaunchWebUiBtn, 162, 38, BgCard,
                () => AccentEmerald, () => AccentEmeraldHover,
                () => AccentEmerald, () => Color.FromArgb(6, 20, 14),
                9, new Font("Segoe UI", 9.5f, FontStyle.Bold));
            btnHeroWebUi.Click += delegate { TriggerWebUiAction(); };

            btnHeroDaily = CreatePillButton(
                Loc.DailyUpdateBtn, 198, 38, BgCard,
                () => AccentIndigo, () => AccentIndigoHover,
                () => AccentIndigo, () => Color.White,
                9, new Font("Segoe UI", 9.25f, FontStyle.Bold));
            btnHeroDaily.Click += delegate
            {
                CommandItem daily = CommandRegistry.Find("2");
                if (daily != null) LaunchCommand(daily);
            };

            btnHeroStop = CreatePillButton(
                Loc.BtnStop, 92, 26, BgCard,
                () => Color.FromArgb(127, 29, 29), () => AccentRed,
                () => AccentRed, () => Color.White,
                7, new Font("Segoe UI", 8f, FontStyle.Bold));
            btnHeroStop.Visible = false;
            btnHeroStop.Click += delegate { StopCurrentProcess(); };

            btnHeroTasks = CreatePillButton(
                Loc.ActiveTasksBadge(2), 92, 26, BgCard,
                () => Color.FromArgb(30, 41, 59), () => BgCardHover,
                () => AccentIndigo, () => Color.FromArgb(165, 180, 252),
                7, new Font("Segoe UI", 8f, FontStyle.Bold));
            btnHeroTasks.Visible = false;
            btnHeroTasks.Click += delegate { ToggleConsoleDrawer(true); };

            btnHeroResult = CreatePillButton(
                Loc.CurrentLanguage == AppLanguage.RU ? "Результат" : "View Result", 112, 26, BgCard,
                () => Color.FromArgb(30, 41, 59), () => BgCardHover,
                () => AccentEmerald, () => AccentEmerald,
                7, new Font("Segoe UI", 8f, FontStyle.Bold));
            btnHeroResult.Visible = false;
            btnHeroResult.Click += delegate { ShowLastResultDialog(); };

            btnHeroOpenWeb = CreatePillButton(
                Loc.CurrentLanguage == AppLanguage.RU ? "В WebUI" : "Open WebUI", 104, 26, BgCard,
                () => Color.FromArgb(38, 42, 82), () => AccentIndigo,
                () => AccentIndigo, () => Color.White,
                7, new Font("Segoe UI", 8f, FontStyle.Bold));
            btnHeroOpenWeb.Visible = false;
            btnHeroOpenWeb.Click += delegate { OpenWebRoute(lastRunWebRoute); };

            lblHeroStatus = new Label
            {
                Text = Loc.StatusIdle,
                Font = new Font("Segoe UI", 8.25f, FontStyle.Regular),
                ForeColor = TextMuted,
                BackColor = BgCard,
                Location = new Point(22, 80),
                Size = new Size(340, 18),
                AutoSize = false,
                AutoEllipsis = true
            };

            heroProgressTrack = new SmoothPanel
            {
                Location = new Point(370, 84),
                Size = new Size(200, 8),
                BackColor = BgCard
            };
            lblHeroPct = new Label
            {
                Text = "",
                Font = new Font("Consolas", 8.5f, FontStyle.Bold),
                ForeColor = TextSecondary,
                BackColor = BgCard,
                Location = new Point(580, 80),
                Size = new Size(96, 18),
                TextAlign = ContentAlignment.MiddleRight,
                AutoSize = false
            };
            heroProgressTrack.Paint += delegate(object s, PaintEventArgs e)
            {
                e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
                e.Graphics.PixelOffsetMode = PixelOffsetMode.HighQuality;
                using (SolidBrush clear = new SolidBrush(BgCard))
                {
                    e.Graphics.FillRectangle(clear, heroProgressTrack.ClientRectangle);
                }
                float w = Math.Max(4f, heroProgressTrack.Width - 1f);
                float h = Math.Max(2f, heroProgressTrack.Height - 1f);
                RectangleF tr = new RectangleF(0.5f, 0.5f, w, h);
                using (GraphicsPath gp = CreateRoundedRectF(tr, h / 2f))
                using (SolidBrush br = new SolidBrush(Color.FromArgb(34, 44, 58)))
                {
                    e.Graphics.FillPath(br, gp);
                    bool runningNow = activeTask != null && activeTask.IsRunning;
                    double pctNow = activeTask != null ? activeTask.ProgressPercent : -1.0;
                    double elapsedSec = activeTask != null ? activeTask.Watch.Elapsed.TotalSeconds : 0.0;
                    if (runningNow || pctNow >= 100.0)
                    {
                        Region oldClip = e.Graphics.Clip;
                        e.Graphics.SetClip(gp, CombineMode.Intersect);
                        if (pctNow >= 0.0)
                        {
                            float frac = (float)Math.Max(0.02, Math.Min(1.0, pctNow / 100.0));
                            float fillW = Math.Max(h, w * frac);
                            RectangleF fillRect = new RectangleF(tr.X, tr.Y, fillW, h);
                            using (LinearGradientBrush fb = new LinearGradientBrush(
                                new PointF(tr.X, 0f),
                                new PointF(tr.X + Math.Max(4f, fillW), 0f),
                                Color.FromArgb(16, 185, 129),
                                Color.FromArgb(56, 189, 248)))
                            using (GraphicsPath fp = CreateRoundedRectF(fillRect, h / 2f))
                            {
                                e.Graphics.FillPath(fb, fp);
                            }
                            if (runningNow && fillW > 24f)
                            {
                                double st = (elapsedSec * 0.75) % 1.0;
                                float sheenW = Math.Max(22f, fillW * 0.25f);
                                float sx = tr.X - sheenW + (float)st * (fillW + sheenW);
                                RectangleF sheenRect = new RectangleF(sx, tr.Y, sheenW, h);
                                using (LinearGradientBrush sb = new LinearGradientBrush(
                                    new PointF(sheenRect.Left - 1f, 0f),
                                    new PointF(sheenRect.Right + 1f, 0f),
                                    Color.FromArgb(0, 255, 255, 255),
                                    Color.FromArgb(0, 255, 255, 255)))
                                {
                                    ColorBlend scb = new ColorBlend(3);
                                    scb.Positions = new float[] { 0f, 0.5f, 1f };
                                    scb.Colors = new Color[]
                                    {
                                        Color.FromArgb(0, 255, 255, 255),
                                        Color.FromArgb(115, 255, 255, 255),
                                        Color.FromArgb(0, 255, 255, 255)
                                    };
                                    sb.InterpolationColors = scb;
                                    e.Graphics.FillRectangle(sb, sheenRect);
                                }
                            }
                        }
                        else
                        {
                            double t = elapsedSec * 0.95;
                            float u = (float)(0.5 - 0.5 * Math.Cos(t * Math.PI));
                            float barW = Math.Max(42f, w * 0.28f);
                            float x = tr.X + u * Math.Max(0f, w - barW);
                            RectangleF barRect = new RectangleF(x, tr.Y, barW, h);
                            using (LinearGradientBrush lb = new LinearGradientBrush(
                                new PointF(barRect.Left - 1f, 0f),
                                new PointF(barRect.Right + 1f, 0f),
                                Color.FromArgb(153, 27, 27),
                                Color.FromArgb(153, 27, 27)))
                            {
                                ColorBlend cb = new ColorBlend(5);
                                cb.Positions = new float[] { 0f, 0.25f, 0.5f, 0.75f, 1f };
                                cb.Colors = new Color[]
                                {
                                    Color.FromArgb(40, 239, 68, 68),
                                    Color.FromArgb(220, 239, 68, 68),
                                    Color.FromArgb(255, 248, 113, 113),
                                    Color.FromArgb(220, 239, 68, 68),
                                    Color.FromArgb(40, 239, 68, 68)
                                };
                                lb.InterpolationColors = cb;
                                using (GraphicsPath bp = CreateRoundedRectF(barRect, h / 2f))
                                {
                                    e.Graphics.FillPath(lb, bp);
                                }
                            }
                        }
                        e.Graphics.Clip = oldClip;
                    }
                }
            };

            heroCard.Controls.Add(lblHeroTitle);
            heroCard.Controls.Add(lblHeroSub);
            heroCard.Controls.Add(btnHeroWebUi);
            heroCard.Controls.Add(btnHeroDaily);
            heroCard.Controls.Add(btnHeroStop);
            heroCard.Controls.Add(btnHeroTasks);
            heroCard.Controls.Add(btnHeroResult);
            heroCard.Controls.Add(btnHeroOpenWeb);
            heroCard.Controls.Add(lblHeroStatus);
            heroCard.Controls.Add(heroProgressTrack);
            heroCard.Controls.Add(lblHeroPct);
            heroCard.Resize += delegate { LayoutHeroCard(); };

            // Search Bar Toolbar
            cardsToolbar = new Panel
            {
                Dock = DockStyle.Top,
                Height = 58,
                BackColor = BgCanvas,
                Padding = new Padding(0, 14, 0, 8)
            };

            searchWrapper = new SmoothPanel
            {
                Dock = DockStyle.Left,
                Width = 340,
                BackColor = BgCanvas,
                Padding = new Padding(12, 8, 12, 8)
            };
            searchWrapper.Paint += delegate(object s, PaintEventArgs e)
            {
                PaintRoundedSurface(e.Graphics, searchWrapper, BgCanvas, BgInput, BorderCol, 9, 1f);
            };

            txtSearch = new TextBox
            {
                Dock = DockStyle.Fill,
                BackColor = BgInput,
                ForeColor = TextPrimary,
                Font = new Font("Segoe UI", 9.75f, FontStyle.Regular),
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
                RenderCards(string.IsNullOrEmpty(query) ? activeCategory : "", query);
            };
            searchWrapper.Controls.Add(txtSearch);
            cardsToolbar.Controls.Add(searchWrapper);

            // Responsive Card Grid
            cardsContainer = new FlowLayoutPanel
            {
                Dock = DockStyle.Fill,
                FlowDirection = FlowDirection.LeftToRight,
                WrapContents = true,
                AutoScroll = true,
                BackColor = BgCanvas,
                Padding = new Padding(0, 4, 0, 12)
            };
            cardsContainer.Resize += delegate { ResizeCards(); };

            advancedSettingsPanel = new AdvancedSettingsPanel(
                this.rootDir,
                delegate(string pyArgs)
                {
                    CommandItem rebuildCmd = new CommandItem(
                        "policies", "Policies", "Политики", "REBUILD",
                        "Rebuild Session Timing Log", "Пересборка лога Session Policy",
                        "Replay session_timing_log with updated parameters and clear cache",
                        "Пересборка session_timing_log с обновлёнными параметрами и сброс кэша",
                        pyArgs, "POLICY", false, "base");
                    LaunchCommand(rebuildCmd);
                },
                delegate(string msg)
                {
                    lblHeroStatus.Text = msg;
                    lblHeroStatus.ForeColor = AccentEmerald;
                    AppendLog("[Advanced Settings] " + msg, AccentEmerald);
                });
            advancedSettingsPanel.Visible = false;

            workspacePanel.Controls.Add(advancedSettingsPanel);
            workspacePanel.Controls.Add(cardsContainer);
            workspacePanel.Controls.Add(cardsToolbar);
            workspacePanel.Controls.Add(heroCard);

            // 5. Minimal Status Strip
            statusStrip = new StatusStrip
            {
                BackColor = BgSidebar,
                ForeColor = TextMuted
            };
            statusStrip.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(BorderSubtle, 1))
                {
                    e.Graphics.DrawLine(p, 0, 0, statusStrip.Width, 0);
                }
            };
            lblFooterStatus = new ToolStripStatusLabel
            {
                Text = Loc.ReadyStatus(this.rootDir)
            };
            statusStrip.Items.Add(lblFooterStatus);

            this.Controls.Add(workspacePanel);
            this.Controls.Add(consoleDrawer);
            this.Controls.Add(sidebarPanel);
            this.Controls.Add(statusStrip);
            this.Controls.Add(topPanel);

            LayoutHeroCard();
            ApplyUiMode();
            AppendWelcomeLog();
        }

        private void LayoutHeroCard()
        {
            if (heroCard == null) return;
            int rightPad = 20;
            btnHeroDaily.Location = new Point(heroCard.Width - rightPad - btnHeroDaily.Width, 18);
            btnHeroWebUi.Location = new Point(btnHeroDaily.Left - 10 - btnHeroWebUi.Width, 18);
            int textW = Math.Max(180, btnHeroWebUi.Left - 36);
            lblHeroSub.Width = textW;

            btnHeroStop.Location = new Point(heroCard.Width - rightPad - btnHeroStop.Width, 74);
            int rightEdge = btnHeroStop.Visible ? (btnHeroStop.Left - 10) : (heroCard.Width - rightPad);
            if (btnHeroTasks != null && btnHeroTasks.Visible)
            {
                btnHeroTasks.Location = new Point(rightEdge - btnHeroTasks.Width, 74);
                rightEdge = btnHeroTasks.Left - 8;
            }
            if (!btnHeroStop.Visible && btnHeroOpenWeb != null && btnHeroOpenWeb.Visible)
            {
                btnHeroOpenWeb.Location = new Point(rightEdge - btnHeroOpenWeb.Width, 74);
                rightEdge = btnHeroOpenWeb.Left - 8;
            }
            if (!btnHeroStop.Visible && btnHeroResult != null && btnHeroResult.Visible)
            {
                btnHeroResult.Location = new Point(rightEdge - btnHeroResult.Width, 74);
                rightEdge = btnHeroResult.Left - 8;
            }
            int pctW = string.IsNullOrEmpty(lblHeroPct.Text) ? 0 : 96;
            lblHeroPct.Visible = pctW > 0;
            if (pctW > 0)
            {
                lblHeroPct.Location = new Point(rightEdge - pctW, 80);
                lblHeroPct.Width = pctW;
            }
            int trackRight = pctW > 0 ? (lblHeroPct.Left - 10) : rightEdge;
            lblHeroStatus.Width = Math.Min(380, Math.Max(150, (trackRight - 22) / 2));
            int trackLeft = lblHeroStatus.Right + 14;
            heroProgressTrack.Location = new Point(trackLeft, 84);
            heroProgressTrack.Width = Math.Max(60, trackRight - trackLeft);
            heroCard.Invalidate();
        }

        private int ComputeCardWidth()
        {
            int avail = cardsContainer.ClientSize.Width - SystemInformation.VerticalScrollBarWidth - 6;
            if (avail >= 700) return Math.Max(310, (avail - 16) / 2);
            return Math.Max(300, avail - 4);
        }

        private void ResizeCards()
        {
            int cw = ComputeCardWidth();
            cardsContainer.SuspendLayout();
            foreach (Control c in cardsContainer.Controls)
            {
                if (c is Panel)
                {
                    c.Width = cw;
                    c.Invalidate();
                }
            }
            cardsContainer.ResumeLayout();
        }

        private void ToggleConsoleDrawer(bool? forceState = null)
        {
            consoleOpen = forceState.HasValue ? forceState.Value : !consoleOpen;
            consoleDrawer.Visible = consoleOpen;
            btnToggleConsole.Text = Loc.ConsoleToggleBtn(consoleOpen);
            btnToggleConsole.Invalidate();
        }

        private void RefreshUiLanguage()
        {
            lblTitle.Text = Loc.AppTitle;
            lblSubtitle.Text = Loc.AppSubtitle;
            lblCatHeader.Text = Loc.SectionHeader;
            btnLang.Text = Loc.LangToggleBtn;
            if (btnModeSimple != null && btnModeAdvanced != null)
            {
                btnModeSimple.Text = Loc.ModeSimpleLabel;
                btnModeAdvanced.Text = Loc.ModeAdvancedLabel;
                btnModeSimple.Invalidate();
                btnModeAdvanced.Invalidate();
                UpdateModeTooltips();
            }
            if (btnUpdate != null)
            {
                btnUpdate.Text = GetUpdateButtonLabel();
                UpdateUpdateButtonTooltip();
                btnUpdate.Invalidate();
            }
            btnToggleConsole.Text = Loc.ConsoleToggleBtn(consoleOpen);
            btnHeroDaily.Text = Loc.DailyUpdateBtn;
            btnHeroStop.Text = Loc.BtnStop;
            if (btnHeroResult != null)
            {
                btnHeroResult.Text = Loc.CurrentLanguage == AppLanguage.RU ? "Результат" : "View Result";
                btnHeroResult.Invalidate();
            }
            if (btnHeroOpenWeb != null)
            {
                btnHeroOpenWeb.Text = Loc.CurrentLanguage == AppLanguage.RU ? "В WebUI" : "Open WebUI";
                btnHeroOpenWeb.Invalidate();
            }
            btnStop.Text = Loc.BtnStop;
            btnCopy.Text = Loc.BtnCopy;
            btnClear.Text = Loc.BtnClear;
            lblHeroTitle.Text = Loc.CurrentLanguage == AppLanguage.RU ? "Быстрый старт" : "Quick Start";
            lblHeroSub.Text = Loc.HeroReadySubtitle;
            if (activeTask == null || !activeTask.IsRunning)
            {
                lblHeroStatus.Text = Loc.StatusIdle;
                lblProcStatus.Text = Loc.StatusIdle;
            }
            UpdateHeroTasksBadge();
            RefreshTaskTabLabels();
            lblFooterStatus.Text = Loc.ReadyStatus(this.rootDir);
            lblWebPill.Text = isWebUp ? Loc.WebUiOnline : Loc.WebUiOffline;
            btnHeroWebUi.Text = isWebUp ? Loc.OpenBrowserBtn : Loc.LaunchWebUiBtn;
            lblWebPill.Invalidate();
            btnHeroWebUi.Invalidate();

            CheckWebUIStatus();
            BuildCategorySidebar();
            if (advancedSettingsPanel != null) advancedSettingsPanel.RefreshLanguage();
            RenderCards(activeCategory, txtSearch.Text.Trim());
        }

        private void BuildCategorySidebar()
        {
            categoryListPanel.SuspendLayout();
            categoryListPanel.Controls.Clear();
            categoryButtons.Clear();

            var categories = new[]
            {
                new { Id = "daily",     En = "Daily",       Ru = "Главное" },
                new { Id = "signals",   En = "Signals",     Ru = "Сигналы" },
                new { Id = "analytics", En = "Analytics",   Ru = "Аналитика" },
                new { Id = "analyst",   En = "Analyst",     Ru = "Аналитик" },
                new { Id = "rl",        En = "Universal RL",Ru = "Universal RL" },
                new { Id = "policies",  En = "Policies",    Ru = "Политики" },
                new { Id = "research",  En = "Research & TA",Ru = "Теханализ" },
                new { Id = "services",  En = "Services",          Ru = "Службы и БД" },
                new { Id = "advanced",  En = "Advanced Settings", Ru = "Advanced Settings" },
                new { Id = "all",       En = "All Actions",       Ru = "Все действия" }
            };

            foreach (var cat in categories)
            {
                string catId = cat.Id;
                string catTitle = Loc.CurrentLanguage == AppLanguage.RU ? cat.Ru : cat.En;

                Button catBtn = new Button
                {
                    Text = catTitle,
                    Size = new Size(190, 38),
                    Margin = new Padding(0, 0, 0, 4),
                    FlatStyle = FlatStyle.Flat,
                    BackColor = BgSidebar,
                    ForeColor = (catId == activeCategory) ? TextPrimary : TextSecondary,
                    Font = new Font("Segoe UI", 9.25f, (catId == activeCategory) ? FontStyle.Bold : FontStyle.Regular),
                    TextAlign = ContentAlignment.MiddleLeft,
                    Cursor = Cursors.Hand,
                    Tag = catId
                };
                catBtn.FlatAppearance.BorderSize = 0;
                catBtn.FlatAppearance.MouseDownBackColor = Color.Transparent;
                catBtn.FlatAppearance.MouseOverBackColor = Color.Transparent;

                bool hovered = false;
                catBtn.MouseEnter += delegate { hovered = true; catBtn.Invalidate(); };
                catBtn.MouseLeave += delegate { hovered = false; catBtn.Invalidate(); };
                catBtn.Paint += delegate(object s, PaintEventArgs e)
                {
                    Button b = (Button)s;
                    bool isAct = (string)b.Tag == activeCategory;
                    e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
                    e.Graphics.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
                    Color fill = isAct ? Color.FromArgb(26, 36, 50) : (hovered ? Color.FromArgb(21, 28, 39) : BgSidebar);
                    PaintRoundedSurface(e.Graphics, b, BgSidebar, fill, Color.Transparent, 8, 0);
                    if (isAct)
                    {
                        using (SolidBrush ab = new SolidBrush(AccentEmerald))
                        {
                            e.Graphics.FillRectangle(ab, 2, 9, 3, b.Height - 18);
                        }
                    }
                    TextRenderer.DrawText(e.Graphics, b.Text, b.Font,
                        new Rectangle(14, 0, b.Width - 20, b.Height),
                        isAct ? TextPrimary : (hovered ? TextPrimary : TextSecondary),
                        TextFormatFlags.Left | TextFormatFlags.VerticalCenter);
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
                bool isAct = (string)b.Tag == activeId;
                b.Font = new Font("Segoe UI", 9.25f, isAct ? FontStyle.Bold : FontStyle.Regular);
                b.Invalidate();
            }
        }

        private void UpdateModeTooltips()
        {
            if (uiToolTip == null || btnModeSimple == null || btnModeAdvanced == null) return;
            bool ru = Loc.CurrentLanguage == AppLanguage.RU;
            uiToolTip.SetToolTip(btnModeSimple,
                ru ? "Базовый режим: только главные ежедневные действия" : "Simple mode: essential daily actions");
            uiToolTip.SetToolTip(btnModeAdvanced,
                ru ? "Расширенный режим: все вкладки, обучение, исследования и настройки" : "Advanced mode: all tabs, training, research & settings");
        }

        private void ApplyUiMode()
        {
            bool pro = Loc.IsProMode;
            if (btnModeSimple != null && btnModeAdvanced != null)
            {
                btnModeSimple.Text = Loc.ModeSimpleLabel;
                btnModeAdvanced.Text = Loc.ModeAdvancedLabel;
                btnModeSimple.Invalidate();
                btnModeAdvanced.Invalidate();
            }
            if (sidebarPanel != null) sidebarPanel.Visible = pro;
            if (!pro)
            {
                activeCategory = "daily";
                if (txtSearch != null) txtSearch.Text = "";
                if (advancedSettingsPanel != null) advancedSettingsPanel.Visible = false;
            }
            else
            {
                HighlightCategoryButton(activeCategory);
            }
            RenderCards(activeCategory, pro && txtSearch != null ? txtSearch.Text.Trim() : "");
        }

        private void RenderCards(string category, string searchFilter)
        {
            bool pro = Loc.IsProMode;
            bool showAdvanced = (pro && category == "advanced" && string.IsNullOrEmpty(searchFilter));
            if (advancedSettingsPanel != null)
            {
                advancedSettingsPanel.Visible = showAdvanced;
                if (showAdvanced)
                {
                    cardsContainer.Visible = false;
                    cardsToolbar.Visible = false;
                    advancedSettingsPanel.BringToFront();
                    return;
                }
            }
            cardsContainer.Visible = true;
            cardsToolbar.Visible = pro;

            cardsContainer.SuspendLayout();
            cardsContainer.Controls.Clear();

            int cardW = ComputeCardWidth();
            if (string.IsNullOrEmpty(searchFilter) && !IsSystemInitialized())
            {
                Panel banner = CreateOnboardingBanner(Math.Max(cardW, cardsContainer.ClientSize.Width - 36));
                cardsContainer.Controls.Add(banner);
            }
            List<CommandItem> all = CommandRegistry.GetCommands();
            List<CommandItem> filtered = new List<CommandItem>();

            foreach (CommandItem item in all)
            {
                if (!pro)
                {
                    if (item.IsSimple) filtered.Add(item);
                }
                else if (!string.IsNullOrEmpty(searchFilter))
                {
                    bool match = item.Id.IndexOf(searchFilter, StringComparison.OrdinalIgnoreCase) >= 0 ||
                                 item.Name.IndexOf(searchFilter, StringComparison.OrdinalIgnoreCase) >= 0 ||
                                 item.Description.IndexOf(searchFilter, StringComparison.OrdinalIgnoreCase) >= 0 ||
                                 item.CategoryTitle.IndexOf(searchFilter, StringComparison.OrdinalIgnoreCase) >= 0;
                    if (match) filtered.Add(item);
                }
                else if (category == "all" || item.Category.Equals(category, StringComparison.OrdinalIgnoreCase))
                {
                    filtered.Add(item);
                }
            }

            foreach (CommandItem item in filtered)
            {
                Panel card = CreateCommandCard(item, cardW);
                cardsContainer.Controls.Add(card);
            }

            cardsContainer.ResumeLayout();
        }

        private bool IsSystemInitialized()
        {
            try
            {
                string marketDb = Path.Combine(this.rootDir, "market.db");
                string ssMeta = Path.Combine(this.rootDir, "models", "session_split", "meta.json");
                return File.Exists(marketDb) && File.Exists(ssMeta);
            }
            catch
            {
                return true;
            }
        }

        private Panel CreateOnboardingBanner(int width)
        {
            bool ru = Loc.CurrentLanguage == AppLanguage.RU;
            SmoothPanel banner = new SmoothPanel
            {
                Width = Math.Max(420, width),
                Height = 84,
                Margin = new Padding(0, 0, 0, 12),
                BackColor = BgCanvas
            };
            banner.Paint += delegate(object s, PaintEventArgs e)
            {
                e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
                PaintRoundedSurface(e.Graphics, banner, BgCanvas, Color.FromArgb(24, 34, 28), Color.FromArgb(16, 185, 129), 10, 1.5f);
            };

            Label lblHead = new Label
            {
                Text = ru ? "Первичная настройка Atratus — требуется инициализация" : "First-Time Setup — Atratus Needs Initialization",
                Font = new Font("Segoe UI", 10.5f, FontStyle.Bold),
                ForeColor = AccentEmerald,
                AutoSize = true,
                Location = new Point(16, 14),
                BackColor = Color.Transparent
            };

            Label lblBody = new Label
            {
                Text = ru
                    ? "База данных market.db или базовые модели ещё не созданы. Запустите мастер, чтобы скачать историю и обучить модели."
                    : "market.db or core models are not created yet. Launch the guided wizard to download history and train models.",
                Font = new Font("Segoe UI", 8.75f, FontStyle.Regular),
                ForeColor = TextSecondary,
                Location = new Point(16, 38),
                Size = new Size(Math.Max(220, banner.Width - 210), 34),
                BackColor = Color.Transparent
            };

            Button btnGo = CreatePillButton(
                ru ? "Запустить мастер →" : "Start Setup Wizard →",
                168, 34, Color.FromArgb(24, 34, 28),
                () => AccentEmerald,
                () => Color.FromArgb(52, 211, 153),
                () => AccentEmerald,
                () => Color.FromArgb(6, 33, 24),
                8, new Font("Segoe UI", 9f, FontStyle.Bold));
            btnGo.Location = new Point(banner.Width - 184, 25);
            btnGo.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            btnGo.Click += delegate
            {
                CommandItem setupCmd = CommandRegistry.Find("SETUP");
                if (setupCmd != null) LaunchCommand(setupCmd);
            };

            banner.Controls.Add(lblHead);
            banner.Controls.Add(lblBody);
            banner.Controls.Add(btnGo);
            return banner;
        }

        private Color CategoryAccent(string cat)
        {
            switch (cat)
            {
                case "daily": return AccentEmerald;
                case "rl": return Color.FromArgb(168, 85, 247);
                case "signals": return Color.FromArgb(56, 189, 248);
                case "analytics": return AccentAmber;
                case "analyst": return Color.FromArgb(99, 102, 241);
                case "policies": return Color.FromArgb(244, 114, 182);
                case "research": return Color.FromArgb(129, 140, 248);
                default: return Color.FromArgb(52, 211, 153);
            }
        }

        private Panel CreateCommandCard(CommandItem item, int cardWidth)
        {
            SmoothPanel card = new SmoothPanel
            {
                Size = new Size(cardWidth, 106),
                Margin = new Padding(0, 0, 12, 12),
                BackColor = BgCanvas,
                Cursor = Cursors.Hand
            };

            Color accent = CategoryAccent(item.Category);
            bool hasOpts = CommandOptionsRegistry.HasOptions(item.Id);
            bool hovered = false;

            card.Paint += delegate(object s, PaintEventArgs e)
            {
                e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
                e.Graphics.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;

                Color fill = hovered ? BgCardHover : BgCard;
                Color border = hovered ? Color.FromArgb(71, 85, 105) : BorderCol;
                PaintRoundedSurface(e.Graphics, card, BgCanvas, fill, border, 10, 1f);

                // Accent badge pill
                Rectangle badgeRect = new Rectangle(14, 14, 48, 28);
                using (GraphicsPath bp = CreateRoundedRect(badgeRect, 7))
                using (SolidBrush bb = new SolidBrush(Color.FromArgb(28, accent.R, accent.G, accent.B)))
                {
                    e.Graphics.FillPath(bb, bp);
                }
                TextRenderer.DrawText(e.Graphics, item.Id, new Font("Consolas", 9.5f, FontStyle.Bold),
                    badgeRect, accent, TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter);

                // Tag pill top-right
                string tagText = hasOpts ? (item.Tag + " • " + Loc.HeroOptionsLabel) : item.Tag;
                Font tagFont = new Font("Segoe UI", 7.25f, FontStyle.Bold);
                Size tagSz = TextRenderer.MeasureText(tagText, tagFont);
                int pillW = Math.Min(110, tagSz.Width + 14);
                Rectangle tagRect = new Rectangle(card.Width - 14 - pillW, 17, pillW, 20);
                using (GraphicsPath tp = CreateRoundedRect(tagRect, 10))
                using (SolidBrush tb = new SolidBrush(Color.FromArgb(30, 41, 56)))
                {
                    e.Graphics.FillPath(tb, tp);
                }
                TextRenderer.DrawText(e.Graphics, tagText, tagFont, tagRect, TextSecondary,
                    TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis);

                // Title
                Rectangle titleRect = new Rectangle(72, 16, Math.Max(80, tagRect.Left - 80), 22);
                TextRenderer.DrawText(e.Graphics, item.Name, new Font("Segoe UI", 9.75f, FontStyle.Bold),
                    titleRect, hovered ? Color.White : TextPrimary,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis);

                // Description
                Rectangle descRect = new Rectangle(16, 50, Math.Max(100, card.Width - 32), 44);
                TextRenderer.DrawText(e.Graphics, item.Description, new Font("Segoe UI", 8.5f, FontStyle.Regular),
                    descRect, TextSecondary,
                    TextFormatFlags.Left | TextFormatFlags.Top | TextFormatFlags.WordBreak | TextFormatFlags.EndEllipsis);
            };

            card.MouseEnter += delegate { hovered = true; card.Invalidate(); };
            card.MouseLeave += delegate { hovered = false; card.Invalidate(); };
            CommandItem captured = item;
            card.Click += delegate { LaunchCommand(captured); };

            return card;
        }

        private TaskResourceGroup ClassifyTaskGroup(CommandItem item, LaunchSpec spec)
        {
            string id = (item.Id ?? "").ToUpperInvariant();
            string args = (spec != null && spec.Arguments != null) ? spec.Arguments.ToLowerInvariant() : "";
            string env = (spec != null && spec.Env != null) ? spec.Env.ToLowerInvariant() : "";

            if (id == "WU" || id == "DT") return TaskResourceGroup.UiService;

            if (id == "ANR" || id == "ANA" || id == "ANI" || id == "ANX" || id == "ANH")
            {
                if (args.Contains("--llm ollama-cloud") || args.Contains("--llm claude") || args.Contains("--llm openai"))
                    return TaskResourceGroup.Read;
                return TaskResourceGroup.LocalLlm;
            }

            if (env == "gpu" || args.StartsWith("train_") || id == "TR" || id == "RL" || id == "HYB"
                || id == "SS" || id == "VR" || id == "TA" || id == "TAH" || id == "TP" || id == "TL"
                || id == "AR" || id == "OPT" || id == "BT" || id == "WFO" || id == "ML" || id == "CAL"
                || id == "RC" || id == "OS")
                return TaskResourceGroup.GpuTrain;

            if (id == "2" || id == "3" || id == "4" || id == "4H" || id == "AL" || id == "DF"
                || id == "REPAIR" || id == "SELF_UPDATE")
                return TaskResourceGroup.DbWrite;

            return TaskResourceGroup.Read;
        }

        private TaskSession FindConflictingTask(CommandItem item, TaskResourceGroup grp)
        {
            string id = (item.Id ?? "").ToUpperInvariant();
            if (grp == TaskResourceGroup.UiService || grp == TaskResourceGroup.Read)
                return null;

            foreach (TaskSession t in tasks)
            {
                if (!t.IsRunning) continue;
                string tid = (t.Item.Id ?? "").ToUpperInvariant();
                if (id == "SELF_UPDATE" || tid == "SELF_UPDATE")
                    return t;
                if (grp == TaskResourceGroup.LocalLlm && (t.Group == TaskResourceGroup.LocalLlm || t.Group == TaskResourceGroup.GpuTrain))
                    return t;
                if (grp == TaskResourceGroup.GpuTrain && (t.Group == TaskResourceGroup.GpuTrain || t.Group == TaskResourceGroup.LocalLlm))
                    return t;
                if (grp == TaskResourceGroup.DbWrite && t.Group == TaskResourceGroup.DbWrite)
                {
                    if (tid == id || ((tid == "2" || tid == "4") && (id == "2" || id == "4")))
                        return t;
                }
            }
            return null;
        }

        private int CountRunningTasks()
        {
            int n = 0;
            foreach (TaskSession t in tasks)
                if (t.IsRunning) n++;
            return n;
        }

        private void UpdateHeroTasksBadge()
        {
            if (btnHeroTasks == null) return;
            int running = CountRunningTasks();
            bool show = running > 1 || (running == 1 && (activeTask == null || !activeTask.IsRunning));
            btnHeroTasks.Visible = show;
            if (show)
            {
                btnHeroTasks.Text = Loc.ActiveTasksBadge(running);
                btnHeroTasks.Invalidate();
            }
            LayoutHeroCard();
        }

        private void AddTaskTabButton(TaskSession session)
        {
            Button btn = new Button
            {
                FlatStyle = FlatStyle.Flat,
                Height = 24,
                AutoSize = true,
                AutoSizeMode = AutoSizeMode.GrowAndShrink,
                Padding = new Padding(6, 0, 6, 0),
                Margin = new Padding(0, 1, 6, 0),
                Font = new Font("Segoe UI", 8f, FontStyle.Bold),
                Cursor = Cursors.Hand,
                BackColor = BgCard,
                ForeColor = TextSecondary
            };
            btn.FlatAppearance.BorderSize = 1;
            btn.FlatAppearance.BorderColor = BorderCol;
            btn.Click += delegate { SelectTask(session); };
            btn.MouseUp += delegate(object s, MouseEventArgs me)
            {
                if (me.Button == MouseButtons.Right && !session.IsRunning)
                    RemoveFinishedTask(session);
            };
            session.TabButton = btn;
            taskTabsBar.Controls.Add(btn);
            taskTabsBar.Visible = tasks.Count > 0;
            RefreshTaskTabLabels();
        }

        private void RemoveFinishedTask(TaskSession session)
        {
            if (session == null || session.IsRunning) return;
            tasks.Remove(session);
            if (session.TabButton != null)
            {
                taskTabsBar.Controls.Remove(session.TabButton);
                session.TabButton.Dispose();
                session.TabButton = null;
            }
            taskTabsBar.Visible = tasks.Count > 0;
            if (activeTask == session)
            {
                TaskSession next = tasks.Count > 0 ? tasks[tasks.Count - 1] : null;
                if (next != null) SelectTask(next);
                else
                {
                    activeTask = null;
                    txtLog.Clear();
                    AppendWelcomeLog();
                    SyncHeroToActiveTask();
                }
            }
            UpdateHeroTasksBadge();
        }

        private void RefreshTaskTabLabels()
        {
            foreach (TaskSession t in tasks)
            {
                if (t.TabButton == null) continue;
                string mark = t.IsRunning ? "●" : (t.ExitCode == 0 ? "✓" : "✗");
                string shortId = string.IsNullOrEmpty(t.Item.Id) ? ("#" + t.TaskId) : t.Item.Id;
                string label = t.IsRunning
                    ? string.Format("{0} {1} {2}", mark, shortId, FormatElapsed(t.Watch))
                    : string.Format("{0} {1}", mark, shortId);
                t.TabButton.Text = label;

                bool isSel = (t == activeTask);
                t.TabButton.BackColor = isSel ? Color.FromArgb(30, 41, 59) : Color.FromArgb(15, 23, 42);
                t.TabButton.ForeColor = t.IsRunning
                    ? (isSel ? AccentEmerald : Color.FromArgb(110, 231, 183))
                    : (t.ExitCode == 0 ? (isSel ? Color.White : TextSecondary) : AccentRed);
                t.TabButton.FlatAppearance.BorderColor = isSel ? AccentIndigo : BorderCol;
            }
        }

        private void SelectTask(TaskSession session)
        {
            if (session == null) return;
            activeTask = session;

            txtLog.SuspendLayout();
            txtLog.Clear();
            currentLineStart = 0;
            currentColor = session.CurrentColor;
            for (int i = 0; i < session.Chunks.Count; i++)
            {
                LogChunk ch = session.Chunks[i];
                txtLog.SelectionStart = txtLog.TextLength;
                txtLog.SelectionLength = 0;
                txtLog.SelectionColor = ch.Color;
                txtLog.AppendText(ch.Text);
                if (ch.Text.EndsWith("\n"))
                    currentLineStart = txtLog.TextLength;
            }
            txtLog.SelectionStart = txtLog.TextLength;
            txtLog.SelectionLength = 0;
            txtLog.ScrollToCaret();
            txtLog.ResumeLayout();

            lastRunOutput = session.RawOutput.ToString().Trim();
            lastRunTitle = session.Item.Name;
            lastRunExitCode = session.ExitCode;
            lastRunWebRoute = session.WebRoute;

            SyncHeroToActiveTask();
            RefreshTaskTabLabels();
        }

        private void SyncHeroToActiveTask()
        {
            if (activeTask == null)
            {
                lblProcStatus.Text = Loc.StatusIdle;
                lblProcStatus.ForeColor = TextSecondary;
                lblHeroStatus.Text = Loc.StatusIdle;
                lblHeroStatus.ForeColor = TextMuted;
                lblHeroPct.Text = "";
                btnStop.Enabled = false;
                btnHeroStop.Visible = false;
                if (btnHeroResult != null) btnHeroResult.Visible = false;
                if (btnHeroOpenWeb != null) btnHeroOpenWeb.Visible = false;
                LayoutHeroCard();
                heroProgressTrack.Invalidate();
                return;
            }

            if (activeTask.IsRunning)
            {
                string runMsg = Loc.StatusRunning(activeTask.Item.Id, activeTask.Item.Name);
                lblProcStatus.Text = runMsg;
                lblProcStatus.ForeColor = AccentEmerald;
                lblHeroStatus.Text = string.IsNullOrEmpty(activeTask.StatusText) ? runMsg : activeTask.StatusText;
                lblHeroStatus.ForeColor = AccentEmerald;
                btnStop.Enabled = true;
                btnHeroStop.Visible = true;
                if (btnHeroResult != null) btnHeroResult.Visible = false;
                if (btnHeroOpenWeb != null) btnHeroOpenWeb.Visible = false;
                UpdateHeroProgressLabel();
            }
            else
            {
                lblProcStatus.Text = activeTask.StatusText;
                lblProcStatus.ForeColor = activeTask.StatusColor;
                lblHeroStatus.Text = activeTask.StatusText;
                lblHeroStatus.ForeColor = activeTask.StatusColor;
                lblHeroPct.Text = activeTask.FinalPctText;
                lblHeroPct.ForeColor = activeTask.StatusColor;
                btnStop.Enabled = false;
                btnHeroStop.Visible = false;
                lastRunOutput = activeTask.RawOutput.ToString().Trim();
                lastRunTitle = activeTask.Item.Name;
                lastRunExitCode = activeTask.ExitCode;
                lastRunWebRoute = activeTask.WebRoute;
                if (btnHeroResult != null) btnHeroResult.Visible = !string.IsNullOrEmpty(lastRunOutput);
                if (btnHeroOpenWeb != null) btnHeroOpenWeb.Visible = !string.IsNullOrEmpty(lastRunWebRoute);
            }
            LayoutHeroCard();
            heroProgressTrack.Invalidate();
        }

        private void LaunchCommand(CommandItem item)
        {
            if (item.Id.Equals("WU", StringComparison.OrdinalIgnoreCase) && IsPortListening(8000))
            {
                AppendLog("    [WebUI] Server already running at http://127.0.0.1:8000\n", AccentEmerald);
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
                        return;
                    spec = dlg.ResultSpec;
                }
            }

            TaskResourceGroup grp = ClassifyTaskGroup(item, spec);
            TaskSession conflict = FindConflictingTask(item, grp);
            if (conflict != null)
            {
                DialogResult dr = MessageBox.Show(
                    Loc.TaskConflictPrompt(conflict.Item.Name, item.Name),
                    Loc.ProcessBusyTitle, MessageBoxButtons.YesNo, MessageBoxIcon.Question);
                if (dr == DialogResult.Yes) StopTask(conflict);
                else return;
            }

            // Cap finished history tabs at 12
            while (tasks.Count >= 12)
            {
                TaskSession oldestDone = null;
                foreach (TaskSession t in tasks)
                {
                    if (!t.IsRunning && t != activeTask) { oldestDone = t; break; }
                }
                if (oldestDone != null) RemoveFinishedTask(oldestDone);
                else break;
            }

            string pyPath = CommandRegistry.ResolvePython(spec.Env);
            TaskSession session = new TaskSession
            {
                TaskId = nextTaskId++,
                Item = item,
                Spec = spec,
                Group = grp,
                IsRunning = true,
                WebRoute = GetWebRouteForCommand(item.Id),
                StatusText = Loc.StatusRunning(item.Id, item.Name),
                StatusColor = AccentEmerald
            };
            session.Watch.Restart();
            tasks.Add(session);

            bool keepCurrentFocus = (grp == TaskResourceGroup.UiService && activeTask != null && activeTask.IsRunning);
            AddTaskTabButton(session);
            if (!keepCurrentFocus)
                SelectTask(session);
            else
                UpdateHeroTasksBadge();

            AppendTaskHeader(session, Loc.StatusStart(item.Name, spec.Arguments, pyPath), AccentEmerald);
            if (item.Id.Equals("WU", StringComparison.OrdinalIgnoreCase))
            {
                AppendTaskHeader(session, Loc.WebUiAutoPrompt, Color.FromArgb(99, 102, 241));
                ThreadPool.QueueUserWorkItem(delegate
                {
                    bool launched = false;
                    for (int i = 0; i < 40; i++)
                    {
                        Thread.Sleep(300);
                        if (IsPortListening(8000))
                        {
                            Loc.OpenBrowser("http://127.0.0.1:8000");
                            launched = true;
                            break;
                        }
                    }
                    if (!launched) Loc.OpenBrowser("http://127.0.0.1:8000");
                });
            }

            if (!progressTimer.Enabled) progressTimer.Start();
            UpdateHeroTasksBadge();

            try
            {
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

                Process proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
                session.Proc = proc;
                proc.Exited += delegate
                {
                    int code = 0;
                    try { code = proc.ExitCode; } catch { }
                    if (!this.IsDisposed && this.IsHandleCreated)
                    {
                        this.BeginInvoke(new Action(delegate
                        {
                            if (!session.IsRunning) return;
                            session.IsRunning = false;
                            session.ExitCode = code;
                            session.Watch.Stop();
                            AppendTaskHeader(session, "\n" + Loc.StatusFinished(item.Name, code), Color.FromArgb(56, 189, 248));
                            session.ProgressPercent = (code == 0) ? 100.0 : -1.0;
                            session.FinalPctText = (code == 0) ? "100%" : "";
                            session.StatusText = code == 0
                                ? (Loc.CurrentLanguage == AppLanguage.RU ? "Готово: " + item.Name : "Done: " + item.Name)
                                : (Loc.CurrentLanguage == AppLanguage.RU ? "Ошибка (код " + code + ")" : "Exited with code " + code);
                            session.StatusColor = code == 0 ? AccentEmerald : AccentAmber;

                            if (CountRunningTasks() == 0) progressTimer.Stop();
                            if (session.Group == TaskResourceGroup.UiService && code == 0)
                            {
                                RemoveFinishedTask(session);
                                return;
                            }
                            if (activeTask == session) SyncHeroToActiveTask();
                            RefreshTaskTabLabels();
                            UpdateHeroTasksBadge();

                            if (item.Id == "SELF_UPDATE" && code == 0)
                            {
                                HandleSelfUpdateCompleted();
                            }
                            else if (code != 0 && activeTask == session)
                            {
                                ToggleConsoleDrawer(true);
                            }
                            else if (IsReportCommand(item.Id) && activeTask == session && session.RawOutput.Length > 0)
                            {
                                ShowLastResultDialog();
                            }
                        }));
                    }
                };

                proc.Start();
                StartStreamReader(session, proc.StandardOutput, false, "AtratusStdOut_" + session.TaskId);
                StartStreamReader(session, proc.StandardError, true, "AtratusStdErr_" + session.TaskId);
            }
            catch (Exception ex)
            {
                session.IsRunning = false;
                session.ExitCode = -1;
                session.Watch.Stop();
                string errPrefix = Loc.CurrentLanguage == AppLanguage.RU ? "[ОШИБКА] " : "[ERROR] ";
                AppendTaskHeader(session, errPrefix + ex.Message + "\n", AccentRed);
                session.StatusText = Loc.CurrentLanguage == AppLanguage.RU ? "Ошибка запуска" : "Launch error";
                session.StatusColor = AccentRed;
                if (CountRunningTasks() == 0) progressTimer.Stop();
                if (activeTask == session)
                {
                    SyncHeroToActiveTask();
                    ToggleConsoleDrawer(true);
                }
                RefreshTaskTabLabels();
                UpdateHeroTasksBadge();
            }
        }

        private void AppendTaskHeader(TaskSession session, string text, Color col)
        {
            if (string.IsNullOrEmpty(text)) return;
            text = text.Replace("\a", "").Replace("\x07", "");
            session.Chunks.Add(new LogChunk(text, col));
            session.ChunksCharCount += text.Length;
            session.LineStartChunkIdx = session.Chunks.Count;
            if (activeTask == session)
                AppendLog(text, col);
        }

        private void StartStreamReader(TaskSession session, StreamReader reader, bool isStderr, string threadName)
        {
            Thread t = new Thread(new ThreadStart(delegate
            {
                try
                {
                    char[] buf = new char[512];
                    int n;
                    while ((n = reader.Read(buf, 0, buf.Length)) > 0)
                    {
                        string text = new string(buf, 0, n);
                        if (!this.IsDisposed && this.IsHandleCreated)
                        {
                            this.BeginInvoke(new Action(delegate { AppendStreamingChunk(session, text, isStderr); }));
                        }
                    }
                }
                catch { }
            }))
            {
                IsBackground = true,
                Name = threadName
            };
            t.Start();
        }

        private string FormatElapsed(Stopwatch sw)
        {
            TimeSpan ts = sw != null ? sw.Elapsed : TimeSpan.Zero;
            if (ts.TotalHours >= 1.0)
                return string.Format("{0:00}:{1:00}:{2:00}", (int)ts.TotalHours, ts.Minutes, ts.Seconds);
            return string.Format("{0:00}:{1:00}", ts.Minutes, ts.Seconds);
        }

        private void UpdateHeroProgressLabel()
        {
            if (activeTask == null || !activeTask.IsRunning) return;
            string elapsed = FormatElapsed(activeTask.Watch);
            if (activeTask.ProgressPercent >= 0.0)
            {
                int pctInt = (int)Math.Round(Math.Max(0.0, Math.Min(100.0, activeTask.ProgressPercent)));
                lblHeroPct.Text = string.Format("{0}% · {1}", pctInt, elapsed);
                lblHeroPct.ForeColor = AccentEmerald;
            }
            else
            {
                lblHeroPct.Text = elapsed;
                lblHeroPct.ForeColor = TextSecondary;
            }
        }

        private void ParseProgressFromSegment(TaskSession session, string rawSegment)
        {
            if (session == null || !session.IsRunning || string.IsNullOrEmpty(rawSegment)) return;
            string clean = AnsiRegex.Replace(rawSegment, "").Trim();
            if (clean.Length < 2) return;

            var pm = PctRegex.Match(clean);
            if (pm.Success)
            {
                double v;
                if (double.TryParse(pm.Groups[1].Value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out v) && v >= 0.0 && v <= 100.0)
                {
                    session.ProgressPercent = v;
                    if (activeTask == session) UpdateHeroProgressLabel();
                }
            }
            else
            {
                var fm = FracRegex.Match(clean);
                if (fm.Success)
                {
                    int done, total;
                    if (int.TryParse(fm.Groups[1].Value, out done) && int.TryParse(fm.Groups[2].Value, out total) && total >= 2 && done >= 0 && done <= total)
                    {
                        session.ProgressPercent = (100.0 * done) / total;
                        if (activeTask == session) UpdateHeroProgressLabel();
                    }
                }
            }

            string summary = clean.Replace("\t", " ");
            while (summary.Contains("  ")) summary = summary.Replace("  ", " ");
            if (summary.Length >= 4 && !summary.StartsWith("---") && !summary.StartsWith("==="))
            {
                if (summary.Length > 54) summary = summary.Substring(0, 51) + "...";
                session.StatusText = string.IsNullOrEmpty(session.Item.Name) ? summary : (session.Item.Name + " · " + summary);
                if (activeTask == session) lblHeroStatus.Text = session.StatusText;
            }
        }

        private void StopCurrentProcess()
        {
            if (activeTask != null && activeTask.IsRunning)
                StopTask(activeTask);
        }

        private void StopTask(TaskSession session)
        {
            if (session == null || !session.IsRunning) return;
            try
            {
                AppendTaskHeader(session, Loc.CurrentLanguage == AppLanguage.RU ? "\n[СТОП] Остановка...\n" : "\n[STOP] Stopping...\n", AccentRed);
                if (session.Proc != null && !session.Proc.HasExited)
                {
                    session.Proc.Kill();
                    session.Proc.WaitForExit(1000);
                }
            }
            catch { }
            finally
            {
                session.IsRunning = false;
                session.ExitCode = -1;
                session.Watch.Stop();
                AppendTaskHeader(session, Loc.StatusStopped(session.Item.Name), AccentAmber);
                session.StatusText = Loc.CurrentLanguage == AppLanguage.RU ? "Остановлено: " + session.Item.Name : "Stopped: " + session.Item.Name;
                session.StatusColor = TextMuted;
                session.FinalPctText = "";
                session.ProgressPercent = -1.0;
                if (CountRunningTasks() == 0) progressTimer.Stop();
                if (activeTask == session) SyncHeroToActiveTask();
                RefreshTaskTabLabels();
                UpdateHeroTasksBadge();
            }
        }

        private void StopAllTasks()
        {
            foreach (TaskSession t in tasks)
            {
                if (t.IsRunning && t.Proc != null)
                {
                    try
                    {
                        if (!t.Proc.HasExited)
                        {
                            t.Proc.Kill();
                            t.Proc.WaitForExit(500);
                        }
                    }
                    catch { }
                    t.IsRunning = false;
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

        private void AppendTaskChunk(TaskSession session, string text, Color col, bool isLive)
        {
            if (string.IsNullOrEmpty(text)) return;
            session.Chunks.Add(new LogChunk(text, col));
            session.ChunksCharCount += text.Length;
            if (session.ChunksCharCount > 260000)
            {
                int drop = 0;
                int droppedChars = 0;
                while (drop < session.Chunks.Count && droppedChars < 80000)
                {
                    droppedChars += session.Chunks[drop].Text.Length;
                    drop++;
                }
                if (drop > 0)
                {
                    session.Chunks.RemoveRange(0, drop);
                    session.ChunksCharCount = Math.Max(0, session.ChunksCharCount - droppedChars);
                    session.LineStartChunkIdx = Math.Max(0, session.LineStartChunkIdx - drop);
                }
            }
            if (isLive)
                AppendTextInternal(text, col);
        }

        private void AppendStreamingChunk(TaskSession session, string text, bool isStderr)
        {
            if (session == null || string.IsNullOrEmpty(text) || this.IsDisposed || !this.IsHandleCreated) return;
            text = text.Replace("\a", "").Replace("\x07", "");
            if (text.Length == 0) return;

            bool isLive = (activeTask == session);

            if (session.RawOutput.Length < 400000)
            {
                string clean = AnsiRegex.Replace(text, "");
                session.RawOutput.Append(clean.Replace("\r\n", "\n").Replace("\r", "\n"));
            }

            int i = 0;
            while (i < text.Length)
            {
                if (text[i] == '\r')
                {
                    if (i + 1 < text.Length && text[i + 1] == '\n')
                    {
                        AppendTaskChunk(session, "\n", session.CurrentColor, isLive);
                        session.LineStartChunkIdx = session.Chunks.Count;
                        if (isLive) currentLineStart = txtLog.TextLength;
                        i += 2;
                        continue;
                    }
                    if (session.Chunks.Count > session.LineStartChunkIdx)
                    {
                        for (int k = session.LineStartChunkIdx; k < session.Chunks.Count; k++)
                            session.ChunksCharCount = Math.Max(0, session.ChunksCharCount - session.Chunks[k].Text.Length);
                        session.Chunks.RemoveRange(session.LineStartChunkIdx, session.Chunks.Count - session.LineStartChunkIdx);
                    }
                    if (isLive && txtLog.TextLength > currentLineStart)
                    {
                        txtLog.Select(currentLineStart, txtLog.TextLength - currentLineStart);
                        txtLog.SelectedText = "";
                    }
                    i++;
                    continue;
                }
                if (text[i] == '\n')
                {
                    AppendTaskChunk(session, "\n", session.CurrentColor, isLive);
                    session.LineStartChunkIdx = session.Chunks.Count;
                    if (isLive) currentLineStart = txtLog.TextLength;
                    i++;
                    continue;
                }
                int nextCr = text.IndexOfAny(new char[] { '\r', '\n' }, i);
                int segLen = (nextCr >= 0) ? (nextCr - i) : (text.Length - i);
                string seg = text.Substring(i, segLen);
                RenderSegmentWithAnsi(session, seg, isStderr, isLive);
                ParseProgressFromSegment(session, seg);
                i += segLen;
            }

            if (isLive)
            {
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
        }

        private void RenderSegmentWithAnsi(TaskSession session, string segment, bool isStderr, bool isLive)
        {
            var matches = AnsiRegex.Matches(segment);
            if (matches.Count == 0)
            {
                AppendTaskChunk(session, segment, PickColorForLog(segment, isStderr), isLive);
                return;
            }
            int lastIdx = 0;
            foreach (System.Text.RegularExpressions.Match m in matches)
            {
                if (m.Index > lastIdx)
                    AppendTaskChunk(session, segment.Substring(lastIdx, m.Index - lastIdx), session.CurrentColor, isLive);
                if (m.Groups[2].Value == "m")
                    ApplyAnsiColor(session, m.Groups[1].Value);
                lastIdx = m.Index + m.Length;
            }
            if (lastIdx < segment.Length)
                AppendTaskChunk(session, segment.Substring(lastIdx), session.CurrentColor, isLive);
        }

        private void ApplyAnsiColor(TaskSession session, string code)
        {
            if (string.IsNullOrEmpty(code) || code == "0")
            {
                session.CurrentColor = Color.FromArgb(203, 213, 225);
                return;
            }
            foreach (string p in code.Split(';'))
            {
                int val;
                if (!int.TryParse(p, out val)) continue;
                switch (val)
                {
                    case 0: session.CurrentColor = Color.FromArgb(203, 213, 225); break;
                    case 31: case 91: session.CurrentColor = AccentRed; break;
                    case 32: case 92: session.CurrentColor = AccentEmerald; break;
                    case 33: case 93: session.CurrentColor = AccentAmber; break;
                    case 34: case 94: session.CurrentColor = Color.FromArgb(96, 165, 250); break;
                    case 36: case 96: session.CurrentColor = Color.FromArgb(56, 189, 248); break;
                    case 90: session.CurrentColor = TextMuted; break;
                }
            }
        }

        private Color PickColorForLog(string segment, bool isStderr)
        {
            string t = segment.TrimStart();
            if (t.StartsWith("INFO:", StringComparison.OrdinalIgnoreCase)) return AccentEmerald;
            if (t.StartsWith("WARNING:", StringComparison.OrdinalIgnoreCase)) return AccentAmber;
            if (t.StartsWith("ERROR:", StringComparison.OrdinalIgnoreCase) || t.StartsWith("CRITICAL:", StringComparison.OrdinalIgnoreCase) || t.StartsWith("Traceback", StringComparison.OrdinalIgnoreCase))
                return AccentRed;
            if (segment.Contains(" 200 OK") || segment.Contains(" 304 Not Modified")) return AccentEmerald;
            if (segment.Contains(" 500 ")) return AccentRed;
            return Color.FromArgb(203, 213, 225);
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
            AppendLog("Atratus Desktop Launcher\n", AccentEmerald);
            AppendLog("Select an action card above, or click Open WebUI / Daily Update & Forecast.\n", TextSecondary);
            AppendLog("---------------------------------------------------------------------------\n", BorderCol);
        }

        private void SetupTimers()
        {
            statusTimer = new System.Windows.Forms.Timer { Interval = 2500 };
            statusTimer.Tick += delegate { CheckWebUIStatus(); };
            statusTimer.Start();

            progressTimer = new System.Windows.Forms.Timer { Interval = 16 };
            progressTimer.Tick += delegate
            {
                if (CountRunningTasks() > 0)
                {
                    if (activeTask != null && activeTask.IsRunning)
                        heroProgressTrack.Invalidate();
                    long ms = uiClock.ElapsedMilliseconds;
                    if (ms - lastMetaTickMs >= 500)
                    {
                        lastMetaTickMs = ms;
                        UpdateHeroProgressLabel();
                        RefreshTaskTabLabels();
                    }
                }
            };

            CheckWebUIStatus();
        }

        private void TriggerWebUiAction()
        {
            if (IsPortListening(8000))
            {
                Loc.OpenBrowser("http://127.0.0.1:8000");
                return;
            }
            CommandItem wu = CommandRegistry.Find("WU");
            if (wu != null) LaunchCommand(wu);
            else Loc.OpenBrowser("http://127.0.0.1:8000");
        }

        private bool IsPortListening(int port)
        {
            try
            {
                using (TcpClient tcp = new TcpClient())
                {
                    IAsyncResult ar = tcp.BeginConnect("127.0.0.1", port, null, null);
                    if (ar.AsyncWaitHandle.WaitOne(250) && tcp.Connected)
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
            if (Interlocked.CompareExchange(ref webCheckInFlight, 1, 0) != 0)
                return;
            ThreadPool.QueueUserWorkItem(delegate
            {
                try
                {
                    bool up = IsPortListening(8000);
                    if (this.IsDisposed || !this.IsHandleCreated) return;
                    this.BeginInvoke(new Action(delegate
                    {
                        if (!webStatusInitialized || up != isWebUp)
                        {
                            webStatusInitialized = true;
                            isWebUp = up;
                            lblWebPill.Text = isWebUp ? Loc.WebUiOnline : Loc.WebUiOffline;
                            btnHeroWebUi.Text = isWebUp ? Loc.OpenBrowserBtn : Loc.LaunchWebUiBtn;
                            lblWebPill.Invalidate();
                            btnHeroWebUi.Invalidate();
                        }
                    }));
                }
                catch { }
                finally
                {
                    Interlocked.Exchange(ref webCheckInFlight, 0);
                }
            });
        }

        private static string GetWebRouteForCommand(string id)
        {
            if (string.IsNullOrEmpty(id)) return "";
            switch (id.ToUpperInvariant())
            {
                case "N": return "/news";
                case "H": return "/performance";
                case "L": return "/levels";
                case "R": return "/risk";
                case "C": return "/correlations";
                case "P": return "/portfolio";
                case "D": return "/market";
                case "RL":
                case "RLS": return "/rl";
                case "AN":
                case "ANB":
                case "ANF":
                case "ANR":
                case "ANA": return "/analyst";
                case "SS": return "/sessions";
                case "HY": return "/hybrid";
                case "RM": return "/strength";
                case "4H":
                case "HREC": return "/intraday";
                case "LIVE":
                case "AL": return "/live";
                case "2":
                case "3": return "/";
                default: return "";
            }
        }

        private static bool IsReportCommand(string id)
        {
            if (string.IsNullOrEmpty(id)) return false;
            switch (id.ToUpperInvariant())
            {
                case "N":
                case "H":
                case "L":
                case "Q":
                case "R":
                case "C":
                case "WL":
                case "D":
                case "CONF":
                case "ANR":
                case "ANA":
                case "HREC":
                case "VR":
                case "MC":
                case "ST":
                case "W5":
                case "PF":
                case "RM":
                case "HY":
                case "PS":
                case "TR":
                case "OS":
                    return true;
                default:
                    return false;
            }
        }

        private void OpenWebRoute(string route)
        {
            string r = string.IsNullOrEmpty(route) ? "/" : (route.StartsWith("/") ? route : "/" + route);
            string url = "http://127.0.0.1:8000" + r;
            if (IsPortListening(8000))
            {
                Loc.OpenBrowser(url);
                return;
            }
            CommandItem wu = CommandRegistry.Find("WU");
            if (wu != null)
            {
                LaunchCommand(wu);
                ThreadPool.QueueUserWorkItem(delegate
                {
                    for (int i = 0; i < 40; i++)
                    {
                        Thread.Sleep(300);
                        if (IsPortListening(8000))
                        {
                            Loc.OpenBrowser(url);
                            return;
                        }
                    }
                });
            }
        }

        private void ShowLastResultDialog()
        {
            if (string.IsNullOrEmpty(lastRunOutput))
            {
                ToggleConsoleDrawer(true);
                return;
            }
            using (ResultDialog dlg = new ResultDialog(
                lastRunTitle,
                lastRunOutput,
                lastRunExitCode,
                lastRunWebRoute,
                delegate { OpenWebRoute(lastRunWebRoute); }))
            {
                dlg.ShowDialog(this);
            }
        }

        private string GetUpdateButtonLabel()
        {
            bool ru = (Loc.CurrentLanguage == AppLanguage.RU);
            if (updateAvailable)
            {
                return ru ? "Доступно обновление!" : "Update available!";
            }
            return ru ? "Обновление" : "Updates";
        }

        private void UpdateUpdateButtonTooltip()
        {
            if (uiToolTip == null || btnUpdate == null) return;
            bool ru = (Loc.CurrentLanguage == AppLanguage.RU);
            if (updateAvailable)
            {
                string tip = !string.IsNullOrEmpty(latestReleaseTag)
                    ? (ru ? ("Доступно обновление: " + latestReleaseTag) : ("Update available: " + latestReleaseTag))
                    : (ru ? "Доступно новое обновление Atratus" : "A new Atratus update is available");
                uiToolTip.SetToolTip(btnUpdate, tip);
            }
            else
            {
                uiToolTip.SetToolTip(btnUpdate, ru ? "Проверить обновления Atratus" : "Check for Atratus updates");
            }
        }

        private void CheckForUpdatesAsync(bool interactive)
        {
            if (updateCheckInFlight) return;
            updateCheckInFlight = true;

            if (interactive && btnUpdate != null)
            {
                btnUpdate.Text = Loc.CurrentLanguage == AppLanguage.RU ? "Проверка..." : "Checking...";
                btnUpdate.Invalidate();
            }

            ThreadPool.QueueUserWorkItem(delegate
            {
                string currentVer = "";
                string latestVer = "";
                string tag = "";
                string notes = "";
                string err = "";
                bool avail = false;
                try
                {
                    string py = CommandRegistry.ResolvePython("base");
                    ProcessStartInfo psi = new ProcessStartInfo
                    {
                        FileName = py,
                        Arguments = "-m core.updater --check",
                        WorkingDirectory = this.rootDir,
                        UseShellExecute = false,
                        CreateNoWindow = true,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        StandardOutputEncoding = Encoding.UTF8,
                        StandardErrorEncoding = Encoding.UTF8
                    };
                    using (Process p = Process.Start(psi))
                    {
                        string stdout = p.StandardOutput.ReadToEnd().Trim();
                        string stderr = p.StandardError.ReadToEnd().Trim();
                        p.WaitForExit(12000);
                        if (!string.IsNullOrEmpty(stdout))
                        {
                            var ser = new System.Web.Script.Serialization.JavaScriptSerializer();
                            var obj = ser.DeserializeObject(stdout) as Dictionary<string, object>;
                            if (obj != null)
                            {
                                if (obj.ContainsKey("current_version") && obj["current_version"] != null)
                                    currentVer = obj["current_version"].ToString();
                                if (obj.ContainsKey("latest_version") && obj["latest_version"] != null)
                                    latestVer = obj["latest_version"].ToString();
                                if (obj.ContainsKey("tag") && obj["tag"] != null)
                                    tag = obj["tag"].ToString();
                                if (obj.ContainsKey("notes") && obj["notes"] != null)
                                    notes = obj["notes"].ToString();
                                if (obj.ContainsKey("error") && obj["error"] != null)
                                    err = obj["error"].ToString();
                                if (obj.ContainsKey("update_available") && obj["update_available"] is bool)
                                    avail = (bool)obj["update_available"];
                            }
                        }
                        else if (!string.IsNullOrEmpty(stderr))
                        {
                            err = stderr;
                        }
                    }
                }
                catch (Exception ex)
                {
                    err = ex.Message;
                }

                if (!this.IsDisposed && this.IsHandleCreated)
                {
                    this.BeginInvoke(new Action(delegate
                    {
                        updateCheckInFlight = false;
                        if (!string.IsNullOrEmpty(currentVer)) currentLocalVersion = currentVer;
                        if (!string.IsNullOrEmpty(tag)) latestReleaseTag = tag;
                        latestReleaseNotes = notes ?? "";
                        updateAvailable = avail;

                        if (btnUpdate != null)
                        {
                            btnUpdate.Text = GetUpdateButtonLabel();
                            UpdateUpdateButtonTooltip();
                            btnUpdate.Invalidate();
                        }

                        if (!interactive) return;

                        bool ru = (Loc.CurrentLanguage == AppLanguage.RU);
                        if (!string.IsNullOrEmpty(err))
                        {
                            MessageBox.Show(
                                this,
                                (ru ? "Не удалось проверить обновления:\n" : "Failed to check for updates:\n") + err,
                                ru ? "Обновление Atratus" : "Atratus Updates",
                                MessageBoxButtons.OK,
                                MessageBoxIcon.Warning);
                            return;
                        }

                        string preview = latestReleaseNotes;
                        if (preview.Length > 450) preview = preview.Substring(0, 450) + "...";

                        string prompt;
                        if (avail)
                        {
                            prompt = ru
                                ? string.Format("Доступна новая версия Atratus: {0} (установлена v{1}).\n\n{2}\n\nСкачать и установить обновление сейчас? (Ваши .env, базы данных и модели сохранятся.)",
                                    tag, currentVer, preview)
                                : string.Format("A new Atratus release is available: {0} (installed: v{1}).\n\n{2}\n\nDownload and install now? (Your .env, databases, and models will be preserved.)",
                                    tag, currentVer, preview);
                        }
                        else
                        {
                            prompt = ru
                                ? string.Format("Установлена актуальная версия v{0} (последний релиз: {1}).\n\nВсё равно синхронизировать файлы с main и пересобрать лаунчер?",
                                    currentVer, tag)
                                : string.Format("You are on the latest release v{0} (latest tag: {1}).\n\nSync latest files from main and rebuild launcher anyway?",
                                    currentVer, tag);
                        }

                        DialogResult dr = MessageBox.Show(
                            this,
                            prompt,
                            ru ? "Обновление Atratus" : "Atratus Updates",
                            MessageBoxButtons.YesNo,
                            avail ? MessageBoxIcon.Information : MessageBoxIcon.Question);

                        if (dr == DialogResult.Yes)
                        {
                            StartSelfUpdate();
                        }
                    }));
                }
                else
                {
                    updateCheckInFlight = false;
                }
            });
        }

        private void StartSelfUpdate()
        {
            if (CountRunningTasks() > 0)
            {
                bool ru = (Loc.CurrentLanguage == AppLanguage.RU);
                MessageBox.Show(
                    this,
                    ru ? "Сначала остановите все активные задачи." : "Please stop all currently running tasks first.",
                    ru ? "Обновление Atratus" : "Atratus Updates",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Information);
                return;
            }

            CommandItem updCmd = new CommandItem(
                "advanced",
                "Advanced",
                "Расширенные",
                "SELF_UPDATE",
                "Atratus Self-Update",
                "Обновление Atratus",
                "Download and apply the latest Atratus release and stage updated launcher binary.",
                "Загрузка и установка обновления Atratus с обновлением лаунчера.",
                "-m core.updater --apply --rebuild-exe",
                "UPD",
                false,
                "base");

            ToggleConsoleDrawer(true);
            LaunchCommand(updCmd);
        }

        private void HandleSelfUpdateCompleted()
        {
            bool ru = (Loc.CurrentLanguage == AppLanguage.RU);
            updateAvailable = false;
            if (btnUpdate != null)
            {
                btnUpdate.Text = GetUpdateButtonLabel();
                UpdateUpdateButtonTooltip();
                btnUpdate.Invalidate();
            }

            string stagedHub = Path.Combine(this.rootDir, "AtratusHub.exe.new");
            string curHub = Path.Combine(this.rootDir, "AtratusHub.exe");
            string stagedCli = Path.Combine(this.rootDir, "AtratusCli.exe.new");
            string curCli = Path.Combine(this.rootDir, "AtratusCli.exe");

            if (File.Exists(stagedHub))
            {
                DialogResult dr = MessageBox.Show(
                    this,
                    ru
                        ? "Обновление установлено! Перезапустить AtratusHub.exe сейчас, чтобы применить новый лаунчер?"
                        : "Update installed! Restart AtratusHub.exe now to switch to the updated launcher?",
                    ru ? "Обновление завершено" : "Update Complete",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Information);

                if (dr == DialogResult.Yes)
                {
                    try
                    {
                        string scriptPath = Path.Combine(Path.GetTempPath(), "atratus_swap_hub.bat");
                        string bat = "@echo off\r\n"
                            + "timeout /t 2 /nobreak >nul\r\n"
                            + "move /Y \"" + stagedHub + "\" \"" + curHub + "\" >nul\r\n"
                            + "if exist \"" + stagedCli + "\" move /Y \"" + stagedCli + "\" \"" + curCli + "\" >nul\r\n"
                            + "start \"\" \"" + curHub + "\"\r\n"
                            + "del \"%~f0\" >nul 2>&1\r\n";
                        File.WriteAllText(scriptPath, bat, Encoding.Default);

                        ProcessStartInfo psi = new ProcessStartInfo
                        {
                            FileName = "cmd.exe",
                            Arguments = "/c \"" + scriptPath + "\"",
                            WorkingDirectory = this.rootDir,
                            UseShellExecute = false,
                            CreateNoWindow = true,
                            WindowStyle = ProcessWindowStyle.Hidden
                        };
                        Process.Start(psi);
                        Application.Exit();
                    }
                    catch (Exception ex)
                    {
                        MessageBox.Show(
                            this,
                            (ru ? "Не удалось перезапустить лаунчер автоматически:\n" : "Could not auto-restart launcher:\n") + ex.Message,
                            "Atratus",
                            MessageBoxButtons.OK,
                            MessageBoxIcon.Warning);
                    }
                }
            }
            else
            {
                MessageBox.Show(
                    this,
                    ru ? "Обновление Atratus успешно завершено." : "Atratus update completed successfully.",
                    ru ? "Обновление завершено" : "Update Complete",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Information);
            }
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            try { StopAllTasks(); } catch { }
            try
            {
                if (IsPortListening(8000))
                {
                    var req = (System.Net.HttpWebRequest)System.Net.WebRequest.Create("http://127.0.0.1:8000/api/system/shutdown");
                    req.Method = "POST";
                    req.Timeout = 1200;
                    req.ContentLength = 0;
                    using (req.GetResponse()) { }
                }
            }
            catch { }
            base.OnFormClosing(e);
        }
    }
}
