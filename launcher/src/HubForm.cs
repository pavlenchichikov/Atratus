using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Windows.Forms;

namespace Atratus.Launcher
{
    public class HubForm : Form
    {
        private Panel topPanel;
        private Panel leftPanel;
        private Panel rightPanel;
        private Label lblTitle;
        private Label lblWebStatus;
        private Label lblProcStatus;
        private Button btnOpenBrowser;
        private Button btnStop;
        private Button btnClear;
        private RichTextBox txtLog;
        private StatusStrip statusStrip;
        private ToolStripStatusLabel lblFooterStatus;

        private Process currentProc = null;
        private System.Windows.Forms.Timer statusTimer;
        private string rootDir;

        public HubForm()
        {
            this.rootDir = AppDomain.CurrentDomain.BaseDirectory;
            Directory.SetCurrentDirectory(this.rootDir);

            InitializeComponents();
            SetupTimer();
        }

        private void InitializeComponents()
        {
            this.Text = "ATRATUS CONTROL HUB - Universal Quantitative Platform";
            this.Size = new Size(1180, 780);
            this.MinimumSize = new Size(950, 600);
            this.StartPosition = FormStartPosition.CenterScreen;
            this.BackColor = Color.FromArgb(22, 27, 34);
            this.ForeColor = Color.FromArgb(240, 246, 252);
            this.Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);

            // Top Header Panel
            topPanel = new Panel();
            topPanel.Dock = DockStyle.Top;
            topPanel.Height = 70;
            topPanel.BackColor = Color.FromArgb(13, 17, 23);
            topPanel.Padding = new Padding(15, 10, 15, 10);
            this.Controls.Add(topPanel);

            lblTitle = new Label();
            lblTitle.Text = "ATRATUS QUANTITATIVE HUB";
            lblTitle.Font = new Font("Segoe UI", 14f, FontStyle.Bold);
            lblTitle.ForeColor = Color.FromArgb(0, 255, 136);
            lblTitle.AutoSize = true;
            lblTitle.Location = new Point(15, 10);
            topPanel.Controls.Add(lblTitle);

            lblProcStatus = new Label();
            lblProcStatus.Text = "Status: Idle";
            lblProcStatus.ForeColor = Color.FromArgb(139, 148, 158);
            lblProcStatus.Font = new Font("Segoe UI", 9f);
            lblProcStatus.AutoSize = true;
            lblProcStatus.Location = new Point(18, 40);
            topPanel.Controls.Add(lblProcStatus);

            lblWebStatus = new Label();
            lblWebStatus.Text = "WebUI: Checking...";
            lblWebStatus.ForeColor = Color.FromArgb(210, 153, 34);
            lblWebStatus.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);
            lblWebStatus.AutoSize = true;
            lblWebStatus.Location = new Point(340, 25);
            topPanel.Controls.Add(lblWebStatus);

            btnOpenBrowser = CreateHeaderButton("🌐 Open WebUI", Color.FromArgb(35, 134, 54), new Point(540, 16));
            btnOpenBrowser.Click += delegate { Process.Start("http://localhost:8000"); };
            topPanel.Controls.Add(btnOpenBrowser);

            btnStop = CreateHeaderButton("🛑 Stop Process", Color.FromArgb(218, 54, 51), new Point(700, 16));
            btnStop.Click += delegate { StopCurrentProcess(); };
            topPanel.Controls.Add(btnStop);

            btnClear = CreateHeaderButton("🧹 Clear Log", Color.FromArgb(48, 54, 61), new Point(860, 16));
            btnClear.Click += delegate { txtLog.Clear(); };
            topPanel.Controls.Add(btnClear);

            // Status strip
            statusStrip = new StatusStrip();
            statusStrip.BackColor = Color.FromArgb(13, 17, 23);
            lblFooterStatus = new ToolStripStatusLabel();
            lblFooterStatus.Text = string.Format("Workspace: {0} | Ready", this.rootDir);
            lblFooterStatus.ForeColor = Color.FromArgb(139, 148, 158);
            statusStrip.Items.Add(lblFooterStatus);
            this.Controls.Add(statusStrip);

            // Left Navigation Menu Panel
            leftPanel = new Panel();
            leftPanel.Dock = DockStyle.Left;
            leftPanel.Width = 340;
            leftPanel.BackColor = Color.FromArgb(22, 27, 34);
            leftPanel.AutoScroll = true;
            leftPanel.Padding = new Padding(10, 10, 10, 10);
            this.Controls.Add(leftPanel);

            // Right Log Console Panel
            rightPanel = new Panel();
            rightPanel.Dock = DockStyle.Fill;
            rightPanel.Padding = new Padding(10, 10, 10, 10);
            rightPanel.BackColor = Color.FromArgb(13, 17, 23);
            this.Controls.Add(rightPanel);

            txtLog = new RichTextBox();
            txtLog.Dock = DockStyle.Fill;
            txtLog.BackColor = Color.FromArgb(13, 17, 23);
            txtLog.ForeColor = Color.FromArgb(88, 166, 255);
            txtLog.Font = new Font("Consolas", 10f, FontStyle.Regular);
            txtLog.BorderStyle = BorderStyle.None;
            txtLog.ReadOnly = true;
            txtLog.ScrollBars = RichTextBoxScrollBars.Vertical;
            rightPanel.Controls.Add(txtLog);

            PopulateCommandButtons();

            this.FormClosing += delegate { StopCurrentProcess(); };
        }

        private Button CreateHeaderButton(string text, Color bg, Point loc)
        {
            Button btn = new Button();
            btn.Text = text;
            btn.BackColor = bg;
            btn.ForeColor = Color.White;
            btn.FlatStyle = FlatStyle.Flat;
            btn.FlatAppearance.BorderSize = 0;
            btn.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);
            btn.Size = new Size(140, 36);
            btn.Location = loc;
            btn.Cursor = Cursors.Hand;
            return btn;
        }

        private void PopulateCommandButtons()
        {
            List<CommandItem> commands = CommandRegistry.GetCommands();
            string curCategory = "";
            int currentY = 10;

            foreach (CommandItem item in commands)
            {
                if (item.Category != curCategory)
                {
                    curCategory = item.Category;
                    Label catHeader = new Label();
                    catHeader.Text = curCategory.ToUpper();
                    catHeader.Font = new Font("Segoe UI", 9f, FontStyle.Bold);
                    catHeader.ForeColor = Color.FromArgb(88, 166, 255);
                    catHeader.AutoSize = true;
                    catHeader.Location = new Point(10, currentY + 10);
                    leftPanel.Controls.Add(catHeader);
                    currentY += 34;
                }

                Button cmdBtn = new Button();
                cmdBtn.Text = string.Format("[{0}] {1}", item.Id, item.Name);
                cmdBtn.TextAlign = ContentAlignment.MiddleLeft;
                cmdBtn.BackColor = Color.FromArgb(33, 38, 45);
                cmdBtn.ForeColor = Color.FromArgb(240, 246, 252);
                cmdBtn.FlatStyle = FlatStyle.Flat;
                cmdBtn.FlatAppearance.BorderColor = Color.FromArgb(48, 54, 61);
                cmdBtn.FlatAppearance.BorderSize = 1;
                cmdBtn.Font = new Font("Segoe UI", 9f, FontStyle.Regular);
                cmdBtn.Size = new Size(300, 32);
                cmdBtn.Location = new Point(10, currentY);
                cmdBtn.Cursor = Cursors.Hand;

                CommandItem captured = item;
                cmdBtn.Click += delegate { LaunchCommand(captured); };

                leftPanel.Controls.Add(cmdBtn);
                currentY += 38;
            }
        }

        private void LaunchCommand(CommandItem item)
        {
            if (currentProc != null && !currentProc.HasExited)
            {
                DialogResult dr = MessageBox.Show(
                    "A process is currently running. Do you want to stop it and launch " + item.Name + "?",
                    "Process Active", MessageBoxButtons.YesNo, MessageBoxIcon.Question);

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
            AppendLog(string.Format("\n>>> [START] {0}\n    Command: {1}\n    Interpreter: {2}\n------------------------------------------------------------\n",
                item.Name, item.Command, pyPath), Color.FromArgb(0, 255, 136));

            lblProcStatus.Text = string.Format("Status: Running {0}...", item.Name);
            lblProcStatus.ForeColor = Color.FromArgb(0, 255, 136);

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
                    int code = currentProc != null ? currentProc.ExitCode : -1;
                    this.BeginInvoke(new Action(delegate
                    {
                        lblProcStatus.Text = "Status: Idle";
                        lblProcStatus.ForeColor = Color.FromArgb(139, 148, 158);
                        AppendLog(string.Format("\n>>> [FINISHED] {0} (Exit code: {1})\n", item.Name, code),
                            code == 0 ? Color.FromArgb(0, 255, 136) : Color.FromArgb(248, 81, 73));
                    }));
                };

                currentProc.Start();
                currentProc.BeginOutputReadLine();
                currentProc.BeginErrorReadLine();
            }
            catch (Exception ex)
            {
                lblProcStatus.Text = "Status: Error";
                lblProcStatus.ForeColor = Color.FromArgb(248, 81, 73);
                AppendLog(string.Format("[ERROR] Failed to launch: {0}\n", ex.Message), Color.FromArgb(248, 81, 73));
            }
        }

        private void StopCurrentProcess()
        {
            if (currentProc != null && !currentProc.HasExited)
            {
                try
                {
                    AppendLog("\n[STOPPING PROCESS...]\n", Color.FromArgb(248, 81, 73));
                    currentProc.Kill();
                }
                catch { }
                finally
                {
                    currentProc = null;
                    lblProcStatus.Text = "Status: Idle";
                    lblProcStatus.ForeColor = Color.FromArgb(139, 148, 158);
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

        private void SetupTimer()
        {
            statusTimer = new System.Windows.Forms.Timer();
            statusTimer.Interval = 3000;
            statusTimer.Tick += delegate { CheckWebUIStatus(); };
            statusTimer.Start();
            CheckWebUIStatus();
        }

        private void CheckWebUIStatus()
        {
            bool isUp = false;
            try
            {
                using (TcpClient tcp = new TcpClient())
                {
                    IAsyncResult ar = tcp.BeginConnect("127.0.0.1", 8000, null, null);
                    bool success = ar.AsyncWaitHandle.WaitOne(300);
                    if (success && tcp.Connected)
                    {
                        isUp = true;
                        tcp.EndConnect(ar);
                    }
                }
            }
            catch { }

            if (isUp)
            {
                lblWebStatus.Text = "WebUI: ● ONLINE (port 8000)";
                lblWebStatus.ForeColor = Color.FromArgb(0, 255, 136);
                btnOpenBrowser.Enabled = true;
            }
            else
            {
                lblWebStatus.Text = "WebUI: ○ OFFLINE";
                lblWebStatus.ForeColor = Color.FromArgb(139, 148, 158);
            }
        }
    }
}
