using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace Atratus.Launcher
{
    public class OptionsDialog : Form
    {
        private static readonly Color BgCanvas = Color.FromArgb(13, 17, 23);
        private static readonly Color BgHeader = Color.FromArgb(16, 21, 29);
        private static readonly Color BgCard = Color.FromArgb(22, 28, 38);
        private static readonly Color BgInput = Color.FromArgb(15, 20, 28);
        private static readonly Color BorderCol = Color.FromArgb(38, 49, 66);
        private static readonly Color TextPrimary = Color.FromArgb(240, 244, 248);
        private static readonly Color TextSecondary = Color.FromArgb(148, 163, 184);
        private static readonly Color AccentEmerald = Color.FromArgb(16, 185, 129);
        private static readonly Color AccentEmeraldHover = Color.FromArgb(5, 150, 105);

        private readonly CommandItem item;
        private readonly List<CommandOption> options;
        private readonly string rootDir;
        private readonly Dictionary<string, string> values = new Dictionary<string, string>();
        private readonly Dictionary<string, Panel> rowPanels = new Dictionary<string, Panel>();
        private readonly Dictionary<string, Control> inputControls = new Dictionary<string, Control>();
        private readonly Dictionary<string, string> lastFetchedProvider = new Dictionary<string, string>();

        private FlowLayoutPanel fieldsPanel;
        private TextBox txtPreview;
        private Button btnLaunch;
        private Button btnCancel;

        public LaunchSpec ResultSpec { get; private set; }

        public OptionsDialog(CommandItem item, List<CommandOption> options, string rootDir)
        {
            this.item = item;
            this.options = options;
            this.rootDir = rootDir;

            foreach (CommandOption opt in options)
            {
                values[opt.Key] = opt.DefaultValue ?? "";
            }

            this.AutoScaleMode = AutoScaleMode.None;
            this.DoubleBuffered = true;
            this.FormBorderStyle = FormBorderStyle.FixedDialog;
            this.MaximizeBox = false;
            this.MinimizeBox = false;
            this.StartPosition = FormStartPosition.CenterParent;
            this.Size = new Size(640, 610);
            this.BackColor = BgCanvas;
            this.ForeColor = TextPrimary;
            this.Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);
            this.Text = item.Name;

            BuildUi();
            RefreshVisibilityAndPreview();
        }

        private static GraphicsPath RoundedRect(Rectangle r, int radius)
        {
            GraphicsPath path = new GraphicsPath();
            int d = radius * 2;
            path.AddArc(r.X, r.Y, d, d, 180, 90);
            path.AddArc(r.Right - d, r.Y, d, d, 270, 90);
            path.AddArc(r.Right - d, r.Bottom - d, d, d, 0, 90);
            path.AddArc(r.X, r.Bottom - d, d, d, 90, 90);
            path.CloseFigure();
            return path;
        }

        private Button MakePillButton(string text, int w, int h, bool primary)
        {
            Button btn = new Button
            {
                Text = text,
                Size = new Size(w, h),
                FlatStyle = FlatStyle.Flat,
                Cursor = Cursors.Hand,
                Font = new Font("Segoe UI", 9.25f, primary ? FontStyle.Bold : FontStyle.Regular),
                BackColor = Color.Transparent,
                ForeColor = primary ? Color.FromArgb(6, 20, 14) : TextPrimary
            };
            btn.FlatAppearance.BorderSize = 0;
            btn.FlatAppearance.MouseDownBackColor = Color.Transparent;
            btn.FlatAppearance.MouseOverBackColor = Color.Transparent;

            bool hover = false;
            btn.MouseEnter += delegate { hover = true; btn.Invalidate(); };
            btn.MouseLeave += delegate { hover = false; btn.Invalidate(); };
            btn.Paint += delegate(object s, PaintEventArgs e)
            {
                e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
                e.Graphics.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
                using (SolidBrush bgClear = new SolidBrush(BgHeader))
                {
                    e.Graphics.FillRectangle(bgClear, btn.ClientRectangle);
                }
                Rectangle rect = new Rectangle(0, 0, btn.Width - 1, btn.Height - 1);
                Color fill = primary
                    ? (hover ? AccentEmeraldHover : AccentEmerald)
                    : (hover ? Color.FromArgb(30, 39, 54) : BgCard);
                Color border = primary ? fill : BorderCol;
                using (GraphicsPath gp = RoundedRect(rect, 8))
                using (SolidBrush br = new SolidBrush(fill))
                using (Pen pn = new Pen(border, 1f))
                {
                    e.Graphics.FillPath(br, gp);
                    e.Graphics.DrawPath(pn, gp);
                }
                TextRenderer.DrawText(e.Graphics, btn.Text, btn.Font, rect,
                    primary ? Color.FromArgb(6, 20, 14) : TextPrimary,
                    TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter);
            };
            return btn;
        }

        private void BuildUi()
        {
            Panel header = new Panel
            {
                Dock = DockStyle.Top,
                Height = 72,
                BackColor = BgHeader,
                Padding = new Padding(20, 12, 20, 12)
            };
            header.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(BorderCol, 1))
                {
                    e.Graphics.DrawLine(p, 0, header.Height - 1, header.Width, header.Height - 1);
                }
            };

            Label lblTitle = new Label
            {
                Text = item.Name,
                Font = new Font("Segoe UI", 12f, FontStyle.Bold),
                ForeColor = TextPrimary,
                Location = new Point(20, 13),
                Size = new Size(585, 24),
                AutoSize = false,
                AutoEllipsis = true
            };
            Label lblDesc = new Label
            {
                Text = item.Description,
                Font = new Font("Segoe UI", 8.75f, FontStyle.Regular),
                ForeColor = TextSecondary,
                Location = new Point(20, 40),
                Size = new Size(585, 22),
                AutoSize = false,
                AutoEllipsis = true
            };
            header.Controls.Add(lblTitle);
            header.Controls.Add(lblDesc);

            Panel footer = new Panel
            {
                Dock = DockStyle.Bottom,
                Height = 122,
                BackColor = BgHeader,
                Padding = new Padding(20, 10, 20, 12)
            };
            footer.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(BorderCol, 1))
                {
                    e.Graphics.DrawLine(p, 0, 0, footer.Width, 0);
                }
            };

            Label lblPrev = new Label
            {
                Text = Loc.CurrentLanguage == AppLanguage.RU ? "ПРЕДПРОСМОТР КОМАНДЫ" : "COMMAND PREVIEW",
                Font = new Font("Segoe UI", 7.5f, FontStyle.Bold),
                ForeColor = TextSecondary,
                Location = new Point(20, 10),
                AutoSize = true
            };

            txtPreview = new TextBox
            {
                Location = new Point(20, 28),
                Size = new Size(584, 34),
                ReadOnly = true,
                Multiline = true,
                BackColor = BgInput,
                ForeColor = Color.FromArgb(203, 213, 225),
                Font = new Font("Consolas", 8.75f, FontStyle.Regular),
                BorderStyle = BorderStyle.FixedSingle
            };

            btnCancel = MakePillButton(Loc.CurrentLanguage == AppLanguage.RU ? "Отмена" : "Cancel", 112, 36, false);
            btnCancel.Location = new Point(360, 72);
            btnCancel.DialogResult = DialogResult.Cancel;

            btnLaunch = MakePillButton(Loc.CurrentLanguage == AppLanguage.RU ? "Запустить" : "Launch", 124, 36, true);
            btnLaunch.Location = new Point(480, 72);
            btnLaunch.Click += delegate
            {
                ResultSpec = CommandOptionsRegistry.BuildLaunch(item, values);
                this.DialogResult = DialogResult.OK;
                this.Close();
            };

            footer.Controls.Add(lblPrev);
            footer.Controls.Add(txtPreview);
            footer.Controls.Add(btnCancel);
            footer.Controls.Add(btnLaunch);

            fieldsPanel = new FlowLayoutPanel
            {
                Dock = DockStyle.Fill,
                FlowDirection = FlowDirection.TopDown,
                WrapContents = false,
                AutoScroll = true,
                BackColor = BgCanvas,
                Padding = new Padding(20, 14, 20, 14)
            };

            foreach (CommandOption opt in options)
            {
                Panel row = CreateOptionRow(opt);
                rowPanels[opt.Key] = row;
                fieldsPanel.Controls.Add(row);
            }

            this.Controls.Add(fieldsPanel);
            this.Controls.Add(footer);
            this.Controls.Add(header);

            this.AcceptButton = btnLaunch;
            this.CancelButton = btnCancel;
        }

        private Panel CreateOptionRow(CommandOption opt)
        {
            bool hasHint = !string.IsNullOrEmpty(opt.Hint);
            int rowHeight = opt.Kind == OptionKind.Bool ? 46 : (hasHint ? 82 : 66);

            Panel row = new Panel
            {
                Size = new Size(578, rowHeight),
                Margin = new Padding(0, 0, 0, 10),
                BackColor = BgCanvas,
                Padding = new Padding(14, 10, 14, 10)
            };
            row.Paint += delegate(object s, PaintEventArgs e)
            {
                e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
                Rectangle rect = new Rectangle(0, 0, row.Width - 1, row.Height - 1);
                using (GraphicsPath gp = RoundedRect(rect, 10))
                using (SolidBrush br = new SolidBrush(BgCard))
                using (Pen p = new Pen(BorderCol, 1))
                {
                    e.Graphics.FillPath(br, gp);
                    e.Graphics.DrawPath(p, gp);
                }
            };

            CommandOption captured = opt;

            if (opt.Kind == OptionKind.Bool)
            {
                CheckBox cb = new CheckBox
                {
                    Text = opt.Label,
                    Checked = (opt.DefaultValue ?? "").Equals("true", StringComparison.OrdinalIgnoreCase),
                    BackColor = BgCard,
                    ForeColor = TextPrimary,
                    Font = new Font("Segoe UI", 9.5f, FontStyle.Regular),
                    Location = new Point(14, 11),
                    Size = new Size(548, 24),
                    AutoSize = false,
                    Cursor = Cursors.Hand
                };
                cb.CheckedChanged += delegate
                {
                    values[captured.Key] = cb.Checked ? "true" : "false";
                    RefreshVisibilityAndPreview();
                };
                inputControls[opt.Key] = cb;
                row.Controls.Add(cb);
                return row;
            }

            Label lbl = new Label
            {
                Text = opt.Label,
                BackColor = BgCard,
                Font = new Font("Segoe UI", 8.75f, FontStyle.Bold),
                ForeColor = TextPrimary,
                Location = new Point(14, 9),
                Size = new Size(548, 18),
                AutoSize = false
            };
            row.Controls.Add(lbl);

            if (opt.Kind == OptionKind.Choice)
            {
                ComboBox cmb = new ComboBox
                {
                    DropDownStyle = ComboBoxStyle.DropDownList,
                    Location = new Point(14, 30),
                    Size = new Size(548, 26),
                    BackColor = BgInput,
                    ForeColor = TextPrimary,
                    FlatStyle = FlatStyle.Flat,
                    Font = new Font("Segoe UI", 9.25f, FontStyle.Regular)
                };
                int selIdx = 0;
                for (int i = 0; i < opt.Choices.Count; i++)
                {
                    cmb.Items.Add(opt.Choices[i]);
                    if (opt.Choices[i].Value.Equals(opt.DefaultValue ?? "", StringComparison.OrdinalIgnoreCase))
                        selIdx = i;
                }
                if (cmb.Items.Count > 0) cmb.SelectedIndex = selIdx;
                cmb.SelectedIndexChanged += delegate
                {
                    OptionChoice ch = cmb.SelectedItem as OptionChoice;
                    values[captured.Key] = ch != null ? ch.Value : "";
                    RefreshVisibilityAndPreview();
                };
                inputControls[opt.Key] = cmb;
                row.Controls.Add(cmb);
            }
            else if (opt.Kind == OptionKind.ModelPicker)
            {
                ComboBox cmb = new ComboBox
                {
                    DropDownStyle = ComboBoxStyle.DropDown,
                    Location = new Point(14, 30),
                    Size = new Size(454, 26),
                    BackColor = BgInput,
                    ForeColor = TextPrimary,
                    FlatStyle = FlatStyle.Flat,
                    Font = new Font("Consolas", 9.25f, FontStyle.Regular),
                    Text = opt.DefaultValue ?? ""
                };
                cmb.TextChanged += delegate
                {
                    values[captured.Key] = cmb.Text.Trim();
                    UpdatePreviewOnly();
                };
                cmb.SelectedIndexChanged += delegate
                {
                    values[captured.Key] = cmb.Text.Trim();
                    UpdatePreviewOnly();
                };

                Button btnRefresh = new Button
                {
                    Text = Loc.CurrentLanguage == AppLanguage.RU ? "Список" : "Fetch",
                    Location = new Point(474, 29),
                    Size = new Size(88, 26),
                    BackColor = Color.FromArgb(30, 39, 54),
                    ForeColor = TextPrimary,
                    FlatStyle = FlatStyle.Flat,
                    Font = new Font("Segoe UI", 8.5f, FontStyle.Bold),
                    Cursor = Cursors.Hand
                };
                btnRefresh.FlatAppearance.BorderColor = BorderCol;
                btnRefresh.Click += delegate
                {
                    lastFetchedProvider[captured.Key] = "";
                    LoadModelsForOption(captured, cmb);
                };

                inputControls[opt.Key] = cmb;
                row.Controls.Add(cmb);
                row.Controls.Add(btnRefresh);
            }
            else
            {
                TextBox tb = new TextBox
                {
                    Location = new Point(14, 30),
                    Size = new Size(548, 24),
                    BackColor = BgInput,
                    ForeColor = TextPrimary,
                    BorderStyle = BorderStyle.FixedSingle,
                    Font = new Font("Consolas", 9.25f, FontStyle.Regular),
                    Text = opt.DefaultValue ?? ""
                };
                tb.TextChanged += delegate
                {
                    values[captured.Key] = tb.Text.Trim();
                    UpdatePreviewOnly();
                };
                inputControls[opt.Key] = tb;
                row.Controls.Add(tb);
            }

            if (hasHint)
            {
                Label lblHint = new Label
                {
                    Text = opt.Hint,
                    BackColor = BgCard,
                    Font = new Font("Segoe UI", 8f, FontStyle.Regular),
                    ForeColor = TextSecondary,
                    Location = new Point(14, 58),
                    Size = new Size(548, 16),
                    AutoSize = false,
                    AutoEllipsis = true
                };
                row.Controls.Add(lblHint);
            }

            return row;
        }

        private void RefreshVisibilityAndPreview()
        {
            fieldsPanel.SuspendLayout();
            foreach (CommandOption opt in options)
            {
                bool vis = opt.IsVisibleFor(values);
                if (opt.Kind == OptionKind.ModelPicker && !string.IsNullOrEmpty(opt.ProviderOptionKey))
                {
                    string prov;
                    values.TryGetValue(opt.ProviderOptionKey, out prov);
                    if (string.IsNullOrEmpty(prov) || prov.Equals("none", StringComparison.OrdinalIgnoreCase))
                        vis = false;
                }

                Panel row;
                if (rowPanels.TryGetValue(opt.Key, out row))
                {
                    row.Visible = vis;
                }

                if (vis && opt.Kind == OptionKind.ModelPicker)
                {
                    Control ctrl;
                    if (inputControls.TryGetValue(opt.Key, out ctrl) && ctrl is ComboBox)
                    {
                        LoadModelsForOption(opt, (ComboBox)ctrl);
                    }
                }
            }
            fieldsPanel.ResumeLayout();
            UpdatePreviewOnly();
        }

        private void LoadModelsForOption(CommandOption opt, ComboBox cmb)
        {
            if (string.IsNullOrEmpty(opt.ProviderOptionKey)) return;
            string prov;
            if (!values.TryGetValue(opt.ProviderOptionKey, out prov) || string.IsNullOrEmpty(prov) || prov == "none")
                return;

            string prev;
            if (lastFetchedProvider.TryGetValue(opt.Key, out prev) && prev == prov)
                return;

            lastFetchedProvider[opt.Key] = prov;
            string capturedProv = prov;

            ThreadPool.QueueUserWorkItem(delegate
            {
                List<string> fetched = CommandOptionsRegistry.FetchModels(capturedProv, rootDir);
                if (this.IsDisposed || !this.IsHandleCreated) return;
                try
                {
                    this.BeginInvoke(new Action(delegate
                    {
                        string curProv;
                        if (!values.TryGetValue(opt.ProviderOptionKey, out curProv) || curProv != capturedProv)
                            return;

                        string typed = cmb.Text;
                        cmb.Items.Clear();
                        cmb.Items.Add("");
                        foreach (string m in fetched)
                        {
                            cmb.Items.Add(m);
                        }
                        if (!string.IsNullOrEmpty(typed))
                        {
                            cmb.Text = typed;
                        }
                    }));
                }
                catch { }
            });
        }

        private void UpdatePreviewOnly()
        {
            LaunchSpec spec = CommandOptionsRegistry.BuildLaunch(item, values);
            StringBuilder sb = new StringBuilder();
            if (spec.EnvVars.Count > 0)
            {
                foreach (KeyValuePair<string, string> kv in spec.EnvVars)
                {
                    sb.Append(kv.Key).Append("=").Append(kv.Value).Append("  ");
                }
            }
            sb.Append("python [").Append(spec.Env).Append("] ").Append(spec.Arguments);
            txtPreview.Text = sb.ToString();
        }
    }
}
