using System;
using System.Collections.Generic;
using System.Drawing;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace Atratus.Launcher
{
    public class OptionsDialog : Form
    {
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
            this.Size = new Size(640, 620);
            this.BackColor = Color.FromArgb(8, 11, 17);
            this.ForeColor = Color.FromArgb(240, 246, 252);
            this.Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);
            this.Text = string.Format("[{0}] {1}", item.Id, item.Name);

            BuildUi();
            RefreshVisibilityAndPreview();
        }

        private void BuildUi()
        {
            // Header
            Panel header = new Panel
            {
                Dock = DockStyle.Top,
                Height = 68,
                BackColor = Color.FromArgb(12, 16, 25),
                Padding = new Padding(16, 10, 16, 10)
            };
            header.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(Color.FromArgb(227, 162, 58), 2))
                {
                    e.Graphics.DrawLine(p, 0, header.Height - 1, header.Width, header.Height - 1);
                }
            };

            Label lblTitle = new Label
            {
                Text = string.Format("[{0}]  {1}", item.Id, item.Name),
                Font = new Font("Segoe UI", 11.5f, FontStyle.Bold),
                ForeColor = Color.FromArgb(0, 255, 163),
                Location = new Point(16, 10),
                Size = new Size(590, 24),
                AutoSize = false,
                AutoEllipsis = true
            };
            Label lblDesc = new Label
            {
                Text = item.Description,
                Font = new Font("Segoe UI", 8.5f, FontStyle.Regular),
                ForeColor = Color.FromArgb(145, 160, 182),
                Location = new Point(16, 36),
                Size = new Size(590, 22),
                AutoSize = false,
                AutoEllipsis = true
            };
            header.Controls.Add(lblTitle);
            header.Controls.Add(lblDesc);

            // Footer (preview + buttons)
            Panel footer = new Panel
            {
                Dock = DockStyle.Bottom,
                Height = 116,
                BackColor = Color.FromArgb(12, 16, 25),
                Padding = new Padding(16, 10, 16, 12)
            };
            footer.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(Color.FromArgb(28, 38, 56), 1))
                {
                    e.Graphics.DrawLine(p, 0, 0, footer.Width, 0);
                }
            };

            Label lblPrev = new Label
            {
                Text = Loc.CurrentLanguage == AppLanguage.RU ? "ПРЕДПРОСМОТР КОМАНДЫ:" : "COMMAND PREVIEW:",
                Font = new Font("Segoe UI", 7.5f, FontStyle.Bold),
                ForeColor = Color.FromArgb(0, 212, 255),
                Location = new Point(16, 8),
                AutoSize = true
            };

            txtPreview = new TextBox
            {
                Location = new Point(16, 26),
                Size = new Size(592, 34),
                ReadOnly = true,
                Multiline = true,
                BackColor = Color.FromArgb(16, 22, 33),
                ForeColor = Color.FromArgb(215, 228, 242),
                Font = new Font("Consolas", 8.5f, FontStyle.Regular),
                BorderStyle = BorderStyle.FixedSingle
            };

            btnCancel = new Button
            {
                Text = Loc.CurrentLanguage == AppLanguage.RU ? "Отмена" : "Cancel",
                Size = new Size(120, 36),
                Location = new Point(348, 68),
                BackColor = Color.FromArgb(22, 29, 42),
                ForeColor = Color.FromArgb(185, 198, 218),
                FlatStyle = FlatStyle.Flat,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
                Cursor = Cursors.Hand,
                DialogResult = DialogResult.Cancel
            };
            btnCancel.FlatAppearance.BorderColor = Color.FromArgb(42, 56, 80);

            btnLaunch = new Button
            {
                Text = Loc.CurrentLanguage == AppLanguage.RU ? "Запустить" : "Launch",
                Size = new Size(130, 36),
                Location = new Point(478, 68),
                BackColor = Color.FromArgb(14, 82, 52),
                ForeColor = Color.FromArgb(0, 255, 163),
                FlatStyle = FlatStyle.Flat,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
                Cursor = Cursors.Hand
            };
            btnLaunch.FlatAppearance.BorderColor = Color.FromArgb(0, 255, 163);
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

            // Scrollable options container
            fieldsPanel = new FlowLayoutPanel
            {
                Dock = DockStyle.Fill,
                FlowDirection = FlowDirection.TopDown,
                WrapContents = false,
                AutoScroll = true,
                BackColor = Color.FromArgb(8, 11, 17),
                Padding = new Padding(16, 12, 16, 12)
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
            int rowHeight = opt.Kind == OptionKind.Bool ? 42 : (hasHint ? 78 : 62);

            Panel row = new Panel
            {
                Size = new Size(582, rowHeight),
                Margin = new Padding(0, 0, 0, 8),
                BackColor = Color.FromArgb(14, 18, 28),
                Padding = new Padding(12, 8, 12, 8)
            };
            row.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(Color.FromArgb(26, 36, 54), 1))
                {
                    e.Graphics.DrawRectangle(p, 0, 0, row.Width - 1, row.Height - 1);
                }
            };

            CommandOption captured = opt;

            if (opt.Kind == OptionKind.Bool)
            {
                CheckBox cb = new CheckBox
                {
                    Text = opt.Label,
                    Checked = (opt.DefaultValue ?? "").Equals("true", StringComparison.OrdinalIgnoreCase),
                    ForeColor = Color.FromArgb(230, 240, 250),
                    Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
                    Location = new Point(12, 10),
                    Size = new Size(554, 24),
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
                Font = new Font("Segoe UI", 8.75f, FontStyle.Bold),
                ForeColor = Color.FromArgb(215, 226, 240),
                Location = new Point(12, 7),
                Size = new Size(554, 18),
                AutoSize = false
            };
            row.Controls.Add(lbl);

            if (opt.Kind == OptionKind.Choice)
            {
                ComboBox cmb = new ComboBox
                {
                    DropDownStyle = ComboBoxStyle.DropDownList,
                    Location = new Point(12, 27),
                    Size = new Size(556, 26),
                    BackColor = Color.FromArgb(20, 27, 40),
                    ForeColor = Color.FromArgb(240, 246, 252),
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
                    Location = new Point(12, 27),
                    Size = new Size(462, 26),
                    BackColor = Color.FromArgb(20, 27, 40),
                    ForeColor = Color.FromArgb(240, 246, 252),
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
                    Location = new Point(480, 26),
                    Size = new Size(88, 26),
                    BackColor = Color.FromArgb(20, 32, 48),
                    ForeColor = Color.FromArgb(0, 212, 255),
                    FlatStyle = FlatStyle.Flat,
                    Font = new Font("Segoe UI", 8.5f, FontStyle.Bold),
                    Cursor = Cursors.Hand
                };
                btnRefresh.FlatAppearance.BorderColor = Color.FromArgb(38, 62, 92);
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
                    Location = new Point(12, 27),
                    Size = new Size(556, 24),
                    BackColor = Color.FromArgb(20, 27, 40),
                    ForeColor = Color.FromArgb(240, 246, 252),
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
                    Font = new Font("Segoe UI", 7.75f, FontStyle.Regular),
                    ForeColor = Color.FromArgb(120, 136, 158),
                    Location = new Point(12, 55),
                    Size = new Size(556, 16),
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
