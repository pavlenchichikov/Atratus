using System;
using System.Drawing;
using System.IO;
using System.Text;
using System.Windows.Forms;

namespace Atratus.Launcher
{
    public class ResultDialog : Form
    {
        private readonly Color BgCanvas = Color.FromArgb(13, 17, 23);
        private readonly Color BgCard = Color.FromArgb(20, 26, 36);
        private readonly Color BorderCol = Color.FromArgb(40, 50, 66);
        private readonly Color TextPrimary = Color.FromArgb(241, 245, 249);
        private readonly Color TextSecondary = Color.FromArgb(156, 168, 186);
        private readonly Color AccentEmerald = Color.FromArgb(16, 185, 129);
        private readonly Color AccentIndigo = Color.FromArgb(99, 102, 241);
        private readonly Color AccentAmber = Color.FromArgb(245, 158, 11);

        private readonly RichTextBox txtOutput;
        private readonly string rawOutput;
        private readonly string taskTitle;
        private readonly Action openWebAction;

        public ResultDialog(string title, string outputText, int exitCode, string webRoute, Action onOpenWeb)
        {
            this.taskTitle = title ?? "Result";
            this.rawOutput = outputText ?? "";
            this.openWebAction = onOpenWeb;

            bool ru = (Loc.CurrentLanguage == AppLanguage.RU);
            this.Text = (ru ? "Результат: " : "Result: ") + this.taskTitle;
            this.Size = new Size(880, 620);
            this.MinimumSize = new Size(600, 420);
            this.StartPosition = FormStartPosition.CenterParent;
            this.BackColor = BgCanvas;
            this.ForeColor = TextPrimary;
            this.Font = new Font("Segoe UI", 9.5f);

            // Header bar
            Panel header = new Panel
            {
                Dock = DockStyle.Top,
                Height = 56,
                BackColor = BgCard,
                Padding = new Padding(18, 10, 18, 10)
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
                Text = this.taskTitle,
                Font = new Font("Segoe UI", 12f, FontStyle.Bold),
                ForeColor = TextPrimary,
                AutoSize = true,
                Location = new Point(18, 9),
                BackColor = BgCard
            };

            string statusTxt = (exitCode == 0)
                ? (ru ? "Выполнено успешно" : "Completed successfully")
                : (ru ? ("Завершено с кодом " + exitCode) : ("Exited with code " + exitCode));
            Label lblStatus = new Label
            {
                Text = statusTxt,
                Font = new Font("Segoe UI", 8.5f, FontStyle.Bold),
                ForeColor = (exitCode == 0) ? AccentEmerald : AccentAmber,
                AutoSize = true,
                Location = new Point(19, 32),
                BackColor = BgCard
            };

            header.Controls.Add(lblTitle);
            header.Controls.Add(lblStatus);

            // Footer action bar
            Panel footer = new Panel
            {
                Dock = DockStyle.Bottom,
                Height = 56,
                BackColor = BgCard,
                Padding = new Padding(16, 11, 16, 11)
            };
            footer.Paint += delegate(object s, PaintEventArgs e)
            {
                using (Pen p = new Pen(BorderCol, 1))
                {
                    e.Graphics.DrawLine(p, 0, 0, footer.Width, 0);
                }
            };

            FlowLayoutPanel leftBtns = new FlowLayoutPanel
            {
                Dock = DockStyle.Left,
                AutoSize = true,
                FlowDirection = FlowDirection.LeftToRight,
                WrapContents = false,
                BackColor = BgCard
            };

            Button btnCopy = MakeButton(ru ? "Копировать" : "Copy", 112, Color.FromArgb(30, 41, 59), TextPrimary);
            btnCopy.Click += delegate
            {
                if (!string.IsNullOrEmpty(this.rawOutput))
                {
                    Clipboard.SetText(this.rawOutput);
                    btnCopy.Text = ru ? "Скопировано!" : "Copied!";
                }
            };
            leftBtns.Controls.Add(btnCopy);

            Button btnSave = MakeButton(ru ? "Сохранить .txt" : "Save .txt", 124, Color.FromArgb(30, 41, 59), TextPrimary);
            btnSave.Click += delegate { SaveToFile(ru); };
            leftBtns.Controls.Add(btnSave);

            if (!string.IsNullOrEmpty(webRoute) && this.openWebAction != null)
            {
                string webLbl = ru ? ("Открыть в WebUI (" + webRoute + ")") : ("Open in WebUI (" + webRoute + ")");
                Button btnWeb = MakeButton(webLbl, 210, AccentIndigo, Color.White);
                btnWeb.Click += delegate { this.openWebAction(); };
                leftBtns.Controls.Add(btnWeb);
            }

            Button btnClose = MakeButton(ru ? "Закрыть" : "Close", 104, AccentEmerald, Color.FromArgb(6, 20, 14));
            btnClose.Dock = DockStyle.Right;
            btnClose.Click += delegate { this.Close(); };

            footer.Controls.Add(leftBtns);
            footer.Controls.Add(btnClose);

            // Output body
            Panel bodyWrap = new Panel
            {
                Dock = DockStyle.Fill,
                BackColor = BgCanvas,
                Padding = new Padding(14)
            };

            txtOutput = new RichTextBox
            {
                Dock = DockStyle.Fill,
                ReadOnly = true,
                BackColor = Color.FromArgb(9, 12, 17),
                ForeColor = Color.FromArgb(226, 232, 240),
                BorderStyle = BorderStyle.None,
                Font = new Font("Consolas", 10f),
                WordWrap = true,
                DetectUrls = true,
                Text = string.IsNullOrWhiteSpace(this.rawOutput)
                    ? (ru ? "(Нет текстового вывода)" : "(No text output)")
                    : this.rawOutput
            };
            txtOutput.LinkClicked += delegate(object s, LinkClickedEventArgs e)
            {
                try { Loc.OpenBrowser(e.LinkText); } catch { }
            };

            bodyWrap.Controls.Add(txtOutput);

            this.Controls.Add(bodyWrap);
            this.Controls.Add(footer);
            this.Controls.Add(header);
            this.CancelButton = btnClose;
        }

        private Button MakeButton(string text, int width, Color bg, Color fg)
        {
            Button b = new Button
            {
                Text = text,
                Width = width,
                Height = 32,
                FlatStyle = FlatStyle.Flat,
                BackColor = bg,
                ForeColor = fg,
                Font = new Font("Segoe UI", 8.75f, FontStyle.Bold),
                Cursor = Cursors.Hand,
                Margin = new Padding(0, 0, 8, 0)
            };
            b.FlatAppearance.BorderSize = 1;
            b.FlatAppearance.BorderColor = BorderCol;
            return b;
        }

        private void SaveToFile(bool ru)
        {
            using (SaveFileDialog sfd = new SaveFileDialog())
            {
                sfd.Filter = "Text files (*.txt)|*.txt|All files (*.*)|*.*";
                string safeName = this.taskTitle;
                foreach (char ch in Path.GetInvalidFileNameChars()) safeName = safeName.Replace(ch, '_');
                sfd.FileName = safeName + "_" + DateTime.Now.ToString("yyyyMMdd_HHmm") + ".txt";
                if (sfd.ShowDialog(this) == DialogResult.OK)
                {
                    File.WriteAllText(sfd.FileName, this.rawOutput, Encoding.UTF8);
                    MessageBox.Show(
                        this,
                        (ru ? "Сохранено: " : "Saved: ") + sfd.FileName,
                        "Atratus",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Information);
                }
            }
        }
    }
}
