using System;
using System.Windows.Forms;

namespace Atratus.Launcher
{
    static class HubProgram
    {
        [STAThread]
        static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new HubForm());
        }
    }
}
