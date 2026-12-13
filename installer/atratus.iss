#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{7E8C9F2A-4B1D-4E83-9A55-6C0F2D18A4E1}
AppName=Atratus
AppVersion={#AppVersion}
AppPublisher=Atratus
AppPublisherURL=https://github.com/pavlenchichikov/Atratus
AppSupportURL=https://github.com/pavlenchichikov/Atratus/issues
AppUpdatesURL=https://github.com/pavlenchichikov/Atratus/releases
DefaultDirName={localappdata}\Atratus
DefaultGroupName=Atratus
AllowNoIcons=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=..\LICENSE
SetupIconFile=..\launcher\app.ico
UninstallDisplayIcon={app}\AtratusHub.exe
OutputDir=dist
OutputBaseFilename=Atratus-Setup-{#AppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[CustomMessages]
english.TaskEnvGroup=Python Environment Setup (isolated Python 3.12 .venv):
russian.TaskEnvGroup=Настройка Python-окружения (изолированный Python 3.12 .venv):
english.TaskEnvCpu=Install Python 3.12 + dependencies (CPU mode — smaller & works everywhere)
russian.TaskEnvCpu=Установить Python 3.12 и зависимости (CPU — меньше размер, работает везде)
english.TaskEnvCuda=Install Python 3.12 + dependencies (NVIDIA CUDA GPU mode)
russian.TaskEnvCuda=Установить Python 3.12 и зависимости (NVIDIA CUDA GPU)
english.TaskEnvSkip=Skip Python setup now (configure manually later)
russian.TaskEnvSkip=Пропустить настройку Python (установить позже вручную)
english.StatusBootstrapCpu=Installing isolated Python 3.12 and dependencies (CPU)...
russian.StatusBootstrapCpu=Установка изолированного Python 3.12 и библиотек (CPU)...
english.StatusBootstrapCuda=Installing isolated Python 3.12 and dependencies (CUDA GPU)...
russian.StatusBootstrapCuda=Установка изолированного Python 3.12 и библиотек (CUDA GPU)...
english.LaunchHub=Launch Atratus Control Hub
russian.LaunchHub=Запустить Atratus Control Hub
english.IconTerminal=Atratus Terminal
russian.IconTerminal=Atratus Терминал
english.IconRepairCpu=Repair Python Environment (CPU)
russian.IconRepairCpu=Восстановить Python-окружение (CPU)
english.IconRepairCuda=Repair Python Environment (CUDA GPU)
russian.IconRepairCuda=Восстановить Python-окружение (CUDA GPU)
english.IconUninstall=Uninstall Atratus
russian.IconUninstall=Удалить Atratus

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "env_cpu"; Description: "{cm:TaskEnvCpu}"; GroupDescription: "{cm:TaskEnvGroup}"; Flags: exclusive
Name: "env_cuda"; Description: "{cm:TaskEnvCuda}"; GroupDescription: "{cm:TaskEnvGroup}"; Flags: exclusive unchecked
Name: "env_skip"; Description: "{cm:TaskEnvSkip}"; GroupDescription: "{cm:TaskEnvGroup}"; Flags: exclusive unchecked

[Files]
Source: "stage\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Atratus"; Filename: "{app}\AtratusHub.exe"; WorkingDir: "{app}"; IconFilename: "{app}\launcher\app.ico"
Name: "{group}\{cm:IconTerminal}"; Filename: "{app}\AtratusCli.exe"; WorkingDir: "{app}"; IconFilename: "{app}\launcher\app.ico"
Name: "{group}\{cm:IconRepairCpu}"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\bootstrap_env.ps1"" -AppDir ""{app}"" -Mode cpu"; WorkingDir: "{app}"; IconFilename: "{app}\launcher\app.ico"
Name: "{group}\{cm:IconRepairCuda}"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\bootstrap_env.ps1"" -AppDir ""{app}"" -Mode cuda"; WorkingDir: "{app}"; IconFilename: "{app}\launcher\app.ico"
Name: "{group}\{cm:IconUninstall}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Atratus"; Filename: "{app}\AtratusHub.exe"; WorkingDir: "{app}"; IconFilename: "{app}\launcher\app.ico"; Tasks: desktopicon

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\bootstrap_env.ps1"" -AppDir ""{app}"" -Mode cpu -NonInteractive"; WorkingDir: "{app}"; StatusMsg: "{cm:StatusBootstrapCpu}"; Flags: waituntilterminated; Tasks: env_cpu
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\bootstrap_env.ps1"" -AppDir ""{app}"" -Mode cuda -NonInteractive"; WorkingDir: "{app}"; StatusMsg: "{cm:StatusBootstrapCuda}"; Flags: waituntilterminated; Tasks: env_cuda
Filename: "{app}\AtratusHub.exe"; Description: "{cm:LaunchHub}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\.python"
Type: filesandordirs; Name: "{app}\.uv-cache"
Type: filesandordirs; Name: "{app}\__pycache__"
