; packaging/windows/mantissa.iss - Mantissa-Setup.exe (Inno Setup 6): Mantissa for Windows, the folder package_app.py
; made.  The release workflow compiles it after package_app.py:
;   ISCC /DAppVersion=1.2.0 /DSourceDir=dist\Mantissa /DOutputDir=dist mantissa.iss
; Per-user (no admin): into %LOCALAPPDATA%\Programs\Mantissa, "Mantissa" in the Start menu.  The models are not in it:
; the first start finds them on the PC or downloads them (after asking) into Mantissa-data\models beside that folder,
; which an update keeps and an uninstall deletes only when asked.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef SourceDir
  #error SourceDir (the folder package_app.py made) is needed
#endif
#ifndef OutputDir
  #define OutputDir "."
#endif

[Setup]
AppId={{CAEEE227-95B2-4F46-AF6C-7F436D86E9A8}
AppName=Mantissa
AppVersion={#AppVersion}
AppVerName=Mantissa {#AppVersion}
VersionInfoVersion={#AppVersion}
AppPublisher=Mantissa
AppPublisherURL=https://github.com/Rccrd12/mantissa
AppSupportURL=https://github.com/Rccrd12/mantissa/issues
AppUpdatesURL=https://github.com/Rccrd12/mantissa/releases/latest
DefaultDirName={localappdata}\Programs\Mantissa
DefaultGroupName=Mantissa
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
DisableReadyPage=yes
; (the folder page stays: the models, ~35 GB, go beside the folder chosen there)
DisableDirPage=no
; the model and its index, beside the folder (Mantissa-data\models): asked for up front, so a full disk shows here
ExtraDiskSpaceRequired=38000000000
OutputDir={#OutputDir}
OutputBaseFilename=Mantissa-Setup
SetupIconFile={#SourceDir}\mantissa.ico
UninstallDisplayIcon={app}\mantissa.ico
UninstallDisplayName=Mantissa
Compression=lzma2/max
SolidCompression=yes
LZMANumBlockThreads=4
WizardStyle=modern
CloseApplications=yes

[Messages]
WelcomeLabel2=This installs Mantissa [ver]: big mixture-of-experts models on your own NVIDIA GPU, with a chat in your browser and an OpenAI-compatible server.%n%nYou need an NVIDIA RTX 20, 30, 40 or 50 series GPU with 8 GB of VRAM or more, the NVIDIA driver 580 or newer, 32 GB of RAM and about 40 GB free on an SSD.%n%nNothing else to install: no CUDA, Visual Studio or Python. The first start downloads the model (after asking).
SelectDirBrowseLabel=Mantissa goes into this folder, and the models (about 35 GB) into Mantissa-data beside it. A fast SSD is best. To continue, click Next.

[Tasks]
Name: "desktopicon"; Description: "A desktop shortcut"; GroupDescription: "Shortcuts:"; Flags: unchecked

[InstallDelete]
; an update: what the release before installed, so no file of it is left behind (the configs, beside, stay)
Type: filesandordirs; Name: "{app}\serve"
Type: filesandordirs; Name: "{app}\tools"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\docs"
Type: filesandordirs; Name: "{app}\third_party"
Type: filesandordirs; Name: "{app}\build"
Type: filesandordirs; Name: "{app}\build-vision"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\Mantissa"; Filename: "{app}\START-MANTISSA.bat"; WorkingDir: "{app}"; IconFilename: "{app}\mantissa.ico"; Comment: "Start Mantissa: the model, and its page in the browser"
Name: "{group}\Mantissa - set up again"; Filename: "{app}\START-MANTISSA.bat"; Parameters: "--setup"; WorkingDir: "{app}"; IconFilename: "{app}\mantissa.ico"; Comment: "Another context length or model, or the setup again"
Name: "{group}\Mantissa - check this PC"; Filename: "{cmd}"; Parameters: "/k ""{app}\START-MANTISSA.bat"" --check"; WorkingDir: "{app}"; IconFilename: "{app}\mantissa.ico"
Name: "{group}\Mantissa - speed test"; Filename: "{cmd}"; Parameters: "/k ""{app}\START-MANTISSA.bat"" --bench"; WorkingDir: "{app}"; IconFilename: "{app}\mantissa.ico"; Comment: "A standard speed test of the installed model (a few minutes); writes mantissa-bench.txt"
Name: "{group}\Mantissa folder"; Filename: "{app}"
Name: "{group}\Uninstall Mantissa"; Filename: "{uninstallexe}"
Name: "{userdesktop}\Mantissa"; Filename: "{app}\START-MANTISSA.bat"; WorkingDir: "{app}"; IconFilename: "{app}\mantissa.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\START-MANTISSA.bat"; WorkingDir: "{app}"; Description: "Start Mantissa now (the first start sets it up and asks before downloading the model)"; Flags: postinstall nowait skipifsilent shellexec

[UninstallDelete]
; what Mantissa wrote beside itself: the configs, their start scripts and logs, the reports, Python's caches
Type: files; Name: "{app}\mantissa-*.json"
Type: files; Name: "{app}\mantissa-*.log"
Type: files; Name: "{app}\mantissa-*.txt"
Type: files; Name: "{app}\run-mantissa-*.bat"
Type: files; Name: "{app}\mantissa-app.lock"
Type: files; Name: "{app}\.mantissa-*.json"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: filesandordirs; Name: "{app}\serve"
Type: filesandordirs; Name: "{app}\tools"
Type: filesandordirs; Name: "{app}\build"
Type: dirifempty; Name: "{app}"

[Code]
function NvidiaSmiAnswers(): Boolean;
var
  Code: Integer;
begin
  Result := Exec(ExpandConstant('{cmd}'), '/c nvidia-smi -L >nul 2>nul', '', SW_HIDE, ewWaitUntilTerminated, Code)
            and (Code = 0);
end;

function InitializeSetup(): Boolean;
begin
  Result := True;
  if (not WizardSilent()) and (not NvidiaSmiAnswers()) then
    Result := MsgBox('No NVIDIA GPU was found (nvidia-smi did not answer).' + #13#10#13#10 +
                     'Mantissa needs an NVIDIA GPU and its driver (580 or newer, from nvidia.com/drivers). ' +
                     'Install it anyway?', mbConfirmation, MB_YESNO) = IDYES;
end;

function ModelsDir(): String;
begin
  Result := ExtractFileDir(ExpandConstant('{app}')) + '\Mantissa-data';
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usPostUninstall) and DirExists(ModelsDir()) and (not UninstallSilent()) then
    if MsgBox('Also delete the models Mantissa downloaded?' + #13#10#13#10 + ModelsDir() + #13#10#13#10 +
              'They take tens of GB. Keep them if you will install Mantissa again: it finds them there.',
              mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      DelTree(ModelsDir(), True, True, True);
end;
