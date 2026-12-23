; VibeVoiceStudio_<version>_Setup.exe, compiled by tools/build.py --setup.
; Everything is inside, the models too: no download, no Python, no account.

[Setup]
AppId={{B2D4B0E1-5C0C-4B0E-9B6F-3E0B7C1A52F4}
AppName=VibeVoice Studio
AppVersion={#Version}
AppVerName=VibeVoice Studio {#Version}
AppPublisher=VibeVoice Studio
DefaultDirName={localappdata}\Programs\VibeVoice Studio
DisableDirPage=no
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
SetupArchitecture=x64
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; DirectML is part of Windows 10 1903 and newer.
MinVersion=10.0.18362
AppMutex=VibeVoiceStudio
OutputDir={#Out}
OutputBaseFilename=VibeVoiceStudio_{#Version}_Setup
SetupIconFile={#Icon}
UninstallDisplayIcon={app}\VibeVoice Studio.exe
VersionInfoVersion={#Version}
WizardStyle=modern
Compression=lzma2/fast
SolidCompression=no
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=6

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "hu"; MessagesFile: "compiler:Languages\Hungarian.isl"

[CustomMessages]
en.DataKept=VibeVoice Studio was removed. Your transcripts and settings were kept in this folder:%n%n%1%n%nDelete it if you do not need them. Live recordings are in your Music folder.
hu.DataKept=A VibeVoice Studio eltávolítva. A leirataid és a beállításaid megmaradtak ebben a mappában:%n%n%1%n%nHa nem kellenek, törölheted. Az élő felvételek a Zene mappában vannak.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"

[InstallDelete]
; Program files of an earlier version. The user's files are never here.
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\runtime"

[Files]
; Compression would make the largest file only a tenth smaller, and the installation a minute longer.
Source: "{#App}\vibevoice-models\canary\encoder.onnx.data"; DestDir: "{app}\vibevoice-models\canary"; Flags: ignoreversion nocompression
Source: "{#App}\*"; DestDir: "{app}"; Excludes: "\vibevoice-models\canary\encoder.onnx.data"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\VibeVoice Studio"; Filename: "{app}\VibeVoice Studio.exe"; WorkingDir: "{app}"; AppUserModelID: "VibeVoice.Studio"
Name: "{autodesktop}\VibeVoice Studio"; Filename: "{app}\VibeVoice Studio.exe"; WorkingDir: "{app}"; AppUserModelID: "VibeVoice.Studio"; Tasks: desktopicon

[Run]
Filename: "{app}\VibeVoice Studio.exe"; Description: "{cm:LaunchProgram,VibeVoice Studio}"; Flags: nowait postinstall skipifsilent

[Code]
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usPostUninstall) and DirExists(ExpandConstant('{userappdata}\VibeVoiceStudio')) then
    SuppressibleMsgBox(FmtMessage(CustomMessage('DataKept'), [ExpandConstant('{userappdata}\VibeVoiceStudio')]),
                       mbInformation, MB_OK, IDOK);
end;
