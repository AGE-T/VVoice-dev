; VibeVoice Studio — Inno Setup Installer Script
;
; Builds a native Windows installer that:
;   1. Installs embedded Python 3.12
;   2. Creates a virtual environment
;   3. Installs all Python dependencies
;   4. Installs CUDA-compatible PyTorch
;   5. Downloads the selected ASR model
;   6. Verifies installation
;   7. Creates desktop + start menu shortcuts
;   8. Launches the application
;
; The user only needs to click: Next → Next → Finish.
;
; Compile with: iscc installer\vibevoice.iss
;
; NOTE: Before compiling, you must download the Python 3.12 embeddable
; package and extract it to: native\python-3.12-embed-amd64\
; Download from: https://www.python.org/downloads/windows/
; (Look for "Windows embeddable package (64-bit)" under Python 3.12)

#define AppName "VibeVoice Studio"
#define AppVersion "1.0.0"
#define AppPublisher "VibeVoice"
#define AppURL "https://github.com/vibevoice/studio"
#define AppExeName "VibeVoiceStudio.exe"

[Setup]
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
AllowNoIcons=yes
; Output the built installer to native\dist\
OutputDir=..\dist
OutputBaseFilename=VibeVoiceStudio-{#AppVersion}-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
PrivilegesRequired=lowest
; IMPORTANT: Show the directory selection page so the user can choose
; where to install the application.
DisableDirPage=no
DisableProgramGroupPage=yes
; IMPORTANT: Set SourceDir to the parent (native/) so all Source: paths
; below are relative to native/, not native/installer/.
SourceDir=..

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop icon"; GroupDescription: "Additional shortcuts:"

[Files]
; Application source code (src/ → {app}\src\)
Source: "src\*"; DestDir: "{app}\src"; Flags: recursesubdirs ignoreversion

; Requirements file
Source: "requirements.txt"; DestDir: "{app}"; Flags: ignoreversion

; Windows launcher script
Source: "run.bat"; DestDir: "{app}"; Flags: ignoreversion

; Post-install Python setup script
Source: "setup_python.py"; DestDir: "{app}"; Flags: ignoreversion

; Application icon (optional — won't error if missing)
Source: "icon.ico"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

; Embedded Python 3.12 (you must download and extract this first)
; Download from: https://www.python.org/downloads/windows/
; Extract to: native\python-3.12-embed-amd64\
Source: "python-3.12-embed-amd64\*"; DestDir: "{app}\python"; Flags: recursesubdirs skipifsourcedoesntexist; Check: PythonEmbeddableExists

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\run.bat"; WorkingDir: "{app}"; IconFilename: "{app}\icon.ico"; Check: IconExists
Name: "{group}\{#AppName}"; Filename: "{app}\run.bat"; WorkingDir: "{app}"; Check: not IconExists
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\run.bat"; WorkingDir: "{app}"; IconFilename: "{app}\icon.ico"; Tasks: desktopicon; Check: IconExists
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\run.bat"; WorkingDir: "{app}"; Tasks: desktopicon; Check: not IconExists

[Run]
; --- Run the Python setup script if embedded Python exists ---
; This script: installs pip, installs all deps, installs PyTorch, downloads model
Filename: "{app}\python\python.exe"; Parameters: "{app}\setup_python.py"; StatusMsg: "Setting up Python environment and downloading model (this may take 10+ minutes)…"; Flags: runhidden; Check: PythonEmbeddableExists

; --- Launch application (optional, checkbox) ---
Filename: "{app}\run.bat"; Description: "Launch {#AppName}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[Code]
// Check if the Python embeddable package exists in the SOURCE directory
// (before installation). The [Files] Check: runs BEFORE files are copied,
// so we must check the source, not {app}.
function PythonEmbeddableExists(): Boolean;
begin
  Result := FileExists(ExpandConstant('{src}\python-3.12-embed-amd64\python.exe'));
end;

// Check if the icon file exists in the SOURCE directory.
function IconExists(): Boolean;
begin
  Result := FileExists(ExpandConstant('{src}\icon.ico'));
end;

function InitializeSetup(): Boolean;
begin
  Result := True;
end;
