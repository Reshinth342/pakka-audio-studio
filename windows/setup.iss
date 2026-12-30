[Setup]
AppId=PakkaAudioStudio
AppName=Pakka Audio Studio
AppVersion=1.2.0
AppPublisher=Reshinth342
DefaultDirName={localappdata}\Programs\PakkaAudioStudio
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=PakkaAudioStudio-Setup-x64
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName=Pakka Audio Studio
[Files]
Source: "..\bundle\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{userprograms}\Pakka Audio Studio"; Filename: "{app}\runtime\python.exe"; Parameters: "-I ""{app}\launcher.py"""; WorkingDir: "{app}"
[Run]
Filename: "{app}\runtime\python.exe"; Parameters: "-I ""{app}\launcher.py"""; WorkingDir: "{app}"; Description: "Start Pakka Audio Studio"; Flags: nowait postinstall skipifsilent
