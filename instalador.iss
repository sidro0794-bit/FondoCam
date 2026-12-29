; Instalador de FondoCam (Inno Setup 6). Incluye la cámara virtual de OBS.
; /DApp=carpeta  de dónde coge la app (dist\FondoCam)      /DPrueba  instala sin permisos de administrador
#ifndef App
  #define App "dist\FondoCam"
#endif
#define Version GetVersionNumbersString(AddBackslash(App) + "FondoCam.exe")
#ifndef Clsid
  #define Clsid "{{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"
#endif

[Setup]
AppName=FondoCam
AppVersion={#Copy(Version, 1, RPos(".", Version) - 1)}
AppPublisherURL=https://github.com/sidro0794-bit/FondoCam
VersionInfoVersion={#Version}
#ifdef Prueba
AppId=FondoCamPrueba
PrivilegesRequired=lowest
#else
AppId=FondoCam
PrivilegesRequired=admin
#endif
DefaultDirName={autopf}\FondoCam
OutputDir=dist
OutputBaseFilename=FondoCam-Instalador
SetupIconFile=fondocam.ico
UninstallDisplayIcon={app}\FondoCam.exe
UninstallDisplayName=FondoCam
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
WizardStyle=modern
DisableWelcomePage=yes
DisableDirPage=yes
DisableProgramGroupPage=yes
Compression=lzma2/max
SolidCompression=yes

[Languages]
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"

[Messages]
es.ReadyLabel1=Todo listo para instalar FondoCam con su cámara virtual.
es.ReadyLabel2b=Pulsa Instalar y espera un momento.

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#App}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
; si ya estaba no se toca: puede estar usándola otra app
Source: "camara\*"; DestDir: "{app}\camara"; Flags: onlyifdoesntexist uninsrestartdelete

[Icons]
Name: "{autoprograms}\FondoCam"; Filename: "{app}\FondoCam.exe"; AppUserModelID: "FondoCam.App"
#ifndef Prueba
Name: "{autodesktop}\FondoCam"; Filename: "{app}\FondoCam.exe"; AppUserModelID: "FondoCam.App"
#endif

[Run]
Filename: "{app}\FondoCam.exe"; Description: "Abrir FondoCam"; Flags: nowait postinstall skipifsilent runasoriginaluser

[Code]
function CamaraRegistrada(Raiz: Integer): String;
begin
  if not RegQueryStringValue(Raiz, 'SOFTWARE\Classes\CLSID\' + ExpandConstant('{#Clsid}') + '\InprocServer32', '', Result) then
    Result := '';
end;

function Registrar(Raiz: Integer; Programa, Archivo: String): Boolean;
var
  Codigo: Integer;
begin
  Result := FileExists(CamaraRegistrada(Raiz));  // si ya hay una (la de OBS), se deja esa
  if not Result then
    Result := Exec(ExpandConstant(Programa), '/s "' + ExpandConstant('{app}\camara\') + Archivo + '"', '',
                   SW_HIDE, ewWaitUntilTerminated, Codigo) and (Codigo = 0);
end;

procedure Quitar(Raiz: Integer; Programa, Archivo: String);
var
  Codigo: Integer;
begin
  // solo si la cámara registrada es la nuestra, no la de un OBS instalado
  if CompareText(CamaraRegistrada(Raiz), ExpandConstant('{app}\camara\') + Archivo) = 0 then
    Exec(ExpandConstant(Programa), '/u /s "' + ExpandConstant('{app}\camara\') + Archivo + '"', '',
         SW_HIDE, ewWaitUntilTerminated, Codigo);
end;

procedure CurStepChanged(Paso: TSetupStep);
var
  Bien64, Bien32: Boolean;
begin
  if Paso = ssPostInstall then
  begin
    Bien64 := Registrar(HKLM64, '{sysnative}\regsvr32.exe', 'obs-virtualcam-module64.dll');
    Bien32 := Registrar(HKLM32, '{syswow64}\regsvr32.exe', 'obs-virtualcam-module32.dll');
    if not (Bien64 and Bien32) then
      SuppressibleMsgBox('FondoCam se ha instalado, pero no la cámara virtual. Reinicia el ordenador y vuelve a abrir este instalador.',
                         mbError, MB_OK, IDOK);
  end;
end;

procedure CurUninstallStepChanged(Paso: TUninstallStep);
begin
  if Paso = usUninstall then
  begin
    Quitar(HKLM64, '{sysnative}\regsvr32.exe', 'obs-virtualcam-module64.dll');
    Quitar(HKLM32, '{syswow64}\regsvr32.exe', 'obs-virtualcam-module32.dll');
  end;
end;
