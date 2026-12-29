# Crea el acceso directo de FondoCam en el escritorio
$aqui = Split-Path -Parent $MyInvocation.MyCommand.Path
$lnk = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'FondoCam.lnk'))
$pythonw = Join-Path $aqui 'env\Scripts\pythonw.exe'
if (Test-Path $pythonw) { $lnk.TargetPath = $pythonw; $lnk.Arguments = 'fondocam.py' }
else { $lnk.TargetPath = Join-Path $aqui 'ABRIR.bat' }
$lnk.WorkingDirectory = $aqui
$lnk.IconLocation = Join-Path $aqui 'fondocam.ico'
$lnk.Save()
