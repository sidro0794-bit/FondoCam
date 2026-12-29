@echo off
rem Crea dist\FondoCam-Instalador.exe. Antes hay que haber abierto ABRIR.bat una vez, para que exista env\
rem y tener instalado Inno Setup 6: https://jrsoftware.org/isdl.php
cd /d "%~dp0"
env\Scripts\python -m pip install pyinstaller
env\Scripts\python -m PyInstaller --noconfirm FondoCam.spec
if errorlevel 1 goto fin
"%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" instalador.iss
:fin
pause
