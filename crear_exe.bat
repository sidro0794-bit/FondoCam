@echo off
rem Crea dist\FondoCam.exe. Antes hay que haber abierto ABRIR.bat una vez, para que exista env\
cd /d "%~dp0"
env\Scripts\python -m pip install pyinstaller
env\Scripts\python -m PyInstaller --noconfirm FondoCam.spec
pause
