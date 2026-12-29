@echo off
cd /d "%~dp0"
if exist "env\listo3.txt" goto abrir

echo Instalando por primera vez, tarda unos minutos...
py -3.11 -V >nul 2>&1
if errorlevel 1 (
  winget install -e --id Python.Python.3.11 --accept-package-agreements --accept-source-agreements
  echo.
  echo Python instalado. Cierra esta ventana y vuelve a abrir ABRIR.bat
  pause
  exit /b
)
if not exist "%ProgramFiles%\obs-studio" (
  winget install -e --id OBSProject.OBSStudio --accept-package-agreements --accept-source-agreements
)
if not exist "env\Scripts\python.exe" py -3.11 -m venv env
env\Scripts\python -m pip install onnxruntime-directml==1.20.1 numpy==1.26.4 opencv-contrib-python==4.10.0.84 pyvirtualcam mediapipe==0.10.21 moderngl==5.12.0
if errorlevel 1 (
  echo Ha fallado la instalacion. Copia el texto de arriba y abre un aviso (Issue) en GitHub.
  pause
  exit /b
)
echo ok> env\listo3.txt

:abrir
env\Scripts\python fondocam.py
if errorlevel 1 pause
