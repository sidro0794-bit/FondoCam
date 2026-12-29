# Receta de PyInstaller: deja la app en dist\FondoCam\. Se usa con crear_exe.bat
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

datos = [("fondocam.ico", "."), ("miniaturas.png", "."), ("miniaturas_acc.png", "."),
         ("miniaturas_estilos.png", "."), ("ejemplo_modelo.json", ".")]
datos += collect_data_files("mediapipe", excludes=["**/*.py", "**/*.pyi"])

a = Analysis(["fondocam.py"], datas=datos, binaries=collect_dynamic_libs("onnxruntime"),
             hiddenimports=["glcontext", "pyvirtualcam"],
             excludes=["jax", "jaxlib", "scipy", "sympy", "torch", "tensorflow", "IPython", "pytest",
                       "onnxruntime.transformers", "onnxruntime.quantization", "onnxruntime.tools"])
pyz = PYZ(a.pure)
espera = Splash("espera.png", binaries=a.binaries, datas=a.datas, always_on_top=False)
exe = EXE(pyz, a.scripts, espera, exclude_binaries=True, name="FondoCam", icon="fondocam.ico",
          console=False, upx=False, version="version.txt")
COLLECT(exe, a.binaries, a.datas, espera.binaries, name="FondoCam", upx=False)
