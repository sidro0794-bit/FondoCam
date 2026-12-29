"""Dónde vive cada cosa: igual con Python que dentro del .exe."""
import os
import sys
import threading
import urllib.request

VERSION = "1.0.2"
WEB = "https://github.com/sidro0794-bit/FondoCam"
EXE = getattr(sys, "frozen", False)
RECURSOS = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__))  # iconos y miniaturas
# lo que se guarda (modelos, avatares, récords): en el .exe, en la carpeta de datos del usuario
DATOS = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "FondoCam") if EXE else RECURSOS
os.makedirs(DATOS, exist_ok=True)
_candado = threading.Lock()


def recurso(nombre):
    return os.path.join(RECURSOS, nombre)


def dato(nombre):
    return os.path.join(DATOS, nombre)


def descargar(url, ruta):
    """Baja un modelo la primera vez. Si se corta a medias, no deja un archivo roto."""
    with _candado:  # dos partes de la app pueden pedir el mismo a la vez
        if not os.path.exists(ruta):
            urllib.request.urlretrieve(url, ruta + ".tmp")
            os.replace(ruta + ".tmp", ruta)
    return ruta
