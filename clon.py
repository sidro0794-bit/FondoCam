"""Mi clon: graba un vídeo tuyo con una guía en pantalla y luego lo pone detrás de ti."""
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import rutas

AQUI = rutas.DATOS
ARCHIVO = os.path.join(AQUI, "clon.npz")
SALIR, PREPARADO, GRABAR, FINAL = 10, 3, 12, 7  # segundos de cada paso
TAM = (960, 540)  # tamaño al que se guarda el clon: se lee y se graba mucho más rápido
CONSEJOS = ("Entra por un lado y pasa por detrás de tu silla",
            "Saluda a la cámara o haz algo raro",
            "Ahora sal del todo del plano")


def pitido(frecuencia, ms=150):
    """Para enterarte de los cambios sin mirar la pantalla."""
    def sonar():
        try:
            import winsound
            winsound.Beep(frecuencia, ms)
        except Exception:
            pass
    threading.Thread(target=sonar, daemon=True).start()


_letras, _textos = {}, {}


def _texto(texto, tam, color):
    """Texto con tildes (OpenCV no sabe): se dibuja una vez y se guarda."""
    clave = texto, tam, color
    if clave not in _textos:
        from PIL import Image, ImageDraw, ImageFont
        if tam not in _letras:
            for nombre in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
                try:
                    _letras[tam] = ImageFont.truetype(nombre, tam)
                    break
                except OSError:
                    _letras[tam] = ImageFont.load_default()
        letra = _letras[tam]
        caja = letra.getbbox(texto)
        lienzo = Image.new("L", (caja[2] + 8, int(tam * 1.4)), 0)
        ImageDraw.Draw(lienzo).text((4, 0), texto, font=letra, fill=255)
        a = np.array(lienzo).astype(np.float32)[..., None] / 255
        _textos[clave] = a, np.array(color, np.float32)
    return _textos[clave]


def escribir(img, texto, y, tam=40, color=(255, 255, 255)):
    a, color = _texto(texto, tam, color)
    h, w = a.shape[:2]
    w = min(w, img.shape[1])
    x = (img.shape[1] - w) // 2
    zona = img[y:y + h, x:x + w]
    zona[:] = (zona * (1 - a[:zona.shape[0], :w]) + color * a[:zona.shape[0], :w]).astype(np.uint8)


def _banda(img, y, alto):
    zona = img[y:y + alto]
    zona[:] = cv2.convertScaleAbs(zona, alpha=0.3)


class Clon:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.paso, self.t0 = None, 0  # None, "salir", "preparado", "grabar", "final"
        self.fotos, self.alfas, self.tiempos = [], [], []
        self.inicio, self.segundo = None, None  # reproducción en marcha; último pitido
        self.hilo = ThreadPoolExecutor(1)  # comprime sin frenar la grabación
        self.silueta, self.turno = None, 0
        self.cargar()

    # ---------- guardar ----------
    @property
    def hay(self):
        return bool(self.fotos)

    def cargar(self):
        try:
            with np.load(ARCHIVO) as d:
                cortes = np.cumsum(d["largos"])[:-1]
                self.fotos = np.split(d["datos"], cortes)
                self.alfas, self.tiempos = list(d["alfas"]), list(d["tiempos"])
        except (OSError, ValueError, KeyError):
            pass

    def _guardar(self, fotos, alfas, tiempos):
        try:
            np.savez_compressed(ARCHIVO + ".tmp.npz", datos=np.concatenate(fotos),
                                largos=np.array([len(f) for f in fotos]),
                                alfas=np.stack(alfas), tiempos=np.array(tiempos))
            os.replace(ARCHIVO + ".tmp.npz", ARCHIVO)
        except OSError:
            traceback.print_exc()

    def borrar(self):
        self.paso, self.inicio = None, None
        self.fotos, self.alfas, self.tiempos = [], [], []
        if os.path.exists(ARCHIVO):
            os.remove(ARCHIVO)

    # ---------- crear ----------
    @property
    def creando(self):
        return self.paso is not None

    def empezar(self):
        self.paso, self.t0, self.inicio, self.segundo = "salir", time.time(), None, None
        pitido(700)

    def cancelar(self):
        if self.paso in ("grabar", "preparado", "salir"):
            self.fotos, self.alfas, self.tiempos = [], [], []
            self.cargar()  # se queda el clon anterior, si había
        self.paso = None

    def _anotar(self, foto, a, invertida, fotos, alfas):
        a = cv2.resize(cv2.flip(a, 1) if invertida else a, (448, 256), interpolation=cv2.INTER_AREA)
        alfas.append(np.where(a > 0.04, a * 255, 0).astype(np.uint8))
        chica = cv2.resize(foto, TAM, interpolation=cv2.INTER_AREA)
        fotos.append(cv2.imencode(".jpg", chica, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].ravel())

    def _pasar(self, paso, t):
        self.paso, self.t0, self.segundo = paso, t, None

    def guiar(self, f, rec, invertida, tomar_vacio, t=None):
        """Un paso de la creación. Devuelve la imagen con la guía (solo para la ventana de FondoCam).
        tomar_vacio(f) se llama cuando ya has salido del plano."""
        t = time.time() if t is None else t
        dt, img = t - self.t0, f.copy()
        if self.paso == "salir":
            quedan = int(np.ceil(SALIR - dt))
            _banda(img, 0, 250)
            escribir(img, "CREAR MI CLON  ·  Paso 1 de 3", 18, 34, (255, 190, 120))
            escribir(img, "Sal del todo del plano y no muevas la cámara", 75, 46)
            escribir(img, "Tu clon saldrá detrás de ti en las llamadas", 140, 30, (210, 210, 210))
            escribir(img, "%d" % max(quedan, 1), 180, 52, (80, 220, 255))
            if quedan <= 3 and quedan != self.segundo:
                self.segundo = quedan
                pitido(700)
            if dt >= SALIR:
                tomar_vacio(f)
                self._pasar("preparado", t)
        elif self.paso == "preparado":
            _banda(img, 0, 250)
            escribir(img, "Paso 2 de 3", 18, 34, (255, 190, 120))
            escribir(img, "Cuando pite, entra y actúa", 75, 52)
            escribir(img, "%d" % max(int(np.ceil(PREPARADO - dt)), 1), 160, 60, (80, 220, 255))
            if dt >= PREPARADO:
                self.fotos, self.alfas, self.tiempos = [], [], []
                rec.memoria = [np.zeros((1, 1, 1, 1), np.float32)] * 4
                self._pasar("grabar", t)
                pitido(1400, 350)
        elif self.paso == "grabar":
            if not self.tiempos or dt - self.tiempos[-1] >= 1 / 31:
                original = cv2.flip(f, 1) if invertida else f  # se guarda sin invertir
                self.hilo.submit(self._anotar, original.copy(), rec.alfa(f), invertida,
                                 self.fotos, self.alfas)
                self.tiempos.append(dt)
            _banda(img, 0, 190)
            cv2.circle(img, (50, 45), 16, (40, 40, 255), -1, cv2.LINE_AA)
            escribir(img, "GRABANDO  ·  quedan %d s" % max(int(np.ceil(GRABAR - dt)), 0), 18, 34, (120, 120, 255))
            escribir(img, CONSEJOS[min(int(dt / GRABAR * 3), 2)], 80, 46)
            cv2.rectangle(img, (240, 160), (240 + int(800 * min(dt / GRABAR, 1)), 172), (80, 220, 255), -1)
            if dt >= GRABAR:
                self._pasar("final", t)
                pitido(500, 500)
                if self.tiempos:  # va detrás de las últimas imágenes en el mismo hilo
                    self.hilo.submit(self._guardar, self.fotos, self.alfas, list(self.tiempos))
        elif self.paso == "final":
            _banda(img, 0, 250)
            escribir(img, "Paso 3 de 3  ·  ¡Tu clon está listo!", 18, 40, (140, 255, 140))
            escribir(img, "Siéntate. Para que aparezca, pulsa Ctrl + Espacio + B", 90, 40)
            escribir(img, "También vale el gesto OK durante 1 segundo", 145, 30, (210, 210, 210))
            escribir(img, "Repítelo para quitarlo", 195, 30, (210, 210, 210))
            if dt >= FINAL:
                self.paso = None
        return img

    # ---------- reproducir ----------
    def alternar(self):
        if self.inicio is not None:
            self.inicio = None
        elif self.hay and not self.creando:
            self.inicio, self.silueta, self.turno = time.time(), None, 0

    def poner(self, salida, silueta, invertida, t=None):
        """Pone el clon por detrás de ti. silueta() = tu recorte actual (0..1) a tamaño completo."""
        if self.inicio is None:
            return salida
        dt = (time.time() if t is None else t) - self.inicio
        if not self.hay or dt > self.tiempos[-1] or len(self.fotos) < len(self.tiempos):
            self.inicio = None
            return salida
        i = min(int(np.searchsorted(self.tiempos, dt)), len(self.fotos) - 1)
        foto = cv2.imdecode(self.fotos[i], cv2.IMREAD_COLOR)
        foto = cv2.resize(foto, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        a = cv2.resize(self.alfas[i], (self.W, self.H)).astype(np.float32) / 255
        if invertida:
            foto, a = cv2.flip(foto, 1), cv2.flip(a, 1)
        if not a.any():
            return salida
        if self.silueta is None or self.turno % 2 == 0:  # recortarte es lo lento: 1 de cada 2
            self.silueta = silueta()
        self.turno += 1
        a = a * (1 - self.silueta)  # tú siempre quedas delante
        return cv2.blendLinear(foto, salida, a, 1 - a)
