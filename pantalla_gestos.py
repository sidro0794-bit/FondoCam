"""Pantalla flotante manejada con las manos.

Dos palmas abiertas: activa o cierra. Una palma abierta 1 segundo: permite pellizcar.
Pellizco: saca la pantalla (o tu imagen, si has elegido una) y la mueve.
Pellizco con las dos manos: la agranda o la encoge.
Signo de la paz con las dos manos: entra o sale del modo VTuber."""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import rutas

import aliento
import cabeza
import explosion
import fuego
import jutsu
import pizarra
import telarana
import puntero

AQUI = rutas.DATOS
MODELO = os.path.join(AQUI, "manos.task")
URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/latest/hand_landmarker.task")
HUESOS = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
          (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))
PUNTAS = (4, 8, 12, 16, 20)


def dist(a, b):
    return float(np.linalg.norm(a - b))


def tam_mano(m):
    return max(dist(m[9], m[0]), dist(m[17], m[5]) * 1.5, 1.0)


def palma_abierta(m):
    estirados = all(dist(m[t], m[0]) > dist(m[t - 2], m[0]) * 1.15 for t in (8, 12, 16, 20))
    # medido con manos reales: así un pellizco con los otros dedos estirados no cuenta como palma
    return bool(estirados and dist(m[4], m[5]) > tam_mano(m) * 0.38 and dist(m[4], m[8]) > tam_mano(m) * 0.6)


def ok(m):
    """Gesto OK: pulgar e índice en círculo y los otros tres dedos estirados."""
    estirados = all(dist(m[t], m[0]) > dist(m[t - 2], m[0]) * 1.15 for t in (12, 16, 20))
    return bool(estirados and dist(m[4], m[8]) < tam_mano(m) * 0.3)


def paz(m, w):
    """Índice y corazón arriba y separados; anular y meñique doblados."""
    estirados = all(dist(w[t], w[0]) > dist(w[t - 2], w[0]) * 1.15 and m[t][1] < m[t - 3][1] for t in (8, 12))
    cerrados = all(dist(w[t], w[0]) < dist(w[t - 2], w[0]) * 1.12 for t in (16, 20))
    return bool(estirados and cerrados and dist(w[8], w[12]) > dist(w[5], w[9]) * 1.25)


class Control:
    """Solo la lógica de los gestos: recibe los puntos de las manos y decide qué pasa."""

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.activo, self.desde, self.ultima, self.armado = False, None, 0, True
        self.paneles = {}  # nombre -> [x, y, ancho]; el último es el que está encima
        self.nacio, self.agarrado = {}, None
        self.formas = {"pantalla": H / W}  # alto/ancho de lo que se puede sacar, en este orden
        self.pellizcos, self.agarre = [], None
        self.visto = 0, 0  # manos y palmas abiertas que se ven ahora
        self.palma_desde, self.palma_ultima, self.palma_en = None, 0, None
        self.listo_hasta, self.carga = 0, 0  # hasta cuándo se puede pellizcar; 0..1 mientras se carga
        self.paz_desde, self.paz_ultima, self.paz_armada, self.pedir_vtuber = None, 0, True, False
        self.pausado, self.espera_hasta = False, 0

    def actualizar(self, manos, t, mundo=None):
        mundo = mundo or manos
        self.visto = len(manos), sum(palma_abierta(m) for m in manos)
        if self.pausado:  # recién usada la pizarra: 1 s sin gestos de pantalla
            self.pausado, self.espera_hasta = False, t + 1.0
        if t < self.espera_hasta:
            return
        if len(manos) == 2 and all(paz(m, w) for m, w in zip(manos, mundo)):
            if self.paz_desde is None:
                self.paz_desde = t
            self.paz_ultima = t
            if self.paz_armada and t - self.paz_desde >= 0.7:
                self.pedir_vtuber, self.paz_armada = True, False
            self.pellizcos, self.agarre = [], None
            return
        if t - self.paz_ultima > 0.4:
            self.paz_desde, self.paz_armada = None, True
        if self.visto == (2, 2):
            if self.desde is None:
                self.desde = t
            self.ultima = t
            if self.armado and t - self.desde >= 0.6:  # hay que mantenerlas un momento
                self.activo, self.armado = not self.activo, False
                if not self.activo:
                    self.paneles, self.listo_hasta = {}, 0
            self.pellizcos, self.agarre = [], None
            return
        if t - self.ultima > 0.4:  # para volver a cambiar hay que bajar antes las palmas
            self.desde, self.armado = None, True
        if self.activo:
            self._cargar(manos, t)
            self._pellizcar(manos, t)

    def pausar(self):
        self.pellizcos, self.agarre, self.desde, self.palma_desde, self.carga = [], None, None, None, 0
        self.listo_hasta, self.pausado = 0, True

    def _cargar(self, manos, t):
        """Una palma abierta durante 1 segundo permite pellizcar."""
        palma = next((m for m in manos if palma_abierta(m)), None)
        if palma is not None:
            if self.palma_desde is None:
                self.palma_desde = t
            self.palma_ultima, self.palma_en = t, palma[9]
            if t - self.palma_desde >= 1.0:
                self.listo_hasta = t + 3
        elif t - self.palma_ultima > 0.3:
            self.palma_desde = None
        self.carga = 0 if self.palma_desde is None else min(1.0, t - self.palma_desde)

    def _pellizcar(self, manos, t):
        ahora = []
        for m in manos:
            punto = (m[4] + m[8]) / 2
            seguia = any(dist(punto, p) < 220 for p in self.pellizcos)
            # pellizco: pulgar e índice juntos, con el índice separado de la palma (un puño no cuenta)
            junto = dist(m[4], m[8]) < tam_mano(m) * (0.5 if seguia else 0.28)
            if junto and dist(m[8], m[0]) > tam_mano(m) * (0.8 if seguia else 1.0):
                ahora.append(punto)
        ahora = ahora[:2]
        if ahora:
            if not self.pellizcos and t > self.listo_hasta:  # sin la palma antes, no cuenta
                ahora = []
            else:
                self.listo_hasta = t + 3  # tras soltar quedan 3 segundos para volver a coger
        ahora.sort(key=lambda p: p[0])
        if not ahora:
            self.pellizcos, self.agarre = [], None
            return
        centro = sum(ahora) / len(ahora)
        if self.agarre is None:  # primer pellizco: ¿qué se coge?
            self.agarrado = self._elegir(centro, t)
        x, y, ancho = self.paneles[self.agarrado]
        if self.agarre is None or len(ahora) != len(self.pellizcos):  # se acaba de agarrar
            desfase = np.array([x, y]) - centro
            if not self._dentro(self.agarrado, centro):
                desfase[:] = 0  # pellizco fuera: viene a la mano
            separacion = dist(*ahora) if len(ahora) == 2 else 0
            self.agarre = desfase, max(separacion, 1.0), ancho
        desfase, separacion, ancho0 = self.agarre
        if len(ahora) == 2:
            ancho += 0.45 * (np.clip(ancho0 * dist(*ahora) / separacion, 160, self.W) - ancho)
        destino = np.clip(centro + desfase, (0, 0), (self.W, self.H))
        self.paneles[self.agarrado] = [x + 0.55 * (float(destino[0]) - x), y + 0.55 * (float(destino[1]) - y),
                                       float(ancho)]
        self.pellizcos = ahora

    def _dentro(self, nombre, punto):
        x, y, ancho = self.paneles[nombre]
        return abs(punto[0] - x) <= ancho / 2 and abs(punto[1] - y) <= ancho * self.formas[nombre] / 2

    def _elegir(self, punto, t):
        if "pantalla" not in self.paneles:
            ancho = min(560.0, 420.0 / self.formas["pantalla"])
            self.paneles["pantalla"], self.nacio["pantalla"] = [float(punto[0]), float(punto[1]), ancho], t
        return "pantalla"

    def tener_imagen(self, forma):
        """forma = alto/ancho de la imagen elegida (sale en lugar de la pantalla), o None."""
        forma = forma or self.H / self.W
        if forma != self.formas["pantalla"]:
            self.formas["pantalla"] = forma
            if "pantalla" in self.paneles:
                self.paneles["pantalla"][2] = min(self.paneles["pantalla"][2], 420.0 / forma)


def regla(img, a, b):
    d = b - a
    largo = np.linalg.norm(d)
    if largo < 30:
        return
    u = d / largo
    n = np.array([-u[1], u[0]])
    a, b = a - u * 45, b + u * 45
    p = lambda v: (int(v[0]), int(v[1]))
    cv2.line(img, p(a), p(b), (255, 225, 255), 2, cv2.LINE_AA)
    for k in range(1, int((largo + 90) // 34)):
        q = a + u * 34 * k
        cv2.line(img, p(q), p(q + n * 7), (235, 235, 235), 1, cv2.LINE_AA)
    for extremo in (a, b):
        cv2.line(img, p(extremo - n * 13), p(extremo + n * 13), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(img, p(extremo + u * 9), 5, (255, 255, 255), 2, cv2.LINE_AA)


def pintar_lineas(img, manos):
    if len(manos) != 2:
        return
    capa = img.copy()
    for i, t in enumerate(PUNTAS):  # cada dedo con el contrario: las líneas se cruzan
        regla(capa, manos[0][t], manos[1][PUNTAS[4 - i]])
    cv2.addWeighted(capa, 0.8, img, 0.2, 0, dst=img)


def pintar_manos(img, manos):
    for m in manos:
        q = [(int(x), int(y)) for x, y in m]
        for a, b in HUESOS:
            cv2.line(img, q[a], q[b], (60, 220, 60), 3, cv2.LINE_AA)
        for punto in q:
            cv2.circle(img, punto, 6, (40, 40, 210), -1, cv2.LINE_AA)


def pintar_panel(img, panel, contenido, edad):
    H, W = img.shape[:2]
    x, y, ancho = panel
    e = min(1.0, edad / 0.25)
    ancho *= 0.2 + 0.8 * (1 - (1 - e) ** 3)  # aparece creciendo
    w = int(ancho)
    h = int(ancho * contenido.shape[0] / contenido.shape[1])
    x0, y0 = int(x - w / 2), int(y - h / 2)
    ax, ay, bx, by = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if bx > ax and by > ay:
        chico = cv2.resize(contenido, (w, h), interpolation=cv2.INTER_AREA)
        trozo = chico[ay - y0:by - y0, ax - x0:bx - x0]
        if trozo.shape[2] == 4:  # PNG con transparencia
            a = trozo[..., 3:].astype(np.uint16)
            img[ay:by, ax:bx] = (trozo[..., :3] * a + img[ay:by, ax:bx] * (255 - a)) // 255
        else:
            img[ay:by, ax:bx] = trozo
    cv2.rectangle(img, (x0 - 4, y0 - 4), (x0 + w + 3, y0 + h + 3), (255, 190, 90), 3, cv2.LINE_AA)
    cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + w, y0 + h), (255, 255, 255), 1, cv2.LINE_AA)


def leer_imagen(ruta):
    img = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_UNCHANGED)  # admite tildes
    if img is None or img.dtype != np.uint8:
        img = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("No se puede leer esa imagen")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    e = 1280 / max(img.shape[:2])
    if e < 1:
        img = cv2.resize(img, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
    return img


def pintar_carga(img, c, t):
    """Anillo en la palma que se llena en 1 segundo; verde cuando ya puedes pellizcar."""
    if c.carga and c.palma_en is not None and t > c.listo_hasta:
        cv2.ellipse(img, (int(c.palma_en[0]), int(c.palma_en[1])), (38, 38), -90, 0, 360 * c.carga,
                    (255, 255, 255), 5, cv2.LINE_AA)
    elif t <= c.listo_hasta and c.palma_en is not None and c.carga >= 1:
        cv2.circle(img, (int(c.palma_en[0]), int(c.palma_en[1])), 38, (60, 230, 60), 6, cv2.LINE_AA)


class PantallaGestos:
    """Busca las manos en otro hilo, mueve la pantalla y la dibuja encima de la imagen."""

    def __init__(self, W, H):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        rutas.descargar(URL, MODELO)
        with open(MODELO, "rb") as f:  # en memoria: admite rutas con tildes
            datos = f.read()
        self.mp = mp
        self.det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=datos), num_hands=2,
            running_mode=vision.RunningMode.VIDEO))
        self.hilo, self.tarea = ThreadPoolExecutor(1), None
        self.det_juego = None
        self.puntero, self.gris_pedido = puntero.Puntero(W, H), None
        self.opciones_juego = vision.HandLandmarkerOptions(  # una sola mano: el doble de rápido
            base_options=BaseOptions(model_asset_buffer=datos), num_hands=1, running_mode=vision.RunningMode.VIDEO)
        self.control, self.pizarra = Control(W, H), pizarra.Pizarra(W, H)
        self.jutsu, self.det_cerca = jutsu.Jutsu(W, H), None
        self.fuego = fuego.Fuego(W, H)
        self.telarana = telarana.Telarana(W, H)
        self.explosion = explosion.Explosion(W, H, self.fuego)
        self.aliento = aliento.Aliento(W, H, self.fuego)
        self.cabeza = cabeza.Cabeza(W, H, self.aliento)
        self.opciones_cerca = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_buffer=datos),
                                                           num_hands=2)
        self.vision = vision
        self.manos, self.ms, self.pedido = [], 0, 0
        self.captura, self.monitor = None, None
        self.anotado, self.lineas = 0, 0
        self.hay_clon, self.pide_clon = False, False
        self.juego = None  # el juego en marcha, si lo hay
        self.ok_desde, self.ok_visto, self.ok_armado = None, 0, True
        self.ok_vistas, self.ok_si = 0, 0

    def _detectar(self, imagen, ms, frame):
        """Va en el otro hilo. Con las manos entrelazadas el detector falla a distancia:
        si algún dedo sale cruzado, se vuelve a mirar esa zona ampliada."""
        r = self.det.detect_for_video(imagen, ms)
        H, W = frame.shape[:2]
        manos = [np.array([(q.x * W, q.y * H) for q in m]) for m in r.hand_landmarks]
        cerca = []
        dudosa = next((m for m in manos if jutsu.de_lado(m)), None)
        if dudosa is not None and not jutsu.sello(manos):
            if self.det_cerca is None:
                self.det_cerca = self.vision.HandLandmarker.create_from_options(self.opciones_cerca)
            x, y, lado = jutsu.zona_de_zoom(dudosa, W, H)
            trozo = cv2.cvtColor(cv2.resize(frame[y:y + lado, x:x + lado], (384, 384)), cv2.COLOR_BGR2RGB)
            z = self.det_cerca.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=trozo))
            cerca = [np.array([(x + q.x * lado, y + q.y * lado) for q in m]) for m in z.hand_landmarks]
        return r, cerca

    def _mirar_ok(self, manos, t):
        """OK mantenido 1,5 segundos con la mano derecha hacia arriba: aparece o se va el clon.
        Devuelve True mientras se hace."""
        c = self.control  # mientras se usa la pantalla (pellizco) no cuenta
        hecho = bool(self.hay_clon and not c.pellizcos and t > c.listo_hasta and any(
            ok(m) and m[0][1] - m[9][1] > tam_mano(m) * 0.6 for m in manos))
        if self.ok_desde is not None and t - self.ok_visto > 0.3:  # se ha soltado: cuenta de cero
            self.ok_desde = None
        if t - self.ok_visto > 0.6:
            self.ok_armado = True
        if hecho:
            if self.ok_desde is None:
                self.ok_desde, self.ok_vistas, self.ok_si = t, 0, 0
            self.ok_visto = t
        if self.ok_desde is not None:
            self.ok_vistas, self.ok_si = self.ok_vistas + 1, self.ok_si + hecho
            # tiene que verse casi todo el rato, así no salta con detecciones sueltas
            if hecho and self.ok_armado and t - self.ok_desde >= 1.5 and self.ok_si >= self.ok_vistas * 0.7:
                self.pide_clon, self.ok_armado = True, False
        return self.ok_desde is not None

    def _preparar(self, frame):
        chica = cv2.cvtColor(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        self.ms = max(self.ms + 1, int(time.monotonic() * 1000))
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=chica)

    def _buscar_jugando(self, frame, t):
        """En el juego se busca la mano (o la cara) en este mismo fotograma, sin retraso."""
        if self.tarea is not None:
            self.tarea.result()
            self.tarea = None
        self.juego.encargo(t)
        if self.juego.necesita == "cara":
            self.manos = []
            self.juego.mirar(frame, t)
        else:
            if self.det_juego is None:
                self.det_juego = self.vision.HandLandmarker.create_from_options(self.opciones_juego)
            imagen = self._preparar(frame)
            r = self.hilo.submit(self.det_juego.detect_for_video, imagen, self.ms).result()
            H, W = frame.shape[:2]
            manos = [np.array([(q.x * W, q.y * H) for q in m]) for m in r.hand_landmarks]
            self.manos = self.puntero.detectado(manos, self.puntero.gris, t)[:1] if manos else \
                [h[0] for h in self.puntero.manos][:1]  # si no la ve (va rápida), sigue el flujo
            self.juego.mover(self.manos, t)
        self.control.pausar()
        self.fuego.apagar()
        self.aliento.apagar()
        self.telarana.apagar()
        self.explosion.apagar()
        self.cabeza.apagar()
        self.jutsu.estado, self.jutsu.desde = "visible", None

    def buscar(self, frame):
        t = time.time()
        # las manos, llevadas a donde están en este fotograma
        seguidas = self.puntero.avanzar(frame, t) if self.puntero.manos or self.tarea is not None else []
        if not self.puntero.manos:
            self.puntero.gris = None
        if self.juego is not None and self.juego.activo:  # jugando no hay gestos
            self._buscar_jugando(frame, t)
            return
        if self.tarea is not None and self.tarea.done():
            (r, cerca), self.tarea = self.tarea.result(), None
            H, W = frame.shape[:2]
            manos = [np.array([(q.x * W, q.y * H) for q in m]) for m in r.hand_landmarks]
            mundo = [np.array([(q.x, q.y, q.z) for q in m]) for m in r.hand_world_landmarks]
            orden = sorted(range(len(manos)), key=lambda i: manos[i][0, 0])
            manos = [manos[i] for i in orden]
            seguidas = self.puntero.detectado(manos, self.gris_pedido, t)
            manos = seguidas[:len(manos)]  # los gestos usan dónde están ahora, no hace un rato
            self.manos = sorted(seguidas, key=lambda m: m[0, 0])
            if self.fuego.estado in ("dedo", "lanzado"):  # con la llama en el dedo nada la interrumpe
                self.fuego.actualizar(manos, t)
                self.control.pausar()
                self.jutsu.desde = None
            elif self.jutsu.estado == "visible" and not self.jutsu.animando and self.cabeza.actualizar(
                    frame, manos, t, not self.pizarra.activa and not self.control.pellizcos):
                self.control.pausar()  # con las manos en la cabeza no hay otros gestos
                self.fuego.apagar()
                self.jutsu.desde = self.explosion.desde = self.ok_desde = None
                if self.telarana.estado == "cargando":
                    self.telarana.apagar()
            else:
                sellando = self.jutsu.actualizar(manos + cerca if jutsu.sello(manos + cerca) else manos, t)
                if sellando or self.jutsu.animando or self.jutsu.estado == "oculto":
                    self.control.pausar()  # con el jutsu (o invisible) no hay otros gestos
                    self.fuego.apagar()
                elif self.explosion.actualizar(manos, t, not self.pizarra.activa and not self.control.pellizcos):
                    self.control.pausar()
                    self.fuego.apagar()
                elif self.telarana.actualizar(manos, t, not self.pizarra.activa and not self.control.pellizcos,
                                             [mundo[i] for i in orden]):
                    self.control.pausar()
                    self.fuego.apagar()
                elif self.fuego.actualizar(manos, t, not self.pizarra.activa and not self.control.pellizcos):
                    self.control.pausar()
                elif self._mirar_ok(manos, t):
                    self.control.pausar()
                elif self.pizarra.actualizar(manos, t):
                    self.control.pausar()  # con la pizarra no se pellizca ni hay otros gestos
                else:
                    self.control.actualizar(manos, t, [mundo[i] for i in orden])
            self.anotar(t)
        elif seguidas:
            self.manos = sorted(seguidas, key=lambda m: m[0, 0])
        self.pizarra.seguir(seguidas, t)
        self.fuego.seguir_punta(seguidas, t)
        # apagado solo mira 10 veces por segundo, para no quitar fluidez
        seguido = (self.control.activo or self.pizarra.activa or self.pizarra.cargando
                   or self.jutsu.cargando or self.fuego.cargando or self.ok_desde or self.telarana.cargando
                   or self.explosion.cargando or self.cabeza.cargando)
        if self.tarea is None and (seguido or t - self.pedido > 0.1):
            self.pedido = t
            imagen = self._preparar(frame)
            self.gris_pedido = puntero.gris(frame)
            if self.puntero.gris is None:
                self.puntero.gris = self.gris_pedido
            self.tarea = self.hilo.submit(self._detectar, imagen, self.ms, frame)

    def anotar(self, t):
        """Apunta en gestos_log.txt lo que se ve (solo números), para ajustar los gestos."""
        if not self.manos or t - self.anotado < 0.4 or self.lineas > 1500:
            return
        self.anotado, self.lineas = t, self.lineas + 1
        datos = []
        for m in self.manos:
            tam = tam_mano(m)
            dedos = " ".join("%.2f" % (dist(m[i], m[0]) / max(dist(m[i - 2], m[0]), 1)) for i in (8, 12, 16, 20))
            grados = np.degrees(np.arctan2(m[9][0] - m[0][0], m[0][1] - m[9][1]))
            datos.append("tam %.0f alto %.2f %.2f" % (tam, (m[16][1] - m[8][1]) / tam, (m[20][1] - m[8][1]) / tam))
            datos.append("dedos %s pulgar %.2f pinza %.2f giro %.0f" % (
                dedos, dist(m[4], m[5]) / tam, dist(m[4], m[8]) / tam, grados))
        c = self.control
        if len(self.manos) == 2:  # separación entre manos, medida en tamaños de mano
            a, b = self.manos
            tam = (tam_mano(a) + tam_mano(b)) / 2
            datos.append("puntas %.2f munecas %.2f" % (dist(a[8], b[8]) / tam, dist(a[0], b[0]) / tam))
        datos.append("sello %d fuego %s pizarra %d" % (
            jutsu.sello(self.manos), self.fuego.estado, self.pizarra.activa))
        try:
            with open(os.path.join(AQUI, "gestos_log.txt"), "a" if self.lineas > 1 else "w", encoding="utf-8") as f:
                f.write("%s manos=%d palmas=%d activo=%d paneles=%s | %s\n" % (
                    time.strftime("%H:%M:%S"), len(self.manos), c.visto[1], c.activo, list(c.paneles), " | ".join(datos)))
        except OSError:
            pass

    def aplicar(self, frame, salida, monitor, imagen=None):
        """frame es la cámara (donde se buscan las manos); salida, lo que se va a enviar."""
        img = self._componer(frame, salida, monitor, imagen)
        if self.juego is not None and self.juego.activo:
            return img
        t = time.time()
        if self.jutsu.estado == "visible":
            self.aliento.siempre = self.cabeza.activa or self.cabeza.cargando
            self.aliento.mirar(frame, t)
            return self.aliento.pintar(self.cabeza.pintar(img, t), t)
        self.aliento.apagar()
        self.cabeza.apagar()
        return img

    def _componer(self, frame, salida, monitor, imagen):
        c = self.control
        c.tener_imagen(None if imagen is None else imagen.shape[0] / imagen.shape[1])
        self.buscar(frame)
        if self.captura and ("pantalla" not in c.paneles or monitor != self.monitor or imagen is not None):
            self.soltar()
        if self.juego is not None and self.juego.activo:
            self.soltar()
            img = salida.copy()
            self.juego.pintar(img, time.time())
            return img
        dibujando = self.pizarra.activa
        if not c.activo and not dibujando:
            if self.fuego.estado != "nada" or self.telarana.estado != "nada" or self.explosion.cargando:
                salida = salida.copy()
                self.fuego.pintar(salida, time.time())
                self.telarana.pintar(salida, time.time())
                self.explosion.pintar_carga(salida, time.time())
            return salida
        img = salida.copy()
        if not c.activo:  # la pizarra funciona sin activar la pantalla
            self.pizarra.pintar(img)
            return img
        if not dibujando:
            pintar_lineas(img, self.manos)
        if "pantalla" in c.paneles:
            contenido = imagen
            if contenido is None:
                if self.captura is None:
                    import ventana
                    self.captura, self.monitor = ventana.FondoPantalla(monitor, c.W, c.H), monitor
                contenido = self.captura.frame()
            pintar_panel(img, c.paneles["pantalla"], contenido, time.time() - c.nacio["pantalla"])
        if dibujando:
            self.pizarra.pintar(img)
        else:
            pintar_manos(img, self.manos)
            pintar_carga(img, c, time.time())
        self.fuego.pintar(img, time.time())
        self.telarana.pintar(img, time.time())
        self.explosion.pintar_carga(img, time.time())
        return img

    def soltar(self):
        if self.captura:
            self.captura.cerrar()
            self.captura = None

    def cerrar(self):
        self.soltar()
        self.hilo.shutdown(wait=True)
        self.det.close()
        self.cabeza.cerrar()
        if self.det_juego:
            self.det_juego.close()
        if self.det_cerca:
            self.det_cerca.close()
