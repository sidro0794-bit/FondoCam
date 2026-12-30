"""Manos a la cabeza 1,3 s, con los codos abiertos: te arde la cabeza entera 3 segundos."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import rutas

MANTENER = 1.3       # segundos con las manos en la cabeza
PRENDE, APAGA = 0.35, 0.5
DURA = 3.0           # segundos ardiendo, contando el apagado; se apaga sola
OJOS = ((33, 160, 159, 158, 133, 153, 145, 144), (362, 385, 386, 387, 263, 373, 374, 380))


class Ejes:
    """Tu cabeza como regla: x hacia un lado (1 = ancho de la cara), y hacia arriba (0 = la frente)."""

    def __init__(self, p):
        self.frente = p[10]
        self.alto = max(np.linalg.norm(p[10] - p[152]), 1)
        self.arriba = (p[10] - p[152]) / self.alto
        self.derecha = np.array((-self.arriba[1], self.arriba[0]))
        self.medio = (p[234] + p[454]) / 2
        self.ancho = max(np.linalg.norm(p[234] - p[454]), self.alto * 0.7, 1)

    def medir(self, q):
        return (float(np.dot(q - self.medio, self.derecha) / self.ancho),
                float(np.dot(q - self.frente, self.arriba) / self.alto))


def _mano_en_la_cabeza(e, m):
    """La muñeca a un lado de la cabeza y los dedos por encima, hacia el centro. Devuelve el lado, o 0."""
    x, y = e.medir(m[0])
    dx, dy = e.medir((m[8] + m[12] + m[16]) / 3)
    lado = 1 if x > 0 else -1
    bien = (0.38 < abs(x) < 1.35 and -0.85 < y < 0.45 and 0.02 < dy < 0.95 and dx * lado < 0.62
            and x * lado - dx * lado > 0.2 and dy > y + 0.1)
    return lado if bien else 0


def manos_en_la_cabeza(e, manos):
    return sorted(_mano_en_la_cabeza(e, m) for m in manos) == [-1, 1]


def cuerpo_en_postura(e, c):
    """c: puntos del cuerpo. Codos abiertos a los lados y en alto, y las muñecas junto a la cabeza."""
    (ax, ay), (bx, by) = e.medir(c[13]), e.medir(c[14])
    (cx, cy), (dx, dy) = e.medir(c[15]), e.medir(c[16])
    codos = ax * bx < 0 and min(abs(ax), abs(bx)) > 1.3 and min(ay, by) > -1.15 and max(ay, by) < 0.6
    munecas = (cx * ax > 0 and dx * bx > 0 and max(abs(cx), abs(dx)) < 1.35 and min(cy, dy) > -0.6
               and max(cy, dy) < 0.7)
    dentro = abs(ax) - abs(cx) > 0.5 and abs(bx) - abs(dx) > 0.5
    return bool(codos and munecas and dentro)


class Cabeza:
    def __init__(self, W, H, aliento):
        self.W, self.H, self.aliento = W, H, aliento  # aliento presta la cara; su fuego, las llamas
        self.det = self.det_manos = self.hilo = self.tarea = None
        self.ms, self.pedido = 0, 0
        self.avatar = None  # con un personaje puesto: (centro, medio ancho, medio alto) de su cabeza
        self.apagar()

    def apagar(self):
        self.estado = "nada"  # nada, ardiendo, apagando
        self.desde, self.visto, self.t0, self.suelta = None, 0, 0, True
        self.confirmado, self.veces = 0, 0  # cuándo se vieron los dedos sobre la cabeza, y cuántas veces
        self.sitio, self.sitio_t = None, 0

    @property
    def cargando(self):
        return self.desde is not None

    @property
    def activa(self):
        return self.estado != "nada"

    # ---------- postura ----------
    def _cargar(self):
        if self.det is not None:
            return
        from mediapipe.tasks.python import BaseOptions, vision
        import avatar
        datos = []
        for url, ruta in ((avatar.URL_CUERPO, avatar.MODELO_CUERPO), (avatar.URL_MANOS, avatar.MODELO_MANOS)):
            rutas.descargar(url, ruta)
            with open(ruta, "rb") as f:
                datos.append(f.read())
        self.det_manos = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=datos[1]), num_hands=2, min_hand_detection_confidence=0.4))
        self.det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=datos[0]), num_poses=1,
            running_mode=vision.RunningMode.VIDEO))

    def _detectar(self, frame, ms, p, buscar_manos):
        """Va en otro hilo. Devuelve (el cuerpo está en postura, los dedos están sobre la cabeza)."""
        import mediapipe as mp
        self._cargar()

        def imagen(img):
            return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        e = Ejes(p)
        r = self.det.detect_for_video(imagen(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)), ms)
        if not r.pose_landmarks:
            return False, False
        if not cuerpo_en_postura(e, np.array([(q.x * self.W, q.y * self.H) for q in r.pose_landmarks[0]])):
            return False, False
        if not buscar_manos:
            return True, False
        # la zona de la cabeza ampliada y con más luz: así se ven las manos de lejos o a oscuras
        lado = int(min(max(e.ancho * 4, 120), self.H, self.W))
        x = int(np.clip(e.frente[0] - lado / 2, 0, self.W - lado))
        y = int(np.clip(e.frente[1] - lado / 2, 0, self.H - lado))
        zona = cv2.resize(frame[y:y + lado, x:x + lado], (448, 448))
        zona = cv2.convertScaleAbs(zona, alpha=float(np.clip(120 / max(zona.mean(), 1), 1, 3)))
        z = self.det_manos.detect(imagen(zona))
        manos = [np.array([(x + q.x * lado, y + q.y * lado) for q in m]) for m in z.hand_landmarks]
        return True, manos_en_la_cabeza(e, manos)

    def actualizar(self, frame, manos, t, libre=True):
        """Devuelve True mientras tienes las manos en la cabeza (los demás gestos esperan)."""
        p = self.aliento.puntos if t - self.aliento.puntos_t < 0.5 else None
        dedos = p is not None and manos_en_la_cabeza(Ejes(p), manos)
        if self.tarea is not None and self.tarea.done():
            (cuerpo, encima), self.tarea = self.tarea.result(), None
            if cuerpo:
                self.visto = self.pedido
                if encima or dedos:
                    self.confirmado, self.veces = t, self.veces + 1
        espera = 0.05 if self.cargando or dedos and self.suelta else 0.2  # sin nada a la vista, mira 5 veces por segundo
        if self.tarea is None and p is not None and t - self.pedido > espera:
            if self.hilo is None:
                self.hilo = ThreadPoolExecutor(1)
            self.pedido, self.ms = t, max(self.ms + 1, int(t * 1000))
            self.tarea = self.hilo.submit(self._detectar, frame, self.ms, p, not dedos)
        bien = t - self.visto < 0.4
        if not bien and t - self.visto > 0.8:
            self.suelta = True  # hay que bajar las manos antes de repetir
        if bien and libre and self.suelta:
            if self.desde is None:
                self.desde = self.visto
                self.veces = min(self.veces, 1)
            elif t - self.desde >= MANTENER and self.veces >= 2 and t - self.confirmado < 0.6:
                self.desde, self.suelta, self.veces, self.t0 = None, False, 0, t
                self.estado = "ardiendo"
        elif self.desde is not None:
            self.desde, self.veces = None, 0
        return bien

    # ---------- dibujo ----------
    def _colocar(self, t):
        """Centro y tamaño de la cabeza en la imagen que se envía; sin temblor."""
        if self.aliento.puntos is None or t - self.aliento.puntos_t > 0.6:
            return self.sitio is not None and t - self.sitio_t < 0.6
        e = Ejes(self.aliento.puntos)
        if self.avatar is not None:
            centro, a, b = self.avatar
            nuevo = np.array((*centro, a, b, *e.arriba), float)
        else:
            centro = e.frente - e.arriba * e.alto * 0.33  # del pelo a la barbilla
            nuevo = np.array((*centro, e.ancho * 0.66, e.alto * 0.74, *e.arriba), float)
        if self.aliento.encoger:
            nuevo[:2] = self.aliento._sitio(nuevo[:2])
            nuevo[2:4] *= 0.42
        lejos = self.sitio is None or np.linalg.norm(nuevo[:2] - self.sitio[:2]) > nuevo[2] * 0.6
        self.sitio = nuevo if lejos else self.sitio * 0.35 + nuevo * 0.65
        self.sitio_t = t
        return True

    def _abrasar(self, img, cara):
        """La cara se oscurece y se tiñe de brasa."""
        filas, columnas = np.flatnonzero(cara.max(axis=1) > 0.01), np.flatnonzero(cara.max(axis=0) > 0.01)
        if not len(filas):
            return
        ay, by, ax, bx = filas[0], filas[-1] + 1, columnas[0], columnas[-1] + 1
        zona = img[ay * 4:by * 4, ax * 4:bx * 4]
        gris = cv2.cvtColor(zona, cv2.COLOR_BGR2GRAY)
        k = np.arange(256) / 255
        tabla = np.dstack([np.clip(c, 0, 255) for c in (k ** 3 * 90, k ** 1.9 * 215, k ** 1.15 * 330)]).astype(np.uint8)
        brasa = cv2.LUT(cv2.merge((gris, gris, gris)), tabla)
        m = cv2.resize(cara[ay:by, ax:bx].astype(np.float32) * 0.85, (zona.shape[1], zona.shape[0]))
        zona[:] = cv2.blendLinear(brasa, np.ascontiguousarray(zona), m, 1 - m)

    def pintar(self, img, t):
        """Devuelve la imagen con las llamas (la misma si no hay nada que pintar)."""
        if self.estado == "ardiendo" and t - self.t0 >= DURA - APAGA:
            self.estado, self.t0 = "apagando", self.t0 + DURA - APAGA
        if self.estado == "apagando" and t - self.t0 >= APAGA:
            self.estado = "nada"
        if not self.activa and not (self.cargando and self.veces) or not self._colocar(t):
            return img
        dt = t - self.t0
        if self.estado == "ardiendo":  # prende de golpe y se asienta
            fuerza = min(1.0, dt / PRENDE) + 0.55 * np.exp(-((dt - PRENDE) / 0.22) ** 2)
        elif self.estado == "apagando":
            fuerza = max(0.0, 1 - dt / APAGA)
        else:  # mientras aguantas, va humeando
            fuerza = 0.3 * min(1.0, (t - self.desde) / MANTENER) ** 1.5
        x, y, a, b, ux, uy = self.sitio
        arriba = np.array((ux, uy)) / max(np.hypot(ux, uy), 1e-6)
        img = img.copy()
        fuego = self.aliento.fuego
        ruido = fuego._llamas(t)
        otro = np.roll(ruido, 97, axis=1)
        dx, dy = fuego.x - x, fuego.y - y
        # coordenadas de la cabeza: 1 = el borde. s, de lado a lado; v, hacia arriba
        s = (-dx * arriba[1] + dy * arriba[0]) / a
        v = (dx * arriba[0] + dy * arriba[1]) / b
        sube = np.clip(v, 0, 4)
        s = s + (ruido - 0.5) * 0.5 * np.clip(sube + 0.25, 0, 1.6) + 0.08 * np.sin(t * 6 + sube * 3) * sube
        s = s * (1 + 0.3 * np.clip(sube - 1, 0, 2))  # se juntan en punta
        estira = 1 + 1.75 * min(fuerza, 1.4) * (0.7 + 0.85 * otro)  # las llamas salen hacia arriba
        borde = np.sqrt(s * s + np.where(v > 0, v / estira, v) ** 2)
        calor = np.clip((1.36 - borde + (ruido - 0.5) * 0.55) * 1.3, 0, 1) * (0.6 + 0.65 * ruido)
        # fuego que no falta nunca pegado a la cabeza, con el borde irregular y sin llegar al cuello
        fino = cv2.resize(ruido, None, fx=0.5, fy=1, interpolation=cv2.INTER_AREA)
        fino = np.hstack([fino, fino[:, ::-1]])  # el mismo ruido con lenguas más finas, en espejo: sin costuras
        lleno = np.clip((1.2 - borde + (fino - 0.5) * 0.75) / 0.45, 0, 1) * np.clip((v + 1.12) / 0.4, 0, 1)
        calor = np.maximum(calor * np.clip((v + 1.35) / 0.4, 0, 1), lleno * (0.42 + 0.5 * fino))
        calor = (calor * min(fuerza * 1.5, 1)).astype(np.float32)
        # en la cara el fuego es más transparente, para que se te siga viendo
        cara = np.clip(1.35 - np.sqrt(((-dx * arriba[1] + dy * arriba[0]) / (a * 0.86)) ** 2
                                      + ((dx * arriba[0] + dy * arriba[1] + b * 0.2) / (b * 0.82)) ** 2), 0, 0.5) * 2
        cara = cara.astype(np.float32)
        self._abrasar(img, cara * min(fuerza, 1))
        lenguas = np.clip((ruido * 0.6 + otro * 0.4 - 0.5) * 3.2, 0, 1)  # llamas sueltas que cruzan la cara
        calor = calor * (1 - cara * (0.5 - 0.42 * lenguas))
        tapa = np.clip(calor * 2.0 - 0.15, 0, 0.93) * (1 - cara * (0.86 - 0.5 * lenguas))
        self.aliento._sumar(img, np.clip(calor, 0, 0.97), tapa.astype(np.float32))
        # ojos al rojo vivo y la luz del fuego alrededor
        d = np.sqrt(dx * dx + (dy + b * 0.4) ** 2) / (a * 3.6)
        luz = np.clip(1 - d, 0, 1) ** 2 * 0.24 * min(fuerza, 1.2) * (1 + 0.18 * np.sin(t * 31) * np.sin(t * 13))
        luz = luz.astype(np.float32)
        if self.avatar is None and self.activa:
            ojos = np.zeros_like(luz)
            for ojo in OJOS:
                p = self.aliento._sitio(self.aliento.puntos[list(ojo)])
                cv2.fillPoly(ojos, [np.round(p / 4 * 16).astype(np.int32)], 1.0, cv2.LINE_AA, 4)
            halo = cv2.GaussianBlur(ojos, (0, 0), max(a / 28, 1)) * 0.9
            luz = luz + (cv2.GaussianBlur(ojos, (0, 0), 0.8) * 0.85 + halo) * min(fuerza, 1)
        self.aliento._sumar(img, luz)
        for i in range(int(26 * min(fuerza, 1))):  # ascuas que salen volando
            f = (t * (0.5 + i % 5 * 0.12) + i * 0.381) % 1.0
            lado = np.sin(i * 2.4) * 0.95 + np.sin(t * 3 + i) * 0.22 * f
            q = np.array((x, y)) + arriba * (b * 0.3 + f * a * 4) + np.array((-arriba[1], arriba[0])) * lado * a
            r = max(1, round(a / 60 * (1.6 - f)))
            cv2.circle(img, (int(q[0]), int(q[1])), r, (70, 210 - int(f * 130), 255), -1, cv2.LINE_AA)
        return img

    def cerrar(self):
        if self.hilo:
            self.hilo.shutdown(wait=True)
        if self.det:
            self.det.close()
            self.det_manos.close()
