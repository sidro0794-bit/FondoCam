"""Fuego en el dedo: un índice arriba enciende una llama que sigue la punta.
Al lanzarla (movimiento rápido, abriendo la mano o hacia la cámara) el fuego cubre toda la pantalla."""
import cv2
import numpy as np

import pizarra

ENCENDER = 0.8                                  # segundos con el índice arriba
VUELO, CRECE, ARDE, APAGA = 0.4, 0.5, 1.2, 0.9  # segundos de cada fase del lanzamiento
VELOCIDAD = 600                                 # píxeles por segundo para que cuente como lanzamiento


def _d(a, b):
    return float(np.linalg.norm(a - b))


def dedo_arriba(m):
    """Solo el índice, y apuntando hacia arriba."""
    d = m[8] - m[5]
    # los otros tres bien cerrados: a medio doblar suele ser el sello visto como una sola mano
    cerrados = sum(_d(m[t], m[0]) / max(_d(m[t - 2], m[0]), 1) for t in (12, 16, 20)) / 3 < 0.85
    return cerrados and pizarra.solo_indice(m) and -d[1] > abs(d[0]) * 1.6 and -d[1] > pizarra._tam(m) * 0.6


def _paleta():
    """Intensidad 0..255 -> color del fuego (BGR)."""
    puntos = [0, 50, 100, 150, 205, 255]
    colores = np.array([(0, 0, 0), (0, 10, 120), (0, 50, 230), (0, 140, 255), (60, 220, 255), (215, 255, 255)])
    return np.dstack([np.interp(np.arange(256), puntos, colores[:, i]) for i in range(3)]).astype(np.uint8)


def _ruido(azar, celda, alto):
    """Ruido de 320x360 que se repite sin costuras en vertical."""
    base = azar.random((360 // alto, 320 // celda)).astype(np.float32)
    grande = cv2.resize(np.tile(base, (3, 1)), (320, 1080), interpolation=cv2.INTER_CUBIC)
    return np.clip(grande[360:720], 0, 1)


class Fuego:
    def __init__(self, W, H):
        self.W, self.H = W, H
        azar = np.random.default_rng(7)
        self.ruido_a, self.ruido_b = _ruido(azar, 32, 60), _ruido(azar, 10, 24)  # alargado: lenguas
        self.ruido_c = _ruido(azar, 4, 8)
        self.paleta = _paleta()
        self.y, self.x = np.mgrid[0:180, 0:320].astype(np.float32) * 4  # malla a 1/4, en píxeles de imagen
        self.apagar()

    def apagar(self):
        self.estado = "nada"  # nada, cargando, dedo, lanzado
        self.desde, self.visto, self.t0 = None, 0, 0
        self.objetivo, self.pos, self.tam = None, None, 100
        self.huella = []  # (t, punta, tamaño de la mano) de los últimos instantes
        self.otra_postura, self.abierta = None, 0
        self.origen, self.destino = None, None

    @property
    def cargando(self):
        return self.estado in ("cargando", "dedo")

    def actualizar(self, manos, t, libre=True):
        """Devuelve True mientras el fuego manda (los demás gestos esperan)."""
        if self.estado == "lanzado":
            return True
        if self.estado == "dedo":  # ya encendida: solo cuenta lanzarla o apagarla
            return self._seguir(manos, t)
        arriba = [m for m in manos if dedo_arriba(m)]
        dos = sum(pizarra.solo_indice(m) for m in manos) >= 2  # dos índices es la pizarra
        juntas = len(manos) == 2 and _d(manos[0][0], manos[1][0]) < pizarra._tam(manos[0]) * 2.2
        if not libre or dos or juntas:
            self.apagar()
            return False
        if len(arriba) == 1:
            if self.desde is None:
                self.desde = t
            self.visto, self.estado = t, "cargando"
            m = arriba[0]
            self.objetivo = m[8].astype(float)
            if t - self.desde >= ENCENDER:
                self.estado, self.t0 = "dedo", t
                self.tam = pizarra._tam(m)
                self.pos = self.objetivo.copy()
                self.huella, self.otra_postura, self.abierta = [(t, self.objetivo, self.tam)], None, 0
        elif t - self.visto > 0.35:
            self.desde, self.estado = None, "nada"
        return self.estado == "cargando"

    def _seguir(self, manos, t):
        cerca = [m for m in manos if _d(m[8], self.objetivo) < 700]
        if not cerca:
            # la mano desaparece: si se estaba moviendo es que la has lanzado (sale borrosa)
            v = self._velocidad(0.02)
            if manos and t - self.t0 > 0.3:  # ha saltado lejísimos de golpe
                m = min(manos, key=lambda h: _d(h[8], self.objetivo))
                self._lanzar(m[8] - self.objetivo, t)
            elif t - self.visto < 0.5 and np.linalg.norm(v) > VELOCIDAD * 0.45:
                self._lanzar(v, t)
            elif t - self.visto > 0.8:
                self.apagar()
                return False
            return True
        m = min(cerca, key=lambda h: _d(h[8], self.objetivo))
        punta, tam = m[8].astype(float), pizarra._tam(m)
        self.objetivo, self.tam, self.visto = punta, tam, t
        self.huella = [h for h in self.huella if t - h[0] <= 0.3] + [(t, punta, tam)]
        v = self._velocidad()
        antes = min(h[2] for h in self.huella)
        # abrir la mano también la lanza (dos veces seguidas, para que no salte por un error)
        abierta = all(_d(m[p], m[0]) > _d(m[p - 2], m[0]) * 1.15 for p in (8, 12, 16, 20))
        self.abierta = self.abierta + 1 if abierta else 0
        if t - self.t0 > 0.3:
            if self.abierta >= 2:
                self._lanzar(v, t)
                return True
            if self._golpe(t):
                return True
            if tam > antes * 1.4 and tam > 110:  # empujón hacia la cámara
                self._lanzar(np.zeros(2), t)
                return True
        # otra postura tranquila durante 1,2 s apaga la llama
        if pizarra.solo_indice(m):
            self.otra_postura = None
        elif self.otra_postura is None:
            self.otra_postura = t
        elif t - self.otra_postura > 1.2:
            self.apagar()
            return False
        return True

    def seguir_punta(self, manos, t):
        """Entre detecciones: la llama va con la punta del dedo."""
        if self.estado != "dedo" or not manos:
            return
        m = min(manos, key=lambda h: _d(h[8], self.objetivo))
        if _d(m[8], self.objetivo) < 500:
            self.objetivo = np.array(m[8], float)
            self.huella = [h for h in self.huella if t - h[0] <= 0.3] + [(t, self.objetivo, self.tam)]
            self._golpe(t)

    def _golpe(self, t):
        """Cualquier movimiento medio brusco la lanza. Devuelve True si ha salido."""
        if self.estado != "dedo" or t - self.t0 < 0.3:
            return False
        v = self._velocidad()
        if np.linalg.norm(v) <= VELOCIDAD:
            return False
        self._lanzar(v, t)
        return True

    def _velocidad(self, minimo=0.02):
        if len(self.huella) < 2:
            return np.zeros(2)
        fin = self.huella[-1]
        mejor = np.zeros(2)
        for h in self.huella[:-1]:
            dt = fin[0] - h[0]
            if minimo <= dt <= 0.25 and _d(fin[1], h[1]) > 60:
                v = (fin[1] - h[1]) / dt
                if np.linalg.norm(v) > np.linalg.norm(mejor):
                    mejor = v
        return mejor

    def _lanzar(self, v, t):
        self.estado, self.t0 = "lanzado", t
        self.origen = (self.pos if self.pos is not None else self.objetivo).copy()
        largo = np.linalg.norm(v)
        if largo > 1:
            destino = self.origen + v / largo * 600
        else:
            destino = np.array((self.W / 2, self.H / 2))
        self.destino = np.clip(destino, (60, 60), (self.W - 60, self.H - 60))

    # ---------- dibujo ----------
    def _llamas(self, t):
        """Ruido de fuego que sube, 180x320, valores 0..1."""
        a = int(t * 240) % 180
        b = int(t * 430) % 180
        c = int(t * 610) % 180
        n = self.ruido_a[a:a + 180] * 0.52 + self.ruido_b[b:b + 180] * 0.32 + self.ruido_c[c:c + 180] * 0.16
        return np.clip((n - 0.5) * 1.25 + 0.5, 0, 1)

    def _sumar(self, img, calor, alfa=None):
        """calor: 0..1 a 1/4 de tamaño. Sin alfa suma luz; con alfa tapa la imagen."""
        h8 = (np.clip(calor, 0, 1) * 255).astype(np.uint8)
        color = cv2.LUT(cv2.merge((h8, h8, h8)), self.paleta)
        color = cv2.resize(color, (self.W, self.H))
        if alfa is None:
            cv2.add(img, color, dst=img)
        else:
            a = cv2.resize(np.clip(alfa, 0, 1).astype(np.float32), (self.W, self.H))
            cv2.blendLinear(color, img, a, 1 - a, dst=img)

    def _bola(self, centro, radio, t, cola):
        """Llama con la punta en la dirección `cola` (arriba cuando está quieta en el dedo)."""
        u = cola / max(np.linalg.norm(cola), 1e-6)
        dx, dy = self.x - centro[0], self.y - centro[1]
        largo = dx * u[0] + dy * u[1]
        ancho = -dx * u[1] + dy * u[0]
        ruido = self._llamas(t)
        ancho = ancho + (ruido - 0.5) * radio * 1.6 * np.clip(largo / radio, 0, 2)
        estira = np.where(largo > 0, 2.8, 1.0)
        estrecha = 1 + np.clip(largo / (radio * 2.8), 0, 1) * 1.5
        d = np.sqrt((largo / estira) ** 2 + (ancho * estrecha) ** 2) / radio
        forma = np.clip(1.25 - d, 0, 1) * (0.55 + ruido * 0.9)
        halo = np.clip(1 - np.sqrt(dx * dx + dy * dy) / (radio * 3.2), 0, 1) ** 2 * 0.3
        return forma * 1.15 + halo

    def _chispas(self, img, centro, radio, t):
        for i in range(18):
            f = (t * (0.9 + i % 4 * 0.25) + i * 0.173) % 1.0
            x = centro[0] + np.sin(i * 2.3 + t * 5) * radio * (0.3 + f)
            y = centro[1] - f * radio * 4.5
            if f < 0.85:
                cv2.circle(img, (int(x), int(y)), 1 + i % 3, (80, 200 - int(f * 130), 255), -1, cv2.LINE_AA)

    def pintar(self, img, t):
        """Dibuja sobre img (se modifica). No hace nada si no hay fuego."""
        if self.estado == "cargando":  # chispitas: se está encendiendo
            f = min(1.0, (t - self.desde) / ENCENDER)
            self._chispas(img, self.objetivo, 8 + 22 * f, t)
        elif self.estado == "dedo":
            self.pos += (self.objetivo - self.pos) * 0.85
            radio = float(np.clip(self.tam * 0.3, 30, 80)) * min(1.0, 0.3 + (t - self.t0) * 2.5)
            centro = self.pos + (0, -radio * 0.75)
            self._sumar(img, self._bola(centro, radio, t, np.array((0.0, -1.0))))
            self._chispas(img, centro, radio, t)
        elif self.estado == "lanzado":
            self._lanzamiento(img, t - self.t0, t)

    def _lanzamiento(self, img, dt, t):
        if dt < VUELO:
            f = dt / VUELO
            centro = self.origen + (self.destino - self.origen) * (1 - (1 - f) ** 2)
            cola = self.origen - self.destino
            if np.linalg.norm(cola) < 30:
                cola = np.array((0.0, -1.0))
            self._sumar(img, self._bola(centro, 55 + 170 * f * f, t, cola))
            return
        dt -= VUELO
        if dt >= CRECE + ARDE + APAGA:
            self.apagar()
            return
        ruido = self._llamas(t)
        d = np.sqrt((self.x - self.destino[0]) ** 2 + (self.y - self.destino[1]) ** 2)
        lejos = float(np.hypot(self.W, self.H)) + 500
        radio = 220 + lejos * min(1.0, dt / CRECE) ** 1.6
        frente = np.clip((radio - d + (ruido - 0.5) * 420) / 200, 0, 1)
        calor = np.clip(0.16 + (ruido - 0.25) * 1.35 + (self.y / self.H - 0.5) * 0.45, 0.2, 0.97)
        calor = np.maximum(calor, np.clip(1 - np.abs(d - radio) / 160, 0, 1) * 0.95)  # borde que avanza
        resto = max(0.0, (dt - CRECE - ARDE) / APAGA)
        if resto:  # se consume desde arriba, a jirones
            frente *= np.clip((ruido * 0.55 + self.y / self.H * 0.75 - resto * 1.5) * 3 + 0.35, 0, 1)
            frente *= min(1.0, (1 - resto) * 3)
        self._sumar(img, calor, frente)
        destello = max(0.0, 1 - dt / 0.2)
        if destello:
            cv2.addWeighted(img, 1 - destello * 0.6, np.full_like(img, (190, 235, 255)), destello * 0.6, 0, dst=img)
