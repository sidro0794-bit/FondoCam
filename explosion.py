"""Pulgar arriba 1,3 s: explosión detrás de ti y el fondo se queda en negro. Repitiéndolo, vuelve."""
import cv2
import numpy as np

MANTENER = 1.3                  # segundos con el pulgar arriba
ESTALLA, VUELVE = 1.8, 0.6      # lo que dura la explosión y la vuelta del fondo


def _d(a, b):
    return float(np.linalg.norm(a - b))


def pulgar_arriba(m):
    """El pulgar estirado hacia arriba y los otros cuatro dedos cerrados."""
    palma = max(_d(m[9], m[0]), _d(m[17], m[5]) * 1.4, 1)
    d = m[4] - m[2]
    arriba = -d[1] > abs(d[0]) * 1.2 and -d[1] > palma * 0.45
    el_mas_alto = m[4][1] < min(m[i][1] for i in (5, 8, 12, 16, 20)) - palma * 0.2
    cerrados = all(_d(m[p], m[0]) < _d(m[p - 2], m[0]) * 1.12 for p in (8, 12, 16, 20))
    return bool(arriba and el_mas_alto and cerrados)


class Explosion:
    def __init__(self, W, H, fuego):
        self.W, self.H, self.fuego = W, H, fuego  # fuego presta sus llamas y colores
        self.azar = np.random.default_rng()
        self.y, self.x = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32) * 4  # en píxeles de la imagen entera
        self.apagar()

    def apagar(self):
        self.estado = "nada"  # nada, negro (explotando o ya a oscuras), volviendo
        self.desde, self.visto, self.t0, self.suelta = None, 0, 0, True
        self.mano, self.centro, self.trozos = None, None, []

    @property
    def cargando(self):
        return self.desde is not None

    @property
    def activa(self):
        return self.estado != "nada"

    def actualizar(self, manos, t, libre=True):
        """Devuelve True mientras se carga o estalla (los demás gestos esperan)."""
        arriba = [m for m in manos if pulgar_arriba(m)]
        if arriba:
            self.visto = t
        elif t - self.visto > 0.4:
            self.suelta = True  # hay que bajar el pulgar antes de repetir
        estallando = self.estado == "negro" and t - self.t0 < ESTALLA
        if estallando or self.estado == "volviendo":
            self.desde = None
            return True
        if arriba and libre and self.suelta:
            self.mano = arriba[0][4].astype(float)
            if self.desde is None:
                self.desde = t
            elif t - self.desde >= MANTENER:
                self.desde, self.suelta, self.t0 = None, False, t
                if self.estado == "nada":
                    self.estallar(t)
                else:
                    self.estado = "volviendo"
        elif self.desde is not None and (not libre or t - self.visto > 0.25):
            self.desde = None
        return self.desde is not None

    def estallar(self, t):
        self.estado, self.t0, self.centro = "negro", t, None
        n = 170
        angulo = self.azar.uniform(0, 2 * np.pi, n)
        vel = self.azar.uniform(250, 1300, n)
        self.trozos = list(zip(np.cos(angulo) * vel, np.sin(angulo) * vel, self.azar.uniform(0.5, 1.7, n),
                               self.azar.integers(2, 7, n)))

    def pintar_carga(self, img, t):
        """El aro alrededor del pulgar mientras aguantas."""
        if self.desde is not None:
            f = min(1.0, (t - self.desde) / MANTENER)
            p = self.mano.astype(int).tolist()
            cv2.ellipse(img, p, (30, 30), -90, 0, 360 * f, (40, 160, 255), 5, cv2.LINE_AA)

    def componer(self, salida, silueta, t):
        """salida: la imagen normal. silueta(): dónde estás tú (0..1). Devuelve la nueva imagen."""
        if not self.activa:
            return salida
        dt = t - self.t0
        if self.estado == "volviendo" and dt >= VUELVE:
            self.estado = "nada"
            return salida
        a = silueta().astype(np.float32)
        if a.max() > 1.5:
            a /= 255
        if self.estado == "volviendo":
            fondo = cv2.convertScaleAbs(salida, alpha=dt / VUELVE)
        else:
            if self.centro is None:  # estalla justo detrás de ti
                chica = a[::8, ::8] > 0.5
                if chica.any():
                    ys, xs = np.nonzero(chica)
                    self.centro = np.array((np.median(xs) * 8, np.percentile(ys, 35) * 8), float)
                else:
                    self.centro = np.array((self.W / 2, self.H / 2))
            fondo = self._explosion(salida, dt, t) if dt < ESTALLA else np.zeros_like(salida)
        yo = salida
        if self.estado == "negro" and dt < 0.9:  # la luz de la explosión te tiñe de naranja
            k = (1 - dt / 0.9) * 0.45
            yo = cv2.addWeighted(salida, 1 - k, np.full_like(salida, (40, 140, 255)), k, 0)
        return cv2.blendLinear(yo, fondo, a, 1 - a)

    def _explosion(self, salida, dt, t):
        cx, cy = self.centro
        medio = (self.W // 2, self.H // 2)
        salida = cv2.resize(salida, medio, interpolation=cv2.INTER_AREA)
        d = np.sqrt((self.x - cx) ** 2 + (self.y - cy) ** 2)
        ruido = self.fuego._llamas(t)
        lejos = float(np.hypot(self.W, self.H))
        radio = 60 + lejos * min(1.0, dt / 0.55) ** 0.7
        dentro = np.clip((radio - d + (ruido - 0.5) * 380) / 90, 0, 1)
        # la bola de fuego: se abre, se enfría y deja todo negro desde el centro
        hueco = lejos * 1.25 * max(0.0, (dt - 0.45) / (ESTALLA - 0.55)) ** 1.3
        quema = np.clip((d - hueco + (ruido - 0.5) * 520) / 220, 0, 1)
        calor = np.clip((1.05 - d / (radio + 1) * 0.55 + (ruido - 0.5) * 1.3) * (1 - 0.45 * dt / ESTALLA), 0, 1)
        tapa = cv2.resize(dentro.astype(np.float32), medio)
        fondo = cv2.blendLinear(np.zeros_like(salida), salida, tapa, 1 - tapa)  # lo que aún no ha alcanzado
        h8 = (np.clip(calor * quema, 0, 1) * 255).astype(np.uint8)
        color = cv2.resize(cv2.LUT(cv2.merge((h8, h8, h8)), self.fuego.paleta), medio)
        llama = cv2.resize(np.clip(dentro * quema, 0, 1).astype(np.float32), medio)
        fondo = cv2.blendLinear(color, fondo, llama, 1 - llama)
        if dt < 0.7:  # onda expansiva
            r = int(80 + dt * 2300) // 2
            fuerza = 1 - dt / 0.7
            cv2.circle(fondo, (int(cx) // 2, int(cy) // 2), r, (int(200 * fuerza), int(235 * fuerza), int(255 * fuerza)),
                       max(1, int(13 * fuerza)), cv2.LINE_AA)
        for vx, vy, vida, grosor in self.trozos:  # chispas y cascotes
            if dt >= vida:
                continue
            frena = (1 - np.exp(-dt * 2.2)) / 2.2
            p = np.array((cx + vx * frena, cy + vy * frena + 260 * dt * dt))
            cola = p - np.array((vx, vy)) * np.exp(-dt * 2.2) * 0.035
            f = 1 - dt / vida
            cv2.line(fondo, (cola / 2).astype(int).tolist(), (p / 2).astype(int).tolist(),
                     (int(120 * f * f), int(235 * f), 255), max(1, int(grosor) // 2), cv2.LINE_AA)
        if dt < 0.18:  # fogonazo
            k = 1 - dt / 0.18
            cv2.addWeighted(fondo, 1 - k, np.full_like(fondo, (220, 250, 255)), k, 0, dst=fondo)
        k = max(0.0, 1 - dt / 0.8) * 13  # sacudida
        if k:
            fondo = cv2.warpAffine(fondo, np.float32([[1, 0, np.sin(t * 95) * k], [0, 1, np.cos(t * 80) * k]]),
                                   medio, borderMode=cv2.BORDER_REFLECT)
        return cv2.resize(fondo, (self.W, self.H))
