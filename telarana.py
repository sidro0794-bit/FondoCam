"""Telarañas: índice y meñique arriba (corazón y anular doblados) y se lanzan por toda la pantalla."""
import cv2
import numpy as np

MANTENER = 0.35                       # segundos haciendo el gesto
VUELO, CRECE, DURA, CAE = 0.22, 0.28, 1.8, 0.7


def _d(a, b):
    return float(np.linalg.norm(a - b))


def _recto(w, b):
    """1 = dedo recto. w son los puntos en 3D, así vale aunque apunte a la cámara."""
    largo = _d(w[b], w[b + 1]) + _d(w[b + 1], w[b + 2]) + _d(w[b + 2], w[b + 3])
    return _d(w[b], w[b + 3]) / max(largo, 1e-6)


def gesto(m, w=None):
    """Índice y meñique estirados, los dos de en medio recogidos. El pulgar da igual."""
    if w is not None:
        indice, corazon, anular, menique = (_recto(w, b) for b in (5, 9, 13, 17))
        extremos = min(indice, menique)
        if extremos > 0.88 and corazon < min(0.82, extremos - 0.12) and anular < 0.92:
            return True
    fuera = _d(m[8], m[0]) > _d(m[6], m[0]) * 1.18 and _d(m[20], m[0]) > _d(m[18], m[0]) * 1.14
    dentro = all(_d(m[p], m[0]) < _d(m[p - 2], m[0]) * 1.09 for p in (12, 16))
    corto = _d(m[12], m[0]) + _d(m[16], m[0]) < (_d(m[8], m[0]) + _d(m[20], m[0])) * 0.84
    return bool(fuera and dentro and corto)


class Telarana:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.azar = np.random.default_rng()
        self.apagar()

    def apagar(self):
        self.estado = "nada"  # nada, cargando, lanzada
        self.desde, self.visto, self.t0 = 0, 0, 0
        self.origen, self.telas, self.suelta = None, [], True

    @property
    def cargando(self):
        return self.estado == "cargando"

    @property
    def activa(self):
        return self.estado == "lanzada"

    def actualizar(self, manos, t, libre=True, mundo=()):
        """Devuelve True mientras manda (los demás gestos esperan)."""
        con_gesto = [m for i, m in enumerate(manos) if gesto(m, mundo[i] if i < len(mundo) else None)]
        if con_gesto:
            self.visto = t
        elif t - self.visto > 0.3:
            self.suelta = True  # hay que deshacer el gesto para volver a lanzar
        if self.estado == "lanzada":
            return True
        if not libre or not self.suelta:
            self.estado = "nada"
            return False
        if con_gesto:
            self.origen = con_gesto[0][9].astype(float)
            if self.estado == "nada":
                self.estado, self.desde = "cargando", t
            elif t - self.desde >= MANTENER:
                self.lanzar(t)
        elif self.estado == "cargando" and t - self.visto > 0.25:
            self.estado = "nada"
        return self.estado != "nada"

    # ---------- forma de las telas ----------
    def _tela(self, centro, radio, retraso):
        """Radios y vueltas colgando, como líneas alrededor de (0, 0)."""
        a = self.azar
        n = int(a.integers(9, 13))
        angulos = np.linspace(0, 2 * np.pi, n, endpoint=False) + a.uniform(0, 1) + a.uniform(-0.12, 0.12, n)
        largos = radio * a.uniform(0.9, 1.3, n)
        rayos = [np.array(((0, 0), (np.cos(g) * l, np.sin(g) * l))) for g, l in zip(angulos, largos)]
        vueltas = []
        for f in (0.13, 0.25, 0.39, 0.54, 0.7, 0.87):
            puntos = []
            for i in range(n):
                g0, g1 = angulos[i], angulos[(i + 1) % n]
                if g1 < g0:
                    g1 += 2 * np.pi
                p0 = np.array((np.cos(g0), np.sin(g0))) * radio * f * a.uniform(0.94, 1.06)
                p1 = np.array((np.cos(g1), np.sin(g1))) * radio * f * a.uniform(0.94, 1.06)
                for k in np.linspace(0, 1, 6):  # cada tramo se comba hacia el centro
                    puntos.append((p0 + (p1 - p0) * k) * (1 - 0.16 * np.sin(np.pi * k)))
            vueltas.append(np.array(puntos + puntos[:1]))
        return dict(c=np.array(centro, float), rayos=rayos, vueltas=vueltas, retraso=retraso,
                    cae=a.uniform(0.6, 1.4))

    def lanzar(self, t):
        self.estado, self.t0, self.suelta = "lanzada", t, False
        W, H, a = self.W, self.H, self.azar
        self.telas = []
        # las esquinas, los bordes y el centro: entre todas tapan la pantalla
        sitios = [(0.04, 0.06), (0.96, 0.06), (0.04, 0.94), (0.96, 0.94), (0.5, 0.02), (0.5, 0.97),
                  (0.27, 0.45), (0.73, 0.42), (0.5, 0.55)]
        for i, (x, y) in enumerate(sitios):
            centro = (x * W + a.uniform(-60, 60), y * H + a.uniform(-40, 40))
            radio = a.uniform(250, 340) if i < 6 else a.uniform(280, 390)
            self.telas.append(self._tela(centro, radio, float(a.uniform(0, 0.3))))

    # ---------- dibujo ----------
    def _hilo(self, capa, a, b, t, semilla):
        """Cuerda de la mano al punto de impacto: varias hebras que ondean."""
        k = np.linspace(0, 1, 24)[:, None]
        v = b - a
        n = np.array((-v[1], v[0])) / max(np.linalg.norm(v), 1)
        for hebra, grosor in ((0, 4), (1, 2), (-1, 2)):
            onda = np.sin(k * 9 + t * 22 + semilla) * 5 + hebra * 7 * (1 - k)
            puntos = a + v * k + n * onda * np.sin(np.pi * k) ** 0.5
            cv2.polylines(capa, [puntos.astype(np.int32)], False, 255, grosor, cv2.LINE_AA)

    def pintar(self, img, t):
        """Dibuja sobre img (se modifica)."""
        if self.estado == "cargando":  # hebras que se van juntando en la mano
            f = min(1.0, (t - self.desde) / MANTENER)
            for k in range(8):
                g = k * np.pi / 4 + t * 3
                d = np.array((np.cos(g), np.sin(g)))
                cv2.line(img, (self.origen + d * (15 + 50 * (1 - f))).astype(int).tolist(),
                         (self.origen + d * (30 + 80 * (1 - f))).astype(int).tolist(),
                         (245, 245, 245), 2, cv2.LINE_AA)
            return
        if self.estado != "lanzada":
            return
        dt = t - self.t0
        fin = VUELO + 0.3 + CRECE + DURA
        if dt >= fin + CAE:
            self.estado, self.telas = "nada", []
            return
        caida = max(0.0, (dt - fin) / CAE)
        capa = np.zeros((self.H, self.W), np.uint8)
        for i, tela in enumerate(self.telas):
            d = dt - tela["retraso"]
            if d <= 0:
                continue
            baja = np.array((0, caida * caida * self.H * tela["cae"]))
            centro = tela["c"] + baja
            if d < VUELO:  # el disparo va de camino
                punta = self.origen + (centro - self.origen) * (d / VUELO)
                self._hilo(capa, self.origen, punta, t, i)
                cv2.circle(capa, punta.astype(int).tolist(), 11, 255, -1, cv2.LINE_AA)
                continue
            f = min(1.0, (d - VUELO) / CRECE)
            escala = 1 - (1 - f) ** 3 + 0.07 * np.sin(f * np.pi)  # se abre de golpe y rebota
            if d < VUELO + 0.45:
                self._hilo(capa, self.origen, centro, t, i)
            cv2.polylines(capa, [(centro + r * escala).astype(np.int32) for r in tela["rayos"]], False, 255, 3,
                          cv2.LINE_AA)
            cv2.polylines(capa, [(centro + v * escala).astype(np.int32) for v in tela["vueltas"]], False, 215, 2,
                          cv2.LINE_AA)
            cv2.circle(capa, centro.astype(int).tolist(), int(13 * escala), 255, -1, cv2.LINE_AA)
        # sombra por detrás para que se vea también sobre fondos claros, y un velo lechoso
        fuera = 1 - caida
        limpia = img.copy() if fuera < 1 else None
        velo = 0.14 * min(1.0, dt / 0.5)
        cv2.convertScaleAbs(img, dst=img, alpha=1 - velo, beta=255 * velo)
        hilos = cv2.cvtColor(capa, cv2.COLOR_GRAY2BGR)
        sombra = cv2.convertScaleAbs(hilos[:-5, :-4], alpha=0.42)
        cv2.subtract(img[5:, 4:], sombra, dst=img[5:, 4:])
        cv2.max(img, hilos, dst=img)  # hilos blancos encima
        if limpia is not None:  # al caer se van volviendo transparentes
            cv2.addWeighted(img, fuera, limpia, 1 - fuera, 0, dst=img)
