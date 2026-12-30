"""Aliento de fuego: con la boca MUY abierta durante 1 segundo, sale fuego por la boca."""
import cv2
import numpy as np

import juegos

CARGA = 1.0              # segundos con la boca muy abierta
ABRE, CIERRA = 0.155, 0.105  # hueco entre labios / alto de la cara (hablando no pasa de ~0.10)
ANCHO = 0.48             # además, hueco / ancho de la boca (una sonrisa grande no llega)
MAXIMO = 4.0             # segundos seguidos echando fuego
LABIOS = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191)


def medir(p):
    """p: los puntos de la cara. Devuelve cuánto está abierta la boca y por dónde sale el fuego."""
    hueco = np.linalg.norm(p[13] - p[14])
    cara = max(np.linalg.norm(p[10] - p[152]), 1)
    abajo = (p[152] - p[10]) / cara  # ejes de tu cabeza, para que valga inclinada
    derecha = np.array((abajo[1], -abajo[0]))
    medio = (p[234] + p[454]) / 2
    ancho = max(np.linalg.norm(p[234] - p[454]), cara * 0.75, 1)  # de perfil la cara se estrecha
    contorno = p[list(LABIOS)]
    return dict(alto=float(hueco / cara), redonda=float(hueco / max(np.linalg.norm(p[78] - p[308]), 1)),
                contorno=contorno, boca=contorno.mean(axis=0), cara=float(ancho),
                giro=float(np.dot(p[1] - medio, derecha) / ancho), abajo=abajo)


class Aliento:
    def __init__(self, W, H, fuego):
        self.W, self.H, self.fuego = W, H, fuego  # fuego presta sus llamas y colores
        self.detector, self.de_lejos = None, None
        self.zoom, self.donde = False, (W / 2, H / 2)  # si estás lejos, se amplía donde estabas
        self.azar = np.random.default_rng()
        self.manchas = {}
        self.puntos, self.puntos_t, self.siempre = None, 0, False  # la última cara, para el fuego de la cabeza
        self.encoger = False  # modo stream: tú sales pequeño abajo a la izquierda
        self.apagar()

    def apagar(self):
        self.estado = "nada"  # nada, cargando, fuego, cansado (hay que cerrar la boca)
        self.desde, self.visto, self.mirado, self.antes = 0, 0, 0, None
        self.cara, self.gotas = None, []

    @property
    def activo(self):
        return self.estado == "fuego" or bool(self.gotas)

    def mirar(self, frame, t):
        # parado mira 10 veces por segundo; con la boca abierta, en todos los fotogramas
        if self.estado == "nada" and not self.siempre and t - self.mirado < 0.1:
            return
        self.mirado = t
        if self.detector is None:
            self.detector = juegos.Cara(self.W, self.H)
        p = self._buscar(frame, t)
        if p is not None:
            self.puntos, self.puntos_t = p, t
        self.actualizar(None if p is None else medir(p), t)

    def _buscar(self, frame, t):
        """La cara entera; si no la ve (lejos se hace pequeña), prueba ampliando la zona donde estaba."""
        p = None if self.zoom else self.detector.puntos(frame, t)
        if p is None:
            if self.de_lejos is None:
                self.de_lejos = juegos.Cara(self.W, self.H)
            w, h = self.W // 2, self.H // 2
            x = int(np.clip(self.donde[0] - w / 2, 0, self.W - w))
            y = int(np.clip(self.donde[1] - h / 2, 0, self.H - h))
            p = self.de_lejos.puntos(cv2.resize(frame[y:y + h, x:x + w], (self.W, self.H)), t)
            if p is not None:
                p = p * 0.5 + (x, y)
            # ampliado mientras siga siendo pequeña
            self.zoom = p is not None and np.linalg.norm(p[10] - p[152]) < self.H * 0.25
        if p is not None:
            self.donde = p[1]
        return p

    def actualizar(self, cara, t):
        abierta = cara is not None and cara["alto"] > ABRE and cara["redonda"] > ANCHO
        sigue = cara is not None and cara["alto"] > CIERRA
        if cara is not None:
            if self.cara is not None and self.estado != "nada":  # sin temblor
                for k in ("contorno", "boca", "giro", "cara", "abajo"):
                    cara[k] = self.cara[k] * 0.35 + cara[k] * 0.65
            self.cara = cara
        if self.estado == "nada":
            if abierta:
                self.estado, self.desde, self.visto = "cargando", t, t
        elif self.estado == "cargando":
            if abierta:
                self.visto = t
                if t - self.desde >= CARGA:
                    self.estado, self.desde = "fuego", t
            elif t - self.visto > 0.15:  # un fallo suelto no cuenta; cerrarla, sí
                self.estado = "nada"
        elif self.estado == "fuego":
            if sigue:
                self.visto = t
            if t - self.desde > MAXIMO:
                self.estado = "cansado"
            elif t - self.visto > 0.2:
                self.estado = "nada"
        elif not sigue:  # cansado: se recarga al cerrar la boca
            self.estado = "nada"

    # ---------- dibujo ----------
    def _sitio(self, p):
        """De la cámara a la imagen que se envía."""
        if not self.encoger:
            return p
        return p * 0.42 + (0, self.H - self.H * 0.42)

    def _mancha(self, r):
        if r not in self.manchas:
            y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
            self.manchas[r] = np.clip(1 - np.sqrt(x * x + y * y) / r, 0, 1) ** 1.3
        return self.manchas[r]

    def _sumar(self, img, calor, alfa=None):
        """Como el del fuego, pero solo en el trozo donde hay algo: mucho más rápido."""
        filas, columnas = np.flatnonzero(calor.max(axis=1) > 0.01), np.flatnonzero(calor.max(axis=0) > 0.01)
        if not len(filas):
            return
        ay, by, ax, bx = filas[0], filas[-1] + 1, columnas[0], columnas[-1] + 1
        zona = img[ay * 4:by * 4, ax * 4:bx * 4]
        tam = (zona.shape[1], zona.shape[0])
        h8 = (np.clip(calor[ay:by, ax:bx], 0, 1) * 255).astype(np.uint8)
        color = cv2.resize(cv2.LUT(cv2.merge((h8, h8, h8)), self.fuego.paleta), tam)
        if alfa is None:
            cv2.add(zona, color, dst=zona)
        else:
            a = cv2.resize(np.clip(alfa[ay:by, ax:bx], 0, 1).astype(np.float32), tam)
            zona[:] = cv2.blendLinear(color, np.ascontiguousarray(zona), a, 1 - a)

    def _soltar_gotas(self, t, dt):
        c, k = self.cara, 0.42 if self.encoger else 1.0
        lado = float(np.clip((abs(c["giro"]) - 0.05) / 0.2, 0, 1))  # 0 de frente, 1 de perfil
        abajo = c["abajo"] / max(np.linalg.norm(c["abajo"]), 1e-6)
        derecha = np.array((abajo[1], -abajo[0]))
        chorro = derecha * (np.sign(c["giro"]) or 1.0) + abajo * 0.2
        hacia = np.arctan2(chorro[1], chorro[0])
        frente = np.arctan2(abajo[1], abajo[0])
        boca = self._sitio(c["boca"])
        ancho = np.ptp(self._sitio(c["contorno"])[:, 0])
        for _ in range(int(240 * dt) + 1):
            if self.azar.random() < lado:  # chorro hacia donde miras
                angulo, vel = hacia + self.azar.normal(0, 0.16), self.azar.uniform(850, 1250)
                grande = self.azar.uniform(0.32, 0.55)
            else:  # de frente: se abre hacia la cámara, cada vez más grande
                angulo, vel = frente + self.azar.normal(0, 0.8), self.azar.uniform(380, 1050)
                grande = self.azar.uniform(0.45, 0.85)
            v = np.array((np.cos(angulo), np.sin(angulo))) * vel * k
            p = boca + self.azar.normal(0, max(ancho, 8) * 0.12, 2)
            self.gotas.append((p, v, t - self.azar.uniform(0, dt), self.azar.uniform(0.35, 0.7),
                               c["cara"] * k * grande, max(ancho * 0.3, 8)))

    def pintar(self, img, t):
        """Devuelve la imagen con el fuego (la misma si no hay nada que pintar)."""
        dt = 0.033 if self.antes is None else min(max(t - self.antes, 0), 0.1)
        self.antes = t
        if self.estado == "fuego":
            self._soltar_gotas(t, dt)
        self.gotas = [g for g in self.gotas if t - g[2] < g[3]]
        encendiendo = self.estado == "cargando"
        if not self.gotas and not encendiendo and self.estado != "fuego":
            return img
        img = img.copy()
        calor = np.zeros((self.H // 4, self.W // 4), np.float32)
        alto, ancho = calor.shape
        for p, v, nace, vida, grande, chica in self.gotas:
            e = (t - nace) / vida
            edad = t - nace
            centro = p + v * edad * (1 - 0.35 * e) + (0, -140 * edad * edad)  # frena y sube
            r = int(np.clip((chica + (grande - chica) * e) / 4, 2, 90))
            x, y = int(centro[0] / 4), int(centro[1] / 4)
            ax, ay, bx, by = max(x - r, 0), max(y - r, 0), min(x + r + 1, ancho), min(y + r + 1, alto)
            if bx > ax and by > ay:
                calor[ay:by, ax:bx] += self._mancha(r)[ay - y + r:by - y + r, ax - x + r:bx - x + r] \
                    * (0.55 * (1 - e) ** 1.1)
        # el interior de la boca, con su forma, al rojo vivo
        labios = self._sitio(self.cara["contorno"])
        dentro = np.zeros_like(calor)
        f = min(1.0, (t - self.desde) / CARGA) if encendiendo else 1.0
        if self.estado in ("cargando", "fuego"):
            cv2.fillPoly(dentro, [(labios / 4).astype(np.int32)], float(f), cv2.LINE_AA)
            dentro = cv2.GaussianBlur(dentro, (0, 0), 1.2 + 1.5 * f)
        if self.gotas:
            ruido = self.fuego._llamas(t)
            llamas = (1 - np.exp(-calor * 1.5)) * (0.5 + ruido * 1.0)
            self._sumar(img, np.clip(llamas, 0, 0.97), np.clip(llamas * 2.1 - 0.12, 0, 0.93))
        brillo = dentro * (0.9 if self.estado == "fuego" else 0.75 * f)
        boca = labios.mean(axis=0)
        k = 0.42 if self.encoger else 1.0
        if encendiendo:  # chispas que van a más: se está cargando
            self.fuego._chispas(img, boca, self.cara["cara"] * k * (0.04 + 0.12 * f), t)
        elif self.estado == "fuego":  # el resplandor te ilumina la cara
            r = int(self.cara["cara"] * k * 0.3)
            luz = np.zeros((alto // 2, ancho // 2), np.float32)  # borrosa: basta a media malla
            cv2.circle(luz, (int(boca[0] / 8), int(boca[1] / 8)), max(r // 4, 2), 0.24, -1)
            luz = cv2.GaussianBlur(luz, (0, 0), max(r / 8, 1))
            brillo = brillo + cv2.resize(luz, (ancho, alto)) * (1 + 0.25 * np.sin(t * 34))
        self._sumar(img, brillo)
        return img
