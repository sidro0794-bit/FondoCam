"""Juegos de FondoCam: cortar fruta, nave con la nariz, boca comilona y puzle."""
import os

import cv2
import numpy as np
import rutas

import juego
from juego import pegar, rotulo

AQUI = rutas.DATOS
CUENTA, FIN = 3.0, 8.0  # segundos de cuenta atrás y de pantalla final


def sprite(n, dibujar):
    """Dibujo BGRA de n×n: se hace al triple y se encoge para que los bordes queden suaves."""
    img = np.zeros((n * 3, n * 3, 4), np.uint8)
    dibujar(img, n * 3)
    return cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA)


def c4(color):
    return (*color, 255)


def disco(img, x, y, r, color):
    cv2.circle(img, (int(x), int(y)), int(r), c4(color), -1, cv2.LINE_AA)


def poli(img, puntos, color):
    cv2.fillPoly(img, [np.array(puntos, np.int32)], c4(color), cv2.LINE_AA)


def pegar_en(img, rgb, peso, x, y, sombra=False):
    """Pega una pieza (color y peso 0..1) con su esquina en (x, y). Con sombra solo oscurece."""
    h, w = peso.shape
    x, y = int(x), int(y)
    ax, ay, bx, by = max(x, 0), max(y, 0), min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if bx <= ax or by <= ay:
        return
    recorte = (slice(ay - y, by - y), slice(ax - x, bx - x))
    a, debajo = peso[recorte], img[ay:by, ax:bx]
    encima = np.zeros_like(debajo) if sombra else np.ascontiguousarray(rgb[recorte])
    if sombra:
        a = a * .5
    img[ay:by, ax:bx] = cv2.blendLinear(encima, np.ascontiguousarray(debajo), a, 1 - a)


class Base:
    """Lo común: cuenta atrás, partículas, rótulos, final y récord."""
    nombre, titulo, necesita = "", "", "cara"
    mejor_es_menor = False

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.azar = np.random.default_rng()
        self.estado = "fuera"
        self.archivo = os.path.join(AQUI, "record_%s.txt" % self.nombre)
        try:
            with open(self.archivo) as f:
                self.record = float(f.read())
        except (OSError, ValueError):
            self.record = 0

    def empezar(self, t):
        self.estado, self.t0, self.antes = "cuenta", t, t
        self.puntos, self.nuevo_record = 0, False
        self.chispas, self.avisos = [], []
        self.preparar(t)

    def terminar(self, t, valor=None):
        self.estado, self.t0 = "fin", t
        valor = self.puntos if valor is None else valor
        mejor = (not self.record or valor < self.record) if self.mejor_es_menor else valor > self.record
        if valor and mejor:
            self.record, self.nuevo_record = valor, True
            try:
                with open(self.archivo, "w") as f:
                    f.write(str(valor))
            except OSError:
                pass

    def estallar(self, p, color, t, cuantas=18, fuerza=260):
        for _ in range(cuantas):
            v = self.azar.normal(0, fuerza, 2)
            self.chispas.append([np.array(p, float), v, t, int(self.azar.integers(2, 7)), color])

    def avisar(self, texto, p, t, color=(255, 255, 255)):
        self.avisos.append((t, texto, np.array(p, float), color))

    def cara(self, datos, t):
        pass

    def mover(self, manos, t):
        pass

    def pintar(self, img, t):
        dt = min(max(t - self.antes, 0), 0.05)
        self.antes = t
        if self.estado == "cuenta" and t - self.t0 >= CUENTA:
            self.estado, self.t0 = "jugando", t
            self.arrancar(img, t)
        elif self.estado == "fin" and t - self.t0 > FIN:
            self.estado = "fuera"
            return
        self.dibujar(img, t, dt)
        for c in self.chispas:
            c[1] *= 0.94
            c[0] += c[1] * dt
            r = c[3] * (1 - (t - c[2]) / 0.7)
            if r >= 1:
                cv2.circle(img, c[0].astype(int).tolist(), int(r), c[4], -1, cv2.LINE_AA)
        self.chispas = [c for c in self.chispas if t - c[2] < 0.7]
        for nace, texto, p, color in self.avisos:
            rotulo(img, texto, p[0], p[1] - (t - nace) * 60, 1.0, color)
        self.avisos = [a for a in self.avisos if t - a[0] < 0.9]
        cx = self.W / 2
        if self.estado == "cuenta":
            rotulo(img, self.titulo, cx, self.H * .34, 1.6, (80, 240, 255))
            self.instrucciones(img, t)
            rotulo(img, str(int(CUENTA - (t - self.t0)) + 1), cx, self.H * .66, 4)
        elif self.estado == "fin":
            rotulo(img, self.final(), cx, self.H * .38, 2.4, (80, 200, 255))
            rotulo(img, self.resultado(), cx, self.H * .52, 1.4)
            rotulo(img, "NUEVO RECORD!" if self.nuevo_record else self.texto_record(),
                   cx, self.H * .62, 1, (80, 240, 255))

    def final(self):
        return "FIN"

    def resultado(self):
        return "%d PUNTOS" % self.puntos

    def texto_record(self):
        return "RECORD %d" % self.record

    def vidas_en(self, img, vidas, y=100):
        cx = self.W / 2
        for i in range(3):
            p = (int(cx - 34 + i * 34), y)
            cv2.circle(img, p, 11, (60, 60, 235) if i < vidas else (90, 90, 90), -1, cv2.LINE_AA)
            cv2.circle(img, p, 11, (255, 255, 255), 2, cv2.LINE_AA)


# ---------------------------------------------------------------- nave con la nariz
def _asteroide(azar):
    def dibujar(img, n):
        c = n / 2
        angulos = np.linspace(0, 2 * np.pi, 13)[:-1]
        radios = azar.uniform(0.34, 0.48, 12) * n
        borde = [(c + r * np.cos(a), c + r * np.sin(a)) for a, r in zip(angulos, radios)]
        poli(img, borde, (60, 68, 82))
        poli(img, [((x - c) * .82 + c - n * .04, (y - c) * .82 + c - n * .05) for x, y in borde], (92, 104, 122))
        for _ in range(5):
            x, y = c + azar.uniform(-.22, .22) * n, c + azar.uniform(-.22, .22) * n
            r = azar.uniform(.04, .1) * n
            disco(img, x, y, r, (58, 64, 78))
            disco(img, x + r * .2, y + r * .2, r * .65, (74, 84, 100))
        cv2.polylines(img, [np.array(borde, np.int32)], True, (30, 34, 44, 255), 6, cv2.LINE_AA)
    return sprite(160, dibujar)


def _nave():
    def dibujar(img, n):
        u = n / 100
        P = lambda *q: [(x * u, y * u) for x, y in q]
        poli(img, P((14, 80), (40, 45), (40, 76)), (60, 60, 220))
        poli(img, P((86, 80), (60, 45), (60, 76)), (60, 60, 220))
        poli(img, P((50, 4), (65, 34), (66, 78), (34, 78), (35, 34)), (235, 235, 240))
        poli(img, P((50, 4), (65, 34), (66, 78), (50, 78)), (200, 200, 208))
        poli(img, P((50, 4), (61, 26), (39, 26)), (60, 60, 220))
        disco(img, 50 * u, 46 * u, 11 * u, (90, 60, 40))
        disco(img, 50 * u, 46 * u, 8 * u, (250, 200, 110))
        disco(img, 47 * u, 43 * u, 3 * u, (255, 245, 220))
        poli(img, P((40, 78), (60, 78), (56, 85), (44, 85)), (110, 100, 100))
    return sprite(100, dibujar)


def _estrella():
    def dibujar(img, n):
        c = n / 2
        p = [(c + np.sin(k * np.pi / 5) * n * (.46 if k % 2 == 0 else .2),
              c - np.cos(k * np.pi / 5) * n * (.46 if k % 2 == 0 else .2)) for k in range(10)]
        poli(img, p, (40, 215, 255))
        cv2.polylines(img, [np.array(p, np.int32)], True, (0, 140, 230, 255), 5, cv2.LINE_AA)
    return sprite(52, dibujar)


class Nave(Base):
    nombre, titulo = "nave", "NAVE NARIZ"

    def __init__(self, W, H):
        super().__init__(W, H)
        self.asteroides = [_asteroide(self.azar) for _ in range(5)]
        self.nave, self.estrella = _nave(), _estrella()
        # tres capas de estrellas de fondo, cada una a su velocidad
        self.fondo = [(self.azar.uniform(0, 1, (n, 2)) * (W, H), v, r) for n, v, r in
                      ((90, 25, 1), (45, 60, 2), (16, 130, 3))]

    def preparar(self, t):
        self.base, self.muestras, self.nariz = None, [], None
        self.pos = np.array((self.W / 2, self.H * .84))
        self.meta = self.pos.copy()
        self.cosas, self.vidas, self.protegido, self.visto, self.golpe = [], 3, 0, t, 0
        self.siguiente, self.sig_estrella = 0, 0

    def cara(self, datos, t):
        if datos is None:
            return
        self.nariz, self.visto = datos["nariz"], t
        if self.estado == "cuenta":  # se aprende dónde tienes la cabeza en reposo
            self.muestras = (self.muestras + [self.nariz])[-20:]
            return
        if self.base is None:
            self.base = self.nariz.copy()
        # se amplifica: con mover un poco la cabeza se llega a toda la pantalla
        meta = np.array((self.W / 2, self.H * .6)) + (self.nariz - self.base) * (3.2, 4.2)
        self.meta = np.clip(meta, (40, 130), (self.W - 40, self.H - 50))

    def arrancar(self, img, t):
        if self.muestras:
            self.base = np.median(self.muestras, axis=0)
        self.siguiente, self.sig_estrella = t + .5, t + 1.5

    def instrucciones(self, img, t):
        rotulo(img, "Mueve la cabeza. Esquiva rocas, coge estrellas", self.W / 2, self.H * .45, .9)

    def dibujar(self, img, t, dt):
        cv2.convertScaleAbs(img, dst=img, alpha=.45, beta=6)  # de noche
        for puntos, vel, r in self.fondo:
            puntos[:, 1] = (puntos[:, 1] + vel * dt) % self.H
            for x, y in puntos:
                cv2.circle(img, (int(x), int(y)), r, (235, 225, 215), -1)
        self.pos += (self.meta - self.pos) * min(1.0, dt * 14)
        if self.estado == "jugando":
            jugado = t - self.t0
            if t >= self.siguiente:
                r = float(self.azar.uniform(28, 62))
                x = self.azar.uniform(40, self.W - 40)
                if self.azar.random() < .3:  # alguna va a por ti
                    x = self.pos[0] + self.azar.uniform(-60, 60)
                v = np.array((self.azar.uniform(-60, 60), self.azar.uniform(190, 300) + jugado * 5))
                self.cosas.append(dict(p=np.array((x, -r)), v=v, r=r, giro=0.0, w=self.azar.uniform(-90, 90),
                                       s=cv2.resize(self.asteroides[self.azar.integers(5)],
                                                    (int(r * 2.2),) * 2, interpolation=cv2.INTER_AREA)))
                self.siguiente = t + max(.28, .95 - jugado / 70)
            if t >= self.sig_estrella:
                self.cosas.append(dict(p=np.array((self.azar.uniform(150, self.W - 150), -30.0)),
                                       v=np.array((0.0, 210.0)), r=26, giro=0.0, w=60, s=None))
                self.sig_estrella = t + 2.2
        for c in list(self.cosas):
            c["p"] = c["p"] + c["v"] * dt
            c["giro"] += c["w"] * dt
            cerca = np.linalg.norm(c["p"] - self.pos)
            fuera = c["p"][1] > self.H + 80
            if self.estado == "jugando" and c["s"] is None and cerca < c["r"] + 34:
                self.puntos += 10
                self.avisar("+10", c["p"], t, (80, 240, 255))
                self.estallar(c["p"], (80, 230, 255), t)
                fuera = True
            elif self.estado == "jugando" and c["s"] is not None and cerca < c["r"] * .8 + 24 and t > self.protegido:
                self.vidas -= 1
                self.protegido, self.golpe = t + 1.5, t
                self.estallar(c["p"], (40, 140, 255), t, 40, 420)
                fuera = True
                if self.vidas <= 0:
                    self.terminar(t)
            if fuera:
                self.cosas = [o for o in self.cosas if o is not c]
            else:
                pegar(img, self.estrella if c["s"] is None else c["s"], *c["p"], c["giro"])
        if self.estado != "fin":
            x, y = self.pos
            largo = 30 + 12 * np.sin(t * 40)
            for ancho, l, color in ((13, largo, (20, 110, 255)), (7, largo * .65, (90, 230, 255))):
                poli_ = np.array(((x - ancho, y + 34), (x + ancho, y + 34), (x, y + 34 + l)), np.int32)
                cv2.fillPoly(img, [poli_], color, cv2.LINE_AA)
            if t > self.protegido or int(t * 10) % 2:
                pegar(img, self.nave, x, y, float(np.clip((self.meta[0] - x) * -.12, -22, 22)))
        if self.estado == "jugando":
            self.puntos += int(int((t - self.t0) * 2) - int((t - dt - self.t0) * 2))  # por aguantar
        if t - self.golpe < .3:  # sacudida
            k = (1 - (t - self.golpe) / .3) * 18
            img[:] = cv2.warpAffine(img, np.float32([[1, 0, np.sin(t * 90) * k], [0, 1, np.cos(t * 75) * k]]),
                                    (self.W, self.H), borderMode=cv2.BORDER_REFLECT)
        rotulo(img, str(self.puntos), self.W / 2, 62, 1.8)
        self.vidas_en(img, self.vidas, 92)
        if self.estado == "jugando" and t - self.visto > .8:
            rotulo(img, "NO TE VEO LA CARA", self.W / 2, self.H / 2, 1.2, (80, 120, 255))


# ---------------------------------------------------------------- boca comilona
def _donut(img, n):
    disco(img, n * .5, n * .5, n * .46, (90, 160, 220))
    disco(img, n * .5, n * .48, n * .40, (170, 120, 255))
    disco(img, n * .5, n * .5, n * .15, (70, 130, 190))
    cv2.circle(img, (n // 2, n // 2), int(n * .12), (0, 0, 0, 0), -1, cv2.LINE_AA)
    for k in range(14):
        a = k * 2.4
        p = np.array((np.cos(a), np.sin(a))) * n * (.25 + (k % 3) * .04) + n * .5
        q = p + (np.cos(a * 3) * n * .05, np.sin(a * 3) * n * .05)
        color = ((255, 255, 255), (80, 230, 255), (230, 200, 60))[k % 3]
        cv2.line(img, p.astype(int).tolist(), q.astype(int).tolist(), c4(color), 6, cv2.LINE_AA)


def _pizza(img, n):
    poli(img, [(n * .06, n * .2), (n * .94, n * .2), (n * .5, n * .96)], (70, 200, 255))
    cv2.ellipse(img, (n // 2, int(n * .2)), (int(n * .44), int(n * .12)), 0, 180, 360, (60, 130, 210, 255), -1)
    cv2.rectangle(img, (int(n * .06), int(n * .17)), (int(n * .94), int(n * .27)), (60, 130, 210, 255), -1)
    for x, y in ((.33, .4), (.64, .42), (.49, .66)):
        disco(img, n * x, n * y, n * .09, (45, 45, 205))


def _hamburguesa(img, n):
    cv2.ellipse(img, (n // 2, int(n * .42)), (int(n * .44), int(n * .32)), 0, 180, 360, (60, 150, 230, 255), -1)
    for x, y in ((.34, .24), (.5, .18), (.66, .25), (.56, .32)):
        disco(img, n * x, n * y, n * .022, (200, 235, 255))
    for y, alto, color in ((.43, .08, (60, 190, 90)), (.51, .07, (40, 215, 255)), (.58, .14, (35, 60, 110)),
                           (.72, .14, (70, 160, 235))):
        cv2.rectangle(img, (int(n * .07), int(n * y)), (int(n * .93), int(n * (y + alto))), c4(color), -1)


def _cereza(img, n):
    for x in (.3, .72):
        cv2.line(img, (n // 2 + n // 20, n // 10), (int(n * x), int(n * .66)), (40, 120, 60, 255), 9, cv2.LINE_AA)
        disco(img, n * x, n * .7, n * .22, (50, 35, 220))
        disco(img, n * (x - .07), n * .63, n * .055, (200, 180, 255))


def _galleta(img, n):
    disco(img, n * .5, n * .5, n * .44, (80, 150, 210))
    for x, y in ((.35, .33), (.62, .3), (.5, .55), (.3, .62), (.68, .62), (.52, .76)):
        disco(img, n * x, n * y, n * .065, (30, 50, 90))


def _calcetin(img, n):
    P = lambda *q: [(x * n, y * n) for x, y in q]
    poli(img, P((.35, .1), (.68, .1), (.68, .58), (.45, .88), (.16, .88), (.14, .68), (.35, .55)), (150, 160, 150))
    for y in (.16, .26):
        cv2.line(img, (int(n * .36), int(n * y)), (int(n * .67), int(n * y)), (80, 80, 200, 255), 12)
    for k in range(3):  # peste
        x = n * (.76 + k * .07)
        cv2.polylines(img, [np.array([(x, n * .5), (x + 9, n * .38), (x - 9, n * .26), (x, n * .14)], np.int32)],
                      False, (60, 200, 110, 255), 7, cv2.LINE_AA)


def _raspa(img, n):
    color = (215, 225, 230)
    cv2.line(img, (int(n * .24), n // 2), (int(n * .8), n // 2), c4(color), 10, cv2.LINE_AA)
    for k in range(4):
        x = n * (.34 + k * .12)
        cv2.line(img, (int(x), int(n * .28)), (int(x + n * .06), n // 2), c4(color), 8, cv2.LINE_AA)
        cv2.line(img, (int(x), int(n * .72)), (int(x + n * .06), n // 2), c4(color), 8, cv2.LINE_AA)
    poli(img, [(n * .04, n * .5), (n * .28, n * .3), (n * .28, n * .7)], color)
    disco(img, n * .18, n * .45, n * .03, (30, 30, 30))
    poli(img, [(n * .76, n * .5), (n * .96, n * .3), (n * .96, n * .7)], color)


def _caca(img, n):
    for y, w, h in ((.74, .42, .15), (.56, .31, .13), (.4, .2, .11)):
        cv2.ellipse(img, (n // 2, int(n * y)), (int(n * w), int(n * h)), 0, 0, 360, (35, 70, 115, 255), -1,
                    cv2.LINE_AA)
    poli(img, [(n * .4, n * .34), (n * .62, n * .14), (n * .6, n * .36)], (35, 70, 115))
    for x in (.38, .62):
        disco(img, n * x, n * .66, n * .08, (255, 255, 255))
        disco(img, n * x, n * .67, n * .038, (20, 20, 20))


class Comilon(Base):
    nombre, titulo = "boca", "BOCA COMILONA"
    DURA = 60

    def __init__(self, W, H):
        super().__init__(W, H)
        self.buena = [sprite(86, d) for d in (_donut, _pizza, _hamburguesa, _cereza, _galleta)]
        bomba = cv2.resize(juego._bomba(), (86, 86), interpolation=cv2.INTER_AREA)
        self.mala = [sprite(86, d) for d in (_calcetin, _raspa, _caca)] + [bomba]

    def preparar(self, t):
        self.boca, self.abierta, self.ancho, self.visto = np.array((self.W / 2, self.H * .55)), False, 220.0, t
        self.centro = self.boca.copy()
        self.cosas, self.vidas, self.siguiente, self.mordisco, self.malo = [], 3, 0, 0, 0

    def cara(self, datos, t):
        if datos is None:
            return
        self.boca += (datos["boca"] - self.boca) * .7
        self.ancho, self.visto = datos["ancho"], t
        # dos umbrales para que no parpadee entre abierta y cerrada
        self.abierta = datos["apertura"] > (.2 if self.abierta else .3)

    def arrancar(self, img, t):
        self.centro = self.boca.copy()
        self.siguiente = t + .3

    def instrucciones(self, img, t):
        rotulo(img, "Abre la boca para comer. La basura, con la boca cerrada", self.W / 2, self.H * .45, .9)

    def dibujar(self, img, t, dt):
        cv2.convertScaleAbs(img, dst=img, alpha=.72)  # un poco apagado: se ve mejor lo que cae
        jugado = t - self.t0 if self.estado == "jugando" else 0
        alcance = max(62.0, self.ancho * .34)
        if self.estado == "jugando":
            if jugado >= self.DURA:
                self.terminar(t)
            elif t >= self.siguiente:
                mala = self.azar.random() < min(.42, .22 + jugado / 250)
                lista = self.mala if mala else self.buena
                x = np.clip(self.centro[0] + self.azar.uniform(-300, 300), 70, self.W - 70)
                self.cosas.append(dict(p=np.array((x, -50.0)), v=230 + jugado * 3.5 + self.azar.uniform(-30, 30),
                                       mala=mala, s=lista[self.azar.integers(len(lista))],
                                       giro=0.0, w=self.azar.uniform(-80, 80)))
                self.siguiente = t + max(.5, 1.05 - jugado / 90)
        for c in list(self.cosas):
            c["p"][1] += c["v"] * dt
            c["giro"] += c["w"] * dt
            dentro = self.abierta and np.linalg.norm(c["p"] - self.boca) < alcance
            if dentro and self.estado == "jugando":
                self.mordisco = t
                if c["mala"]:
                    self.vidas -= 1
                    self.malo = t
                    self.avisar("PUAJ!", self.boca, t, (60, 220, 120))
                    self.estallar(self.boca, (60, 180, 100), t, 26)
                    if self.vidas <= 0:
                        self.terminar(t)
                else:
                    self.puntos += 1
                    self.avisar("NAM +1", self.boca, t, (80, 240, 255))
                    self.estallar(self.boca, (90, 190, 255), t)
            if dentro or c["p"][1] > self.H + 60:
                self.cosas = [o for o in self.cosas if o is not c]
            else:
                pegar(img, c["s"], *c["p"], c["giro"])
        if self.estado != "fin" and t - self.visto < .8:  # aro en la boca: verde si está abierta
            color = (80, 240, 90) if self.abierta else (200, 200, 200)
            r = int(alcance + 14 * max(0, 1 - (t - self.mordisco) / .2))
            cv2.circle(img, self.boca.astype(int).tolist(), r, color, 4 if self.abierta else 2, cv2.LINE_AA)
        if t - self.malo < .35:
            tinte = np.full_like(img, (40, 160, 60))
            k = .45 * (1 - (t - self.malo) / .35)
            cv2.addWeighted(img, 1 - k, tinte, k, 0, dst=img)
        rotulo(img, str(self.puntos), self.W / 2, 62, 1.8)
        self.vidas_en(img, self.vidas, 92)
        if self.estado == "jugando":
            resto = self.DURA - jugado
            cv2.rectangle(img, (int(self.W / 2 - 100), 112), (int(self.W / 2 - 100 + 200 * resto / self.DURA), 120),
                          (80, 220, 255), -1)
            if t - self.visto > .8:
                rotulo(img, "NO TE VEO LA CARA", self.W / 2, self.H / 2, 1.2, (80, 120, 255))


# ---------------------------------------------------------------- puzle
def _borde(a, b, normal, signo, saliente):
    """Lado de una pieza de a hasta b con su pestaña (signo 0 = recto)."""
    a, b = np.array(a, float), np.array(b, float)
    if not signo:
        return [a, b]
    curvas = (((.36, 0), (.47, .06), (.27, .22), (.5, .22)), ((.5, .22), (.73, .22), (.53, .06), (.64, 0)))
    puntos = [a]
    for p0, p1, p2, p3 in curvas:
        for k in np.linspace(0, 1, 14):
            u, v = sum(np.array(p) * c for p, c in zip((p0, p1, p2, p3), (
                (1 - k) ** 3, 3 * k * (1 - k) ** 2, 3 * k * k * (1 - k), k ** 3)))
            puntos.append(a + (b - a) * u + np.array(normal) * signo * v * saliente)
    return puntos + [b]


def cortar_piezas(foto, cols, filas, azar):
    """Parte la foto en piezas de puzle. Devuelve (piezas BGRA, margen)."""
    pw, ph = foto.shape[1] // cols, foto.shape[0] // filas
    saliente = min(pw, ph)
    margen = int(saliente * .26)
    horizontales = azar.choice((-1, 1), (filas + 1, cols))
    verticales = azar.choice((-1, 1), (filas, cols + 1))
    horizontales[0] = horizontales[filas] = 0
    verticales[:, 0] = verticales[:, cols] = 0
    con_borde = cv2.copyMakeBorder(foto, margen, margen, margen, margen, cv2.BORDER_REFLECT)
    piezas = []
    for f in range(filas):
        for c in range(cols):
            x0, y0, x1, y1 = margen, margen, margen + pw, margen + ph
            contorno = (_borde((x0, y0), (x1, y0), (0, 1), horizontales[f, c], saliente)
                        + _borde((x1, y0), (x1, y1), (1, 0), verticales[f, c + 1], saliente)
                        + _borde((x0, y1), (x1, y1), (0, 1), horizontales[f + 1, c], saliente)[::-1]
                        + _borde((x0, y0), (x0, y1), (1, 0), verticales[f, c], saliente)[::-1])
            contorno = np.array(contorno, np.int32)
            mascara = np.zeros((ph + 2 * margen, pw + 2 * margen), np.uint8)
            cv2.fillPoly(mascara, [contorno], 255, cv2.LINE_AA)
            rgb = con_borde[f * ph:f * ph + ph + 2 * margen, c * pw:c * pw + pw + 2 * margen].copy()
            cv2.polylines(rgb, [contorno], True, (250, 250, 250), 3, cv2.LINE_AA)
            piezas.append(np.dstack((rgb, mascara)))
    return piezas, margen


def recortar_43(img, ancho=540, alto=405):
    """Recorta el centro a 4:3 y lo deja al tamaño del tablero."""
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    h, w = img.shape[:2]
    if w / h > ancho / alto:
        nuevo = int(h * ancho / alto)
        img = img[:, (w - nuevo) // 2:(w + nuevo) // 2]
    else:
        nuevo = int(w * alto / ancho)
        img = img[(h - nuevo) // 2:(h + nuevo) // 2]
    return cv2.resize(img, (ancho, alto), interpolation=cv2.INTER_AREA)


class Puzle(Base):
    nombre, titulo, necesita = "puzle", "PUZLE", "mano"
    mejor_es_menor = True

    def __init__(self, W, H):
        super().__init__(W, H)
        self.imagen = None  # None = una foto tuya de la cámara
        self.cols, self.filas = 3, 3

    def preparar(self, t):
        self.archivo = os.path.join(AQUI, "record_puzle_%dx%d.txt" % (self.cols, self.filas))
        try:
            with open(self.archivo) as f:
                self.record = float(f.read())
        except (OSError, ValueError):
            self.record = 0
        self.piezas, self.cogida, self.punto, self.pinza, self.suelta = [], None, None, False, 0
        self.tiempo, self.foto = 0, None

    def arrancar(self, img, t):
        self.foto = recortar_43(self.imagen if self.imagen is not None else img.copy())
        trozos, m = cortar_piezas(self.foto, self.cols, self.filas, self.azar)
        pw, ph = 540 // self.cols, 405 // self.filas
        self.pw, self.ph, self.margen = pw, ph, m
        self.origen = np.array(((self.W - 540) // 2, (self.H - 405) // 2 + 30))
        # sitios repartidos a los dos lados del tablero
        total = len(trozos)
        izquierda = (total + 1) // 2
        sitios = []
        for lado, n in ((0, izquierda), (1, total - izquierda)):
            por_columna = (n + 1) // 2
            for k in range(n):
                col, fila = divmod(k, por_columna)
                x = 40 + col * (pw + 12) if lado == 0 else self.W - 40 - pw - col * (pw + 12)
                y = 110 + fila * ((self.H - 140) - ph) / max(por_columna - 1, 1)
                sitios.append((x + self.azar.uniform(-12, 12), y + self.azar.uniform(-12, 12)))
        orden = self.azar.permutation(total)
        for i, trozo in enumerate(trozos):
            destino = self.origen + (i % self.cols * pw, i // self.cols * ph) - m
            desde = self.origen + (i % self.cols * pw, i // self.cols * ph) - m
            self.piezas.append(dict(rgb=np.ascontiguousarray(trozo[..., :3]),
                                    peso=trozo[..., 3].astype(np.float32) / 255, p=desde.astype(float), ir=np.array(sitios[orden[i]]) - m,
                                    destino=destino.astype(float), puesta=False))

    def mover(self, manos, t):
        """Pellizco: coger. Abrir: soltar."""
        if self.estado != "jugando":
            return
        if not manos:
            if self.punto is not None and t - self.visto > .6:
                self._soltar(t)
                self.punto, self.pinza = None, False
            return
        m = manos[0]
        tam = max(np.linalg.norm(m[9] - m[0]), np.linalg.norm(m[17] - m[5]) * 1.5, 1)
        nuevo = (m[4] + m[8]) / 2
        if self.punto is None:
            self.punto = nuevo.astype(float)
        else:  # despacio sin temblor, rápido sin retraso
            k = min(1.0, .35 + np.linalg.norm(nuevo - self.punto) / 70)
            self.punto = self.punto + k * (nuevo - self.punto)
        self.visto = t
        apertura = np.linalg.norm(m[4] - m[8]) / tam
        if not self.pinza and apertura < .28:
            self.pinza, self.suelta = True, 0
            self._coger()
        elif self.pinza and apertura > .48:
            self.suelta += 1
            if self.suelta >= 2:  # dos veces seguidas, para no soltar por un error
                self.pinza = False
                self._soltar(t)
        else:
            self.suelta = 0
        if self.cogida is not None:
            self.cogida["p"] = self.punto - (self.pw / 2 + self.margen, self.ph / 2 + self.margen)

    def _coger(self):
        for pieza in reversed(self.piezas):
            if pieza["puesta"]:
                continue
            x, y = self.punto - pieza["p"] - self.margen
            if -18 <= x <= self.pw + 18 and -18 <= y <= self.ph + 18:
                self.cogida = pieza
                self.piezas = [o for o in self.piezas if o is not pieza] + [pieza]  # arriba del todo
                return

    def _soltar(self, t):
        pieza, self.cogida = self.cogida, None
        if pieza is None:
            return
        pieza["ir"] = None
        if np.linalg.norm(pieza["p"] - pieza["destino"]) < min(self.pw, self.ph) * .4:
            pieza["p"], pieza["puesta"] = pieza["destino"].copy(), True
            centro = pieza["destino"] + self.margen + (self.pw / 2, self.ph / 2)
            self.estallar(centro, (90, 240, 120), t, 26)
            self.avisar("BIEN!", centro, t, (90, 240, 120))
            if all(o["puesta"] for o in self.piezas):
                self.tiempo = t - self.t0
                self.terminar(t, round(self.tiempo, 1))
                for _ in range(9):
                    color = tuple(int(v) for v in self.azar.integers(60, 256, 3))
                    self.estallar(self.azar.uniform((200, 120), (self.W - 200, self.H - 150)), color, t, 30, 420)

    def instrucciones(self, img, t):
        rotulo(img, "Pellizca una pieza, llevala a su sitio y abre los dedos", self.W / 2, self.H * .45, .9)
        if self.imagen is None:
            rotulo(img, "La foto se hace al acabar la cuenta: posa!", self.W / 2, self.H * .52, .9, (80, 240, 255))

    def dibujar(self, img, t, dt):
        cv2.convertScaleAbs(img, dst=img, alpha=.6)  # apagado, para que destaquen las piezas
        if self.foto is None:
            return
        x, y = self.origen
        zona = img[y:y + 405, x:x + 540]
        if self.estado == "fin" and self.cogida is None and all(o["puesta"] for o in self.piezas):
            zona[:] = self.foto
        else:  # tablero oscurecido con la foto muy tenue como guía
            cv2.addWeighted(zona, .35, self.foto, .2, 0, dst=zona)
        cv2.rectangle(img, (int(x) - 3, int(y) - 3), (int(x) + 542, int(y) + 407), (255, 255, 255), 2, cv2.LINE_AA)
        if self.estado == "fin" and all(o["puesta"] for o in self.piezas):
            return
        for pieza in sorted(self.piezas, key=lambda o: not o["puesta"]):
            if pieza["ir"] is not None:  # al empezar, las piezas vuelan a su montón
                pieza["p"] += (pieza["ir"] - pieza["p"]) * min(1.0, dt * 7)
            if pieza is self.cogida:  # sombra: se ve que está en el aire
                pegar_en(img, pieza["rgb"], pieza["peso"], *(pieza["p"] + 12), sombra=True)
            pegar_en(img, pieza["rgb"], pieza["peso"], *pieza["p"])
        if self.punto is not None and self.estado == "jugando":
            p = self.punto.astype(int).tolist()
            color = (90, 240, 120) if self.pinza else (255, 255, 255)
            cv2.circle(img, p, 9 if self.pinza else 16, color, 3, cv2.LINE_AA)
            cv2.circle(img, p, 3, color, -1, cv2.LINE_AA)
        if self.estado == "jugando":
            puestas = sum(o["puesta"] for o in self.piezas)
            rotulo(img, "%d:%02d   %d/%d" % (*divmod(int(t - self.t0), 60), puestas, len(self.piezas)),
                   self.W / 2, 56, 1.2)

    def final(self):
        return "COMPLETADO!" if self.tiempo else "FIN"

    def resultado(self):
        return "%.1f SEGUNDOS" % self.tiempo

    def texto_record(self):
        return "RECORD %.1f s" % self.record


# ---------------------------------------------------------------- la sala de juegos
class Cara:
    """Nariz y boca, con el detector de cara que ya usa el modo VTuber."""

    def __init__(self, W, H):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        import avatar
        rutas.descargar(avatar.URL, avatar.MODELO)
        with open(avatar.MODELO, "rb") as f:
            datos = f.read()
        self.mp, self.W, self.H, self.ms = mp, W, H, 0
        self.det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=datos), num_faces=1,
            running_mode=vision.RunningMode.VIDEO))

    def puntos(self, frame, t):
        """Los 478 puntos de la cara en píxeles, o None."""
        chica = cv2.cvtColor(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        self.ms = max(self.ms + 1, int(t * 1000))
        r = self.det.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=chica), self.ms)
        if not r.face_landmarks:
            return None
        return np.array([(q.x * self.W, q.y * self.H) for q in r.face_landmarks[0]])

    def leer(self, frame, t):
        p = self.puntos(frame, t)
        if p is None:
            return None
        ancho_boca = max(np.linalg.norm(p[61] - p[291]), 1)
        return dict(nariz=p[1], boca=(p[13] + p[14]) / 2, ancho=float(np.linalg.norm(p[234] - p[454])),
                    apertura=float(np.linalg.norm(p[13] - p[14]) / ancho_boca))


class Juegos:
    """El juego en marcha. Los botones van en otro hilo: solo dejan el encargo."""

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.frutas = juego.Frutas(W, H)
        self.lista = {"frutas": self.frutas}
        self.actual, self.pedido, self.detector = None, None, None
        self.piezas, self.imagen = (3, 3), None

    def empezar(self, nombre, imagen=None):
        self.pedido = (nombre, imagen)

    def salir(self):
        self.pedido = ("salir", None)

    @property
    def activo(self):
        if self.pedido:
            return self.pedido[0] != "salir" or self.actual is not None
        return self.actual is not None

    @property
    def necesita(self):
        return "mano" if self.actual is self.frutas else getattr(self.actual, "necesita", "mano")

    def encargo(self, t):
        if not self.pedido:
            return
        (nombre, imagen), self.pedido = self.pedido, None
        if self.actual is self.frutas:
            self.frutas.estado = "fuera"
        if nombre == "salir":
            self.actual = None
            return
        if nombre not in self.lista:  # los dibujos se preparan la primera vez que se juega
            self.lista[nombre] = {"nave": Nave, "boca": Comilon, "puzle": Puzle}[nombre](self.W, self.H)
        self.actual = self.lista[nombre]
        if self.actual is self.frutas:
            self.frutas.empezar()
        else:
            if nombre == "puzle":
                self.actual.imagen = imagen
                self.actual.cols, self.actual.filas = self.piezas
            self.actual.empezar(t)

    def mover(self, manos, t):
        if self.actual is self.frutas:
            self.frutas.mover([m[8] for m in manos], t)
        elif self.actual:
            self.actual.mover(manos, t)

    def mirar(self, frame, t):
        """Para los juegos que se manejan con la cara."""
        if self.detector is None:
            self.detector = Cara(self.W, self.H)
        if self.actual:
            self.actual.cara(self.detector.leer(frame, t), t)

    def pintar(self, img, t):
        self.encargo(t)
        if self.actual is None:
            return
        self.actual.pintar(img, t)
        if self.actual.estado == "fuera":
            self.actual = None
