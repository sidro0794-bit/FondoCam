"""Juego de cortar fruta: se empieza con un botón y se corta pasando la mano rápido."""

import cv2
import numpy as np
import rutas

RECORD = rutas.dato("record_frutas.txt")
CUENTA, VIDAS, GRAVEDAD = 3.0, 3, 900
FILO = 300  # píxeles por segundo: más despacio que esto no corta
# piel, borde y pulpa (BGR)
FRUTAS = {
    "sandia": ((50, 130, 40), (200, 235, 200), (70, 60, 230), 60),
    "naranja": ((20, 140, 250), (200, 230, 255), (40, 175, 255), 48),
    "manzana": ((45, 40, 215), (190, 225, 245), (205, 240, 250), 45),
    "limon": ((40, 215, 250), (220, 250, 255), (120, 235, 255), 41),
    "kiwi": ((55, 95, 130), (60, 180, 130), (80, 205, 150), 41),
}


def _sprite(nombre, abierta):
    """Dibujo BGRA de la fruta: entera (piel) o abierta (pulpa)."""
    piel, borde, pulpa, r = FRUTAS[nombre]
    E = 3  # se dibuja grande y se encoge, para bordes suaves
    n, c = (2 * r + 16) * E, (r + 8) * E
    R = r * E
    img = np.zeros((n, n, 4), np.uint8)

    def circulo(radio, color, x=c, y=c):
        cv2.circle(img, (int(x), int(y)), int(radio), (*color, 255), -1, cv2.LINE_AA)

    circulo(R, piel)
    if abierta:
        circulo(R * .9, borde)
        circulo(R * .8, pulpa)
        if nombre in ("naranja", "limon"):  # gajos
            for k in range(9):
                a = k * np.pi * 2 / 9
                cv2.line(img, (c, c), (int(c + np.cos(a) * R * .8), int(c + np.sin(a) * R * .8)),
                         (*borde, 255), 3 * E, cv2.LINE_AA)
            circulo(R * .12, borde)
        elif nombre == "kiwi":
            circulo(R * .25, (200, 240, 220))
            for k in range(16):
                a = k * np.pi / 8
                circulo(R * .045, (20, 25, 30), c + np.cos(a) * R * .42, c + np.sin(a) * R * .42)
        else:  # pepitas
            color = (25, 20, 30) if nombre == "sandia" else (30, 55, 90)
            for k in range(8 if nombre == "sandia" else 4):
                a = k * np.pi / (4 if nombre == "sandia" else 2) + .3
                lejos = R * (.45 if nombre == "sandia" else .2)
                circulo(R * .055, color, c + np.cos(a) * lejos, c + np.sin(a) * lejos)
    else:
        if nombre == "sandia":
            for k in range(-2, 3):
                cv2.ellipse(img, (c, c), (int(abs(k) * R * .36 + R * .04), int(R * .98)), 0,
                            90 if k < 0 else -90, 270 if k < 0 else 90, (25, 80, 20, 255), 7 * E, cv2.LINE_AA)
        if nombre in ("manzana", "sandia"):
            cv2.line(img, (c, c - R + 6 * E), (c + 10 * E, c - R - 6 * E), (30, 60, 90, 255), 5 * E, cv2.LINE_AA)
        luz = img.copy()
        cv2.circle(luz, (c - R // 3, c - R // 3), R // 4, (255, 255, 255, 255), -1, cv2.LINE_AA)
        img = cv2.addWeighted(luz, .35, img, .65, 0)
    return cv2.resize(img, (n // E, n // E), interpolation=cv2.INTER_AREA)


def _bomba():
    n = 160
    img = np.zeros((n, n, 4), np.uint8)
    cv2.circle(img, (80, 88), 58, (35, 30, 30, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (60, 68), 14, (110, 100, 100, 255), -1, cv2.LINE_AA)
    cv2.rectangle(img, (66, 20), (94, 36), (60, 55, 55, 255), -1)
    cv2.line(img, (80, 22), (108, 6), (60, 150, 210, 255), 5, cv2.LINE_AA)
    cv2.line(img, (58, 68), (104, 110), (50, 50, 235, 255), 11, cv2.LINE_AA)
    cv2.line(img, (104, 68), (58, 110), (50, 50, 235, 255), 11, cv2.LINE_AA)
    return img


def pegar(img, sprite, x, y, giro):
    n = sprite.shape[0]
    M = cv2.getRotationMatrix2D((n / 2, n / 2), giro, 1)
    s = cv2.warpAffine(sprite, M, (n, n))
    x0, y0 = int(x - n / 2), int(y - n / 2)
    ax, ay = max(x0, 0), max(y0, 0)
    bx, by = min(x0 + n, img.shape[1]), min(y0 + n, img.shape[0])
    if bx <= ax or by <= ay:
        return
    s = s[ay - y0:by - y0, ax - x0:bx - x0]
    a = s[..., 3:].astype(np.uint16)
    img[ay:by, ax:bx] = (s[..., :3] * a + img[ay:by, ax:bx] * (255 - a)) // 255


def distancia(p, a, b):
    """Distancia del punto p al trazo a-b."""
    d = b - a
    k = np.clip(np.dot(p - a, d) / max(np.dot(d, d), 1e-6), 0, 1)
    return float(np.linalg.norm(a + d * k - p))


def rotulo(img, texto, x, y, tam, color=(255, 255, 255)):
    """Texto centrado en x, con borde negro."""
    grosor = max(2, int(tam * 2.2))
    (w, _), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_DUPLEX, tam, grosor)
    donde = (int(x - w / 2), int(y))
    cv2.putText(img, texto, donde, cv2.FONT_HERSHEY_DUPLEX, tam, (0, 0, 0), grosor + 5, cv2.LINE_AA)
    cv2.putText(img, texto, donde, cv2.FONT_HERSHEY_DUPLEX, tam, color, grosor, cv2.LINE_AA)


class Frutas:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.sprites = {n: (_sprite(n, False), _sprite(n, True)) for n in FRUTAS}
        self.bomba = cv2.resize(_bomba(), (116, 116), interpolation=cv2.INTER_AREA)
        self.azar = np.random.default_rng()
        self.estado, self.pedido = "fuera", None  # fuera, cuenta, jugando, fin
        try:
            with open(RECORD) as f:
                self.record = int(f.read())
        except (OSError, ValueError):
            self.record = 0

    # los botones van en otro hilo: solo dejan el encargo
    def empezar(self):
        self.pedido = "empezar"

    def salir(self):
        self.pedido = "salir"

    @property
    def activo(self):
        return self.estado != "fuera" or self.pedido == "empezar"

    def _encargo(self, t):
        pedido, self.pedido = self.pedido, None
        if pedido == "salir":
            self.estado = "fuera"
        elif pedido == "empezar":
            self.estado, self.t0, self.antes = "cuenta", t, t
            self.puntos, self.vidas = 0, VIDAS
            self.piezas, self.gotas, self.trazos, self.avisos = [], [], [[], []], []
            self.siguiente, self.cortes, self.nuevo_record = 0, [], False

    def mover(self, puntas, t):
        """puntas: posición de las puntas de los índices que se ven. Corta lo que crucen."""
        self._encargo(t)
        if self.estado == "fuera":
            return
        libres = [0, 1]
        for p in sorted(puntas[:2], key=lambda q: q[0]):
            p = np.array(p, float)
            # cada punta sigue el trazo que le queda más cerca
            i = min(libres, key=lambda k: np.linalg.norm(p - self.trazos[k][-1][1]) if self.trazos[k] else 1e4)
            libres.remove(i)
            trazo = self.trazos[i]
            if trazo and t - trazo[-1][0] < 0.25:
                t1, a = trazo[-1]
                largo = np.linalg.norm(p - a)
                if largo / max(t - t1, 1e-3) > FILO and self.estado == "jugando":
                    self._cortar(a, p, t)
            else:
                trazo.clear()
            trazo.append((t, p))

    def _cortar(self, a, b, t):
        for f in list(self.piezas):
            if f["mitad"] is not None or distancia(f["p"], a, b) > f["r"] + 4:
                continue
            self.piezas = [p for p in self.piezas if p is not f]
            if f["tipo"] == "bomba":
                self.avisos.append((t, "BOOM!", f["p"].copy(), (60, 60, 255)))
                self._acabar(t)
                return
            d = b - a
            normal = np.array((-d[1], d[0])) / max(np.linalg.norm(d), 1e-6)
            abierta = self.sprites[f["tipo"]][1]
            n = abierta.shape[0]
            yy, xx = np.mgrid[0:n, 0:n] - n / 2
            lado = xx * normal[0] + yy * normal[1]
            for s in (-1, 1):  # las dos mitades salen hacia los lados del corte
                mitad = abierta.copy()
                mitad[..., 3][lado * s < 1] = 0
                self.piezas.append(dict(tipo=f["tipo"], p=f["p"] + normal * s * 8, v=f["v"] + normal * s * 260,
                                        giro=0.0, w=s * 120, r=f["r"], mitad=mitad))
            color = FRUTAS[f["tipo"]][2]
            for _ in range(22):
                v = self.azar.normal(0, 240, 2) + d / max(np.linalg.norm(d), 1) * 200
                self.gotas.append([f["p"].copy(), v, t, int(self.azar.integers(3, 9)), color])
            self.puntos += 1
            self.cortes = [c for c in self.cortes if t - c < 0.3] + [t]
            if len(self.cortes) == 3:  # tres de un tajo
                self.puntos += 3
                self.avisos.append((t, "COMBO +3", f["p"].copy(), (80, 240, 255)))
            self.avisos.append((t, "+1", f["p"] - (0, 40), (255, 255, 255)))

    def _acabar(self, t):
        self.estado, self.t0 = "fin", t
        if self.puntos > self.record:
            self.record, self.nuevo_record = self.puntos, True
            try:
                with open(RECORD, "w") as f:
                    f.write(str(self.record))
            except OSError:
                pass

    def _lanzar(self, t):
        jugado = t - self.t0
        cuantas = 1 + int(self.azar.random() < min(.6, jugado / 60)) + int(self.azar.random() < min(.35, jugado / 120))
        for _ in range(cuantas):
            bomba = jugado > 6 and self.azar.random() < .13
            tipo = "bomba" if bomba else str(self.azar.choice(list(FRUTAS)))
            x = self.azar.uniform(.18, .82) * self.W
            altura = self.azar.uniform(.55, .82) * self.H
            v = np.array(((self.W / 2 - x) * self.azar.uniform(.1, .7), -np.sqrt(2 * GRAVEDAD * altura)))
            self.piezas.append(dict(tipo=tipo, p=np.array((x, self.H + 70.0)), v=v, giro=0.0,
                                    w=self.azar.uniform(-140, 140), r=40 if bomba else FRUTAS[tipo][3], mitad=None))
        self.siguiente = t + max(.8, 1.7 - jugado / 90)

    def _avanzar(self, t):
        dt = min(max(t - self.antes, 0), 0.05)
        self.antes = t
        if self.estado == "cuenta" and t - self.t0 >= CUENTA:
            self.estado, self.t0, self.siguiente = "jugando", t, t
        if self.estado == "jugando" and t >= self.siguiente:
            self._lanzar(t)
        for f in list(self.piezas):
            f["v"][1] += GRAVEDAD * dt
            f["p"] = f["p"] + f["v"] * dt
            f["giro"] += f["w"] * dt
            if f["p"][1] > self.H + 110 and f["v"][1] > 0:
                self.piezas = [p for p in self.piezas if p is not f]
                if f["mitad"] is None and f["tipo"] != "bomba" and self.estado == "jugando":
                    self.vidas -= 1
                    if self.vidas <= 0:
                        self._acabar(t)
        for g in self.gotas:
            g[1][1] += GRAVEDAD * dt
            g[0] += g[1] * dt
        self.gotas = [g for g in self.gotas if t - g[2] < 0.7]
        self.avisos = [a for a in self.avisos if t - a[0] < 0.8]
        if self.estado == "fin" and t - self.t0 > 8:
            self.estado = "fuera"

    def pintar(self, img, t):
        """Avanza el juego y lo dibuja sobre img (se modifica)."""
        self._encargo(t)
        if self.estado == "fuera":
            return
        self._avanzar(t)
        for p, _, nace, radio, color in self.gotas:
            cv2.circle(img, (int(p[0]), int(p[1])), max(1, int(radio * (1 - (t - nace) / .7))), color, -1, cv2.LINE_AA)
        for f in self.piezas:
            if f["mitad"] is not None:
                s = f["mitad"]
            else:
                s = self.bomba if f["tipo"] == "bomba" else self.sprites[f["tipo"]][0]
            pegar(img, s, f["p"][0], f["p"][1], -f["giro"])
        for trazo in self.trazos:  # la estela de la hoja
            trazo[:] = [q for q in trazo if t - q[0] < 0.25]
            for k in range(1, len(trazo)):
                a, b = trazo[k - 1][1].astype(int), trazo[k][1].astype(int)
                grosor = 1 + int(8 * k / len(trazo))
                cv2.line(img, a.tolist(), b.tolist(), (255, 220, 160), grosor + 4, cv2.LINE_AA)
                cv2.line(img, a.tolist(), b.tolist(), (255, 255, 255), grosor, cv2.LINE_AA)
            if trazo:
                punta = trazo[-1][1].astype(int).tolist()  # el punto exacto que corta
                cv2.circle(img, punta, 11, (255, 220, 160), 2, cv2.LINE_AA)
                cv2.circle(img, punta, 4, (255, 255, 255), -1, cv2.LINE_AA)
        for nace, texto, p, color in self.avisos:
            rotulo(img, texto, p[0], p[1] - (t - nace) * 70, 1.1, color)
        # marcador en el centro, para que también se vea en un móvil
        cx = self.W / 2
        rotulo(img, str(self.puntos), cx, 70, 1.8)
        for i in range(VIDAS):
            color = (60, 60, 235) if i < self.vidas else (90, 90, 90)
            cv2.circle(img, (int(cx - 34 + i * 34), 100), 11, color, -1, cv2.LINE_AA)
            cv2.circle(img, (int(cx - 34 + i * 34), 100), 11, (255, 255, 255), 2, cv2.LINE_AA)
        if self.estado == "cuenta":
            rotulo(img, "CORTA LA FRUTA", cx, self.H * .38, 1.2, (80, 240, 255))
            rotulo(img, str(int(CUENTA - (t - self.t0)) + 1), cx, self.H * .58, 4)
        elif self.estado == "fin":
            rotulo(img, "FIN", cx, self.H * .38, 3, (80, 120, 255))
            rotulo(img, "%d PUNTOS" % self.puntos, cx, self.H * .52, 1.4)
            rotulo(img, "NUEVO RECORD!" if self.nuevo_record else "RECORD %d" % self.record,
                   cx, self.H * .62, 1, (80, 240, 255))
