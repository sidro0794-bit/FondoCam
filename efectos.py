"""Filtros de imagen y humo."""
import math
import random

import cv2
import numpy as np

import filtros_extra as mas


def _sepia(f):
    return cv2.transform(f, np.array([[.13, .53, .27], [.17, .69, .35], [.19, .77, .39]]))


def _comic(f):
    gris = cv2.cvtColor(cv2.resize(f, (640, 360)), cv2.COLOR_BGR2GRAY)
    bordes = cv2.adaptiveThreshold(cv2.medianBlur(gris, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY, 9, 6)
    color = cv2.LUT(f, np.minimum(np.arange(256) // 48 * 48 + 24, 255).astype(np.uint8))
    return cv2.bitwise_and(color, color, mask=cv2.resize(bordes, (f.shape[1], f.shape[0])))


def _neon(f):
    gris = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    b = cv2.dilate(cv2.Canny(gris, 60, 130), np.ones((3, 3), np.uint8))
    return cv2.addWeighted(f // 5, 1, cv2.bitwise_and(cv2.applyColorMap(
        np.tile(np.linspace(0, 255, f.shape[1]).astype(np.uint8), (f.shape[0], 1)), cv2.COLORMAP_HSV),
        cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)), 1, 0)


_RUIDO = np.random.randint(0, 18, (720, 1280, 3), np.uint8)


def _vhs(f):
    s = f.copy()
    s[..., 2] = np.roll(f[..., 2], 6, axis=1)
    s[..., 0] = np.roll(f[..., 0], -6, axis=1)
    s[::3] = (s[::3] * .65).astype(np.uint8)
    return cv2.add(s, np.roll(_RUIDO, (random.randrange(f.shape[0]), random.randrange(f.shape[1])), (0, 1)))


def _glitch(f):
    s = f.copy()
    for _ in range(7):
        y, h = random.randrange(f.shape[0] - 40), random.randrange(6, 40)
        s[y:y + h] = np.roll(s[y:y + h], random.randint(-60, 60), axis=1)
    return s


def _pixel(f):
    chico = cv2.resize(f, (128, 72), interpolation=cv2.INTER_AREA)
    return cv2.resize(chico, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST)


COPOS = [[random.random(), random.random(), random.randint(2, 6)] for _ in range(140)]


def _nieve(f):
    s = f.copy()
    for c in COPOS:
        c[1] = (c[1] + c[2] * .0016) % 1
        c[0] = (c[0] + random.uniform(-.002, .002)) % 1
        cv2.circle(s, (int(c[0] * f.shape[1]), int(c[1] * f.shape[0])), c[2], (255, 255, 255), -1, cv2.LINE_AA)
    return s


FILTROS = {
    "Ninguno": None,
    "Blanco y negro": lambda f: cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR),
    "Sepia": _sepia,
    "Cómic": _comic,
    "Neón": _neon,
    "VHS": _vhs,
    "Glitch": _glitch,
    "Pixelado": _pixel,
    "Térmico": lambda f: cv2.applyColorMap(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_JET),
    "Frío": lambda f: cv2.multiply(f, (1.25, 1.0, 0.8, 0)),
    "Cálido": lambda f: cv2.multiply(f, (0.8, 1.02, 1.22, 0)),
    "Negativo": cv2.bitwise_not,
    "Nieve": _nieve,
}
FILTROS.update(mas.FILTROS)


def marca(color, alfa, xy, tipo, t):
    """Dibujito junto a la mano: rayitas al rascarse, destellos en los gestos."""
    x, y = xy
    fase = int(t * 8) % 2 * 8
    for k in range(3 if tipo == "rascar" else 6):
        ang = (-2.3 + k * .75) if tipo == "rascar" else k * np.pi / 3
        a = (int(x + np.cos(ang) * (45 + fase)), int(y + np.sin(ang) * (45 + fase)))
        b = (int(x + np.cos(ang) * (75 + fase)), int(y + np.sin(ang) * (75 + fase)))
        tono = (255, 255, 255) if tipo == "rascar" else (90, 214, 255)
        cv2.line(color, a, b, tono, 6, cv2.LINE_AA)
        cv2.line(alfa, a, b, 1.0, 6, cv2.LINE_AA)


class Humo:
    """Humo con remolinos: sale de la boca y, con cigarro, también de la punta."""

    def __init__(self):
        self.nubes, self.ultima, self.blanco = [], None, None

    def _nueva(self, x, y, vx, vy, r, crece, vida, fuerza):
        self.nubes.append([x / 4, y / 4, vx, vy, r, crece, 0, vida, fuerza, random.uniform(0, 6.3)])

    def hilo(self, punta):
        """Hilillo que sube desde la punta encendida."""
        self._nueva(punta[0], punta[1], random.uniform(-.1, .1), -1.1, 1.3, .09, 34, .42)

    def aplicar(self, frame, boca, soplando, cantidad=3):
        alto, ancho = frame.shape[:2]
        if soplando:
            for _ in range(cantidad):
                self._nueva(boca[0] + random.uniform(-6, 6), boca[1], random.uniform(-1.3, 1.3),
                            random.uniform(.2, 1.7), random.uniform(2.5, 5), .5 + cantidad * .03,
                            random.randint(32, 58), .17)
        if not self.nubes:
            return frame
        capa = np.zeros((alto // 4, ancho // 4), np.float32)
        for n in self.nubes:
            n[6] += 1
            remolino = math.sin(n[6] * .17 + n[9]) * .45
            n[0] += n[2] + remolino
            n[1] += n[3]
            n[2] *= .95
            n[3] = n[3] * .95 - .04  # frena y sube
            n[4] += n[5]
            r = int(n[4]) + 1
            x, y = int(n[0]), int(n[1])
            x0, y0 = max(0, x - r), max(0, y - r)
            zona = capa[y0:max(0, y + r + 1), x0:max(0, x + r + 1)]
            if zona.size:
                uno = np.zeros_like(zona)
                cv2.circle(uno, (x - x0, y - y0), r, n[8] * max(0.0, 1 - n[6] / n[7]), -1, cv2.LINE_AA)
                zona += uno
        self.nubes = [n for n in self.nubes if n[6] < n[7]][-260:]
        a = cv2.resize(np.minimum(cv2.GaussianBlur(capa, (13, 13), 0), .8), (ancho, alto))
        self.ultima = a
        if self.blanco is None or self.blanco.shape != frame.shape:
            self.blanco = np.full_like(frame, 236)
        return cv2.blendLinear(self.blanco, frame, a, 1 - a)
