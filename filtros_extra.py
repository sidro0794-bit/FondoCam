"""Más filtros. Todos pensados para ir rápidos a 1280x720."""
import math
import random
import time
from functools import lru_cache

import cv2
import numpy as np

W, H = 1280, 720


def _tabla(puntos_b, puntos_g, puntos_r):
    x = np.arange(256)
    return np.dstack([np.interp(x, (0, 128, 255), p).astype(np.uint8) for p in (puntos_b, puntos_g, puntos_r)])


CINE = _tabla((28, 136, 225), (6, 124, 245), (0, 140, 255))
ATARDECER = _tabla((30, 95, 170), (5, 115, 225), (40, 185, 255))
NOCHE = _tabla((25, 130, 225), (0, 80, 190), (0, 60, 170))
PASTEL = _tabla((90, 190, 255), (70, 172, 248), (100, 190, 255))


@lru_cache(maxsize=1)
def _vineta():
    y, x = np.mgrid[-1:1:H * 1j, -1:1:W * 1j].astype(np.float32)
    v = np.clip(1.25 - (x * x + y * y) * .6, 0, 1)
    return (np.dstack([v] * 3) * 255).astype(np.uint8)


def _oscurecer(f):
    return cv2.multiply(f, _vineta(), scale=1 / 255)


def _cine(f):
    s = _oscurecer(cv2.LUT(f, CINE))
    s[:70] = 0
    s[-70:] = 0
    return s


@lru_cache(maxsize=4)
def _mapa(tipo):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    if tipo == "pez":
        u, v = (x - W / 2) / (H / 2), (y - H / 2) / (H / 2)
        k = .55 + .45 * np.minimum(np.hypot(u, v), 1.6)
        return (W / 2 + u * k * H / 2).astype(np.float32), (H / 2 + v * k * H / 2).astype(np.float32)
    if tipo == "calei":
        u, v = x - W / 2, y - H / 2
        r, a = np.hypot(u, v), np.arctan2(v, u)
        a = np.abs((a % (math.pi / 3)) - math.pi / 6) + math.pi / 2
        return (W / 2 + r * np.cos(a)).astype(np.float32), (H / 2 + r * np.sin(a)).astype(np.float32)
    return x, y


@lru_cache(maxsize=4)
def _fijo(tipo):
    return cv2.convertMaps(*_mapa(tipo), cv2.CV_16SC2)


def _remap(f, tipo):
    mx, my = _fijo(tipo)
    return cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _ondas(f):
    x, y = _mapa("base")
    t = time.time() * 4
    return cv2.remap(f, x + (14 * np.sin(y[:, :1] / 38 + t)), y + (9 * np.sin(x[:1] / 55 + t)), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


def _espejo(f):
    s = f.copy()
    s[:, W // 2:] = f[:, :W // 2][:, ::-1]
    return s


def _lapiz(f):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    borroso = cv2.resize(cv2.GaussianBlur(cv2.resize(255 - g, (640, 360)), (21, 21), 0), (W, H))
    return cv2.cvtColor(cv2.divide(g, 255 - borroso, scale=250), cv2.COLOR_GRAY2BGR)


def _oleo(f):
    chico = cv2.resize(f, (426, 240), interpolation=cv2.INTER_AREA)
    for _ in range(2):
        chico = cv2.bilateralFilter(chico, 7, 60, 7)
    return cv2.resize(chico, (W, H), interpolation=cv2.INTER_CUBIC)


def _sueno(f):
    luz = cv2.resize(cv2.GaussianBlur(cv2.resize(f, (320, 180)), (21, 21), 0), (W, H))
    return cv2.addWeighted(f, .72, luz, .5, 8)


def _ocho_bits(f):
    chico = cv2.resize(f, (192, 108), interpolation=cv2.INTER_AREA)
    chico = (chico // 64) * 72 + 18
    return cv2.resize(chico, (W, H), interpolation=cv2.INTER_NEAREST)


def _gameboy(f):
    g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (240, 135), interpolation=cv2.INTER_AREA)
    paleta = np.array([(15, 56, 15), (48, 98, 48), (15, 172, 139), (15, 188, 155)], np.uint8)
    return cv2.resize(paleta[g >> 6], (W, H), interpolation=cv2.INTER_NEAREST)


def _disco(f):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV_FULL)
    hsv[..., 0] += np.uint8(int(time.time() * 90) % 256)
    hsv[..., 1] = cv2.add(hsv[..., 1], 70)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR_FULL)


_GOTAS = np.random.rand(90) * 1.0


def _matrix(f):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    s = np.zeros_like(f)
    s[..., 1] = cv2.multiply(g, .75)
    t = time.time()
    for i, fase in enumerate(_GOTAS):
        y = int(((t * (.25 + (i % 7) * .06) + fase) % 1) * (H + 200))
        for k in range(8):
            cv2.putText(s, random.choice("01ABCDEF23456789#$%&"), (i * 14 + 4, y - k * 18), cv2.FONT_HERSHEY_PLAIN,
                        1.1, (170, 255, 170) if k == 0 else (0, 255 - k * 28, 0), 1)
    return s


_ESTELA = [None]


def _fantasma(f):
    previo = _ESTELA[0]
    _ESTELA[0] = f.copy() if previo is None or previo.shape != f.shape else cv2.addWeighted(f, .28, previo, .72, 0)
    return _ESTELA[0]


_PARTICULAS = [[random.random() for _ in range(4)] for _ in range(60)]


def _caen(f, forma, sube=False):
    s = f.copy()
    t = time.time()
    for i, (x, fase, vel, tam) in enumerate(_PARTICULAS):
        y = (fase + t * (.1 + vel * .18)) % 1
        y = 1 - y if sube else y
        cx = int((x * W + math.sin(t * 2 + i) * 25) % W)
        forma(s, cx, int(y * (H + 60)) - 30, int(9 + tam * 15), i, t)
    return s


def _corazon(s, x, y, r, i, t):
    color = [(80, 60, 255), (150, 90, 255), (190, 150, 255)][i % 3]
    cv2.circle(s, (x - r // 2, y), r // 2 + 1, color, -1, cv2.LINE_AA)
    cv2.circle(s, (x + r // 2, y), r // 2 + 1, color, -1, cv2.LINE_AA)
    cv2.fillConvexPoly(s, np.array([(x - r, y + 2), (x + r, y + 2), (x, y + r + 4)]), color, cv2.LINE_AA)


def _confeti(s, x, y, r, i, t):
    color = [(80, 80, 255), (60, 200, 255), (110, 220, 90), (255, 170, 60), (220, 110, 220)][i % 5]
    caja = cv2.boxPoints(((x, y), (r, r * abs(math.sin(t * 5 + i)) + 2), (t * 90 + i * 40) % 360))
    cv2.fillConvexPoly(s, caja.astype(np.int32), color, cv2.LINE_AA)


def _burbuja(s, x, y, r, i, t):
    cv2.circle(s, (x, y), r, (255, 240, 220), 2, cv2.LINE_AA)
    cv2.circle(s, (x - r // 3, y - r // 3), max(2, r // 5), (255, 255, 255), -1, cv2.LINE_AA)


def _lluvia(f):
    s = cv2.LUT(f, NOCHE)
    t = time.time()
    for i in range(170):
        x = int((i * 137.5) % W)
        y = int((t * (900 + i % 5 * 90) + i * 53) % (H + 80)) - 40
        cv2.line(s, (x, y), (x - 6, y + 30), (230, 210, 190), 1, cv2.LINE_AA)
    return s


_curvas_gta = None


def _gta(f):
    """Ilustración pintada de videojuego: piel lisa, sombras marcadas, colores cálidos y tinta fina."""
    global _curvas_gta
    if _curvas_gta is None:
        x = np.linspace(0, 1, 256)
        s = x * x * (3 - 2 * x)  # más contraste
        x = .6 * x + .4 * s
        pasos = (np.floor(x * 7) + .5) / 7  # tonos en escalones, sin cortes bruscos
        x = .65 * x + .35 * pasos
        sombra = 1 - np.linspace(0, 1, 256)
        b = x * 255 + 22 * sombra ** 2 - 6
        g = x * 259 + 6 * sombra ** 2 - 2
        r = x * 262 - 2 * sombra ** 2 + 3
        _curvas_gta = np.clip(np.dstack((b, g, r)), 0, 255).astype(np.uint8).reshape(256, 1, 3)
    h, w = f.shape[:2]
    chico = cv2.resize(f, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    liso = cv2.bilateralFilter(chico, 7, 45, 5)
    liso = cv2.resize(liso, (w, h), interpolation=cv2.INTER_LINEAR)
    # se recupera el detalle fino (ojos, pelo, barba)
    liso = cv2.addWeighted(liso, 1.5, cv2.GaussianBlur(liso, (0, 0), 2), -.5, 0)
    hsv = cv2.cvtColor(liso, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=1.1)
    color = cv2.LUT(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), _curvas_gta)
    gris = cv2.GaussianBlur(cv2.cvtColor(chico, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    tinta = cv2.subtract(cv2.GaussianBlur(gris, (0, 0), 2.2), gris)  # líneas donde hay un borde oscuro
    tinta = cv2.resize(cv2.threshold(tinta, 8, 255, cv2.THRESH_TOZERO)[1], (w, h))
    return cv2.subtract(color, cv2.cvtColor(cv2.convertScaleAbs(tinta, alpha=5), cv2.COLOR_GRAY2BGR))


FILTROS = {
    "Cine": _cine,
    "Atardecer": lambda f: _oscurecer(cv2.LUT(f, ATARDECER)),
    "Noche": lambda f: _oscurecer(cv2.LUT(f, NOCHE)),
    "Pastel": lambda f: cv2.LUT(f, PASTEL),
    "Viñeta": _oscurecer,
    "Sueño": _sueno,
    "Lápiz": _lapiz,
    "GTA (tu cara)": _gta,
    "Óleo": _oleo,
    "8 bits": _ocho_bits,
    "Consola retro": _gameboy,
    "Matrix": _matrix,
    "Disco": _disco,
    "Fantasma": _fantasma,
    "Ojo de pez": lambda f: _remap(f, "pez"),
    "Caleidoscopio": lambda f: _remap(f, "calei"),
    "Espejo doble": _espejo,
    "Ondas": _ondas,
    "Lluvia": _lluvia,
    "Corazones": lambda f: _caen(f, _corazon, True),
    "Confeti": lambda f: _caen(f, _confeti),
    "Burbujas": lambda f: _caen(f, _burbuja, True),
}
