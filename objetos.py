"""Personajes que no son avatares: fruta, objetos e iconos con cara (diseños propios)."""
import numpy as np

from avatar import PERSONAJES, P, _color, elipsoide, tubo
from modelos import bola

VERDE, HOJA, TALLO = (90, 180, 70), (120, 205, 80), (120, 82, 44)


def extruido(contorno, hondo, color, borde=None, z=0.0):
    """Figura plana con grosor: el contorno (x, y) visto de frente. Tiene que verse entero desde su centro."""
    p = np.array(contorno, float)
    x, y = p[:, 0], p[:, 1]
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        p = p[::-1]  # siempre en sentido antihorario, o las caras salen oscuras
    c = p.mean(axis=0)
    tris = []

    def cara(a, b, d, color, normal):
        for v in (a, b, d):
            tris.append((*v, *normal, *color))

    lado, liso = _color(borde or color), _color(color)
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]
        cara((c[0], c[1], z + hondo), (a[0], a[1], z + hondo), (b[0], b[1], z + hondo), liso, (0, 0, 1))
        cara((c[0], c[1], z - hondo), (b[0], b[1], z - hondo), (a[0], a[1], z - hondo), liso, (0, 0, -1))
        n = np.array((b[1] - a[1], a[0] - b[0], 0.0))
        n /= max(np.linalg.norm(n), 1e-6)
        if np.dot(n[:2], (a + b) / 2 - c) < 0:
            n = -n
        a0, a1 = (a[0], a[1], z - hondo), (a[0], a[1], z + hondo)
        b0, b1 = (b[0], b[1], z - hondo), (b[0], b[1], z + hondo)
        cara(a0, b0, b1, lado, n)
        cara(a0, b1, a1, lado, n)
    return np.array(tris, np.float32)


def platano():
    piel, luz, punta = (255, 214, 50), (255, 232, 110), (94, 66, 34)
    eje = [(.35, -2.0, -.1), (0, -1.5, 0), (-.18, -.6, 0), (-.12, .35, 0), (.25, 1.15, 0), (.7, 1.75, -.05)]
    return [tubo(eje, [.12, .62, .92, .86, .5, .17], piel, lados=30),
            tubo([(.7, 1.75, -.05), (.95, 2.1, -.05)], [.18, .13], (150, 180, 50)),
            bola(.96, 2.12, -.05, .13, punta, 12), bola(.36, -2.04, -.1, .15, punta, 12),
            tubo([(-.55, -1.25, .5), (-.82, -.4, .45), (-.62, .5, .4)], [.02, .07, .02], luz, aplastar=.5)]


def manzana():
    roja = (222, 46, 52)
    return [elipsoide((s * .34, -.22, 0), (.88, 1.12, .9), roja) for s in (-1, 1)] + [
        tubo([(0, .72, 0), (.04, 1.15, 0), (.2, 1.5, 0)], [.1, .08, .09], TALLO),
        tubo([(.08, 1.1, 0), (.55, 1.45, .1), (1.05, 1.28, .1)], [.03, .33, .01], HOJA, aplastar=.25),
        elipsoide((-.68, .35, .62), (.14, .24, .12), (255, 170, 170), n=14)]


def aguacate():
    piel, carne, hueso = (70, 110, 46), (214, 232, 130), (150, 92, 48)

    def pera(k):
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        y = np.cos(a)
        return [((.98 - .4 * max(v, 0) ** 1.2) * s * k * 1.25, v * 1.75 * k - .25) for s, v in zip(np.sin(a), y)]

    return [extruido(pera(1.0), .42, piel), extruido(pera(.86), .03, carne, z=.45),
            elipsoide((0, -1.25, .5), (.46, .46, .26), hueso, n=28), bola(-.15, -1.1, .74, .09, (200, 140, 90), 10)]


def pizza():
    corteza, queso, pepe = (214, 140, 60), (255, 206, 70), (196, 40, 40)
    piezas = [extruido([(-1.5, 1.0), (1.5, 1.0), (.06, -2.2), (-.06, -2.2)], .2, queso, borde=corteza),
              tubo([(-1.55, 1.05, 0), (-.8, 1.32, 0), (0, 1.4, 0), (.8, 1.32, 0), (1.55, 1.05, 0)], [.28] * 5, corteza)]
    for x, y, r in ((-.82, .62, .24), (.78, .66, .26), (.12, .72, .2), (-.34, -1.2, .22), (.3, -1.0, .15)):
        piezas.append(elipsoide((x, y, .22), (r, r, .06), pepe, n=18))
    return piezas


def martillo():
    acero, brillo, madera, goma = (150, 160, 178), (216, 224, 236), (186, 128, 72), (58, 58, 68)
    return [tubo([(0, -.5, -.1), (0, -2.9, -.1)], [.3, .34], madera),
            tubo([(0, -2.45, -.1), (0, -3.5, -.1)], [.4, .42], goma),
            extruido([(-1.15, .75), (-.75, 1.0), (.9, 1.0), (1.15, .75), (1.15, -.95), (.9, -1.15), (-.75, -1.15),
                      (-1.15, -.95)], .55, acero),
            extruido([(1.15, .6), (1.7, .8), (1.7, -1.0), (1.15, -.8)], .5, brillo),
            tubo([(-1.05, .6, 0), (-1.7, .55, 0), (-2.2, .05, 0)], [.36, .2, .03], acero, aplastar=.7),
            tubo([(-.8, .75, .57), (.8, .75, .57)], [.05, .05], brillo)]


def porro():
    papel, sombra, carton = (240, 232, 208), (214, 204, 178), (196, 164, 112)
    piezas = [tubo([(0, -2.3, -.05), (0, -.7, 0), (0, .5, 0), (.06, 1.45, 0)], [.34, .72, .93, .72], papel, lados=34),
              tubo([(0, -2.35, -.05), (0, -1.75, -.02)], [.37, .46], carton),
              tubo([(.06, 1.4, 0), (.1, 1.75, 0), (-.05, 2.05, 0)], [.7, .2, .04], sombra),
              elipsoide((-.04, 2.12, 0), (.14, .14, .14), (255, 120, 30), n=14),
              tubo([(-.45, -1.5, .4), (0, -1.05, .66), (.55, -.95, .5)], [.015] * 3, sombra)]
    for x, y in ((-.55, .65), (.62, .38), (.4, -1.15), (-.3, .95), (-.6, -1.0), (.2, -1.55)):
        piezas.append(elipsoide((x, y, .72 if abs(x) < .45 else .66), (.06, .045, .04), (96, 140, 60), n=8))
    return piezas


def emoji():
    return [elipsoide((0, -.3, 0), (1.45, 1.45, .95), (255, 204, 40)),
            elipsoide((-.75, .55, .62), (.2, .26, .12), (255, 236, 150), n=14)]


def corazon():
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    puntos = [(np.sin(a) ** 3 * 1.7, (13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)) / 9.5)
              for a in t]
    return [extruido([(x, y - .15) for x, y in puntos], .45, (236, 40, 90), borde=(176, 20, 62)),
            elipsoide((-.95, .6, .5), (.18, .28, .08), (255, 150, 180), n=14)]


def estrella_cara():
    puntos = [(np.sin(k * np.pi / 5) * (2.05 if k % 2 == 0 else 1.12),
               np.cos(k * np.pi / 5) * (2.05 if k % 2 == 0 else 1.12) - .25) for k in range(10)]
    return [extruido(puntos, .4, (255, 208, 40), borde=(226, 140, 20))]


def nube():
    blanco, sombra = (244, 248, 255), (206, 220, 246)
    return [elipsoide((x, y, z), (r, r, r * .7), c, n=30) for x, y, z, r, c in (
        (0, -.1, 0, 1.18, blanco), (-1.15, -.55, -.1, .72, blanco), (1.15, -.55, -.1, .72, blanco),
        (-.62, .45, -.2, .72, blanco), (.68, .55, -.2, .8, blanco), (0, -.85, -.25, .8, sombra))]


def objeto(forma, z, piel, **k):
    """z = por dónde queda la superficie donde va la cara."""
    p = P(piel, **dict(dict(cejas=(70, 44, 40), ropa=piel, detalle=piel), **k))
    p.update(forma=forma, z=z)
    return p


PERSONAJES.update({
    "Plátano": objeto(platano, .93, (255, 214, 50), iris=(90, 55, 25), iris2=(190, 130, 60)),
    "Manzana": objeto(manzana, .94, (222, 46, 52), cejas=(110, 20, 30), rubor=(255, 130, 130)),
    "Aguacate": objeto(aguacate, .52, (214, 232, 130), iris=(80, 110, 40), iris2=(170, 210, 90)),
    "Pizza": objeto(pizza, .29, (255, 206, 70), iris=(120, 50, 30), iris2=(210, 110, 60)),
    "Martillo": objeto(martillo, .6, (150, 160, 178), cejas=(40, 44, 58), rubor=None),
    "Porro": objeto(porro, .96, (240, 232, 208), iris=(140, 40, 40), iris2=(220, 100, 80)),
    "Emoji": objeto(emoji, .98, (255, 204, 40), cejas=(120, 72, 20), rubor=(255, 150, 70)),
    "Corazón": objeto(corazon, .52, (236, 40, 90), cejas=(120, 10, 40), rubor=(255, 130, 170)),
    "Estrella": objeto(estrella_cara, .43, (255, 208, 40), cejas=(150, 90, 10), rubor=(255, 150, 70)),
    "Nube": objeto(nube, .86, (244, 248, 255), cejas=(110, 130, 180)),
})
PERSONAJES["Porro"]["humo"] = (-.04, 2.25, 0.0)
