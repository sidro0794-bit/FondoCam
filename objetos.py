"""Personajes que no son avatares: fruta, objetos e iconos con cara (diseños propios)."""
import numpy as np

from avatar import PERSONAJES, P, _color, elipsoide, norma, rejilla, tubo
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


def ancho_porro(y):
    """Radio del porro a cada altura: un cono, fino en la boquilla."""
    return np.interp(y, (-2.75, -2.0, -1.0, 0, 1.0, 1.75, 2.05), (.56, .64, .82, .93, .98, .98, .94))


def cara_porro(x, y):
    return np.sqrt(np.clip(ancho_porro(y) ** 2 - x ** 2, .04, None)) + .07


def _ruido(azar, forma, celdas):
    """Manchas suaves entre 0 y 1 que dan la vuelta al tubo sin que se note la unión."""
    alto, ancho = forma
    base = azar.random((celdas[0], celdas[1]))
    base = np.concatenate([base, base[:, :1]], axis=1)
    fila, col = np.linspace(0, celdas[0] - 1, alto), np.linspace(0, celdas[1], ancho)
    a, b = fila.astype(int).clip(0, celdas[0] - 2), col.astype(int).clip(0, celdas[1] - 1)
    u, v = (fila - a)[:, None], (col - b)[None]
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    return ((base[a][:, b] * (1 - v) + base[a][:, b + 1] * v) * (1 - u)
            + (base[a + 1][:, b] * (1 - v) + base[a + 1][:, b + 1] * v) * u)


def _tejido(y, r, color):
    """Tubo vertical con radio y color distintos en cada punto."""
    ang = np.linspace(0, 2 * np.pi, y.shape[1])[None]
    p = np.stack([r * np.sin(ang), y, r * np.cos(ang)], -1)
    dv, du = np.gradient(p, axis=0), np.gradient(p, axis=1)
    du[:, 0] = du[:, -1] = (p[:, 1] - p[:, -2]) / 2
    n = norma(np.cross(du, dv))
    if (n[..., 0] * p[..., 0] + n[..., 2] * p[..., 2]).mean() < 0:
        n = -n
    p, n, color = p[:, ::-1], n[:, ::-1], color[:, ::-1]  # para que las caras miren hacia fuera
    malla = rejilla(p, n, (255, 255, 255))
    malla[:, 6:9] = rejilla(color / 255, n, (0, 0, 0))[:, :3]  # mismos triángulos, con el color de cada punto
    return malla


def porro():
    azar = np.random.default_rng(7)

    def mezcla(a, b, k):
        return a * (1 - k[..., None]) + np.array(b, float) * k[..., None]

    # papel: arrugas, hierba que se transparenta, costura en diagonal y borde quemado
    alto, ancho = 170, 121
    forma = alto, ancho
    y = np.repeat(np.linspace(-2.1, 1.95, alto)[:, None], ancho, 1)
    ang = np.linspace(-np.pi, np.pi, ancho)[None]
    ang = np.roll(ang[:, :-1], ancho // 2, axis=1)
    ang = np.concatenate([ang, ang[:, :1]], axis=1)  # 0 = de frente, como en _tejido
    manchas, arrugas = _ruido(azar, forma, (15, 12)), _ruido(azar, forma, (42, 9))
    fibras = _ruido(azar, forma, (30, 60))
    r = ancho_porro(y) + (manchas - .5) * .07 + (arrugas - .5) * .045
    color = np.empty(forma + (3,))
    color[:] = (243, 236, 218)
    color = mezcla(color, (176, 172, 120), np.clip((manchas - .5) * 1.5, 0, .55))
    color = mezcla(color, (206, 190, 156), np.clip((arrugas - .52) * 1.6, 0, .5))
    color = mezcla(color, (222, 210, 184), (fibras > .62) * .45)
    costura = np.abs(ang - (.95 + (y + .2) * .13))
    color = mezcla(color, (182, 160, 118), np.clip(1 - costura / .045, 0, 1) * .8)
    r = r + np.where((ang > .95 + (y + .2) * .13) & (ang < 2.4), .018, 0)  # el papel monta por encima
    quema = 1.72 + (_ruido(azar, forma, (2, 14)) - .5) * .34  # altura del borde quemado
    color = mezcla(color, (150, 104, 58), np.clip((y - quema + .34) / .3, 0, 1) * .85)
    color = mezcla(color, (40, 32, 30), np.clip((y - quema + .07) / .09, 0, 1))
    piezas = [_tejido(y, r, color)]

    # punta: brasa entre la ceniza
    alto, ancho = 46, 97
    forma = alto, ancho
    t = np.repeat(np.linspace(0, 1, alto)[:, None], ancho, 1)
    grumos, finos = _ruido(azar, forma, (9, 13)), _ruido(azar, forma, (18, 30))
    r = .92 * np.sqrt(np.clip(1 - t ** 2.6, 0, 1)) * (1 + (grumos - .5) * .2 + (finos - .5) * .08)
    color = np.empty(forma + (3,))
    color[:] = (150, 148, 150)
    color = mezcla(color, (214, 212, 212), np.clip((grumos - .45) * 2.4, 0, 1))
    color = mezcla(color, (78, 74, 78), (finos > .66) * .7)
    brasa = np.clip(1.25 - t * 2.6 - (grumos - .5) * 1.6, 0, 1)
    color = mezcla(color, (236, 74, 22), brasa)
    color = mezcla(color, (255, 190, 70), np.clip((brasa - .7) * 2.2, 0, 1) * (finos > .45))
    piezas.append(_tejido(1.8 + t * .62 + (grumos - .5) * .06, r, color))

    # boquilla de cartón enrollado
    alto, ancho = 30, 73
    forma = alto, ancho
    y = np.repeat(np.linspace(-2.75, -2.0, alto)[:, None], ancho, 1)
    color = np.empty(forma + (3,))
    color[:] = (205, 170, 116)
    color = mezcla(color, (170, 132, 82), (_ruido(azar, forma, (12, 40)) > .6) * .45)
    color = mezcla(color, (146, 110, 66), np.clip(1 - (y + 2.75) / .1, 0, 1) * .8)
    piezas.append(_tejido(y, ancho_porro(y) - .045, color))
    piezas.append(elipsoide((0, -2.74, 0), (.5, .05, .5), (112, 82, 50), n=26))
    # hebras de hierba que asoman por el borde del papel
    for a, alto_, largo in ((-.9, 1.62, .16), (-.25, 1.7, .13), (.5, 1.6, .17), (1.0, 1.68, .12)):
        c = np.array((np.sin(a) * 1.05, alto_, np.cos(a) * 1.05))
        piezas.append(tubo([c, c + (.05, largo * .6, .04), c + (-.03, largo, .02)], [.035, .045, .008],
                           (92, 112, 52), lados=8, pasos=4))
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
    "Porro": objeto(porro, cara_porro, (240, 232, 208), ojos="cansado", iris=(96, 116, 52), iris2=(164, 186, 92),
                    cejas=(110, 84, 60), rubor=None),
    "Emoji": objeto(emoji, .98, (255, 204, 40), cejas=(120, 72, 20), rubor=(255, 150, 70)),
    "Corazón": objeto(corazon, .52, (236, 40, 90), cejas=(120, 10, 40), rubor=(255, 130, 170)),
    "Estrella": objeto(estrella_cara, .43, (255, 208, 40), cejas=(150, 90, 10), rubor=(255, 150, 70)),
    "Nube": objeto(nube, .86, (244, 248, 255), cejas=(110, 130, 180)),
})
PERSONAJES["Porro"].update(humo=(0, 2.4, 0.0), parpado=(222, 208, 176))
