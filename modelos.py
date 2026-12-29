"""Más personajes, trajes y accesorios (todos de diseño propio)."""
import numpy as np

from avatar import (ACCESORIOS, BLANCO, NEGRO, ORO, PERSONAJES, P, animal, caidas, calcomania, coletas, elipsoide,
                    estrella, flequillo, casco_pelo, melena, orejas, puntas, redondas, tubo)

ROJO, ROSA, PLATA = (212, 40, 56), (255, 140, 180), (184, 192, 210)


def aro(y, rx, rz, grosor, color, cz=0.0, cx=0.0, n=17):
    return tubo([(cx + rx * np.sin(a), y, cz + rz * np.cos(a)) for a in np.linspace(0, 2 * np.pi, n)],
                [grosor] * n, color, pasos=5, lados=12)


def anillo(cx, cy, z, r, grosor, color, n=17):
    return tubo([(cx + r * np.sin(a), cy + r * np.cos(a), z) for a in np.linspace(0, 2 * np.pi, n)],
                [grosor] * n, color, pasos=4, lados=10)


def bola(x, y, z, r, color, n=16):
    return elipsoide((x, y, z), (r, r, r), color, n=n)


# ---------- trajes (van encima de la sudadera) ----------
def corbata(p):
    c = p["detalle"]
    return [tubo([(0, -1.85, .72), (0, -2.1, .78)], [.13, .09], c, aplastar=.5),
            tubo([(0, -2.1, .78), (0, -2.9, .84), (0, -3.5, .86), (0, -3.75, .86)], [.09, .2, .23, .01], c, aplastar=.3),
            tubo([(-.85, -1.6, .35), (-.4, -2.6, .72), (-.05, -3.5, .8)], [.16, .13, .03], BLANCO, aplastar=.35),
            tubo([(.85, -1.6, .35), (.4, -2.6, .72), (.05, -3.5, .8)], [.16, .13, .03], BLANCO, aplastar=.35)]


def kimono(p):
    c = p["detalle"]
    return [tubo([(-.6, -1.4, .2), (-.15, -2.3, .78), (.55, -3.3, .82)], [.19, .19, .16], c, aplastar=.3),
            tubo([(.6, -1.4, .2), (.15, -2.3, .73), (-.2, -2.75, .76)], [.19, .19, .16], c, aplastar=.3),
            aro(-3.55, 1.64, .93, .2, c, cz=-.25)]


def armadura(p):
    piezas = [elipsoide((0, -2.55, .25), (1.15, .85, .65), PLATA, n=28), bola(0, -2.45, .92, .22, p["detalle"])]
    for s in (-1, 1):
        piezas += [elipsoide((s * 1.35, -1.9, -.1), (.66, .45, .62), PLATA, n=24),
                   elipsoide((s * 1.45, -2.2, .05), (.55, .2, .55), ORO, n=18)]
    return piezas


def vestido(p):
    c = p["detalle"]
    piezas = [aro(-3.2, 1.55, .9, .11, c, cz=-.25)]
    for x, y in ((-.55, -1.62), (-.28, -1.82), (0, -1.9), (.28, -1.82), (.55, -1.62)):
        piezas.append(bola(x, y, .62, .11, BLANCO, 12))
    return piezas + estrella(0, -2.45, .82, .28, c)


def dorsal(p):
    c = p["detalle"]
    return [calc for s in (-1, 1) for calc in
            [tubo([(s * .9, -1.7, .45), (s * 1.0, -4.5, .65)], [.09, .09], c, aplastar=.4)]] + \
        estrella(0, -2.7, .8, .45, c)


# ---------- peinados y cabezas ----------
def mohicana(color, claro):
    return [tubo([(0, y * .8, z * .8), (0, y, z), (0, y * 1.5, z * 1.45)], [.2, .16, .01],
                 color if i % 2 else claro, aplastar=.6)
            for i, (y, z) in enumerate([(.75, .75), (.98, .5), (1.08, .18), (1.1, -.18), (.98, -.55), (.7, -.85)])]


def moño(c1, c2):
    return [casco_pelo(c1)] + flequillo(c1, c2) + [bola(0, 1.45, -.15, .48, c1, 24), aro(1.18, .36, .34, .08, ROJO, cz=-.12)]


def elfa():
    piel = (255, 224, 208)
    orejas_elfo = [tubo([(s * .92, -.05, .1), (s * 1.35, .12, .1), (s * 1.95, .55, -.05)], [.2, .15, .008],
                        piel, aplastar=.45) for s in (-1, 1)]
    return melena((236, 206, 122), (252, 228, 150)) + orejas_elfo + [
        aro(.72, 1.14, 1.1, .045, ORO, cz=-.06), bola(0, .72, 1.08, .11, (80, 220, 160))]


def unicornio():
    cuerno = [tubo([(0, .85, .65), (0, 1.55, .85), (0, 2.25, .95)], [.2, .11, .006], ORO)]
    for k, y in enumerate((1.2, 1.5, 1.8)):
        cuerno.append(aro(y, .16 - k * .035, .16 - k * .035, .028, (255, 244, 180), cz=.76 + k * .07, n=13))
    crin = [tubo([(x * .4, 1.0, -.1), (x, 1.15, .1), (x * 1.35, .2, .0), (x * 1.3, -1.2, .1)],
                 [.2, .26, .2, .01], c, aplastar=.55)
            for x, c in ((-1.05, (190, 140, 255)), (-.75, (130, 200, 255)), (.8, (255, 160, 200)))]
    return cuerno + crin + orejas((250, 246, 252), (255, 180, 210), .8)


def dragon():
    verde, claro = (70, 168, 130), (214, 236, 170)
    piezas = []
    for s in (-1, 1):
        piezas += [tubo([(s * .5, .85, -.2), (s * .95, 1.6, -.4), (s * .8, 2.2, -.7)], [.2, .11, .006], ORO),
                   tubo([(s * .95, .1, -.2), (s * 1.6, .35, -.4), (s * 2.0, .9, -.6)], [.3, .2, .01], verde, aplastar=.25),
                   bola(s * .17, -.42, 1.12, .05, NEGRO, 10)]
    for i, (y, z) in enumerate([(1.12, .35), (1.15, -.1), (.95, -.6), (.55, -.95)]):
        piezas.append(tubo([(0, y * .85, z * .85), (0, y * 1.38, z * 1.4)], [.18, .008], (240, 120, 60), aplastar=.4))
    return piezas + [elipsoide((0, -.56, .68), (.52, .36, .46), claro, n=28)]


def cerdito():
    rosa = (255, 168, 184)
    return [elipsoide((0, -.4, .95), (.3, .22, .24), (255, 140, 164), n=24),
            bola(-.1, -.4, 1.19, .06, (150, 60, 90), 10), bola(.1, -.4, 1.19, .06, (150, 60, 90), 10)] + \
        orejas(rosa, (240, 120, 150), .65)


def pingüino():
    negro = (40, 46, 66)
    return [elipsoide((0, .05, -.08), (1.1, 1.16, 1.06), negro,
                      quitar=lambda c: (c[:, 2] > .2) & (np.hypot(c[:, 0], c[:, 1] + .25) < .9)),
            tubo([(.9 * np.sin(a), -.25 + .9 * np.cos(a),
                   1.07 * np.sqrt(max(.02, 1 - (.9 * np.sin(a) / 1.1) ** 2 - ((-.25 + .9 * np.cos(a)) / 1.16) ** 2)))
                  for a in np.linspace(0, 2 * np.pi, 25)], [.07] * 25, negro, pasos=4),
            tubo([(0, -.38, .85), (0, -.45, 1.25), (0, -.5, 1.5)], [.28, .17, .008], (250, 168, 40), aplastar=.5)]


def leon():
    piezas = [bola(1.12 * np.sin(a), 1.12 * np.cos(a) - .05, -.3, .48, (186, 104, 44) if i % 2 else (214, 130, 52), 18)
              for i, a in enumerate(np.linspace(0, 2 * np.pi, 17)[:-1])]
    return piezas


def rayas():
    return [tubo([(x, y, z), (x * .72, y - .03, z + .13)], [.075, .006], (60, 36, 30), aplastar=.4)
            for x, y, z in ((-.95, .05, .42), (.95, .05, .42), (-.95, -.3, .38), (.95, -.3, .38), (-.45, .82, .72),
                            (.45, .82, .72), (0, .9, .72))]


def payaso():
    piezas = [bola(0, -.34, 1.02, .2, ROJO, 24)]
    colores = [(255, 80, 80), (255, 190, 40), (80, 210, 120), (80, 160, 255), (190, 110, 240)]
    for i, a in enumerate(np.linspace(-2.5, 2.5, 13)):
        piezas.append(bola(1.15 * np.sin(a), 1.05 * np.cos(a) + .05, -.05, .43, colores[i % 5], 16))
    return piezas


def zombi():
    piezas = puntas((70, 86, 62), (96, 110, 76))[:6]
    for a, b in (((-.75, -.55, .7), (-.35, -.8, .86)), ((.2, .75, .82), (.7, .55, .72))):
        piezas.append(tubo([a, b], [.022, .022], (40, 30, 40)))
        for t in (.2, .5, .8):
            c = np.array(a) * (1 - t) + np.array(b) * t
            piezas.append(tubo([c + [-.06, -.08, .05], c + [.06, .08, .05]], [.018, .018], (40, 30, 40), pasos=3))
    for s in (-1, 1):
        piezas += [bola(s * 1.05, -.45, 0, .17, PLATA), bola(s * 1.2, -.45, 0, .1, (90, 90, 110), 10)]
    return piezas


def vikingo():
    piezas = [elipsoide((0, .22, -.08), (1.16, 1.08, 1.12), PLATA, quitar=lambda c: c[:, 1] < .5),
              aro(.62, 1.1, 1.07, .12, ORO, cz=-.08)]
    for s in (-1, 1):
        piezas.append(tubo([(s * 1.0, .75, 0), (s * 1.7, 1.0, 0), (s * 1.95, 1.75, 0), (s * 1.75, 2.15, 0)],
                           [.25, .2, .11, .006], (244, 236, 214)))
    barba = (214, 120, 40)
    for x, y, r in ((-.72, -.68, .3), (-.42, -1.0, .38), (0, -1.15, .47), (.42, -1.0, .38), (.72, -.68, .3)):
        piezas.append(elipsoide((x, y, .66), (r, r, r * .75), barba, n=16))
    return piezas + [tubo([(-.5, -.66, .98), (0, -.5, 1.06), (.5, -.66, .98)], [.03, .11, .03], barba)]


def corona_grande():
    piezas = [aro(1.12, .72, .66, .13, ORO, cz=-.1)]
    for a in np.linspace(-2.6, 2.6, 7):
        x, z = .72 * np.sin(a), .66 * np.cos(a) - .1
        piezas += [tubo([(x, 1.15, z), (x * 1.08, 1.68, z)], [.16, .01], ORO, aplastar=.5),
                   bola(x * 1.08, 1.7, z, .075, ROSA, 10)]
    return piezas


def inventora():
    pelo, claro = (222, 84, 120), (244, 120, 150)
    piezas = [casco_pelo(pelo)] + flequillo(pelo, claro)
    for i, (x, y) in enumerate(((1.0, -.35), (1.12, -.8), (1.18, -1.25), (1.2, -1.7), (1.18, -2.12))):
        piezas.append(elipsoide((x, y, .5), (.3 - i * .02, .32 - i * .02, .26), pelo if i % 2 else claro, n=18))
    piezas.append(bola(1.17, -2.45, .52, .13, (80, 200, 190)))
    piezas.append(aro(.7, 1.15, 1.12, .09, (92, 62, 44), cz=-.06))
    for s in (-1, 1):
        piezas += [anillo(s * .34, .82, 1.08, .24, .08, ORO), elipsoide((s * .34, .82, 1.06), (.19, .19, .05),
                                                                        (120, 220, 230), n=18)]
    return piezas


def peto(p):
    c = p["detalle"]
    piezas = [tubo([(0, -2.5, .72), (0, -3.2, .76), (0, -6.0, .7)], [.62, .8, 1.0], c, aplastar=.22, lados=28)]
    for s in (-1, 1):
        piezas += [tubo([(s * .5, -2.55, .85), (s * .85, -1.85, .55), (s * .9, -1.45, .1)], [.11] * 3, c),
                   bola(s * .48, -2.6, .92, .1, ORO, 12)]
    return piezas


def gorra_calle(color, atras=False, ancho=1.0):
    g = -1 if atras else 1
    return [elipsoide((0, .34, -.08), (1.17 * ancho, 1.05 * ancho, 1.13 * ancho), color, quitar=lambda c: c[:, 1] < .42),
            tubo([(0, .82, g * .8), (0, .82, g * 1.25), (0, .76, g * 1.62)], [.62, .55, .3], color, aplastar=.16),
            bola(0, 1.4, -.08, .1, BLANCO, 10)]


def barba_corta(color):
    pts = [(-.95, -.28, .45), (-.72, -.75, .74), (-.36, -.98, .88), (0, -1.02, .93), (.36, -.98, .88),
           (.72, -.75, .74), (.95, -.28, .45)]
    return [tubo(pts, [.05, .14, .19, .21, .19, .14, .05], color, aplastar=.55),
            tubo([(-.4, -.43, 1.02), (0, -.37, 1.08), (.4, -.43, 1.02)], [.03, .085, .03], color, aplastar=.55)]


def bandana(color):
    return [aro(.66, 1.12, 1.1, .13, color, cz=-.04),
            tubo([(.9, .66, -.6), (1.25, .5, -.9), (1.4, .2, -1.0)], [.14, .11, .02], color, aplastar=.4)]


def aretes():
    return [anillo(s * 1.08, -.45, .1, .13, .035, ORO) for s in (-1, 1)]


def cadena_cuello(p):
    return [bola(.9 * np.sin(a), -1.6 - .9 * np.cos(a * .85) ** 3, .6 + .35 * np.cos(a), .09, ORO, 10)
            for a in np.linspace(-1.5, 1.5, 21)] + [bola(0, -2.6, .99, .2, ORO, 16)]


def chaqueta(p):
    c = p["detalle"]
    piezas = [aro(-1.62, .62, .55, .13, c, cz=-.05)]
    for s in (-1, 1):
        piezas.append(tubo([(s * .72, -1.6, .45), (s * .42, -2.6, .82), (s * .3, -4.2, .86), (s * .3, -6, .82)],
                           [.26, .2, .1, .1], c, aplastar=.25))
    return piezas


def gafas_calle():
    piezas = []
    for s in (-1, 1):
        piezas += [elipsoide((s * .34, -.1, 1.09), (.31, .19, .05), (30, 28, 34), n=20),
                   tubo([(s * .62, 0, 1.06), (s * 1.0, .02, .5), (s * 1.08, -.1, -.1)], [.045] * 3, ORO)]
    return piezas + [tubo([(-.1, 0, 1.12), (0, .03, 1.14), (.1, 0, 1.12)], [.03] * 3, ORO)]


PIEL_PALIDA = (255, 232, 220)
PERSONAJES.update({
    "Rapero": P((150, 100, 70), iris=(60, 36, 20), iris2=(130, 86, 50), ropa=(178, 34, 46), detalle=ORO,
                cejas=(30, 22, 20), rubor=None, traje=cadena_cuello,
                extra=lambda: gorra_calle((28, 28, 34), True) + barba_corta((32, 24, 22)) + aretes()),
    "La Jefa": P((206, 152, 114), iris=(70, 44, 24), iris2=(160, 110, 60), ropa=(236, 232, 226),
                 detalle=(30, 30, 38), cejas=(40, 24, 20), traje=chaqueta,
                 extra=lambda: melena((36, 28, 34), (66, 50, 58)) + gafas_calle() + aretes()),
    "Motero": P((232, 182, 148), iris=(50, 90, 120), iris2=(130, 180, 200), ropa=(118, 118, 126),
                detalle=(34, 30, 34), cejas=(92, 60, 36), rubor=None, traje=chaqueta,
                extra=lambda: bandana((180, 30, 40)) + barba_corta((122, 80, 46))),
    "Callejera": P((240, 196, 164), iris=(60, 130, 80), iris2=(150, 210, 130), ropa=(40, 150, 140),
                   detalle=ORO, cejas=(110, 60, 30), traje=cadena_cuello,
                   extra=lambda: melena((150, 82, 40), (188, 112, 58)) + gorra_calle((230, 70, 130), ancho=1.1) + aretes()),
    "Inventora": P((214, 158, 122), iris=(60, 120, 70), iris2=(150, 210, 110), ropa=(236, 176, 56),
                   detalle=(58, 96, 140), cejas=(150, 50, 80), traje=peto, extra=inventora),
    "Idol": P(iris=(30, 110, 200), iris2=(120, 230, 255), ropa=(255, 150, 190), detalle=(255, 232, 90),
              cejas=(40, 100, 150), traje=vestido,
              extra=lambda: coletas((96, 208, 232), (150, 232, 246)) + estrella(.66, .62, 1.04, .17, ROSA)),
    "Princesa": P(PIEL_PALIDA, iris=(60, 120, 220), iris2=(150, 210, 255), ropa=(150, 120, 225), detalle=ORO,
                  traje=vestido, extra=lambda: melena((246, 196, 80), (255, 218, 110)) + corona_grande()),
    "Elfa": P(iris=(40, 130, 80), iris2=(140, 230, 140), ropa=(58, 120, 92), detalle=ORO, traje=kimono, extra=elfa),
    "Samurái": P(iris=(90, 40, 30), iris2=(190, 90, 60), ropa=(52, 66, 116), detalle=(196, 44, 52), traje=kimono,
                 rubor=None, extra=lambda: moño((38, 32, 46), (60, 50, 70))),
    "Caballero": P(iris=(40, 100, 150), iris2=(110, 200, 230), ropa=(96, 104, 128), detalle=(70, 130, 230),
                   traje=armadura, extra=lambda: puntas((238, 208, 110), (255, 228, 140))),
    "Vikingo": P(iris=(40, 100, 160), iris2=(130, 200, 240), ropa=(124, 82, 56), detalle=ORO, traje=armadura,
                 rubor=None, cejas=(150, 80, 30), extra=vikingo),
    "Ejecutivo": P(iris=(70, 50, 40), iris2=(150, 110, 80), ropa=(44, 48, 68), detalle=(190, 40, 56), rubor=None,
                   traje=corbata, extra=lambda: puntas((62, 44, 36), (88, 62, 46))[:7]),
    "Futbolista": P((214, 160, 120), iris=(60, 36, 24), iris2=(140, 90, 50), ropa=(208, 36, 52), detalle=BLANCO,
                    traje=dorsal, cejas=(40, 26, 20), extra=lambda: mohicana((36, 28, 30), (64, 48, 44))),
    "Punk": P(iris=(30, 150, 90), iris2=(130, 255, 160), ropa=(40, 36, 46), detalle=(150, 250, 90),
              extra=lambda: mohicana((236, 40, 140), (255, 90, 180)) + [anillo(-.98, -.42, .05, .17, .035, PLATA)]),
    "Unicornio": P((250, 246, 252), iris=(120, 60, 200), iris2=(255, 140, 210), ropa=(150, 190, 255),
                   hocico=True, extra=lambda: unicornio() + [elipsoide((0, -.56, .68), (.46, .34, .42), (255, 214, 230))]),
    "Dragón": P((70, 168, 130), iris=(200, 120, 0), iris2=(255, 220, 60), ropa=(110, 50, 70), detalle=ORO,
                hocico=True, rubor=None, cejas=(30, 80, 60), extra=dragon),
    "Tigre": P((244, 150, 44), iris=(100, 130, 20), iris2=(220, 240, 70), ropa=(46, 60, 84), hocico=True,
               extra=lambda: animal((244, 150, 44), (255, 244, 228), (210, 90, 100),
                                    redondas((244, 150, 44), (255, 236, 214))) + rayas()),
    "León": P((240, 182, 82), iris=(130, 80, 10), iris2=(240, 180, 40), ropa=(120, 60, 40), hocico=True,
              extra=lambda: leon() + animal((240, 182, 82), (255, 236, 196), (120, 60, 50),
                                            redondas((240, 182, 82), (255, 220, 170)))),
    "Koala": P((162, 168, 182), iris=(50, 40, 40), iris2=(120, 100, 90), ropa=(96, 150, 110), hocico=True,
               extra=lambda: [elipsoide((0, -.38, 1.08), (.17, .24, .12), (54, 50, 62), n=20),
                              elipsoide((0, -.56, .68), (.46, .34, .42), (214, 218, 228), n=24)] +
               [bola(s * 1.05, .72, -.1, .5, (162, 168, 182), 24) for s in (-1, 1)] +
               [bola(s * 1.02, .7, .28, .28, (236, 210, 220), 18) for s in (-1, 1)]),
    "Cerdito": P((255, 180, 192), iris=(70, 40, 60), iris2=(160, 90, 120), ropa=(90, 150, 200), extra=cerdito),
    "Pingüino": P(BLANCO, iris=(30, 60, 110), iris2=(80, 140, 220), ropa=(40, 46, 66), detalle=(250, 168, 40),
                  cejas=None, extra=pingüino),
    "Payaso": P(PIEL_PALIDA, iris=(30, 130, 70), iris2=(120, 230, 130), ropa=(250, 204, 50), detalle=ROJO,
                rubor=(255, 90, 100), traje=dorsal, extra=payaso),
    "Zombi": P((150, 188, 140), iris=(190, 170, 20), iris2=(250, 240, 110), ropa=(92, 84, 70), detalle=(130, 60, 60),
               rubor=(120, 130, 100), cejas=(50, 70, 40), extra=zombi),
})


# ---------- accesorios (cabeza de referencia: ojos en y=.2, frente en y=1.2) ----------
def patillas(color):
    return [tubo([(s * .9, .25, .95), (s * 1.1, .28, .4), (s * 1.12, .15, -.3)], [.045] * 3, color) for s in (-1, 1)]


def gafas_redondas():
    return [anillo(s * .48, .16, 1.0, .36, .045, ORO) for s in (-1, 1)] + patillas(ORO) + [
        tubo([(-.13, .24, 1.0), (0, .3, 1.04), (.13, .24, 1.0)], [.035] * 3, ORO)]


def gafas_corazon():
    piezas = []
    for s in (-1, 1):
        t = np.linspace(0, 2 * np.pi, 25)
        x = s * .5 + .024 * 16 * np.sin(t) ** 3
        y = .18 + .024 * (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        piezas.append(tubo([(a, b, 1.02) for a, b in zip(x, y)], [.07] * 25, (255, 60, 130), pasos=3, lados=8))
    return piezas + patillas((255, 60, 130)) + [tubo([(-.14, .28, 1.0), (.14, .28, 1.0)], [.04] * 2, (255, 60, 130))]


def gafas_pixel():
    piezas = []
    filas = ["XXXXXXXXXXXXXXXX", " XWXXXX  XWXXXX ", " XXWXXX  XXWXXX ", "  XXXX    XXXX  "]
    for j, fila in enumerate(filas):
        for i, c in enumerate(fila):
            if c != " ":
                x, y = (i - 7.5) * .13, .4 - j * .13
                piezas.append(tubo([(x, y + .068, 1.05), (x, y - .068, 1.05)], [.075] * 2,
                                   BLANCO if c == "W" else (20, 18, 26), aplastar=.25, lados=5, pasos=2))
    return piezas


def bigote():
    return [tubo([(0, -.42, 1.05), (s * .3, -.52, 1.05), (s * .62, -.45, .92), (s * .72, -.28, .85)],
                 [.09, .13, .06, .008], (70, 44, 30), aplastar=.55) for s in (-1, 1)]


def nariz_payaso():
    return [bola(0, -.12, 1.12, .24, ROJO, 28), bola(-.09, -.04, 1.34, .05, BLANCO, 8)]


def sombrero_copa():
    negro = (34, 30, 42)
    return [elipsoide((0, 1.2, -.15), (1.4, .1, 1.2), negro, n=28),
            tubo([(0, 1.22, -.15), (0, 2.55, -.15)], [.82, .9], negro, lados=32),
            elipsoide((0, 2.55, -.15), (.9, .08, .9), negro, n=20), aro(1.45, .85, .85, .1, ROJO, cz=-.15)]


def sombrero_vaquero():
    cuero, oscuro = (170, 108, 60), (132, 80, 44)
    piezas = [elipsoide((0, 1.22, 0), (1.55, .09, 1.2), cuero, n=32),
              tubo([(0, 1.25, -.1), (0, 1.85, -.1), (0, 2.1, -.1)], [.86, .7, .3], cuero, aplastar=.85, lados=28),
              aro(1.45, .86, .73, .09, (70, 40, 30), cz=-.1)]
    for s in (-1, 1):  # alas levantadas
        piezas.append(tubo([(s * 1.25, 1.24, .65), (s * 1.62, 1.46, 0), (s * 1.25, 1.24, -.65)],
                           [.03, .16, .03], oscuro))
    return piezas


def halo():
    return [aro(2.0, .75, .5, .09, (255, 232, 110), cz=-.1)]


def auriculares():
    negro, luz = (48, 48, 66), (90, 240, 220)
    piezas = [tubo([(1.18 * np.sin(a), .1 + 1.35 * np.cos(a), 0) for a in np.linspace(-1.5, 1.5, 11)],
                   [.12] * 11, negro)]
    for s in (-1, 1):
        piezas += [elipsoide((s * 1.18, .1, 0), (.24, .48, .42), negro, n=22),
                   elipsoide((s * 1.4, .1, 0), (.06, .24, .22), luz, n=14)]
    return piezas + [tubo([(-1.2, -.2, .2), (-.95, -.62, .85), (-.4, -.68, 1.1)], [.04] * 3, negro),
                     bola(-.36, -.68, 1.12, .11, negro, 12)]


def antifaz():
    negro = (30, 24, 40)
    return [anillo(s * .47, .2, .98, .31, .14, negro) for s in (-1, 1)] + [
        tubo([(-.2, .24, 1.02), (.2, .24, 1.02)], [.11] * 2, negro, aplastar=.4)] + patillas(negro)


def mascarilla():
    tela = (130, 196, 230)
    return [elipsoide((0, -.6, .55), (.74, .52, .52), tela, quitar=lambda c: c[:, 2] < .7)] + [
        tubo([(s * .66, y, .85), (s * 1.08, .05, .0)], [.025] * 2, BLANCO) for s in (-1, 1) for y in (-.35, -.85)]


def lazo():
    c = (240, 44, 100)
    return [elipsoide((s * .42, 1.5, .5), (.42, .27, .16), c, n=20) for s in (-1, 1)] + [bola(0, 1.5, .58, .18, c)]


def gorro_fiesta():
    piezas = [tubo([(0, 1.15, 0), (.12, 1.9, 0), (.3, 2.65, 0)], [.62, .32, .01], (110, 90, 240), lados=28),
              bola(.31, 2.68, 0, .17, (255, 220, 60))]
    return piezas + [aro(1.18, .62, .62, .08, ROSA), aro(1.75, .4, .4, .05, (255, 220, 60), cx=.09)]


def orejas_conejo():
    return [e for s in (-1, 1) for e in (
        tubo([(s * .4, 1.2, 0), (s * .55, 2.0, 0), (s * .85, 2.8, 0)], [.18, .3, .02], (244, 240, 242), aplastar=.4),
        tubo([(s * .43, 1.4, .16), (s * .55, 2.05, .16), (s * .78, 2.55, .08)], [.07, .16, .008], ROSA, aplastar=.3))]


def flores():
    piezas = [aro(1.15, 1.0, .85, .07, (70, 150, 80), cz=-.15)]
    for k, a in enumerate(np.linspace(-2.2, 2.2, 7)):
        x, z = 1.0 * np.sin(a), .85 * np.cos(a) - .15
        color = [(255, 120, 170), (255, 214, 70), (170, 130, 250), BLANCO][k % 4]
        piezas += [bola(x + .15 * np.cos(b), 1.2 + .15 * np.sin(b), z + .08, .11, color, 10)
                   for b in np.linspace(0, 2 * np.pi, 6)[:-1]] + [bola(x, 1.2, z + .14, .09, ORO, 10)]
    return piezas


def cadena_oro():
    return [bola(.92 * np.sin(a), -1.55 - .85 * np.cos(a * .85) ** 3, .55 + .35 * np.cos(a), .085, ORO, 10)
            for a in np.linspace(-1.5, 1.5, 21)] + estrella(0, -2.62, .98, .3, ORO)


ACCESORIOS.update({
    "Gafas redondas": gafas_redondas, "Gafas corazón": gafas_corazon, "Gafas pixel": gafas_pixel,
    "Antifaz": antifaz, "Bigote": bigote, "Nariz de payaso": nariz_payaso, "Mascarilla": mascarilla,
    "Sombrero de copa": sombrero_copa, "Sombrero vaquero": sombrero_vaquero, "Gorro de fiesta": gorro_fiesta,
    "Halo": halo, "Auriculares": auriculares, "Lazo": lazo, "Orejas de conejo": orejas_conejo,
    "Corona de flores": flores, "Cadena de oro": cadena_oro,
})
