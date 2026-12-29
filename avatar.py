"""Chica anime 3D (diseño propio, generado por código) que sigue tu cara."""
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import moderngl
import numpy as np

import rutas

URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
       "face_landmarker/float16/1/face_landmarker.task")
URL_CUERPO = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
              "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")
MODELO = rutas.dato("cara.task")
MODELO_CUERPO = rutas.dato("cuerpo.task")
MODELO_MANOS = rutas.dato("manos.task")
URL_MANOS = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

PIEL, SOMBRA = (255, 224, 208), (240, 190, 180)
PELO, PELO2 = (246, 150, 196), (255, 184, 218)
SUDADERA, DETALLE = (176, 164, 236), (250, 248, 255)
LAZO, ORO = (92, 70, 150), (255, 214, 90)
NEGRO, BLANCO, IRIS, IRIS2 = (62, 34, 56), (255, 255, 255), (40, 150, 175), (120, 232, 222)
BOCA, LENGUA, RUBOR = (150, 50, 75), (240, 120, 135), (255, 170, 172)

RX, RY, RZ = 1.0, 1.05, 0.95  # cabeza


# ---------- geometría: cada pieza es (vértices, normales, colores) sin índices ----------
@lru_cache(maxsize=None)
def _indices(filas, columnas):
    g = np.arange(filas * columnas).reshape(filas, columnas)
    a, b, c, d = g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]
    return np.stack([a, b, c, a, c, d], axis=2).ravel()


def rejilla(p, n, color, quitar=None):
    """Convierte una rejilla (filas, columnas, 3) en triángulos."""
    i = _indices(p.shape[0], p.shape[1])
    v = p.reshape(-1, 3).take(i, axis=0)
    nn = n.reshape(-1, 3).take(i, axis=0)
    if quitar is not None:
        vale = ~quitar(v.reshape(-1, 3, 3).mean(axis=1))
        v = v.reshape(-1, 3, 3)[vale].reshape(-1, 3)
        nn = nn.reshape(-1, 3, 3)[vale].reshape(-1, 3)
    res = np.empty((len(v), 9), np.float32)
    res[:, :3], res[:, 3:6], res[:, 6:] = v, nn, _color(color)
    return res


@lru_cache(maxsize=None)
def _color(c):
    return np.array(c, np.float32) / 255


def norma(v):
    return v / (np.sqrt((v * v).sum(-1, keepdims=True)) + 1e-9)


@lru_cache(maxsize=None)
def _esfera(n):
    u, t = np.meshgrid(np.linspace(0, 2 * np.pi, n * 2), np.linspace(0, np.pi, n))
    return np.stack([np.sin(t) * np.sin(u), np.cos(t), np.sin(t) * np.cos(u)], -1)


def elipsoide(centro, radios, color, quitar=None, menton=0.0, n=48):
    q = _esfera(n)
    p = q * radios
    nn = norma(q / radios)
    if menton:
        p[..., 0] *= 1 - menton * np.clip(-q[..., 1], 0, 1) ** 2
    return rejilla(p + centro, nn, color, quitar)


@lru_cache(maxsize=None)
def _curva(n, pasos):
    """Matrices que convierten n puntos (y sus radios) en la curva suave."""
    B, R = [], []
    for i in range(n - 1):
        for s in np.linspace(0, 1, pasos, endpoint=(i == n - 2)):
            w = 0.5 * np.array([-s + 2 * s * s - s ** 3, 2 - 5 * s * s + 3 * s ** 3,
                                s + 4 * s * s - 3 * s ** 3, -s * s + s ** 3])
            fila = np.zeros(n + 2)
            fila[i:i + 4] = w
            # los extremos fantasma son el reflejo del vecino
            fila[1] += 2 * fila[0]
            fila[2] -= fila[0]
            fila[n] += 2 * fila[n + 1]
            fila[n - 1] -= fila[n + 1]
            B.append(fila[1:n + 1])
            r = np.zeros(n)
            r[i], r[i + 1] = 1 - s, s
            R.append(r)
    return np.array(B), np.array(R)


@lru_cache(maxsize=None)
def _aro(lados):
    ang = np.linspace(0, 2 * np.pi, lados)[None, :, None]
    return np.cos(ang), np.sin(ang)


def tubo(puntos, radios, color, aplastar=1.0, lados=16, pasos=10):
    """Tubo suave que pasa por los puntos; sirve para mechones, brazos y cuerpo."""
    B, R = _curva(len(puntos), pasos)
    camino = B @ np.asarray(puntos, float)
    r = (R @ np.asarray(radios, float))[:, None, None]
    d = np.empty_like(camino)
    d[1:-1] = camino[2:] - camino[:-2]
    d[0], d[-1] = camino[1] - camino[0], camino[-1] - camino[-2]
    tang = norma(d)
    lado = np.stack([tang[:, 1], -tang[:, 0], tang[:, 2] * 0], axis=1)  # producto con el eje Z
    largo = np.sqrt((lado * lado).sum(1))
    if largo.min() >= .45:
        lado = lado / largo[:, None]
    else:  # algún tramo apunta a la cámara: se hereda la orientación anterior para que no se retuerza
        previo = np.array([1.0, 0, 0])
        for i, t in enumerate(tang):
            v = lado[i] if largo[i] >= .45 else previo - t * np.dot(previo, t)
            v = v / (np.linalg.norm(v) + 1e-9)
            if i and np.dot(v, previo) < 0:
                v = -v
            lado[i] = previo = v
    frente = norma(lado[:, [1, 2, 0]] * tang[:, [2, 0, 1]] - lado[:, [2, 0, 1]] * tang[:, [1, 2, 0]])
    cos, sen = _aro(lados)
    ancho, fondo = lado[:, None, :] * cos, frente[:, None, :] * sen
    p = camino[:, None, :] + r * (ancho + fondo * aplastar)
    return rejilla(p, norma(ancho + fondo / aplastar), color)


@lru_cache(maxsize=None)
def _frontal(forma):
    return np.tile([0, 0, 1.0], (*forma, 1))


@lru_cache(maxsize=None)
def _disco(n):
    r, a = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 2 * np.pi, n))
    return r * np.cos(a), r * np.sin(a)


def calcomania(cx, cy, ancho, alto, color, capa, giro=0.0, recorte=None, n=44, hocico=False):
    """Elipse plana pegada a la superficie de la cara (ojos, boca, rubor...)."""
    u, v = _disco(n)
    x, y = u * ancho, v * alto
    x, y = x * np.cos(giro) - y * np.sin(giro) + cx, x * np.sin(giro) + y * np.cos(giro) + cy
    if recorte:
        y = np.clip(y, *recorte)
    ty = np.clip(y / RY, -1, 1)
    rx = RX * (1 - 0.34 * np.clip(-ty, 0, 1) ** 2)
    z = RZ * np.sqrt(np.clip(1 - (x / rx) ** 2 - ty ** 2, 0.02, 1))
    if hocico:  # la boca va por delante del morro
        (mx, my, mz), (ax, ay, az) = HOCICO
        z = np.maximum(z, mz + az * np.sqrt(np.clip(1 - ((x - mx) / ax) ** 2 - ((y - my) / ay) ** 2, 0, 1)))
    z = z + 0.012 + capa * 0.006
    p = np.stack([x, y, z], -1)
    return rejilla(p, _frontal(x.shape), color)


HOCICO = ((0, -.56, .68), (.46, .34, .42))


def estrella(x, y, z, r, color):
    return [tubo([(x, y, z), (x + r * np.cos(a), y + r * np.sin(a), z + .01)],
                 [r * .36, .004], color, aplastar=.4, lados=10, pasos=4)
            for a in np.pi / 2 + np.arange(5) * 2 * np.pi / 5]


def flequillo(c1, c2):
    piezas = []
    for x, fin, ancho in ((-0.72, 0.22, .25), (-0.42, 0.36, .27), (-0.1, 0.27, .29),
                          (0.22, 0.4, .27), (0.52, 0.3, .27), (0.77, 0.16, .23)):
        piezas.append(tubo([(x * .45, 1.17, .28), (x * .85, .86, .86), (x, .52, 1.0), (x * 1.06 + .07, fin, .97)],
                           [.12, ancho, ancho * .72, .012], c1 if x < 0 else c2, aplastar=.32))
    return piezas


def casco_pelo(color, bajo=-.62):
    ventana = lambda c: (c[:, 2] > 0.2) & (c[:, 1] < 0.62)  # hueco para la cara
    return elipsoide((0, 0.07, -0.06), (1.13, 1.17, 1.09), color,
                     quitar=lambda c: ventana(c) | (c[:, 1] < bajo))


def coletas(c1, c2):
    piezas = [casco_pelo(c1)] + flequillo(c1, c2)
    for s in (-1, 1):
        piezas += [
            tubo([(s * .72, .85, .55), (s * 1.02, .2, .55), (s * .95, -.6, .6), (s * .78, -1.5, .66)],
                 [.2, .2, .15, .012], c1, aplastar=.4),
            tubo([(s * .9, .62, -.3), (s * 1.55, .55, -.35), (s * 1.82, -.45, -.3),
                  (s * 1.55, -1.6, -.3), (s * 1.9, -2.7, -.25)], [.2, .44, .4, .27, .012], c1, aplastar=.62),
            tubo([(s * 1.35, .42, -.1), (s * 1.75, -.35, .0), (s * 1.55, -1.25, .0), (s * 1.3, -1.95, -.05)],
                 [.08, .17, .13, .01], c2, aplastar=.5),
            elipsoide((s * 1.02, .84, -.06), (.27, .15, .14), LAZO, n=16),
            elipsoide((s * 1.19, .56, -.06), (.14, .26, .14), LAZO, n=16),
            elipsoide((s * 1.08, .66, .03), (.13, .13, .13), ORO, n=16),
        ]
    piezas.append(tubo([(0, 1.18, .1), (.08, 1.55, .15), (.38, 1.62, .15), (.55, 1.42, .15)],
                       [.09, .07, .045, .008], c1, aplastar=.5))
    return piezas + estrella(-.62, .68, 1.02, .2, ORO)


def melena(c1, c2):
    piezas = [casco_pelo(c1)] + flequillo(c1, c2)
    piezas.append(tubo([(0, .5, -.6), (0, -.8, -.8), (0, -2.2, -.85), (0, -3.3, -.8)],
                       [1.0, 1.3, 1.25, .2], c1, aplastar=.35, lados=28))
    for s in (-1, 1):
        piezas.append(tubo([(s * .75, .9, .45), (s * 1.05, .1, .5), (s * 1.0, -1.1, .55), (s * 1.12, -2.5, .72)],
                           [.2, .25, .23, .012], c1, aplastar=.45))
    return piezas


def puntas(c1, c2):
    piezas = [casco_pelo(c1, -.1)] + flequillo(c1, c2)
    for i, (x, y, z) in enumerate([(-1.45, .9, .1), (-1.1, 1.55, .2), (-.5, 1.85, .3), (.2, 1.95, .1),
                                   (.85, 1.7, .2), (1.4, 1.15, 0), (1.5, .35, -.3), (-1.5, .2, -.3),
                                   (0, 1.6, -1.0), (-.8, 1.3, -.9), (.8, 1.3, -.9)]):
        piezas.append(tubo([(x * .5, y * .5, z * .5), (x * .82, y * .82, z * .8), (x, y, z)],
                           [.45, .26, .008], c1 if i % 3 else c2, aplastar=.7))
    return piezas


def orejas(color, dentro, alto=1.0):
    piezas = []
    for s in (-1, 1):
        piezas += [
            tubo([(s * .55, .8, 0), (s * .82, 1.25, .02), (s * 1.0, .8 + alto * .95, 0)],
                 [.42, .27, .01], color, aplastar=.45),
            tubo([(s * .62, .95, .17), (s * .83, 1.3, .17), (s * .95, .8 + alto * .72, .1)],
                 [.2, .13, .008], dentro, aplastar=.35)]
    return piezas


def animal(color, claro, nariz, ore):
    piezas = [elipsoide(HOCICO[0], HOCICO[1], claro, n=28),
              elipsoide((0, -.38, 1.1), (.11, .08, .07), nariz, n=14)]
    piezas += ore
    for s in (-1, 1):
        for d in (-.1, .1):
            piezas.append(tubo([(s * .42, -.55 + d * .4, 1.0), (s * 1.3, -.55 + d * 2, .75)],
                               [.012, .006], NEGRO, lados=6, pasos=3))
    return piezas


def rana():
    piezas = []
    for s in (-1, 1):
        piezas += [elipsoide((s * .58, .92, .25), (.42, .42, .42), (112, 190, 82), n=24),
                   elipsoide((s * .58, .95, .6), (.24, .24, .12), BLANCO, n=20),
                   elipsoide((s * .58, .95, .72), (.1, .13, .05), NEGRO, n=14)]
    return piezas


def robot():
    piezas = [tubo([(0, 1.0, 0), (0, 1.65, 0)], [.06, .05], (120, 130, 150)),
              elipsoide((0, 1.72, 0), (.16, .16, .16), (255, 80, 80), n=16)]
    for s in (-1, 1):
        piezas += [elipsoide((s * 1.02, -.1, 0), (.2, .36, .36), (120, 130, 150), n=20),
                   elipsoide((s * 1.2, -.1, 0), (.08, .18, .18), (60, 220, 255), n=14)]
    return piezas


def alien():
    piezas = []
    for s in (-1, 1):
        piezas += [tubo([(s * .35, .95, 0), (s * .6, 1.5, 0), (s * .9, 1.7, 0)], [.07, .045, .04], (128, 214, 120)),
                   elipsoide((s * .93, 1.73, 0), (.15, .15, .15), (190, 120, 255), n=14)]
    return piezas


def noel():
    blanco = (248, 246, 244)
    piezas = [casco_pelo(blanco),
              tubo([(0, .72, .05), (.1, 1.45, 0), (.75, 1.8, -.1), (1.45, 1.25, -.1)],
                   [1.02, .66, .3, .08], (212, 40, 50), aplastar=.85, lados=28),
              elipsoide((1.52, 1.14, -.1), (.22, .22, .22), blanco, n=16),
              tubo([(-1.0, .62, .25), (-.6, .7, .9), (0, .73, 1.02), (.6, .7, .9), (1.0, .62, .25)],
                   [.17, .19, .19, .19, .17], blanco)]
    for x, y, r in ((-.75, -.62, .3), (-.45, -.95, .38), (0, -1.12, .46), (.45, -.95, .38), (.75, -.62, .3)):
        piezas.append(elipsoide((x, y, .66), (r, r, r * .75), blanco, n=16))
    return piezas


def sombrero_mago(color):
    return [elipsoide((0, .72, 0), (1.7, .1, 1.5), color, n=28),
            tubo([(0, .72, 0), (0, 1.6, -.05), (.25, 2.25, -.1), (.8, 2.5, -.1)], [1.05, .6, .28, .01],
                 color, lados=28)] + estrella(-.2, 1.25, .84, .22, ORO)


def cuernos():
    return [tubo([(s * .6, .8, .35), (s * 1.05, 1.35, .3), (s * .95, 1.85, .3)], [.2, .12, .008], (200, 40, 60))
            for s in (-1, 1)]


def escafandra():
    blanco, gris = (238, 240, 246), (150, 158, 176)
    return [elipsoide((0, 0, -.12), (1.45, 1.45, 1.35), blanco,
                      quitar=lambda c: (c[:, 2] > .35) & (np.hypot(c[:, 0], c[:, 1]) < 1.2)),
            tubo([(1.2 * np.sin(a), 1.2 * np.cos(a), .72) for a in np.linspace(0, 2 * np.pi, 17)],
                 [.11] * 17, gris, pasos=5),
            elipsoide((-1.45, 0, -.1), (.2, .4, .4), gris, n=18),
            elipsoide((1.45, 0, -.1), (.2, .4, .4), gris, n=18)]


def cascos_gamer():
    piezas = [tubo([(1.2 * np.sin(a), 1.3 * np.cos(a), .0) for a in np.linspace(-1.5, 1.5, 9)],
                   [.11] * 9, (60, 60, 80))]
    for s in (-1, 1):
        piezas += [elipsoide((s * 1.18, -.1, 0), (.24, .46, .42), (60, 60, 80), n=20),
                   elipsoide((s * 1.38, -.1, 0), (.06, .22, .22), (80, 255, 210), n=14),
                   tubo([(s * .4, 1.3, .1), (s * .66, 1.75, .1), (s * .9, 1.35, .1)], [.14, .1, .14],
                        (80, 255, 210), aplastar=.6)]
    return piezas


def conejo():
    piezas = []
    for s in (-1, 1):
        piezas += [tubo([(s * .4, .8, 0), (s * .55, 1.7, 0), (s * .8, 2.6, -.05)], [.25, .34, .02],
                        (238, 234, 236), aplastar=.45),
                   tubo([(s * .43, 1.1, .17), (s * .55, 1.75, .17), (s * .74, 2.35, .08)], [.09, .18, .008],
                        (255, 170, 190), aplastar=.3)]
    return piezas


def redondas(color, dentro):
    return [e for s in (-1, 1) for e in (elipsoide((s * .82, .88, -.05), (.34, .34, .2), color, n=20),
                                         elipsoide((s * .8, .85, .12), (.18, .18, .1), dentro, n=14))]


def caidas(color):
    return [tubo([(s * .7, .85, 0), (s * 1.3, .55, 0), (s * 1.35, -.45, .15)], [.3, .42, .12], color, aplastar=.4)
            for s in (-1, 1)]


def capucha_ninja():
    negro = (36, 38, 52)
    return [elipsoide((0, .02, -.03), (1.12, 1.18, 1.08), negro,
                      quitar=lambda c: (c[:, 2] > .3) & (c[:, 1] < .42) & (c[:, 1] > -.42)),
            tubo([(1.12 * np.sin(a), .55, 1.06 * np.cos(a) - .03) for a in np.linspace(0, 2 * np.pi, 17)],
                 [.12] * 17, (200, 44, 56), aplastar=.6, pasos=5),
            tubo([(.6, .5, -.9), (1.3, .2, -.9), (1.7, -.6, -.8)], [.13, .11, .02], (200, 44, 56), aplastar=.4)]


def pirata():
    negro = (34, 30, 40)
    return [elipsoide((0, .62, -.1), (1.62, .24, 1.35), negro, n=28),
            elipsoide((0, .98, -.15), (1.1, .62, .95), negro, n=28),
            elipsoide((0, 1.08, .82), (.24, .24, .1), BLANCO, n=16),
            calcomania(.42, -.1, .24, .2, negro, 9),
            tubo([(.42, .06, 1.0), (-.2, .45, 1.05), (-.95, .55, .55)], [.035] * 3, negro)]


def P(nombre_piel=PIEL, traje=None, ojos="anime", iris=IRIS, iris2=IRIS2, ropa=SUDADERA, detalle=DETALLE,
      cejas=(120, 70, 100), rubor=RUBOR, hocico=False, parche=None, extra=lambda: []):
    return dict(piel=nombre_piel, ojos=ojos, iris=iris, iris2=iris2, ropa=ropa, detalle=detalle,
                cejas=cejas, rubor=rubor, hocico=hocico, parche=parche, extra=extra, traje=traje)


PERSONAJES = {
    "Chica coletas": P(extra=lambda: coletas(PELO, PELO2)),
    "Chica gamer": P(iris=(130, 80, 200), iris2=(210, 170, 255), ropa=(52, 54, 72), detalle=(80, 255, 210),
                     cejas=(50, 40, 60), extra=lambda: melena((48, 40, 64), (78, 66, 100)) + cascos_gamer()),
    "Chico anime": P(iris=(180, 90, 30), iris2=(255, 190, 80), ropa=(204, 56, 66), cejas=(30, 50, 110),
                     rubor=(246, 204, 190), extra=lambda: puntas((52, 92, 190), (90, 140, 230))),
    "Gato": P((242, 160, 72), ropa=(70, 130, 180), iris=(90, 150, 40), iris2=(200, 240, 90), hocico=True,
              extra=lambda: animal((242, 160, 72), (255, 238, 216), (230, 100, 120),
                                   orejas((242, 160, 72), (255, 180, 190), .9))),
    "Zorro": P((230, 108, 46), ropa=(60, 100, 76), iris=(150, 90, 20), iris2=(255, 200, 60), hocico=True,
               extra=lambda: animal((230, 108, 46), (255, 244, 232), NEGRO,
                                    orejas((230, 108, 46), (70, 40, 40), 1.25))),
    "Panda": P((246, 244, 240), ropa=(210, 70, 80), iris=(60, 40, 40), iris2=(130, 100, 90), hocico=True,
               extra=lambda: animal((246, 244, 240), BLANCO, NEGRO,
                                    [elipsoide((s * .85, .95, -.1), (.4, .4, .22), (40, 36, 44), n=20)
                                     for s in (-1, 1)]), parche=(40, 36, 44)),
    "Rana": P((126, 204, 92), ojos="ninguno", ropa=(240, 196, 60), cejas=(70, 130, 50), extra=rana),
    "Robot": P((176, 188, 206), ojos="led", ropa=(92, 106, 140), cejas=None, rubor=None, extra=robot),
    "Alien": P((146, 226, 134), ojos="alien", ropa=(84, 60, 130), cejas=None, rubor=(110, 200, 130), extra=alien),
    "Papá Noel": P(iris=(40, 90, 170), iris2=(120, 190, 255), ropa=(196, 36, 46), cejas=(235, 235, 235), extra=noel),
    "Maga": P(iris=(170, 110, 20), iris2=(255, 215, 90), ropa=(70, 56, 130), detalle=ORO,
              extra=lambda: melena((226, 226, 244), (250, 250, 255)) + sombrero_mago((70, 56, 130))),
    "Diablillo": P((244, 188, 188), iris=(180, 20, 40), iris2=(255, 130, 90), ropa=(44, 32, 44),
                   detalle=(200, 40, 60), extra=lambda: puntas((120, 24, 50), (176, 40, 70)) + cuernos()),
    "Conejo": P((238, 234, 236), ropa=(236, 130, 160), iris=(170, 40, 80), iris2=(255, 140, 170), hocico=True,
                extra=lambda: animal((238, 234, 236), BLANCO, (240, 120, 150), conejo())),
    "Oso": P((150, 98, 62), ropa=(80, 120, 90), iris=(70, 40, 20), iris2=(160, 100, 50), hocico=True,
             extra=lambda: animal((150, 98, 62), (226, 190, 150), NEGRO, redondas((150, 98, 62), (226, 190, 150)))),
    "Perro": P((226, 176, 112), ropa=(90, 100, 170), iris=(90, 55, 25), iris2=(190, 130, 60), hocico=True,
               extra=lambda: animal((226, 176, 112), (250, 232, 208), NEGRO, caidas((140, 92, 56)))),
    "Ninja": P(iris=(50, 60, 90), iris2=(120, 150, 200), ropa=(36, 38, 52), detalle=(200, 44, 56),
               rubor=None, extra=capucha_ninja),
    "Vampiro": P((226, 222, 232), iris=(190, 20, 30), iris2=(255, 110, 90), ropa=(40, 24, 40),
                 detalle=(160, 20, 40), rubor=None, extra=lambda: puntas((34, 30, 46), (62, 52, 80))),
    "Pirata": P(iris=(60, 110, 140), iris2=(140, 200, 220), ropa=(120, 40, 46), detalle=ORO,
                extra=lambda: melena((110, 66, 40), (138, 86, 52)) + pirata()),
    "Astronauta": P(iris=(40, 110, 90), iris2=(110, 220, 180), ropa=(232, 234, 242), detalle=(90, 130, 220),
                    extra=lambda: puntas((150, 96, 56), (190, 130, 76))[:7] + escafandra()),
}


def al_frente(datos, z):
    """La cara está pensada para una cabeza redonda: se aplana sobre la superficie del objeto."""
    x, y = datos[:, 0], datos[:, 1]
    ty = np.clip(y / RY, -1, 1)
    rx = RX * (1 - 0.34 * np.clip(-ty, 0, 1) ** 2)
    base = RZ * np.sqrt(np.clip(1 - (x / rx) ** 2 - ty ** 2, 0.02, 1))
    res = datos.copy()
    if callable(z):  # la superficie no es plana
        z = z(x, y)
    res[:, 2] = z + (datos[:, 2] - base)
    res[:, 3:6] = (0, 0, 1)
    return res


def cabeza(p):
    if p.get("forma"):  # no es una persona: fruta, objeto, icono...
        return np.vstack(p["forma"]())
    base = [elipsoide((0, 0, 0), (RX, RY, RZ), p["piel"], menton=0.34)]
    return np.vstack(base + p["extra"]())


def cuerpo(p):
    if p.get("forma"):
        return np.zeros((3, 9), np.float32)
    ropa, detalle = p["ropa"], p["detalle"]
    piezas = [
        tubo([(0, -.7, -.12), (0, -1.55, -.15)], [.3, .33], p["piel"]),
        tubo([(0, -1.28, -.2), (0, -1.62, -.2), (0, -2.15, -.22), (0, -3.4, -.25), (0, -7.5, -.25)],
             [.36, 1.02, 1.48, 1.62, 1.85], ropa, aplastar=.55, lados=40),
        elipsoide((0, -1.55, -.62), (1.05, .5, .45), ropa, n=20),
        tubo([(-.55, -1.28, .02), (-.34, -1.62, .42), (0, -1.78, .56), (.34, -1.62, .42), (.55, -1.28, .02)],
             [.1, .14, .15, .14, .1], detalle, aplastar=.6),
        elipsoide((0, -1.95, .64), (.14, .13, .11), ORO, n=16),
    ]
    for s in (-1, 1):
        piezas.append(tubo([(s * .22, -1.82, .6), (s * .27, -2.5, .68), (s * .25, -3.05, .72)],
                           [.035, .035, .055], detalle))
    if p["traje"]:
        piezas += p["traje"](p)
    return np.vstack(piezas)


REPOSO = [np.array([s * 1.2, -2.05, -.2]) for s in (-1, 1)]
REPOSO = [(h, h + [s * .75, -1.9, .2], h + [s * .85, -4.4, .4]) for h, s in zip(REPOSO, (-1, 1))]


def palma(m, color):
    """Superficie que rellena la palma, por delante y por detrás."""
    borde = [m[k] for k in (0, 1, 2, 5, 9, 13, 17)]
    centro = np.mean(borde, axis=0)
    piezas = []
    for dz in (.13, -.13):
        g = np.array([[centro + [0, 0, dz]] * (len(borde) + 1), [b + np.array([0, 0, dz]) for b in borde + borde[:1]]])
        piezas.append(rejilla(g, np.tile([0, 0, 1.0 if dz > 0 else -1.0], (*g.shape[:2], 1)), color))
    return piezas


def mano_real(p, m):
    """Mano con tus dedos: m son 21 puntos en coordenadas del personaje."""
    piel = p["piel"]
    piezas = palma(m, piel)
    piezas.append(tubo([m[0], m[1], m[2], m[5], m[9], m[13], m[17], m[0]], [.21] * 8, piel, lados=10, pasos=2))
    for a in (1, 5, 9, 13, 17):
        g = (.2, .17, .148, .122) if a == 1 else (.158, .14, .126, .11)
        if a == 17:
            g = tuple(x * .88 for x in g)
        piezas.append(tubo([m[a], m[a + 1], m[a + 2], m[a + 3]], g, piel, lados=10, pasos=3))
        piezas.append(elipsoide(m[a + 3], (g[3],) * 3, piel, n=6))
    return piezas


def agarre(tipo, m, boca):
    """Dónde va lo que se fuma: (punto de sujeción, dirección hacia la boquilla)."""
    punto = (m[6] + m[10]) / 2 if tipo in ("Cigarro", "Liado") else (m[5] + m[9] + m[2]) / 3
    punto = punto + [0, 0, .3]
    hacia = np.array(boca) - punto
    cerca = np.clip((2.0 - np.linalg.norm(hacia)) / 1.0, 0, 1)
    reposo = np.array([-.55 if punto[0] > 0 else .55, .8, .15])
    return punto, norma(norma(hacia) * cerca + norma(reposo) * (1 - cerca))


def punta_humo(tipo, m, boca):
    punto, d = agarre(tipo, m, boca)
    return punto - d * (.72 if tipo in ("Cigarro", "Liado") else 1.0) * 1.25


def fumar(tipo, m, boca, calada=False):
    punto, d = agarre(tipo, m, boca)
    lado = norma(np.cross(d, [0, 0, 1.0]))
    d, lado = d * 1.25, lado * 1.25  # a escala de las manos
    if tipo == "Liado":  # de liar: más fino, algo torcido, con boquilla de cartón y la punta retorcida
        boq, fin = punto + d * .52, punto - d * .72
        papel, arruga, carton = (242, 232, 206), (206, 192, 160), (188, 150, 100)
        medio = punto - d * .1 + lado * .03
        filtro = boq - d * .24
        return [tubo([fin + d * .1, medio, filtro], [.094, .078, .062], papel, lados=14),
                tubo([filtro, boq], [.064, .062], carton, lados=14, pasos=3),
                tubo([filtro - d * .01, filtro + d * .03], [.067, .067], arruga, lados=14, pasos=3),
                tubo([fin + d * .1, fin, fin - d * .1 + lado * .05], [.088, .05, .012], arruga, lados=10),
                tubo([medio - lado * .06 + [0, 0, .07], medio + d * .2 + [0, 0, .08]], [.014, .014], arruga,
                     lados=6, pasos=3),
                elipsoide(fin + d * .07, (.1 if calada else .072,) * 3, (255, 170, 50) if calada else (220, 80, 30),
                          n=12),
                elipsoide(boq, (.06,) * 3, (150, 116, 76), n=10)]
    if tipo == "Cigarro":
        boq, fin = punto + d * .52, punto - d * .72

        def t(a, b, r, color):
            return tubo([a, b], [r, r], color, lados=14, pasos=3)

        filtro = boq - d * .36
        return [t(fin + d * .16, filtro, .092, (250, 248, 240)),
                t(filtro, boq, .096, (224, 148, 82)),
                t(filtro + d * .02, filtro + d * .07, .1, ORO),
                t(fin + d * .03, fin + d * .16, .088, (150, 146, 142)),
                elipsoide(fin, (.11 if calada else .085,) * 3, (255, 190, 60) if calada else (240, 80, 30), n=12),
                elipsoide(boq, (.093,) * 3, (232, 170, 110), n=12)]
    boq, base = punto + d * .62, punto - d * .95
    cuerpo_v, metal, luz = (44, 48, 72), (176, 184, 204), (90, 245, 255) if calada else (40, 110, 140)
    return [tubo([base, punto + d * .12], [.25, .25], cuerpo_v, aplastar=.75, lados=20, pasos=3),
            elipsoide(base, (.25, .25, .19), metal, n=16),
            tubo([punto + d * .12, punto + d * .2], [.27, .27], metal, aplastar=.75, lados=20, pasos=3),
            tubo([punto + d * .2, punto + d * .42], [.2, .2], (130, 210, 235), aplastar=.8, lados=18, pasos=3),
            tubo([punto + d * .42, punto + d * .48], [.22, .22], metal, aplastar=.8, lados=18, pasos=3),
            tubo([punto + d * .48, boq], [.11, .085], (26, 26, 34), lados=14, pasos=3),
            elipsoide(punto - d * .18 + [0, 0, .2], (.1, .1, .05), luz, n=14),
            tubo([base + d * .22 + [0, 0, .2], base + d * .5 + [0, 0, .2]], [.035, .035], luz, lados=8, pasos=3),
            tubo([punto - d * .5 + lado * .24, punto - d * .3 + lado * .24], [.05, .05], metal, lados=8, pasos=3)]


def brazos(p, puntos, manos=(None, None), humo=(None, None), boca=(0, -.66, 1.0), calada=False, solo_manos=None):
    """puntos = ((hombro, codo, muñeca) izquierda en pantalla, ... derecha)."""
    piezas = []
    for (hombro, codo, mano), real, tipo in zip(puntos, manos, humo):
        if real is not None:
            mano = real[0]
        d = norma(mano - codo)
        lado = norma(np.cross(d, [0, 0, 1.0]))
        piezas += [tubo([hombro, (hombro + codo) / 2, codo, (codo + mano) / 2, mano],
                        [.45, .4, .36, .33, .3], p["ropa"], aplastar=.8),
                   tubo([mano - d * .1, mano + d * .08], [.33, .31], p["detalle"], pasos=3)]
        if real is not None:
            (piezas if solo_manos is None else solo_manos).extend(
                mano_real(p, real) + (fumar(tipo, real, boca, calada) if tipo else []))
            continue
        piezas += [elipsoide(mano + d * .3, (.3, .3, .2), p["piel"], n=16)]
        for k in (-1.5, -.5, .5, 1.5):  # dedos
            a = mano + d * .42 + lado * k * .13
            piezas.append(tubo([a, a + d * (.42 - abs(k) * .05) + lado * k * .04], [.085, .06],
                               p["piel"], lados=8, pasos=4))
        a = mano + d * .15 + lado * (.22 if mano[0] > 0 else -.22)
        piezas.append(tubo([a, a + d * .28 + lado * (.22 if mano[0] > 0 else -.22)], [.1, .065],
                           p["piel"], lados=8, pasos=4))
    return np.vstack(piezas)


# grietas de los ojos rojos: caminos quebrados desde el borde del ojo hacia el iris (1 = borde del ojo)
VENAS = (((.97, -.12), (.80, -.20), (.69, -.10), (.53, -.21), (.42, -.15)), ((.80, -.20), (.70, -.35), (.56, -.36)),
         ((.88, -.45), (.72, -.52), (.60, -.47), (.44, -.60)), ((.72, -.52), (.62, -.68)),
         ((-.97, -.15), (-.82, -.08), (-.70, -.21), (-.55, -.12), (-.42, -.20)), ((-.70, -.21), (-.62, -.37), (-.50, -.36)),
         ((-.86, -.48), (-.70, -.44), (-.58, -.58), (-.42, -.54)), ((-.58, -.58), (-.50, -.74)),
         ((.22, -.96), (.17, -.80), (.27, -.68)), ((-.16, -.97), (-.21, -.82), (-.11, -.70)))


def ojo_cansado(p, s, x, y, abierto):
    """Ojo medio cerrado: el párpado tapa la mitad de arriba y lo blanco va enrojecido y con venas."""
    w, h = .28, .29 * abierto
    tapa = y + h * .1  # hasta aquí baja el párpado
    corte, r = (y - h, tapa), .105
    ix, iy = x - s * .01, y - .045 * abierto
    piezas = [calcomania(x, y, w + .02, h + .02, NEGRO, 0),
              calcomania(x, y, w, h, p["parpado"], 1),
              calcomania(x, y, w, h, (255, 214, 206), 2, recorte=corte),
              calcomania(x, y - h * .1, w * .8, h * .72, (255, 240, 234), 3, recorte=corte)]
    for camino in VENAS:
        for k, (a, b) in enumerate(zip(camino, camino[1:])):
            ax, ay, bx, by = x + s * a[0] * w, y + a[1] * h, x + s * b[0] * w, y + b[1] * h
            piezas.append(calcomania((ax + bx) / 2, (ay + by) / 2, np.hypot(bx - ax, by - ay) / 2 + .006,
                                     max(.0105 - .0018 * k, .005), (214, 26, 34), 4, n=12,
                                     giro=np.arctan2(by - ay, bx - ax), recorte=corte))
    return piezas + [
        calcomania(ix, iy, r + .016, r + .016, NEGRO, 5, recorte=corte),
        calcomania(ix, iy, r, r, p["iris"], 6, recorte=corte),
        calcomania(ix, iy - .035, r * .74, r * .58, p["iris2"], 7, recorte=corte),
        calcomania(ix, iy, .05, .055, NEGRO, 8, recorte=corte),
        calcomania(ix - .04, iy + .025 * abierto, .023, .023 * abierto, BLANCO, 9, recorte=corte),
        calcomania(x, tapa, w * 1.03, .024, NEGRO, 10),  # borde del párpado
        calcomania(x, y + h * .62, w * .66, .009, p["cejas"], 10),  # pliegue
        calcomania(x, y - h - .05, w * .62, .011, (186, 132, 116), 1)]  # ojera


def rasgos(p, ojo_izq, ojo_der, boca, sonrisa, cejas, beso, lengua=0):
    """Ojos, boca y cejas: se rehacen en cada imagen. 0 = abierto en los ojos."""
    piezas, tipo = [], p["ojos"]
    if tipo == "sin":  # sin cara: un triángulo vacío
        return np.zeros((3, 9), np.float32)
    if tipo == "led":  # visor
        piezas.append(calcomania(0, -.1, .82, .36, (30, 34, 52), -1))
    if p["parche"]:
        piezas += [calcomania(s * .44, -.13, .34, .4, p["parche"], -1, giro=s * .5) for s in (-1, 1)]
    for s, cierre in ((-1, ojo_der), (1, ojo_izq)):
        x, y, abierto = s * .42, -.12, 1 - min(max((cierre - .15) / .45, 0), 1)
        if tipo == "led":
            piezas.append(calcomania(x, y + .02, .17, .02 + .17 * abierto, (80, 235, 255), 2))
        elif tipo == "alien":
            piezas += [calcomania(x, y, .28, .02 + .34 * abierto, NEGRO, 2, giro=s * .5)]
            if abierto > .4:
                piezas.append(calcomania(x - .07, y + .13, .06, .09, BLANCO, 3))
        elif tipo == "cansado" and abierto > .15:
            piezas += ojo_cansado(p, s, x, y, abierto)
        elif tipo == "anime" and abierto > .15:
            h = .25 * abierto
            corte = (y - h, y + h)
            piezas += [
                calcomania(x, y, .235, h, BLANCO, 1),
                calcomania(x - s * .015, y - .01, .172, .238, NEGRO, 2, recorte=corte),
                calcomania(x - s * .015, y - .01, .152, .218, p["iris"], 3, recorte=corte),
                calcomania(x - s * .015, y - .09, .115, .12, p["iris2"], 4, recorte=corte),
                calcomania(x - s * .015, y, .07, .1, NEGRO, 5, recorte=corte),
                calcomania(x - .07, y + h * .42, .055, .06 * abierto, BLANCO, 6),
                calcomania(x + .06, y - h * .45, .028, .028 * abierto, BLANCO, 6),
                calcomania(x + s * .01, y + h, .275, .042, NEGRO, 7, giro=-s * .09),
                calcomania(x + s * .26, y + h - .035, .09, .028, NEGRO, 7, giro=-s * .65),
                calcomania(x + s * .29, y + h + .015, .08, .016, NEGRO, 7, giro=s * .45),
            ]
        elif tipo in ("anime", "cansado"):  # ojo cerrado: arco alegre
            piezas += [calcomania(x - .11, y - .03, .15, .033, NEGRO, 6, giro=.3),
                       calcomania(x + .11, y - .03, .15, .033, NEGRO, 6, giro=-.3)]
        if p["cejas"]:
            piezas.append(calcomania(x, .27 + cejas * .1, .17, .025, p["cejas"], 8, giro=-s * .1))
        if p["rubor"]:
            piezas.append(calcomania(s * .62, -.45, .15, .07, p["rubor"], 1))
    m = p["hocico"]
    if not m:
        piezas.append(calcomania(0, -.42, .022, .018, NEGRO, 2))
    y0 = -.66
    ab = min(max((boca - .04) * 2.0, 0), 1)
    redonda = min(max((beso - .3) * 2, 0), 1)
    ancho = (.14 + .1 * min(sonrisa, 1)) * (1 - .55 * redonda)

    def c(cx, cy, a, h, color, capa, **k):
        return calcomania(cx, cy, a, h, color, capa, hocico=m, **k)

    if ab > .08 or redonda > .2:
        h = .05 + .17 * max(ab, redonda * .4)
        cy = y0 - h * .35
        techo = y0 + .03 if redonda < .3 else 2
        piezas += [c(0, cy, ancho + .028, h + .028, NEGRO, 2, recorte=(-2, techo + .022)),
                   c(0, cy, ancho, h, BOCA, 3, recorte=(-2, techo)),
                   c(0, cy - h * .6, ancho * .62, h * .42, LENGUA, 4)]
        if redonda < .3 and ab > .2:
            piezas.append(c(0, techo, ancho * .72, .045, BLANCO, 5, recorte=(-2, techo)))
    else:
        g = .2 + sonrisa * .5
        piezas += [c(-ancho * .46, y0 + .005, ancho * .56, .027, NEGRO, 2, giro=-g),
                   c(ancho * .46, y0 + .005, ancho * .56, .027, NEGRO, 2, giro=g),
                   c(0, y0 - .045, ancho * .3, .014, LENGUA, 2)]
    if lengua > .5:  # lengua fuera, por delante de la boca
        piezas += [c(0, y0 - .14, .115, .155, NEGRO, 6, recorte=(-2, y0 - .02)),
                   c(0, y0 - .14, .095, .135, LENGUA, 7, recorte=(-2, y0 - .02)),
                   c(0, y0 - .12, .012, .075, (200, 85, 110), 8, recorte=(-2, y0 - .02))]
    return np.vstack(piezas)


# ---------- accesorios que se ponen sobre tu cara real ----------
def gafas():
    piezas = [tubo([(-.14, .22, 1.0), (0, .3, 1.05), (.14, .22, 1.0)], [.05] * 3, NEGRO)]
    for s in (-1, 1):
        piezas += [elipsoide((s * .5, .18, .95), (.38, .27, .06), (28, 30, 46), n=24),
                   tubo([(s * .85, .28, .95), (s * 1.08, .3, .4), (s * 1.12, .2, -.3)], [.055] * 3, NEGRO),
                   elipsoide((s * .5 - .12, .28, 1.02), (.09, .05, .02), BLANCO, n=12)]
    return piezas


def corona():
    piezas = [tubo([(.95 * np.sin(a), 1.4, .8 * np.cos(a) - .2) for a in np.linspace(0, 2 * np.pi, 13)],
                   [.14] * 13, ORO, pasos=5)]
    for a in np.linspace(-2.4, 2.4, 7):
        x, z = .95 * np.sin(a), .8 * np.cos(a) - .2
        piezas += [tubo([(x, 1.42, z), (x * 1.05, 2.05, z)], [.2, .01], ORO, aplastar=.5),
                   elipsoide((x * 1.05, 2.08, z), (.08, .08, .08), (230, 60, 90), n=10)]
    return piezas


def gorro_navidad():
    return [tubo([(0, 1.25, -.2), (.1, 1.9, -.2), (.8, 2.2, -.2), (1.5, 1.6, -.1)], [1.05, .66, .3, .08],
                 (212, 40, 50), aplastar=.85, lados=28),
            tubo([(1.08 * np.sin(a), 1.25, .95 * np.cos(a) - .2) for a in np.linspace(0, 2 * np.pi, 13)],
                 [.2] * 13, BLANCO, pasos=5),
            elipsoide((1.58, 1.48, -.1), (.24, .24, .24), BLANCO, n=16)]


ACCESORIOS = {
    "Ninguno": None,
    "Gorro de Navidad": gorro_navidad,
    "Gafas de sol": gafas,
    "Corona": corona,
    "Orejas de gato": lambda: [elipsoide((0, -9, 0), (.01, .01, .01), NEGRO, n=4)] + [
        tubo([(s * .5, 1.2, 0), (s * .75, 1.65, 0), (s * .95, 2.15, 0)], [.42, .25, .01], (50, 44, 58), aplastar=.4)
        for s in (-1, 1)] + [
        tubo([(s * .58, 1.35, .18), (s * .76, 1.68, .15), (s * .9, 1.98, .08)], [.19, .12, .008],
             (255, 160, 190), aplastar=.3) for s in (-1, 1)],
    "Cuernos": lambda: [tubo([(s * .6, 1.25, .3), (s * 1.05, 1.75, .3), (s * .95, 2.3, .3)], [.2, .12, .008],
                             (200, 40, 60)) for s in (-1, 1)],
}


VS = """#version 330
uniform mat3 rot; uniform vec3 pivote; uniform vec2 pos; uniform float escala; uniform vec2 pantalla;
uniform float borde;
in vec3 p; in vec3 n; in vec3 c; out vec3 vn; out vec3 vc;
void main(){
  vec3 q = rot*(p + n*borde - pivote) + pivote;
  vec2 px = pos + vec2(q.x, -q.y)*escala;
  gl_Position = vec4(px.x/pantalla.x*2.0-1.0, px.y/pantalla.y*2.0-1.0, -q.z/12.0, 1.0);
  vn = rot*n; vc = c;
}"""
FS = """#version 330
uniform float borde; uniform float plano; uniform int estilo;
in vec3 vn; in vec3 vc; out vec4 color;
void main(){
  if(borde > 0.0){
    color = estilo == 3 ? vec4(0.3, 1.0, 0.95, 1.0) : vec4(vc*(estilo == 1 || estilo == 7 ? 0.62 : estilo == 4 || estilo == 6 ? 0.05 : estilo == 5 ? 0.5 : 0.38), 1.0);
    return; }
  vec3 n = normalize(vn); if(n.z < 0.0) n = -n;
  vec3 l = normalize(vec3(-0.35, 0.55, 0.75));
  float luz = dot(n, l);
  float espejo = max(dot(n, normalize(l + vec3(0.0, 0.0, 1.0))), 0.0);
  float canto = pow(1.0 - n.z, 3.0);
  vec3 r;
  if(estilo == 1){        // plastilina: luz suave y brillo ancho
    r = vc*(0.52 + 0.55*max(luz*0.6 + 0.4, 0.0)) + pow(espejo, 24.0)*0.22 + canto*vec3(0.25, 0.22, 0.3);
    if(plano > 0.5) r = vc;
  } else if(estilo == 2){ // metal: reflejos duros de cielo y suelo
    float cielo = smoothstep(-0.25, 0.35, n.y + 0.12*sin(n.x*7.0));
    r = vc*mix(0.28, 0.95, cielo) + pow(espejo, 60.0)*0.9 + canto*0.55;
    if(plano > 0.5) r = vc;
  } else if(estilo == 3){ // holograma
    float raya = 0.75 + 0.25*step(2.0, mod(gl_FragCoord.y, 5.0));
    float g = dot(vc, vec3(0.3, 0.6, 0.1));
    r = vec3(0.1, 0.85, 0.9)*(0.12 + g*0.45 + pow(1.0 - n.z, 1.6)*0.9)*raya;
    if(plano > 0.5) r = vec3(0.55, 1.0, 1.0)*(1.0 - g*0.75);
  } else if(estilo == 4){ // urbano: cartel de sombras duras
    float t = luz > 0.62 ? 1.12 : (luz > 0.22 ? 0.9 : 0.55);
    vec3 v = mix(vec3(dot(vc, vec3(0.3, 0.6, 0.1))), vc, 1.25);
    r = v*t*(t < 0.6 ? vec3(0.92, 0.86, 1.05) : vec3(1.04, 1.0, 0.94)) + step(0.55, 1.0 - n.z)*vec3(0.25, 0.14, 0.05);
    if(plano > 0.5) r = vc*0.95;
  } else if(estilo == 5){ // ghibli: acuarela cálida
    float t = smoothstep(0.18, 0.5, luz);
    vec3 v = mix(vec3(dot(vc, vec3(0.3, 0.6, 0.1))), vc, 0.82);
    r = mix(v*vec3(0.76, 0.72, 0.8), v*vec3(1.03, 1.0, 0.92) + 0.04, t) + canto*vec3(0.16, 0.13, 0.06);
    if(plano > 0.5) r = vc*vec3(1.0, 0.98, 0.94);
  } else if(estilo == 6){ // cartoon: color plano y vivo
    r = clamp(mix(vec3(dot(vc, vec3(0.3, 0.6, 0.1))), vc, 1.35), 0.0, 1.0);
    if(luz < 0.05 && plano < 0.5) r *= 0.82;
  } else if(estilo == 7){ // overwatch: 3D estilizado con tres luces
    float media = clamp(luz*0.55 + 0.45, 0.0, 1.0);
    vec3 v = mix(vec3(dot(vc, vec3(0.3, 0.6, 0.1))), vc, 1.18);
    vec3 sombra = v*vec3(0.5, 0.44, 0.62);
    r = mix(sombra, v*vec3(1.08, 1.02, 0.95), smoothstep(0.1, 0.95, media));
    r += v*vec3(0.3, 0.12, 0.08)*smoothstep(0.35, 0.0, abs(luz - 0.15));  // piel translúcida
    r += pow(espejo, 40.0)*0.3 + canto*vec3(0.35, 0.6, 0.85)*smoothstep(-0.4, 0.5, n.x);  // contraluz frío
    r *= 0.86 + 0.14*smoothstep(-0.8, 0.6, n.y);
    if(plano > 0.5) r = vc*1.02;
  } else {                // anime
    float tono = mix(0.8, 1.02, smoothstep(0.30, 0.38, luz));
    float brillo = smoothstep(0.93, 0.97, luz)*0.08 + canto*0.12;
    r = mix(vc*tono + brillo, vc, plano);
  }
  color = vec4(r, 1.0);
}"""


def giro(x, y, z):
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    X = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Z @ Y @ X


# cómo se ajusta cada accesorio sobre un personaje: (escala, desplazamiento)
ENCAJE = {n: (1.0, (0, -.3, .16)) for n in ("Gafas de sol", "Gafas redondas", "Gafas corazón", "Gafas pixel",
                                            "Antifaz")}
ENCAJE.update({"Bigote": (1.0, (0, -.08, .08)), "Nariz de payaso": (1.0, (0, -.24, .06)),
               "Mascarilla": (1.08, (0, -.08, .1)), "Cadena de oro": (1.0, (0, 0, .05)),
               "Auriculares": (1.1, (0, -.08, 0))})


class Dibujante:
    def __init__(self, W, H, **contexto):
        self.W, self.H = W, H
        self.ctx = moderngl.create_standalone_context(require=330, **contexto)
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.msaa = self.ctx.framebuffer(self.ctx.renderbuffer((W, H), 4, samples=4),
                                         self.ctx.depth_renderbuffer((W, H), samples=4))
        self.fbo = self.ctx.simple_framebuffer((W, H), 4)
        self.estilo, self.montado = 0, None
        self.nombre, self.cab, self.cue, self.acc, self.caras = None, None, None, {}, {}

    def elegir(self, nombre):
        if nombre != self.nombre or PERSONAJES[nombre] is not self.montado:  # también si se ha editado
            self.montado, self.caras = PERSONAJES[nombre], {}
            for v in (self.cab, self.cue):
                if v:
                    self._soltar(v)
            self.nombre, p = nombre, PERSONAJES[nombre]
            self.cab, self.cue = self._vao(cabeza(p)), self._vao(cuerpo(p))

    def _soltar(self, v):
        v[0].release()
        v[1].release()

    def _vao(self, datos):
        buf = self.ctx.buffer(datos.tobytes())
        return self.ctx.vertex_array(self.prog, [(buf, "3f 3f 3f", "p", "n", "c")]), buf

    def _pieza(self, vao, rot, borde=0.0, plano=0.0):
        self.prog["rot"].write(rot.T.astype("f4").tobytes())
        self.prog["plano"].value = plano
        if borde:  # contorno: caras traseras un poco infladas
            self.ctx.enable(moderngl.CULL_FACE)
            self.ctx.cull_face = "back"
            self.prog["borde"].value = borde
            vao[0].render()
            self.ctx.disable(moderngl.CULL_FACE)
        self.prog["borde"].value = 0.0
        vao[0].render()

    def _cara(self, p, cara):
        ojo_i, ojo_d, boca, sonrisa, cejas, beso, lengua = cara
        clave = (self.nombre, round(ojo_i * 10), round(ojo_d * 10), round(boca * 25), round(sonrisa * 5),
                 round(cejas * 5), round(beso * 5), lengua > .5)
        v = self.caras.pop(clave, None)
        if v is None:
            datos = rasgos(p, clave[1] / 10, clave[2] / 10, clave[3] / 25, clave[4] / 5, clave[5] / 5,
                           clave[6] / 5, float(clave[7]))
            if p.get("forma"):
                datos = al_frente(datos, p["z"])
            v = self._vao(datos)
        self.caras[clave] = v  # las usadas hace más tiempo quedan al principio
        if len(self.caras) > 300:
            self._soltar(self.caras.pop(next(iter(self.caras))))
        return v

    def _empezar(self, pos, escala):
        self.msaa.use()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.clear(0, 0, 0, 0, depth=1.0)
        self.prog["pos"].value = (float(pos[0]), float(pos[1]))
        self.prog["escala"].value = float(escala)
        self.prog["pantalla"].value = (self.W, self.H)
        self.prog["estilo"].value = self.estilo

    def _leer(self):
        self.ctx.copy_framebuffer(self.fbo, self.msaa)
        img = np.frombuffer(self.fbo.read(components=4), np.uint8).reshape(self.H, self.W, 4)
        a = img[..., 3].astype(np.float32) / 255
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR), a

    def dibujar(self, pos, escala, angulos, cara, puntos=None, manos=(None, None), humo=(None, None),
                accesorio=None, calada=False):
        """pos = centro de la cara en píxeles. Devuelve (imagen BGR, transparencia 0..1)."""
        if self.nombre is None:
            self.elegir("Chica coletas")
        p = PERSONAJES[self.nombre]
        self._empezar(pos, escala)
        x, y, z = angulos
        self.prog["pivote"].value = (0.0, -1.4, -0.1)
        self._pieza(self.cue, giro(0, y * .25, z * .25), borde=.03)
        self.prog["pivote"].value = (0.0, 0.0, 0.0)
        dedos = []
        v = self._vao(brazos(p, puntos or REPOSO, manos, humo, calada=calada, solo_manos=dedos))
        if not p.get("forma"):  # los objetos no tienen brazos: solo las manos
            self._pieza(v, np.eye(3), borde=.026)
        self._soltar(v)
        if dedos:
            v = self._vao(np.vstack(dedos))
            self._pieza(v, np.eye(3), borde=.04)
            self._soltar(v)
        self.prog["pivote"].value = (0.0, -0.8, -0.1)
        rot = giro(x, y, z)
        self._pieza(self.cab, rot, borde=.022)
        self._pieza(self._cara(p, cara), rot, plano=1.0)
        if accesorio and ACCESORIOS.get(accesorio):
            self._pieza(self._malla(accesorio, en_personaje=True), rot, borde=.02)
        return self._leer()

    def _malla(self, nombre, en_personaje=False):
        clave = nombre, en_personaje
        if clave not in self.acc:
            datos = np.vstack(ACCESORIOS[nombre]())
            if en_personaje:  # los ojos y la boca del personaje están más abajo que los tuyos
                escala, mover = ENCAJE.get(nombre, (1.08, (0, .2, .02)))
                datos[:, :3] = datos[:, :3] * escala + np.array(mover, np.float32)
            self.acc[clave] = self._vao(datos)
        return self.acc[clave]

    def accesorio(self, nombre, pos, ancho_cara, angulos):
        self._empezar(pos, ancho_cara * .5)
        self.prog["pivote"].value = (0.0, 0.0, 0.0)
        self._pieza(self._malla(nombre), giro(*angulos), borde=.03)
        return self._leer()

    def cerrar(self):
        self.ctx.release()


def lengua_fuera(frame, p, boca_abierta):
    """El rastreador no ve la lengua: se mira si bajo el labio hay un tono más rojo que la piel."""
    if boca_abierta < .1:
        return 0.0
    r = max(3, int(np.linalg.norm(p[454] - p[234]) * .03))

    def rojo(i):
        x, y = int(p[i][0]), int(p[i][1])
        zona = frame[max(0, y - r):y + r, max(0, x - r):x + r]
        return float(cv2.cvtColor(zona, cv2.COLOR_BGR2YCrCb)[..., 1].mean()) if zona.size else 0.0

    piel = (rojo(50) + rojo(280)) / 2  # mejillas
    return float(rojo(18) - piel > 9)


TAM_MANO = 1.05  # largo de la palma del personaje (la cara mide unas 2 unidades)


def tam_mano(m):
    return max(np.linalg.norm(m[9] - m[0]), np.linalg.norm(m[17] - m[5]) * 1.5, 1.0)


class Seguidor:
    """Lee tu cara y la convierte en posición, giro y gestos del personaje."""

    def __init__(self, W, H):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        rutas.descargar(URL, MODELO)
        self.mp = mp
        with open(MODELO, "rb") as f:  # en memoria: admite rutas con tildes
            datos = f.read()
        self.det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=datos), num_faces=1,
            running_mode=vision.RunningMode.VIDEO, output_face_blendshapes=True, output_facial_transformation_matrixes=True))
        self.W, self.H = W, H
        # x, y, escala, giro x/y/z, ojo izq, ojo der, boca, sonrisa, cejas
        self.estado = np.array([W / 2, H * .42, H * .15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], float)
        self.boca = (W / 2, H * .6)
        self.hay_cara = False
        rutas.descargar(URL_CUERPO, MODELO_CUERPO)
        with open(MODELO_CUERPO, "rb") as f:
            datos = f.read()
        self.cuerpo = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=datos), num_poses=1,
            running_mode=vision.RunningMode.VIDEO))
        self.hilo, self.tarea, self.pose = ThreadPoolExecutor(1), None, None
        self.brazo = [np.array(b) for b in REPOSO]
        rutas.descargar(URL_MANOS, MODELO_MANOS)
        with open(MODELO_MANOS, "rb") as f:
            datos = f.read()
        self.det_manos = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=datos), num_hands=2,
            running_mode=vision.RunningMode.VIDEO))
        self.hilo2, self.tarea2, self.res_manos = ThreadPoolExecutor(1), None, None
        self.manos_px, self.visto = [None, None], [0, 0]
        self.ms, self.turno = 1, 0
        self.hilo_cara, self.tarea_cara = ThreadPoolExecutor(1), None
        self.manos_activas = True

    def leer(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imagen = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        chica = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA))
        self.ms = max(self.ms + 1, int(time.monotonic() * 1000))
        self.turno += 1
        # el cuerpo se calcula en paralelo y solo una de cada tres imágenes
        if self.manos_activas and (self.tarea is None or (self.tarea.done() and self.turno % 3 == 0)):
            if self.tarea is not None:
                self.pose = self.tarea.result()
            self.tarea = self.hilo.submit(self.cuerpo.detect_for_video, chica, self.ms)
        hay_manos = any(m is not None for m in self.manos_px)
        if not self.manos_activas:
            self.manos_px, self.pose = [None, None], None
        elif self.tarea2 is None or (self.tarea2.done() and (hay_manos or self.turno % 3 == 1)):
            if self.tarea2 is not None:
                self.res_manos = self.tarea2.result()
                self._ordenar_manos()
            self.tarea2 = self.hilo2.submit(self.det_manos.detect_for_video, chica, self.ms)
        # la cara se calcula mientras se dibuja la imagen anterior
        r = self.tarea_cara.result() if self.tarea_cara else self.det.detect_for_video(imagen, self.ms - 1)
        self.tarea_cara = self.hilo_cara.submit(self.det.detect_for_video, imagen, self.ms)
        self.hay_cara = bool(r.face_landmarks)
        if r.face_landmarks:  # si no te ve, el personaje se queda como estaba
            p = np.array([(q.x * self.W, q.y * self.H, q.z * self.W) for q in r.face_landmarks[0]])
            ancho = np.linalg.norm(p[454] - p[234])
            centro = (p[234] + p[454] + p[10] + p[152]) / 4
            R = r.facial_transformation_matrixes[0][:3, :3]
            R = R / np.linalg.norm(R, axis=0)
            x = np.arctan2(R[2, 1], R[2, 2])
            y = -np.arcsin(np.clip(R[2, 0], -1, 1))
            z = np.arctan2(R[1, 0], R[0, 0])
            g = {c.category_name: c.score for c in r.face_blendshapes[0]}
            nuevo = np.array([
                centro[0], centro[1], ancho * .7, x, y, z,
                g.get("eyeBlinkLeft", 0), g.get("eyeBlinkRight", 0), g.get("jawOpen", 0),
                (g.get("mouthSmileLeft", 0) + g.get("mouthSmileRight", 0)) / 2,
                g.get("browInnerUp", 0),
                max(g.get("mouthPucker", 0), g.get("mouthFunnel", 0)),
                lengua_fuera(frame, p, g.get("jawOpen", 0))])
            self.boca = tuple((p[13] + p[14])[:2] / 2)
            suave = np.array([.6, .6, .3, .55, .55, .55, .85, .85, .8, .4, .4, .6, .6])
            self.estado += suave * (nuevo - self.estado)
        e = self.estado
        return (e[0], e[1]), e[2], (e[3], e[4], e[5]), tuple(e[6:])

    def _ordenar_manos(self):
        """Reparte las manos en izquierda y derecha de la pantalla y las suaviza."""
        nuevas = [np.array([(q.x * self.W, q.y * self.H, q.z * self.W) for q in m])
                  for m in self.res_manos.hand_landmarks]
        sitio = [None, None]
        nuevas.sort(key=lambda m: m[0, 0])
        if len(nuevas) == 2:
            sitio = nuevas
        elif nuevas:
            m = nuevas[0]
            antes = [(np.linalg.norm(a[0, :2] - m[0, :2]), i) for i, a in enumerate(self.manos_px) if a is not None]
            lado = min(antes)[1] if antes and min(antes)[0] < self.W * .2 else int(m[0, 0] > self.estado[0])
            sitio[lado] = m
        for i, m in enumerate(sitio):
            if m is not None:
                v = self.manos_px[i]
                self.manos_px[i] = m if v is None else v + .7 * (m - v)
                self.visto[i] = 0
            else:  # aguanta un instante para que no parpadee
                self.visto[i] += 1
                if self.visto[i] > 4:
                    self.manos_px[i] = None

    def manos_modelo(self):
        """Tus manos colocadas respecto a la boca del personaje, nunca pequeñas."""
        res = []
        for m in self.manos_px:
            if m is None:
                res.append(None)
                continue
            q = (m - [*self.boca, m[0, 2]]) / self.estado[2]
            q = q * [1, -1, -1] + [0, -.66, 1.35]
            largo = tam_mano(m) / self.estado[2]
            res.append(q[9] + (q - q[9]) * (np.clip(largo, TAM_MANO, 1.8) / largo))
        return res

    def brazos(self, manos=(None, None)):
        """Traslada tus codos y muñecas al personaje; si no se ven, descansan."""
        puntos = self.pose.pose_landmarks[0] if self.pose and self.pose.pose_landmarks else None
        escala = self.estado[2]
        # en pantalla, tu brazo derecho queda a la izquierda
        for i, ids in enumerate(((12, 14, 16), (11, 13, 15))):
            meta = np.array(REPOSO[i])
            if puntos:
                h, c, m = (puntos[k] for k in ids)
                if m.visibility > .5 and m.y < 1.05:
                    px = lambda q: np.array([q.x * self.W, -q.y * self.H, 0]) / escala
                    meta[1] = meta[0] + px(c) - px(h) + [0, 0, .6]
                    meta[2] = meta[1] + px(m) - px(c) + [0, 0, .5]
            if manos[i] is not None:
                meta[2] = manos[i][0]
                if not (puntos and puntos[ids[1]].visibility > .5):
                    meta[1] = (meta[0] + meta[2]) / 2 + [(-.7, .7)[i], -.9, 0]
            self.brazo[i] += (1 if manos[i] is not None else .55) * (meta - self.brazo[i])
        return [tuple(b) for b in self.brazo]

    def cerrar(self):
        self.hilo_cara.shutdown()
        self.hilo.shutdown()
        self.hilo2.shutdown()
        self.det_manos.close()
        self.cuerpo.close()
        self.det.close()


import modelos  # noqa: E402,F401  (añade más personajes y accesorios)
import objetos  # noqa: E402,F401  (personajes que no son personas)
