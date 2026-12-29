"""Reconoce gestos a partir de los 21 puntos de cada mano."""
from collections import deque

import numpy as np

PUNTAS = [8, 12, 16, 20]


def dedos(m):
    """Qué dedos están estirados: [pulgar, índice, corazón, anular, meñique]."""
    d = lambda a, b: np.linalg.norm(m[a][:2] - m[b][:2])
    return [d(4, 17) > d(3, 17) * 1.12] + [d(t, 0) > d(t - 2, 0) * 1.18 for t in PUNTAS]


def vaivenes(valores, minimo):
    """Cuántas veces cambia de sentido un movimiento, ignorando el temblor."""
    cambios, sentido, ancla = 0, 0, valores[0]
    for v in valores[1:]:
        if abs(v - ancla) > minimo:
            nuevo = 1 if v > ancla else -1
            cambios += sentido != 0 and nuevo != sentido
            sentido, ancla = nuevo, v
        elif (v - ancla) * sentido > 0:
            ancla = v
    return cambios


class Gestos:
    def __init__(self):
        self.rastro = [deque(), deque()]
        self.en_boca = [None, None]  # desde cuándo está cada mano en la boca
        self.exhala_hasta = 0
        self.fumo = [0, 0]  # hasta cuándo sigue el cigarro en la mano

    def actualizar(self, manos, boca, ancho_cara, t):
        """manos = [izquierda, derecha] en píxeles (o None). Devuelve qué hace cada una."""
        res = [None, None]
        cabeza = np.array(boca) - (0, ancho_cara * .45)
        for i, m in enumerate(manos):
            h = self.rastro[i]
            if m is None:
                h.clear()
                self._soltar(i, t)
                self.fumo[i] = 0
                continue
            h.append((t, *m[PUNTAS, :2].mean(axis=0)))
            while t - h[0][0] > 1.2:
                h.popleft()
            x, y = [p[1] for p in h], [p[2] for p in h]
            lejos = np.linalg.norm(m[PUNTAS + [4], :2] - cabeza, axis=1).min()
            en_boca = np.linalg.norm(m[[4, 6, 8, 10, 12], :2] - boca, axis=1).min() < ancho_cara * .33
            temblor = ancho_cara * .035
            d = dedos(m)

            if lejos < ancho_cara * .85 and max(vaivenes(x, temblor), vaivenes(y, temblor)) >= 3:
                res[i], self.en_boca[i] = "rascar", None
            elif en_boca:
                if self.en_boca[i] is None:
                    self.en_boca[i] = t
                if t - self.en_boca[i] > .35:
                    res[i] = "calada"
                    self.fumo[i] = t + 8
            else:
                self._soltar(i, t)
                if lejos > ancho_cara and sum(d[1:]) >= 3 and vaivenes(x, ancho_cara * .1) >= 2:
                    res[i] = "saludar"
                elif d[0] and not any(d[1:]) and m[4][1] < m[0][1] - ancho_cara * .25:
                    res[i] = "pulgar"
                elif d[1] and d[2] and not d[3] and not d[4] and m[8][1] < m[0][1]:
                    res[i] = "victoria"
        return res

    def _soltar(self, i, t):
        """Al apartar la mano de la boca después de una calada, se echa el humo."""
        if self.en_boca[i] is not None and .35 < t - self.en_boca[i] < 6:
            self.exhala_hasta = t + 1.8
        self.en_boca[i] = None
