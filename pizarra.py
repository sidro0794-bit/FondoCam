"""Pizarra en el aire: dos índices la activan, se pinta con la punta del índice y se borra con la palma."""
import cv2
import numpy as np

COLOR = (255, 120, 40)  # azul neón (BGR)


def _d(a, b):
    return float(np.linalg.norm(a - b))


def _tam(m):
    return max(_d(m[9], m[0]), _d(m[17], m[5]) * 1.5, 1.0)


def solo_indice(m):
    """Índice estirado y los otros tres doblados (el pulgar da igual, pero sin tocar la punta)."""
    estirado = _d(m[8], m[0]) > _d(m[6], m[0]) * 1.15
    doblados = all(_d(m[t], m[0]) < _d(m[t - 2], m[0]) * 1.12 for t in (12, 16, 20))
    return bool(estirado and doblados and _d(m[4], m[8]) > _tam(m) * 0.5)


def palma_borra(m):
    """Mano abierta y con los dedos hacia arriba (una mano apoyada en la mesa no borra)."""
    abiertos = all(_d(m[t], m[0]) > _d(m[t - 2], m[0]) * 1.15 for t in (8, 12, 16, 20))
    return bool(abiertos and m[0][1] - m[12][1] > _tam(m) * 0.8)


class Pizarra:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.activa = False
        self.desde, self.ultima, self.armada = None, 0, True
        self.borde = np.zeros((H, W), np.uint8)  # el trazo se guarda como dos máscaras: borde y centro
        self.centro = np.zeros((H, W), np.uint8)
        self.punta, self.visto = None, 0
        self.goma = None

    @property
    def cargando(self):
        return self.desde is not None

    def actualizar(self, manos, t):
        """Devuelve True mientras la pizarra manda (activa o a punto de activarse)."""
        indices = [m for m in manos if solo_indice(m)]
        # el gesto de activar o cerrar: las manos bien separadas (juntas son el sello ninja)
        if len(indices) == 2 and _d(indices[0][8], indices[1][8]) > (_tam(indices[0]) + _tam(indices[1])):
            if self.desde is None:
                self.desde = t
            self.ultima = t
            if self.armada and t - self.desde >= 0.7:
                self.activa, self.armada = not self.activa, False
            self.punta, self.goma = None, None
            return True
        if t - self.ultima > 0.4:
            self.desde, self.armada = None, True
        if not self.activa:
            self.punta, self.goma = None, None
            return False
        palma = next((m for m in manos if palma_borra(m)), None)
        if palma is not None:
            c = palma[[0, 5, 9, 13, 17]].mean(axis=0)
            self.goma = (int(c[0]), int(c[1])), int(_tam(palma) * 0.85)
            for capa in (self.borde, self.centro):
                cv2.circle(capa, *self.goma, 0, -1)
            self.punta = None
            return True
        self.goma = None
        if len(indices) == 1:
            self._trazar(indices[0][8], t)
        elif t - self.visto > 0.25:  # índice recogido: el siguiente trazo empieza aparte
            self.punta = None
        return True

    def _trazar(self, punta, t):
        nueva = np.array(punta, float)
        if self.punta is not None and t - self.visto < 0.3 and _d(nueva, self.punta) < 500:
            # despacio se quita el temblor; rápido va justo al dedo
            k = min(1.0, 0.45 + _d(nueva, self.punta) / 60)
            nueva = self.punta + k * (nueva - self.punta)
            a, b = (int(self.punta[0]), int(self.punta[1])), (int(nueva[0]), int(nueva[1]))
            cv2.line(self.borde, a, b, 255, 14, cv2.LINE_AA)
            cv2.line(self.centro, a, b, 255, 5, cv2.LINE_AA)
        self.punta, self.visto = nueva, t

    def seguir(self, manos, t):
        """Entre detecciones: continúa el trazo en curso con la mano más cercana."""
        if not self.activa or self.punta is None or self.goma or not manos or t - self.visto > 0.3:
            return
        m = min(manos, key=lambda h: _d(h[8], self.punta))
        if _d(m[8], self.punta) < 500:
            visto = self.visto
            self._trazar(m[8], t)
            self.visto = visto  # solo el detector renueva el permiso para pintar

    def pintar(self, img):
        if not self.activa:
            return
        x, y, w, h = cv2.boundingRect(self.borde)
        if w:  # solo se mezcla la zona dibujada
            zona = img[y:y + h, x:x + w]
            for capa, color in ((self.borde, COLOR), (self.centro, (255, 250, 235))):
                a = capa[y:y + h, x:x + w].astype(np.float32) / 255
                liso = np.empty_like(zona)
                liso[:] = color
                zona[:] = cv2.blendLinear(liso, np.ascontiguousarray(zona), a, 1 - a)
        cv2.putText(img, "PIZARRA", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR, 2, cv2.LINE_AA)
        if self.goma:
            cv2.circle(img, *self.goma, (255, 255, 255), 3, cv2.LINE_AA)
        elif self.punta is not None:
            cv2.circle(img, (int(self.punta[0]), int(self.punta[1])), 11, (255, 255, 255), 2, cv2.LINE_AA)
