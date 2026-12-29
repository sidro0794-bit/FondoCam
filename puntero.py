"""Sigue la punta del índice en cada fotograma (flujo óptico), entre una detección y otra.
Así el puntero va donde está el dedo aunque el detector llegue tarde o pierda la mano al moverla rápido."""
import cv2
import numpy as np

AGUANTA = 0.35  # segundos que se sigue una mano que el detector ha dejado de ver
ANCHO, ALTO = 640, 360
FLUJO = dict(winSize=(31, 31), maxLevel=4,
             criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))


def gris(frame):
    return cv2.cvtColor(cv2.resize(frame, (ANCHO, ALTO), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def mover(mano, antes, ahora, escala, pista=None):
    """La mano (21 puntos) llevada de la imagen `antes` a `ahora` según se ha movido el índice.
    None si no se puede saber."""
    puntos = (mano[[8, 7, 6]] * escala).astype(np.float32).reshape(-1, 1, 2)
    if pista is None:
        nuevos, bien, _ = cv2.calcOpticalFlowPyrLK(antes, ahora, puntos, None, **FLUJO)
    else:  # empieza a buscar donde iba a estar según la velocidad que llevaba
        inicio = puntos + (pista * escala).astype(np.float32)
        nuevos, bien, _ = cv2.calcOpticalFlowPyrLK(antes, ahora, puntos, inicio,
                                                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **FLUJO)
    vuelta, bien2, _ = cv2.calcOpticalFlowPyrLK(ahora, antes, nuevos, None, **FLUJO)
    # solo valen los puntos que, seguidos hacia atrás, vuelven a su sitio
    fiables = (bien.ravel() == 1) & (bien2.ravel() == 1) & (np.linalg.norm(vuelta - puntos, axis=2).ravel() < 2.5)
    if not fiables.any():
        return None
    salto = (nuevos - puntos).reshape(-1, 2)
    paso = salto[0] if fiables[0] else np.median(salto[fiables], axis=0)  # manda la punta
    return mano + paso / escala


class Puntero:
    def __init__(self, W, H):
        self.escala = np.array((ANCHO / W, ALTO / H), np.float32)  # de la imagen completa a la pequeña
        self.limpiar()

    def limpiar(self):
        self.gris, self.manos = None, []  # manos: [puntos ahora, última vez detectada, último salto]

    def avanzar(self, frame, t):
        """Llamar con cada fotograma. Devuelve las manos colocadas donde están ahora."""
        nuevo = gris(frame)
        if self.gris is not None:
            quedan = []
            for mano, visto, salto in self.manos:
                movida = mover(mano, self.gris, nuevo, self.escala)
                if movida is None and np.linalg.norm(salto) > 20:  # iba rápida: segundo intento
                    movida = mover(mano, self.gris, nuevo, self.escala, salto)
                if movida is None:
                    movida, salto = mano, salto * 0
                else:
                    salto = movida[8] - mano[8]
                if t - visto <= AGUANTA:
                    quedan.append([movida, visto, salto])
            self.manos = quedan
        self.gris = nuevo
        return [h[0] for h in self.manos]

    def detectado(self, manos, en, t):
        """manos: lo que ha visto el detector en la imagen gris `en` (quizá de hace un rato)."""
        ahora = []
        for m in manos:
            if en is not None and self.gris is not None and en is not self.gris:
                movida = mover(m, en, self.gris, self.escala)
                m = m if movida is None else movida
            viejo = next((h for h in self.manos if np.linalg.norm(m[0] - h[0][0]) <= 320), None)
            ahora.append([m, t, viejo[2] if viejo else np.zeros(2)])
        # las que el detector no ha visto esta vez se siguen un poco más
        for m, visto, salto in self.manos:
            if t - visto <= AGUANTA and len(ahora) < 2 and all(np.linalg.norm(m[0] - h[0][0]) > 320 for h in ahora):
                ahora.append([m, visto, salto])
        self.manos = ahora
        return [h[0] for h in self.manos]
