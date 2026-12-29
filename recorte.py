"""Recorte con Robust Video Matting, más una foto del sitio vacío para silla y humo."""

import cv2
import numpy as np
import onnxruntime as ort

import rutas

URL = "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx"
MODELO = rutas.dato("rvm.onnx")


TAM = (448, 256)  # tamaño al que se recorta: cuanto menor, más fluido


class Recortador:
    def __init__(self):
        rutas.descargar(URL, MODELO)
        op = ort.SessionOptions()
        op.log_severity_level = 3
        op.enable_mem_pattern = False  # lo exige DirectML
        usar = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider")
                if p in ort.get_available_providers()]
        self.s = ort.InferenceSession(MODELO, op, providers=usar)
        self.memoria = [np.zeros((1, 1, 1, 1), np.float32)] * 4
        self.vacio = None
        self.ultima = None  # (fotograma, silueta) de la última vez

    def guardar_vacio(self, frame):
        self.vacio = cv2.GaussianBlur(cv2.resize(frame, TAM, interpolation=cv2.INTER_AREA), (5, 5), 0)

    def alfa(self, frame, humo=False, usar_foto=True):
        chico = cv2.resize(frame, TAM, interpolation=cv2.INTER_AREA)
        src = cv2.cvtColor(chico, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
        entrada = {"src": src, "downsample_ratio": np.array([0.5], np.float32)}
        entrada.update(zip(("r1i", "r2i", "r3i", "r4i"), self.memoria))
        _, pha, *self.memoria = self.s.run(None, entrada)
        a = pha[0, 0]
        if usar_foto and self.vacio is not None:
            a = self.con_foto(a, cv2.GaussianBlur(chico, (5, 5), 0), humo)
        a = cv2.resize(a, (frame.shape[1], frame.shape[0]))
        self.ultima = (frame, a)
        return a

    def con_foto(self, a, ahora, humo):
        # Silla: fuera lo que está igual que en la foto vacía
        dif = cv2.absdiff(ahora, self.vacio).max(axis=2)
        solido = ((a > 0.5) & (dif > 14)).astype(np.uint8)
        solido = cv2.morphologyEx(solido, cv2.MORPH_OPEN, redondo(3))
        solido = cv2.morphologyEx(solido, cv2.MORPH_CLOSE, redondo(9))
        # los huecos rodeados de cuerpo se rellenan y las manchas sueltas se quitan
        formas, _ = cv2.findContours(solido, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lleno = np.zeros_like(solido)
        cv2.drawContours(lleno, [c for c in formas if cv2.contourArea(c) > 600], -1, 1, -1)
        limite = cv2.GaussianBlur(cv2.dilate(lleno, redondo(3)).astype(np.float32), (5, 5), 0)
        res = a * limite
        if humo:  # más claro que la foto vacía y cerca de ti
            claro = (cv2.cvtColor(ahora, cv2.COLOR_BGR2GRAY).astype(np.float32)
                     - cv2.cvtColor(self.vacio, cv2.COLOR_BGR2GRAY))
            cerca = cv2.GaussianBlur(cv2.dilate(lleno, redondo(21)).astype(np.float32), (31, 31), 0)
            res = np.maximum(res, np.clip((claro - 14) / 60, 0, 0.7).astype(np.float32) * cerca)
        return res


def redondo(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def componer(frame, fondo, alfa):
    return cv2.blendLinear(frame, fondo, alfa, 1 - alfa)


def esquina(frame, fondo, alfa, escala=0.42):
    """Modo stream: tú en pequeño abajo a la izquierda, sobre el fondo completo."""
    alto, ancho = frame.shape[:2]
    w, h = round(ancho * escala), round(alto * escala)
    chico = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    a = cv2.resize(alfa, (w, h), interpolation=cv2.INTER_AREA)
    salida = fondo.copy()
    zona = salida[alto - h:alto, 0:w]
    zona[:] = componer(chico, np.ascontiguousarray(zona), a)
    return salida
