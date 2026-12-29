"""Piezas de la interfaz: botones redondeados, tarjetas, interruptores y listas con miniaturas."""
import tkinter as tk

import cv2
import numpy as np

NEGRO, PANEL, TARJETA, ENCIMA = "#12131d", "#1a1c2a", "#272b3f", "#343a55"
FOTO = "#2e3446"  # el mismo fondo que llevan las miniaturas
ACENTO, ACENTO2, TEXTO, GRIS = "#8b5cf6", "#a78bfa", "#f5f4fc", "#a9aec6"
VERDE, AMBAR, ROJO = "#4ade80", "#fbbf24", "#f87171"
ICONOS = "Segoe MDL2 Assets"  # viene con Windows 10 y 11


def bgr(color):
    return tuple(int(color[i:i + 2], 16) for i in (5, 3, 1))


def a_foto(img):
    return tk.PhotoImage(data=cv2.imencode(".ppm", img)[1].tobytes())


def mascara(w, h, r):
    """Rectángulo redondeado con los bordes suaves, 0..1."""
    k = 4
    m = np.zeros((h * k, w * k), np.uint8)
    r = min(r, w // 2, h // 2) * k
    W, H = w * k - 1, h * k - 1
    cv2.rectangle(m, (r, 0), (W - r, H), 255, -1)
    cv2.rectangle(m, (0, r), (W, H - r), 255, -1)
    for x in (r, W - r):
        for y in (r, H - r):
            cv2.circle(m, (x, y), r, 255, -1)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255


_placas = {}


def placa(w, h, r, color, fondo, borde=None, grosor=0, dentro=None):
    """Imagen de una tarjeta redondeada. dentro = miniatura que va centrada arriba."""
    clave = w, h, r, color, fondo, borde
    if dentro is None and clave in _placas:
        return _placas[clave]
    img = np.empty((h, w, 3), np.float32)
    img[:] = bgr(color)
    if dentro is not None:
        alto, ancho = dentro.shape[:2]
        x = (w - ancho) // 2
        img[grosor:grosor + alto, x:x + ancho] = dentro
    if borde:
        m = np.zeros((h, w, 1), np.float32)
        m[grosor:h - grosor, grosor:w - grosor] = mascara(w - 2 * grosor, h - 2 * grosor, r - grosor)
        img = img * m + np.array(bgr(borde), np.float32) * (1 - m)
    m = mascara(w, h, r)
    foto = a_foto((img * m + np.array(bgr(fondo), np.float32) * (1 - m)).round().astype(np.uint8))
    if dentro is None:
        _placas[clave] = foto
    return foto


class Boton(tk.Canvas):
    """Botón redondeado con icono, texto y, si hace falta, una línea de ayuda o una miniatura."""

    def __init__(self, padre, ui, texto, accion, alto=44, icono=None, ayuda=None, color=TARJETA, tinta=TEXTO,
                 tam=14, radio=11, negrita=False, centrado=True, encima=False, foto=None, ancho=10):
        self.ui, px = ui, ui.px
        super().__init__(padre, height=px(alto), width=px(ancho), bg=padre["bg"], highlightthickness=0,
                         cursor="hand2", takefocus=1)
        self.rotulo, self.accion, self.icono, self.ayuda = texto, accion, icono, ayuda
        self.color, self.tinta, self.tam, self.radio = color, tinta, tam, radio
        self.negrita, self.centrado, self.apilado, self.mini = negrita, centrado, encima, foto
        self.activo = self.sobre = self.con_foco = False
        self.bind("<Configure>", lambda ev: self.dibujar())
        self.bind("<Enter>", lambda ev: self.estado(sobre=True))
        self.bind("<Leave>", lambda ev: self.estado(sobre=False))
        self.bind("<Button-1>", lambda ev: self.accion())
        for tecla in ("<Return>", "<space>"):
            self.bind(tecla, lambda ev: self.accion())
        self.bind("<FocusIn>", lambda ev: self.estado(con_foco=True))
        self.bind("<FocusOut>", lambda ev: self.estado(con_foco=False))

    def estado(self, **k):
        if any(getattr(self, n) != v for n, v in k.items()):
            for n, v in k.items():
                setattr(self, n, v)
            self.dibujar()

    def fuente(self, tam, negrita=False):
        return ("Segoe UI", -self.ui.px(tam)) + (("bold",) if negrita else ())

    def dibujar(self):
        w, h, px = self.winfo_width(), self.winfo_height(), self.ui.px
        if w < 8 or h < 8 or (self.mini is not None and w < self.mini.shape[1]):  # aún sin colocar
            return
        self.delete("all")
        encendido = ACENTO2 if self.sobre else ACENTO
        if self.mini is not None:
            color, borde = (ENCIMA if self.sobre and not self.activo else FOTO), ACENTO if self.activo else None
            self._img = placa(w, h, px(self.radio), FOTO, self["bg"], borde or (ENCIMA if self.sobre else None),
                              px(3), self.mini)
        else:
            color = encendido if self.activo else self.color
            if self.sobre and not self.activo:
                color = ACENTO2 if self.color == ACENTO else ENCIMA
            self._img = placa(w, h, px(self.radio), color, self["bg"],
                              ACENTO2 if self.con_foco and not self.activo else None, px(2))
        self.create_image(0, 0, image=self._img, anchor="nw")
        tinta = "white" if self.activo or self.color == ACENTO else self.tinta
        letra = self.fuente(self.tam, self.negrita)
        if self.mini is not None:
            self.create_text(w // 2, h - px(14), text=self.rotulo, font=self.fuente(self.tam, self.activo),
                             fill=tinta, width=w - px(6), justify="center")
        elif self.apilado:  # icono arriba y texto debajo
            self.create_text(w // 2, round(h * .36), text=self.icono, font=(ICONOS, -px(20)), fill=tinta)
            self.create_text(w // 2, round(h * .76), text=self.rotulo, font=letra, fill=tinta)
        elif self.centrado and not self.icono:
            self.create_text(w // 2, h // 2, text=self.rotulo, font=letra, fill=tinta, width=w - px(10),
                             justify="center")
        else:
            x = px(16)
            if self.icono:
                self.create_text(x + px(9), h // 2, text=self.icono, font=(ICONOS, -px(19)),
                                 fill=tinta if self.activo or self.color == ACENTO else ACENTO2)
                x += px(34)
            if self.ayuda:
                self.create_text(x, h // 2 - px(9), text=self.rotulo, font=self.fuente(self.tam, True), fill=tinta,
                                 anchor="w")
                self.create_text(x, h // 2 + px(11), text=self.ayuda, font=self.fuente(12), anchor="w",
                                 fill="#ede9fe" if self.color == ACENTO else GRIS)
            else:
                self.create_text(x, h // 2, text=self.rotulo, font=letra, fill=tinta, anchor="w")


class Desplazable(tk.Frame):
    """Página que se mueve con la rueda, con una barra fina a juego."""

    def __init__(self, padre, ui):
        super().__init__(padre, bg=PANEL)
        self.lienzo = tk.Canvas(self, bg=PANEL, highlightthickness=0)
        self.barra = tk.Canvas(self, bg=PANEL, highlightthickness=0, width=ui.px(6), cursor="hand2")
        self.dentro = tk.Frame(self.lienzo, bg=PANEL)
        hueco = self.lienzo.create_window(0, 0, window=self.dentro, anchor="nw")
        self.lienzo.config(yscrollcommand=self.mover_barra)
        self.lienzo.bind("<Configure>", lambda ev: self.lienzo.itemconfig(hueco, width=ev.width))
        self.dentro.bind("<Configure>",
                         lambda ev: self.lienzo.config(scrollregion=(0, 0, ev.width, ev.height)))
        self.barra.pack(side="right", fill="y")
        self.lienzo.pack(side="left", fill="both", expand=True, padx=(0, ui.px(8)))
        for suceso in ("<Button-1>", "<B1-Motion>"):
            self.barra.bind(suceso, self.arrastrar)

    def mover_barra(self, a, b):
        self.tramo = float(a), float(b)
        w, h = self.barra.winfo_width(), self.barra.winfo_height()
        self.barra.delete("all")
        if self.tramo[1] - self.tramo[0] < .999:
            y1, y2 = self.tramo[0] * h + w / 2, self.tramo[1] * h - w / 2
            self.barra.create_line(w / 2, y1, w / 2, max(y2, y1 + 1), width=w - 1, capstyle="round", fill="#454c6b")

    def arrastrar(self, ev):
        alto = self.tramo[1] - self.tramo[0]
        self.lienzo.yview_moveto(max(0, ev.y / max(self.barra.winfo_height(), 1) - alto / 2))

    def rueda(self, delta):
        if self.dentro.winfo_height() > self.lienzo.winfo_height():
            self.lienzo.yview_scroll(int(-delta / 120) * 3, "units")
