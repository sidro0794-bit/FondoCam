"""Editor de modelos 3D: un "mini Blender" para montar personajes con formas, y abrir o pegar JSON."""
import json
import os
import threading
import tkinter as tk
from tkinter import colorchooser, filedialog

import cv2
import numpy as np
import rutas

import avatar
import creador

AQUI = rutas.DATOS
CARPETA = os.path.join(AQUI, "mis_avatares", "editor")
FORMAS = ("esfera", "cubo", "cilindro", "cono", "toro", "capsula", "tubo", "casco")
NOMBRES = []  # modelos guardados
PIVOTE = np.array((0.0, -0.8, -0.1))


# ---------- formas ----------
def _malla_forma(forma):
    """Puntos y normales de una forma de radio 1, en rejilla."""
    u, t = np.meshgrid(np.linspace(0, 2 * np.pi, 49), np.linspace(0, np.pi, 33))
    s, c, su, cu = np.sin(t), np.cos(t), np.sin(u), np.cos(u)
    esfera = np.stack([s * su, c, s * cu], -1)
    if forma == "esfera":
        return esfera, esfera
    if forma == "cubo":  # cubo de cantos redondeados
        p = np.sign(esfera) * np.abs(esfera) ** .18
        return p, avatar.norma(np.sign(p) * np.abs(p) ** 9)
    if forma == "capsula":
        p = esfera * .6
        p[..., 1] += np.where(c >= 0, .8, -.8)
        return p, esfera
    if forma in ("cilindro", "cono"):
        y = np.sign(c) * np.abs(c) ** .15
        r = s ** .15
        nr, ny = s ** 7, np.sign(c) * np.abs(c) ** 7
        if forma == "cono":
            r = r * np.clip((1 - y) / 2, .02, 1)
            nr, ny = nr * .9, ny + .45 * nr
        return np.stack([r * su, y, r * cu], -1), avatar.norma(np.stack([nr * su, ny, nr * cu], -1))
    v = np.pi / 2 - 2 * t  # toro
    p = np.stack([(.75 + .25 * np.cos(v)) * su, .25 * np.sin(v), (.75 + .25 * np.cos(v)) * cu], -1)
    return p, np.stack([np.cos(v) * su, np.sin(v), np.cos(v) * cu], -1)


def malla(pieza):
    escala = np.array(pieza["escala"], float)
    rot = avatar.giro(*np.radians(pieza["rot"]))
    color = tuple(pieza["color"])
    if pieza["forma"] in ("tubo", "casco"):  # ya vienen en triángulos: solo se colocan
        if pieza["forma"] == "tubo":
            v = avatar.tubo(pieza["puntos"], pieza["radios"], color).copy()
        else:  # casco de pelo, con el hueco de la cara
            v = avatar.casco_pelo(color).copy()
        v[:, :3] = (v[:, :3] * escala) @ rot.T + pieza["pos"]
        v[:, 3:6] = avatar.norma(v[:, 3:6] / escala) @ rot.T
    else:
        p, n = _malla_forma(pieza["forma"])
        v = avatar.rejilla((p * escala) @ rot.T + pieza["pos"], avatar.norma(n / escala) @ rot.T, color)
    if pieza["espejo"]:
        otra = v.reshape(-1, 3, 9)[:, ::-1].reshape(-1, 9).copy()  # al reflejar se invierte cada triángulo
        otra[:, [0, 3]] *= -1
        v = np.vstack([v, otra])
    return v


def centro_y_radio(p):
    """Dónde está una pieza y cuánto ocupa, para elegirla con el ratón."""
    centro, radio = np.array(p["pos"], float), max(p["escala"])
    if p["forma"] == "tubo":
        puntos = np.array(p["puntos"], float) * p["escala"]
        centro = centro + avatar.giro(*np.radians(p["rot"])) @ puntos.mean(0)
        radio = float(np.linalg.norm(puntos - puntos.mean(0), axis=1).max()) * .6 + max(p["radios"])
    return centro, radio


# ---------- modelo en JSON ----------
def _terna(v, defecto, menor, mayor, tipo=float):
    try:
        if len(v) != 3:
            return list(defecto)
        return [tipo(min(mayor, max(menor, float(x)))) for x in v]
    except (TypeError, ValueError):
        return list(defecto)


def limpiar(datos):
    """Comprueba un JSON de modelo y completa lo que falte."""
    if isinstance(datos, list):
        datos = {"piezas": datos}
    if not isinstance(datos, dict) or not isinstance(datos.get("piezas", []), list):
        raise ValueError('El JSON tiene que ser un objeto con una lista "piezas".')
    piezas = []
    for p in datos.get("piezas", [])[:150]:
        if not isinstance(p, dict) or p.get("forma") not in FORMAS:
            raise ValueError("Cada pieza necesita \"forma\": %s." % ", ".join(FORMAS))
        suelta = p["forma"] not in ("tubo", "casco")
        extra = {}
        if p["forma"] == "tubo":
            puntos = p.get("puntos")
            if not isinstance(puntos, list) or len(puntos) < 2:
                raise ValueError('Un "tubo" necesita "puntos": al menos dos [x, y, z].')
            puntos = [_terna(q, (0, 0, 0), -8, 8) for q in puntos[:12]]
            radios = p.get("radios") if isinstance(p.get("radios"), list) else []
            try:
                radios = [min(2.0, max(.005, float(r))) for r in radios[:len(puntos)]]
            except (TypeError, ValueError):
                radios = []
            radios += [radios[-1] if radios else .12] * (len(puntos) - len(radios))
            extra = {"puntos": puntos, "radios": radios}
        piezas.append({**extra, "forma": p["forma"],
                       "pos": _terna(p.get("pos"), (0, 1.3, 0) if suelta else (0, 0, 0), -6, 6),
                       "escala": _terna(p.get("escala"), (.3, .3, .3) if suelta else (1, 1, 1), .02, 4),
                       "rot": _terna(p.get("rot"), (0, 0, 0), -180, 180),
                       "color": _terna(p.get("color"), (220, 60, 80), 0, 255, int),
                       "espejo": bool(p.get("espejo"))})
    nombre = "".join(c for c in str(datos.get("nombre", "")) if c.isalnum() or c in " -_").strip()[:24]
    return {"nombre": nombre or "Mi modelo",
            "piel": _terna(datos.get("piel"), (240, 196, 164), 0, 255, int),
            "ropa": _terna(datos.get("ropa"), (80, 90, 160), 0, 255, int),
            "iris": _terna(datos.get("iris"), (45, 120, 190), 0, 255, int),
            "cejas": _terna(datos.get("cejas"), (70, 46, 40), 0, 255, int),
            "cara": datos.get("cara") is not False,
            "piezas": piezas}


def personaje(modelo):
    piezas = [dict(p) for p in modelo["piezas"]]
    iris = tuple(modelo.get("iris", (45, 120, 190)))
    claro = tuple(min(255, int(c * 1.3) + 30) for c in iris)
    return avatar.P(tuple(modelo["piel"]), ropa=tuple(modelo["ropa"]), cejas=tuple(modelo.get("cejas", (70, 46, 40))),
                    iris=iris, iris2=claro, ojos="anime" if modelo.get("cara", True) else "sin",
                    extra=lambda: [malla(p) for p in piezas])


def registrar(modelo):
    nombre = modelo["nombre"]
    if nombre in avatar.PERSONAJES and nombre not in NOMBRES:
        nombre = modelo["nombre"] = nombre + " (mío)"
    avatar.PERSONAJES[nombre] = personaje(modelo)
    if nombre not in NOMBRES:
        NOMBRES.append(nombre)
    return nombre


def guardar(modelo):
    nombre = registrar(modelo)
    os.makedirs(CARPETA, exist_ok=True)
    with open(os.path.join(CARPETA, nombre + ".json"), "w", encoding="utf-8") as f:
        json.dump(modelo, f, ensure_ascii=False, indent=1)
    return nombre


def cargar(ruta):
    with open(ruta, encoding="utf-8-sig") as f:
        return limpiar(json.load(f))


def cargar_guardados():
    if os.path.isdir(CARPETA):
        for archivo in sorted(os.listdir(CARPETA)):
            if archivo.lower().endswith(".json"):
                try:
                    registrar(cargar(os.path.join(CARPETA, archivo)))
                except (OSError, ValueError):
                    print("No se puede leer", archivo)


# ---------- ventana ----------
class Editor:
    ESCALA_VISTA = .21  # tamaño de la cabeza respecto al ancho de la vista
    CAMPOS = {"Posición": ("pos", -3.0, 3.0, .05), "Tamaño": ("escala", .05, 2.0, .05),
              "Giro": ("rot", -180, 180, 5)}

    def __init__(self, ui, al_guardar):
        from fondocam import ACENTO, GRIS, PANEL, TARJETA, TEXTO, oscurecer
        self.ui, self.al_guardar = ui, al_guardar
        self.colores = dict(acento=ACENTO, gris=GRIS, panel=PANEL, tarjeta=TARJETA, texto=TEXTO)
        px = self.px = ui.px
        self.modelo = limpiar({"nombre": "Mi modelo", "piezas": []})
        self.historia, self.sel, self.campo = [], None, "Posición"
        self.vista_ang, self.pendiente, self.cargando = [0.0, .25], False, False
        self.lado = px(520)
        self.referencia, self.creando, self.paso, self.respuesta = None, False, 0, None
        self.render = avatar.Dibujante(self.lado, self.lado)

        v = self.win = tk.Toplevel(ui.root, bg=PANEL)
        v.title("FondoCam · Editor 3D")
        v.resizable(False, False)
        oscurecer(v)
        izq = tk.Frame(v, bg=PANEL)
        izq.pack(side="left", padx=px(10), pady=px(10))
        self.lienzo = tk.Label(izq, bd=0, cursor="fleur")
        self.lienzo.pack()
        ui.texto(izq, "Clic: elegir pieza · arrastrar: girar la vista · botón derecho: mover · rueda: tamaño",
                 11, color=GRIS).pack(pady=(px(5), 0))
        der = tk.Frame(v, bg=PANEL, width=px(360))
        der.pack(side="left", fill="y", padx=(0, px(10)), pady=px(10))

        fila = None
        fila = self._fila(der)
        self._boton(fila, "Crear desde imagen (IA)", self.desde_imagen, ACENTO)
        fila = None
        for i, forma in enumerate(FORMAS):
            if i % 4 == 0:
                fila = self._fila(der)
            self._boton(fila, "+ " + forma, lambda f=forma: self.anadir(f))
        self.lista = tk.Listbox(der, height=4, width=38, bg=TARJETA, fg=TEXTO, selectbackground=ACENTO, bd=0,
                                highlightthickness=0, activestyle="none", exportselection=False,
                                font=("Segoe UI", -px(13)))
        self.lista.pack(fill="x", pady=px(4))
        self.lista.bind("<<ListboxSelect>>", lambda e: self.elegir(
            self.lista.curselection()[0] if self.lista.curselection() else None))
        fila = self._fila(der)
        self._boton(fila, "Duplicar", self.duplicar)
        self._boton(fila, "Borrar", self.borrar)
        self._boton(fila, "Deshacer", self.deshacer)

        fila = self._fila(der)
        self.pestanas = {n: self._boton(fila, n, lambda n=n: self.cambiar_campo(n)) for n in self.CAMPOS}
        self.deslizadores = []
        for i, eje in enumerate("XYZ"):
            fila = self._fila(der)
            ui.texto(fila, eje, 13, negrita=True, color=GRIS, width=2).pack(side="left", anchor="s")
            s = tk.Scale(fila, orient="horizontal", showvalue=True, bg=PANEL, fg=TEXTO,
                         troughcolor=TARJETA, activebackground=ACENTO, highlightthickness=0, bd=0,
                         sliderrelief="flat", width=px(10), font=("Segoe UI", -px(11)),
                         command=lambda val, i=i: self.deslizar(i, val))
            s.pack(side="left", fill="x", expand=True)
            s.bind("<ButtonPress-1>", lambda e: self.recordar())
            self.deslizadores.append(s)
        fila = self._fila(der)
        self._boton(fila, "Color de la pieza", self.color_pieza)
        self.boton_espejo = self._boton(fila, "Espejo", self.espejo)
        fila = self._fila(der)
        self._boton(fila, "Color de piel", lambda: self.color_base("piel"))
        self._boton(fila, "Color de ropa", lambda: self.color_base("ropa"))

        fila = self._fila(der)
        self.nombre = tk.Entry(fila, bg=TARJETA, fg=TEXTO, insertbackground=TEXTO, relief="flat", width=16,
                               font=("Segoe UI", -px(14)))
        self.nombre.pack(side="left", fill="both", expand=True, padx=px(2))
        self._boton(fila, "Guardar y usar", self.guardar, ACENTO)
        fila = self._fila(der)
        self._boton(fila, "Abrir JSON", self.abrir_json)
        self._boton(fila, "Pegar / ver JSON", self.ver_json)
        self._boton(fila, "Exportar", self.exportar)
        self.aviso = ui.texto(der, "", 12, color="#a78bfa", anchor="w", justify="left", wraplength=px(350))
        self.aviso.pack(fill="x")

        self.lienzo.bind("<ButtonPress-1>", self.pulsar)
        self.lienzo.bind("<B1-Motion>", self.girar)
        self.lienzo.bind("<ButtonRelease-1>", self.soltar)
        self.lienzo.bind("<ButtonPress-3>", self.pulsar_mover)
        self.lienzo.bind("<B3-Motion>", self.mover)
        self.lienzo.bind("<MouseWheel>", self.rueda)
        v.bind("<Control-z>", lambda e: self.deshacer())
        v.bind("<Delete>", lambda e: e.widget is not self.nombre and self.borrar())
        v.protocol("WM_DELETE_WINDOW", self.cerrar)
        self.poner(self.modelo)

    def _fila(self, padre):
        f = tk.Frame(padre, bg=self.colores["panel"])
        f.pack(fill="x", pady=self.px(2))
        return f

    def _boton(self, fila, texto, accion, fondo=None):
        b = self.ui.texto(fila, texto, 13, bg=fondo or self.colores["tarjeta"], pady=self.px(5),
                          padx=self.px(6), cursor="hand2")
        b.pack(side="left", expand=True, fill="x", padx=self.px(2))
        b.bind("<Button-1>", lambda e: accion())
        return b

    # ----- estado -----
    def recordar(self):
        foto = json.dumps(self.modelo)
        if not self.historia or self.historia[-1] != foto:
            self.historia = (self.historia + [foto])[-60:]

    def deshacer(self):
        if self.historia:
            self.poner(json.loads(self.historia.pop()), self.sel)

    def poner(self, modelo, sel=None):
        self.modelo = modelo
        self.nombre.delete(0, "end")
        self.nombre.insert(0, modelo["nombre"])
        self.listar()
        n = len(modelo["piezas"])
        self.elegir(min(sel, n - 1) if sel is not None and n else None)

    def listar(self):
        self.lista.delete(0, "end")
        for i, p in enumerate(self.modelo["piezas"]):
            self.lista.insert("end", "%d. %s%s" % (i + 1, p["forma"], "  (espejo)" if p["espejo"] else ""))

    def pieza(self):
        return None if self.sel is None else self.modelo["piezas"][self.sel]

    def elegir(self, i):
        self.sel = i
        self.lista.selection_clear(0, "end")
        if i is not None:
            self.lista.selection_set(i)
            self.lista.see(i)
        self.cambiar_campo(self.campo)

    def cambiar_campo(self, nombre):
        self.campo = nombre
        for n, b in self.pestanas.items():
            b.config(bg=self.colores["acento" if n == nombre else "tarjeta"])
        clave, menor, mayor, paso = self.CAMPOS[nombre]
        p = self.pieza()
        self.cargando = True
        for i, s in enumerate(self.deslizadores):
            s.config(from_=menor, to=mayor, resolution=paso, state="normal")
            s.set(p[clave][i] if p else 0)
            if not p:
                s.config(state="disabled")
        self.win.update_idletasks()  # que los avisos del deslizador lleguen antes de volver a escuchar
        self.cargando = False
        self.boton_espejo.config(bg=self.colores["acento" if p and p["espejo"] else "tarjeta"])
        self.pedir_dibujo()

    def deslizar(self, eje, valor):
        p = self.pieza()
        if self.cargando or not p:
            return
        p[self.CAMPOS[self.campo][0]][eje] = float(valor)
        self.pedir_dibujo()

    # ----- acciones -----
    def anadir(self, forma):
        self.recordar()
        escala = {"toro": [.6, .6, .6]}.get(forma, [.3, .3, .3])
        pieza = {"forma": forma, "color": [220, 60, 80]}
        if forma == "tubo":
            pieza.update(puntos=[[-.6, 1.1, 0], [0, 1.7, .2], [.6, 1.3, .3]], radios=[.2, .16, .04])
        elif forma != "casco":
            pieza.update(pos=[0, 1.35, 0], escala=escala)
        self.modelo["piezas"].append(limpiar([pieza])["piezas"][0])
        self.listar()
        self.elegir(len(self.modelo["piezas"]) - 1)

    def duplicar(self):
        if self.pieza():
            self.recordar()
            copia = json.loads(json.dumps(self.pieza()))
            copia["pos"][0] += .35
            self.modelo["piezas"].append(copia)
            self.listar()
            self.elegir(len(self.modelo["piezas"]) - 1)

    def borrar(self):
        if self.pieza():
            self.recordar()
            del self.modelo["piezas"][self.sel]
            self.listar()
            self.elegir(None)

    def _pedir_color(self, actual):
        rgb = colorchooser.askcolor("#%02x%02x%02x" % tuple(actual), parent=self.win)[0]
        return [int(x) for x in rgb] if rgb else None

    def color_pieza(self):
        p = self.pieza()
        color = p and self._pedir_color(p["color"])
        if color:
            self.recordar()
            p["color"] = color
            self.pedir_dibujo()

    def color_base(self, clave):
        color = self._pedir_color(self.modelo[clave])
        if color:
            self.recordar()
            self.modelo[clave] = color
            self.pedir_dibujo()

    def espejo(self):
        if self.pieza():
            self.recordar()
            self.pieza()["espejo"] = not self.pieza()["espejo"]
            self.listar()
            self.elegir(self.sel)

    def guardar(self):
        self.modelo["nombre"] = self.nombre.get()
        self.modelo = limpiar(self.modelo)
        nombre = guardar(self.modelo)
        self.poner(self.modelo, self.sel)
        self.aviso.config(text="Guardado: " + nombre)
        self.al_guardar(nombre)

    def _importar(self, texto):
        nuevo = limpiar(json.loads(texto))
        self.recordar()
        self.poner(nuevo)
        self.aviso.config(text="Cargado: %d piezas. Pulsa Guardar y usar." % len(nuevo["piezas"]))

    def abrir_json(self):
        ruta = filedialog.askopenfilename(parent=self.win, filetypes=[("Modelo JSON", "*.json"), ("Todos", "*.*")])
        if ruta:
            try:
                with open(ruta, encoding="utf-8-sig") as f:
                    self._importar(f.read())
            except (OSError, ValueError) as e:
                self.aviso.config(text="No se puede abrir: %s" % e)

    def ver_json(self):
        px, c = self.px, self.colores
        d = tk.Toplevel(self.win, bg=c["panel"], padx=px(10), pady=px(10))
        d.title("JSON del modelo")
        d.transient(self.win)
        caja = tk.Text(d, width=78, height=24, bg=c["tarjeta"], fg=c["texto"], insertbackground=c["texto"],
                       relief="flat", undo=True, font=("Consolas", -px(12)))
        caja.pack()
        self.modelo["nombre"] = self.nombre.get()
        caja.insert("1.0", json.dumps(self.modelo, ensure_ascii=False, indent=1))
        error = self.ui.texto(d, "Pega aquí tu JSON y pulsa Aplicar.", 12, color=c["gris"], wraplength=px(520))
        error.pack()

        def aplicar():
            try:
                self._importar(caja.get("1.0", "end"))
                d.destroy()
            except ValueError as e:
                error.config(text="Error en el JSON: %s" % e, fg="#f87171")

        self._boton(self._fila(d), "Aplicar", aplicar, c["acento"])

    def exportar(self):
        self.modelo["nombre"] = self.nombre.get()
        ruta = filedialog.asksaveasfilename(parent=self.win, defaultextension=".json",
                                            initialfile=self.modelo["nombre"] + ".json",
                                            filetypes=[("Modelo JSON", "*.json")])
        if ruta:
            with open(ruta, "w", encoding="utf-8") as f:
                json.dump(self.modelo, f, ensure_ascii=False, indent=1)
            self.aviso.config(text="Exportado.")

    # ----- vista -----
    def _centro(self):
        return np.array((self.lado / 2, self.lado * .45)), self.lado * self.ESCALA_VISTA

    def _giro_vista(self):
        return avatar.giro(self.vista_ang[0], self.vista_ang[1], 0)

    def pulsar(self, e):
        self.raton, self.arrastrado = (e.x, e.y), False

    def girar(self, e):
        dx, dy = e.x - self.raton[0], e.y - self.raton[1]
        if not self.arrastrado and abs(dx) + abs(dy) < 4:
            return
        self.arrastrado, self.raton = True, (e.x, e.y)
        self.vista_ang[1] += dx * .012
        self.vista_ang[0] = min(1.2, max(-1.2, self.vista_ang[0] + dy * .012))
        self.pedir_dibujo()

    def soltar(self, e):
        if self.arrastrado:
            return
        pos, escala = self._centro()
        rot, mejor = self._giro_vista(), None
        for i, p in enumerate(self.modelo["piezas"]):
            for lado in (1, -1) if p["espejo"] else (1,):
                centro, radio = centro_y_radio(p)
                q = rot @ (centro * (lado, 1, 1) - PIVOTE) + PIVOTE
                d = np.hypot(e.x - pos[0] - q[0] * escala, e.y - pos[1] + q[1] * escala)
                if d < radio * escala + 12 and (mejor is None or q[2] > mejor[0]):
                    mejor = q[2], i
        if mejor:
            self.elegir(mejor[1])

    def pulsar_mover(self, e):
        self.raton = e.x, e.y
        self.recordar()

    def mover(self, e):
        p = self.pieza()
        if not p:
            return
        dx, dy = e.x - self.raton[0], e.y - self.raton[1]
        self.raton = e.x, e.y
        delta = self._giro_vista().T @ np.array((dx, -dy, 0.0)) / self._centro()[1]
        p["pos"] = [round(float(min(6, max(-6, a + b))), 3) for a, b in zip(p["pos"], delta)]
        self.cambiar_campo(self.campo)

    def rueda(self, e):
        p = self.pieza()
        if p:
            self.recordar()
            f = 1.1 if e.delta > 0 else 1 / 1.1
            p["escala"] = [round(min(4, max(.02, v * f)), 3) for v in p["escala"]]
            self.cambiar_campo(self.campo)

    def pedir_dibujo(self):
        if not self.pendiente:
            self.pendiente = True
            self.win.after(30, self.dibujar)

    def imagen(self):
        modelo = dict(self.modelo, piezas=[dict(p) for p in self.modelo["piezas"]])
        p = self.pieza()
        if p:  # la pieza elegida se ve más clara
            modelo["piezas"][self.sel]["color"] = [int(c * .55 + 255 * .45) for c in p["color"]]
        avatar.PERSONAJES["_editor"] = personaje(modelo)
        try:
            self.render.elegir("_editor")
            pos, escala = self._centro()
            color, a = self.render.dibujar(pos, escala, (self.vista_ang[0], self.vista_ang[1], 0),
                                           (0, 0, 0, .5, 0, 0, 0))
        finally:
            del avatar.PERSONAJES["_editor"]
        fondo = np.full_like(color, (58, 44, 40))
        a = a[..., None]
        return (color * a + fondo * (1 - a)).astype(np.uint8)

    # ----- desde una imagen -----
    def desde_imagen(self):
        if self.creando:
            return
        if not creador.leer_clave():
            self.aviso.config(text="Primero pon tu clave de Gemini en la pestaña Crear IA de la ventana principal.")
            return
        ruta = filedialog.askopenfilename(parent=self.win,
                                          filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.webp *.bmp")])
        if ruta:
            self.referencia = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_COLOR)
            if self.referencia is None:
                self.aviso.config(text="No puedo abrir esa imagen.")
                return
            self.ruta_referencia, self.creando, self.paso = ruta, True, 1
            self.pedir_modelo(None)

    def pedir_modelo(self, render):
        """Gemini trabaja en otro hilo; la ventana sigue respondiendo."""
        self.respuesta = None
        anterior = None if render is None else json.dumps(self.modelo)
        self.aviso.config(text="Paso %d de 3: %s (puede tardar un minuto)..." % (
            self.paso, "escribiendo el JSON" if render is None else "comparando y corrigiendo"))

        def trabajo():
            try:
                datos = creador.modelo_desde_imagen(self.ruta_referencia, anterior, render)
                self.respuesta = True, limpiar(datos)
            except Exception as e:
                self.respuesta = False, str(e)

        threading.Thread(target=trabajo, daemon=True).start()
        self.win.after(300, self.revisar)

    def revisar(self):
        if not self.win.winfo_exists():
            return
        if self.respuesta is None:
            self.win.after(300, self.revisar)
            return
        bien, valor = self.respuesta
        if not bien:
            self.creando = False
            hecho = "" if self.paso == 1 else " Se queda la versión anterior."
            self.aviso.config(text=valor + hecho)
            return
        self.recordar()
        self.vista_ang = [0.0, 0.0]
        self.poner(valor)
        if self.paso < 3:
            self.paso += 1
            self.pedir_modelo(cv2.imencode(".png", self.imagen())[1].tobytes())
        else:
            self.creando = False
            self.aviso.config(text="Listo: %d piezas. Retoca lo que quieras y pulsa Guardar y usar. El JSON está "
                                   "en Pegar / ver JSON." % len(valor["piezas"]))

    def dibujar(self):
        self.pendiente = False
        if not self.win.winfo_exists():
            return
        img = self.imagen()
        if self.referencia is not None:  # la imagen original, en una esquina para comparar
            h, w = self.referencia.shape[:2]
            f = self.lado * .28 / max(h, w)
            mini = cv2.resize(self.referencia, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
            img[8:8 + mini.shape[0], 8:8 + mini.shape[1]] = mini
        self.foto = tk.PhotoImage(data=cv2.imencode(".ppm", img)[1].tobytes())
        self.lienzo.config(image=self.foto)

    def cerrar(self):
        self.render.cerrar()
        self.win.destroy()
        self.ui.editor = None
