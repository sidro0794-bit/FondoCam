"""FondoCam: ventana principal."""
import ctypes
import os
import sys
import threading
import tkinter as tk
import traceback
import webbrowser
from tkinter import filedialog

import rutas

if sys.stderr is None:  # abierta sin consola (.exe o acceso directo): los errores van a un archivo
    sys.stdout = sys.stderr = open(rutas.dato("fondocam_log.txt"), "w", encoding="utf-8", buffering=1)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import avatar  # noqa: E402
import creador  # noqa: E402
import editor  # noqa: E402
import efectos  # noqa: E402
import estilos  # noqa: E402
import pantalla_gestos  # noqa: E402
import ventana  # noqa: E402
from interfaz import (ACENTO, ACENTO2, AMBAR, GRIS, NEGRO, PANEL, ROJO, TARJETA, TEXTO, VERDE,  # noqa: E402
                      Boton, Desplazable, a_foto, bgr, mascara)
from motor import Fondo, Motor, H, W  # noqa: E402

ICONO = rutas.recurso("fondocam.ico")
FOTOS = [("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Todos", "*.*")]
# los iconos son letras de la fuente de iconos de Windows
RAPIDOS = (("Personaje", "modo_vt", "\ue76e"), ("Esquina", "modo_stream", "\ue7f4"),
           ("Humo", "ver_humo", "\ue753"), ("Gestos", "gestos_pantalla", "\ue8e1"),
           ("Espejo", "invertir", "\ue8ab"), ("Vista móvil", "modo_movil", "\ue8ea"))
PAGINAS = (("Inicio", "\ue80f"), ("Fondo", "\ue8b9"), ("Personajes", "\ue76e"), ("Accesorios", "\ue734"),
           ("Filtros", "\ue790"), ("Juegos", "\ue7fc"), ("Mi clon", "\ue716"), ("Crear", "\ue70f"),
           ("Gestos", "\ue8e1"), ("Ajustes", "\ue713"))
ANIMALES = {"Gato", "Zorro", "Panda", "Rana", "Conejo", "Oso", "Perro", "Tigre", "León", "Koala", "Cerdito",
            "Pingüino"}
FANTASIA = {"Robot", "Alien", "Papá Noel", "Maga", "Diablillo", "Vampiro", "Elfa", "Unicornio", "Dragón", "Zombi",
            "Princesa", "Caballero", "Vikingo", "Samurái", "Ninja"}
GESTOS = (
    ("Pantalla en el aire", "Dos palmas abiertas", "Enciende o apaga el modo pantalla. Luego: una palma abierta "
     "1 segundo y pellizco para sacarla y moverla; pellizco con las dos manos para cambiar el tamaño."),
    ("Ser un personaje", "Paz con las dos manos", "Entra y sale del modo personaje."),
    ("Pizarra", "Dos índices arriba", "El índice pinta y la palma borra. Repite el gesto para cerrarla."),
    ("Llama en el dedo", "Un índice arriba", "Mueve la mano de golpe para lanzarla y llenar la pantalla de fuego."),
    ("Aliento de fuego", "Boca muy abierta, 1 segundo", "Echas fuego mientras la tengas abierta."),
    ("Cabeza en llamas", "Manos a la cabeza, 1,3 segundos", "Te arde la cabeza entera. "
     "Pon los codos abiertos a los lados. Se apaga sola a los 3 segundos."),
    ("Telarañas", "Índice y meñique estirados", "Salen telarañas por toda la pantalla."),
    ("Explosión", "Un pulgar arriba, 1,3 segundos", "Explota todo detrás de ti y el fondo se queda negro. "
     "Repítelo para volver."),
    ("Invisible", "Sello ninja, 1,5 segundos", "Manos juntas con los índices arriba: desapareces. "
     "Repítelo para volver."),
    ("Mi clon", "Gesto OK, 1,5 segundos", "Aparece o se va tu clon. También con Ctrl + Espacio + B."),
)


class Interfaz:
    def __init__(self, root):
        self.root, self.motor = root, Motor()
        creador.cargar_guardados()
        editor.cargar_guardados()
        self.editor = None
        self.resultado, self.creando = None, False
        root.title("FondoCam")
        root.configure(bg=NEGRO)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        self.e = max(.8, min(root.winfo_fpixels("1i") / 96, sw / 1290, (sh - 70) / 690))
        self.tam = self.px(720), self.px(405)
        root.resizable(False, False)
        self.visto, self.oculta = -1, False
        self.vivos = []  # funciones que ponen al día botones que también cambian con gestos
        self.motor.esconder_ventana = False

        self.poner_menu()
        self.poner_centro()
        der = tk.Frame(root, bg=PANEL, width=self.px(420), height=self.px(660))
        der.pack(side="left", fill="y")
        der.pack_propagate(False)
        self.encabezado = self.texto(der, "", 21, negrita=True, anchor="w")
        self.encabezado.pack(fill="x", padx=self.px(18), pady=(self.px(18), self.px(4)))
        self.zona = tk.Frame(der, bg=PANEL)
        self.zona.pack(fill="both", expand=True, padx=(self.px(18), self.px(8)), pady=(0, self.px(12)))
        self.paginas, self.actual = {}, None
        for nombre, crear in zip([n for n, _ in PAGINAS], (
                self.pagina_inicio, self.pagina_fondo, self.pagina_personajes, self.pagina_accesorios,
                self.pagina_filtros, self.pagina_juegos, self.pagina_clon, self.pagina_crear, self.pagina_gestos,
                self.pagina_ajustes)):
            self.paginas[nombre] = Desplazable(self.zona, self)
            crear(self.paginas[nombre].dentro)
        self.abrir("Inicio")

        root.bind_all("<MouseWheel>", self.rueda)
        root.protocol("WM_DELETE_WINDOW", self.cerrar)
        self.motor.arrancar()
        self.atajo_abajo = False
        self.atajo_clon()
        self.pintar()

    # ---------- piezas ----------
    def px(self, n):
        return round(n * self.e)

    def texto(self, padre, t, tam, color=TEXTO, negrita=False, bg=None, **k):
        fuente = ("Segoe UI", -self.px(tam)) + (("bold",) if negrita else ())
        return tk.Label(padre, text=t, font=fuente, fg=color, bg=bg or padre["bg"], **k)

    def parrafo(self, padre, t, ancho=380, tam=13, **k):
        p = self.texto(padre, t, tam, color=k.pop("color", GRIS), anchor="w", justify="left",
                       wraplength=self.px(ancho), **k)
        p.pack(fill="x", pady=(0, self.px(6)))
        return p

    def titulo(self, padre, t, ayuda=None):
        self.texto(padre, t, 15, negrita=True, anchor="w").pack(fill="x", pady=(self.px(16), self.px(4)))
        if ayuda:
            self.parrafo(padre, ayuda)

    def boton(self, padre, t, accion, principal=False, icono=None, ayuda=None, alto=None):
        b = Boton(padre, self, t, accion, alto or (60 if ayuda else 44), icono, ayuda,
                  color=ACENTO if principal else TARJETA, negrita=principal)
        b.pack(fill="x", pady=self.px(4))
        return b

    def interruptor(self, padre, t, atributo):
        fila = tk.Frame(padre, bg=padre["bg"], cursor="hand2")
        w, h = self.px(44), self.px(24)
        c = tk.Canvas(fila, width=w, height=h, bg=padre["bg"], highlightthickness=0)
        c.pack(side="right", padx=(self.px(10), self.px(4)))
        etiqueta = self.texto(fila, t, 14, anchor="w")
        etiqueta.pack(side="left", fill="x", expand=True)
        puesto = [None]

        def dibujar():
            si = getattr(self.motor, atributo)
            if si == puesto[0]:
                return
            puesto[0], r = si, h // 2
            c.delete("all")
            c.create_line(r, r, w - r, r, width=h - 2, capstyle="round", fill=ACENTO if si else "#434a66")
            x = w - r if si else r
            c.create_oval(x - r + 4, 4, x + r - 4, h - 4, fill="white", outline="")

        def pulsar(ev):
            setattr(self.motor, atributo, not getattr(self.motor, atributo))
            dibujar()

        for pieza in (fila, c, etiqueta):
            pieza.bind("<Button-1>", pulsar)
        dibujar()
        self.vivos.append(dibujar)
        fila.pack(fill="x", pady=self.px(6))

    def rejilla(self, padre, opciones, clave, columnas, hoja=None, al_elegir=None, sin_foto=0):
        """Botones para elegir una opción, con miniatura si hay hoja de imágenes. Devuelve cómo filtrarlos."""
        caja = tk.Frame(padre, bg=PANEL)
        caja.pack(fill="x")
        imagenes = self.cargar_miniaturas(hoja, len(opciones) - sin_foto) if hoja else []
        imagenes = [None] * sin_foto + imagenes  # las primeras opciones van solo con texto
        botones = {}

        def marcar():
            for n, b in botones.items():
                b.estado(activo=self.motor.elegido[clave] == n)

        def elegir(n):
            self.motor.elegido[clave] = n
            marcar()
            if al_elegir:
                al_elegir(n)

        for i, nombre in enumerate(opciones):
            foto = imagenes[i] if i < len(imagenes) else None
            botones[nombre] = Boton(caja, self, nombre, lambda n=nombre: elegir(n), 108 if hoja else 42,
                                    foto=foto, tam=11 if hoja else 13)
        for c in range(columnas):
            caja.columnconfigure(c, weight=1, uniform="col")

        def mostrar(visibles):
            for b in botones.values():
                b.grid_forget()
            for i, n in enumerate(n for n in opciones if n in visibles):
                botones[n].grid(row=i // columnas, column=i % columnas, sticky="nsew", padx=self.px(3),
                                pady=self.px(3))

        mostrar(opciones)
        marcar()
        self.vivos.append(marcar)
        return mostrar

    def fichas(self, padre, nombres, al_elegir, elegida=0):
        """Fila de opciones cortas de las que solo hay una puesta."""
        fila = tk.Frame(padre, bg=padre["bg"])
        fila.pack(fill="x", pady=(self.px(2), self.px(6)))
        botones = []

        def usar(i):
            for k, b in enumerate(botones):
                b.estado(activo=k == i)
            al_elegir(i)

        for i, n in enumerate(nombres):
            b = Boton(fila, self, n, lambda i=i: usar(i), 34, radio=17, tam=12)
            b.activo = i == elegida
            b.grid(row=0, column=i, sticky="ew", padx=self.px(2))
            fila.columnconfigure(i, weight=max(len(n), 3))
            botones.append(b)

    def cargar_miniaturas(self, archivo, cuantas):
        try:  # así funcionan las rutas con tildes
            hoja = cv2.imdecode(np.fromfile(rutas.recurso(archivo), np.uint8), cv2.IMREAD_COLOR)
        except OSError:
            return []
        lado, res = hoja.shape[1] // 8, []
        for i in range(min(cuantas, 8 * (hoja.shape[0] // lado))):
            y, x = i // 8 * lado, i % 8 * lado
            res.append(cv2.resize(hoja[y:y + lado, x:x + lado], (self.px(76),) * 2, interpolation=cv2.INTER_AREA))
        return res

    def tarjeta(self, padre):
        """Caja donde se agrupan un texto y sus botones."""
        t = tk.Frame(padre, bg="#212435", padx=self.px(14), pady=self.px(12))
        t.pack(fill="x", pady=self.px(5))
        return t

    def rueda(self, ev):
        if str(ev.widget).startswith(str(self.zona)):
            self.paginas[self.actual].rueda(ev.delta)

    def abrir(self, nombre):
        if self.actual:
            self.paginas[self.actual].pack_forget()
        self.actual = nombre
        self.encabezado.config(text="Empieza aquí" if nombre == "Inicio" else nombre)
        self.paginas[nombre].pack(fill="both", expand=True)
        for n, b in self.pestanas.items():
            b.estado(activo=n == nombre)

    # ---------- partes fijas ----------
    def poner_menu(self):
        menu = tk.Frame(self.root, bg=NEGRO)
        menu.pack(side="left", fill="y", padx=(self.px(12), 0), pady=self.px(14))
        self.pestanas = {}
        for nombre, icono in PAGINAS:
            b = Boton(menu, self, nombre, lambda n=nombre: self.abrir(n), 58, icono, color=NEGRO, tinta=GRIS,
                      tam=11, encima=True, ancho=84)
            b.pack(pady=self.px(2))
            self.pestanas[nombre] = b

    def poner_centro(self):
        centro = tk.Frame(self.root, bg=NEGRO)
        centro.pack(side="left", padx=self.px(18), pady=self.px(18), anchor="n")
        cab = tk.Frame(centro, bg=NEGRO)
        cab.pack(fill="x", pady=(0, self.px(12)))
        self.texto(cab, "FondoCam", 25, negrita=True).pack(side="left")
        self.estado = self.texto(cab, "", 14, negrita=True)
        self.estado.pack(side="right")
        self.pantalla = tk.Label(centro, bg=NEGRO, bd=0)
        self.pantalla.pack()
        self.forma = mascara(*self.tam, self.px(16))
        self.esquinas = (np.array(bgr(NEGRO), np.float32) * (1 - self.forma)).astype(np.uint8)
        self.foto = None
        self.sin_imagen("Preparando la cámara...")
        rapidos = tk.Frame(centro, bg=NEGRO)
        rapidos.pack(fill="x", pady=(self.px(14), self.px(10)))
        for i, (t, atributo, icono) in enumerate(RAPIDOS):
            b = Boton(rapidos, self, t, None, 64, icono, tam=12, encima=True)

            def poner_al_dia(b=b, a=atributo):
                b.estado(activo=bool(getattr(self.motor, a)))

            def pulsar(a=atributo, al_dia=poner_al_dia):
                if a == "modo_vt":
                    self.motor.alternar_vtuber()  # si estaba en «Nada», vuelve el último personaje
                else:
                    setattr(self.motor, a, not getattr(self.motor, a))
                al_dia()

            b.accion = pulsar
            b.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else self.px(4), 0 if i == 5 else self.px(4)))
            rapidos.columnconfigure(i, weight=1, uniform="r")
            self.vivos.append(poner_al_dia)
        self.aviso = self.texto(centro, "", 13, color=GRIS, anchor="nw", justify="left", wraplength=self.tam[0],
                                height=3)
        self.aviso.pack(fill="x")

    def sin_imagen(self, texto):
        img = np.empty((self.tam[1], self.tam[0], 3), np.uint8)
        img[:] = bgr(TARJETA)
        self.foto = a_foto((img * self.forma).astype(np.uint8) + self.esquinas)
        self.pantalla.config(image=self.foto, text=texto, compound="center", fg=TEXTO,
                             font=("Segoe UI", -self.px(17)), wraplength=self.px(560))

    # ---------- páginas ----------
    def pagina_inicio(self, p):
        self.parrafo(p, "Tres pasos y ya sales con tu fondo o tu personaje en cualquier videollamada.")
        if not hay_camara_virtual():
            t = self.tarjeta(p)
            self.texto(t, "Falta la cámara virtual", 15, negrita=True, color=AMBAR, anchor="w").pack(fill="x")
            if rutas.EXE:
                self.parrafo(t, "Sin ella, las demás apps no ven FondoCam. Vuelve a instalar FondoCam y di que sí "
                                "cuando Windows pida permiso.", 350)
                self.boton(t, "Descargar el instalador", lambda: webbrowser.open(rutas.WEB + "/releases/latest"), True)
            else:
                self.parrafo(t, "Viene con OBS Studio, que es gratis. Instálalo una vez, sin abrirlo, y vuelve a "
                                "abrir FondoCam.", 350)
                self.boton(t, "Descargar OBS Studio", lambda: webbrowser.open("https://obsproject.com/download"), True)
        t = self.tarjeta(p)
        self.texto(t, "1.  Elige cómo sales", 15, negrita=True, anchor="w").pack(fill="x", pady=(0, self.px(6)))
        self.boton(t, "Poner una foto o un vídeo detrás", self.elegir_archivo, True, "\ue8b9")
        self.boton(t, "Convertirme en un personaje", lambda: self.abrir("Personajes"), icono="\ue76e")
        t = self.tarjeta(p)
        self.texto(t, "2.  Elige la cámara en tu app", 15, negrita=True, anchor="w").pack(fill="x")
        self.parrafo(t, "En la lista de cámaras de tu app, elige OBS Virtual Camera en vez de tu webcam.", 350,
                     color=TEXTO)
        for app, donde in (("Discord", "Ajustes, Voz y vídeo, Cámara"),
                           ("OmeTV y Azar", "El icono de cámara del navegador"),
                           ("WhatsApp", "Usa WhatsApp Web: la app de Windows no ve esta cámara")):
            fila = tk.Frame(t, bg=t["bg"])
            fila.pack(fill="x", pady=self.px(2))
            self.texto(fila, app, 13, negrita=True, width=12, anchor="nw").pack(side="left", anchor="n")
            self.texto(fila, donde, 13, color=GRIS, anchor="w", justify="left",
                       wraplength=self.px(235)).pack(side="left", fill="x")
        t = self.tarjeta(p)
        self.texto(t, "3.  Prueba un gesto", 15, negrita=True, anchor="w").pack(fill="x")
        self.parrafo(t, "Levanta un índice y te saldrá una llama en el dedo. Hay nueve gestos más.", 350)
        self.boton(t, "Ver todos los gestos", lambda: self.abrir("Gestos"), icono="\ue8e1")

    def pagina_fondo(self, p):
        self.boton(p, "Elegir foto o vídeo", self.elegir_archivo, True, "\ue8b9",
                   "De tu ordenador. Los vídeos se repiten solos")
        pantallas = ventana.monitores()
        for i, monitor in enumerate(pantallas):
            nombre = "Usar mi pantalla" if len(pantallas) == 1 else "Usar mi pantalla %d" % (i + 1)
            self.boton(p, nombre, lambda m=monitor: self.motor.cambiar_fondo(ventana.FondoPantalla(m, W, H)),
                       icono="\ue7f4", ayuda="Se ve detrás de ti lo que tengas en ella (%d×%d)" % monitor[2:4])
        self.boton(p, "Quitar el fondo", lambda: self.motor.cambiar_fondo(Fondo()), icono="\ue711",
                   ayuda="Vuelve tu habitación de verdad")
        self.interruptor(p, "Que FondoCam no salga en mi pantalla", "esconder_ventana")
        self.titulo(p, "Recortar mejor la silla y el humo",
                    "Haz una foto de tu sitio sin ti. Al pulsar tienes 7 segundos para salir del plano.")
        self.boton(p, "Hacer la foto", self.motor.pedir_vacio, icono="\ue722")
        self.boton(p, "Olvidar la foto", self.motor.olvidar_vacio, icono="\ue74d")

    def pagina_personajes(self, p):
        def activar(_=None):  # elegir personaje o estilo enciende el modo personaje
            self.motor.modo_vt = True

        def quitar_o_poner(nombre):  # "Nada" vuelve a tu cámara normal
            self.motor.modo_vt = nombre != "Nada"

        nombres = [n for n in avatar.PERSONAJES if n not in creador.propios() + editor.NOMBRES]
        objetos = {n for n in nombres if avatar.PERSONAJES[n].get("forma")}
        grupos = (("Todos", set(nombres)), ("Personas", set(nombres) - objetos - ANIMALES - FANTASIA),
                  ("Animales", ANIMALES), ("Fantasía", FANTASIA), ("Objetos", objetos))
        self.fichas(p, [n for n, _ in grupos], lambda i: mostrar({"Nada"} | grupos[i][1]))
        mostrar = self.rejilla(p, ["Nada"] + nombres, "personaje", 4, "miniaturas.png", quitar_o_poner, sin_foto=1)
        self.titulo(p, "Estilo de dibujo")
        self.rejilla(p, estilos.NOMBRES, "estilo", 4, "miniaturas_estilos.png", activar)
        self.titulo(p, "En la mano")
        self.rejilla(p, ("Nada", "Cigarro", "Liado", "Vaper"), "fumas", 4)
        self.titulo(p, "Lo que hay detrás del personaje")
        self.interruptor(p, "Taparme del todo", "ocultarme")
        self.parrafo(p, "¿Se ve borroso alrededor? Haz una foto de tu habitación sin ti: al pulsar tienes 7 segundos "
                        "para salir. Repítela si mueves la cámara o cambia la luz.")
        self.boton(p, "Foto de mi habitación sin mí", self.motor.pedir_vacio, icono="\ue722")

    def pagina_accesorios(self, p):
        self.parrafo(p, "Se ponen sobre tu cara o sobre tu personaje.")
        self.rejilla(p, list(avatar.ACCESORIOS), "accesorio", 4, "miniaturas_acc.png")

    def pagina_filtros(self, p):
        self.parrafo(p, "Cambian toda la imagen, contigo dentro.")
        self.rejilla(p, list(efectos.FILTROS), "filtro", 3)

    def pagina_juegos(self, p):
        j = self.motor.juego
        self.parrafo(p, "Se juega con la cámara, y los demás también lo ven.")
        hueco = tk.Frame(p, bg=PANEL)
        hueco.pack(fill="x")
        salir = self.boton(hueco, "Salir del juego", j.salir, icono="\ue711")
        tk.Frame(hueco, bg=PANEL, height=1).pack()  # así el hueco encoge cuando no hay botón

        def al_dia():
            if bool(j.activo) != bool(salir.winfo_manager()):
                salir.pack(fill="x", pady=self.px(4)) if j.activo else salir.pack_forget()

        self.vivos.append(al_dia)
        for titulo, ayuda, botones in (
                ("Cortar fruta", "Pasa el índice rápido por la fruta. No toques las bombas.",
                 (("Jugar", lambda: j.empezar("frutas")),)),
                ("Nave con la nariz", "Mueve la cabeza: esquiva asteroides y coge estrellas. 3 vidas.",
                 (("Jugar", lambda: j.empezar("nave")),)),
                ("Boca comilona", "Abre la boca para comer lo que cae y ciérrala con la basura. 1 minuto.",
                 (("Jugar", lambda: j.empezar("boca")),)),
                ("Puzle", "Pellizca las piezas y ponlas en su sitio, a contrarreloj.",
                 (("Con una foto mía", lambda: j.empezar("puzle")),
                  ("Con una imagen del ordenador", self.puzle_con_imagen)))):
            t = self.tarjeta(p)
            self.texto(t, titulo, 15, negrita=True, anchor="w").pack(fill="x")
            self.parrafo(t, ayuda, 350)
            if titulo == "Puzle":
                tamanos = (3, 3), (4, 3), (5, 4)
                self.fichas(t, ["9 piezas", "12 piezas", "20 piezas"],
                            lambda i: setattr(j, "piezas", tamanos[i]), tamanos.index(tuple(j.piezas)))
            for i, (texto, accion) in enumerate(botones):
                self.boton(t, texto, accion, i == 0)

    def pagina_clon(self, p):
        self.parrafo(p, "Graba un vídeo tuyo de 12 segundos y aparecerás dos veces: tú y tu clon, detrás de ti. "
                        "Una guía sobre la imagen te dice qué hacer en cada momento.")
        self.boton(p, "Crear mi clon", self.motor.clon.empezar, True, "\ue714")
        self.boton(p, "Mostrar o quitar mi clon", self.motor.clon.alternar, icono="\ue716")
        self.parrafo(p, "También con Ctrl + Espacio + B desde cualquier ventana, o con el gesto OK 1,5 segundos.")
        self.titulo(p, "Grabación")
        self.boton(p, "Cancelar la grabación", self.motor.clon.cancelar, icono="\ue711")
        self.boton(p, "Borrar mi clon", self.motor.clon.borrar, icono="\ue74d")

    def pagina_crear(self, p):
        self.titulo(p, "A mano, con formas", "Junta esferas, cubos, conos y tubos sobre una cabeza que se mueve "
                                             "contigo. También abre modelos JSON.")
        self.boton(p, "Abrir el editor 3D", self.abrir_editor, True, "\ue70f")
        self.mios_editor = tk.Frame(p, bg=PANEL)
        self.mios_editor.pack(fill="x")
        self.listar_modelos()

        fuente = ("Segoe UI", -self.px(14))
        campo = dict(bg=TARJETA, fg=TEXTO, insertbackground=TEXTO, relief="flat", font=fuente, highlightthickness=1,
                     highlightbackground=TARJETA, highlightcolor=ACENTO)
        self.titulo(p, "Con inteligencia artificial", "Describe un personaje o parte de una imagen. Usa Gemini, de "
                                                      "Google, con tu propia clave.")
        self.texto(p, "Tu clave de Gemini", 13, negrita=True, anchor="w").pack(fill="x", pady=self.px(4))
        clave = tk.Entry(p, show="•", **campo)
        clave.insert(0, creador.leer_clave())
        clave.pack(fill="x", ipady=self.px(8))

        def guardar():
            creador.guardar_clave(clave.get())
            estado.config(text="Clave guardada en tu ordenador. No la compartas.")

        self.boton(p, "Guardar la clave", guardar)
        self.boton(p, "Conseguir una clave en Google AI Studio",
                   lambda: webbrowser.open("https://aistudio.google.com/apikey"))
        self.texto(p, "Cómo es tu personaje", 13, negrita=True, anchor="w").pack(fill="x", pady=self.px(4))
        texto = tk.Text(p, height=3, wrap="word", width=10, **campo)
        texto.insert("1.0", "pirata espacial con pelo azul y chaqueta naranja")  # ejemplo, se puede borrar
        texto.pack(fill="x", ipady=self.px(4))
        referencia = [None]

        def elegir():
            ruta = filedialog.askopenfilename(filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.webp *.bmp")])
            if ruta:
                referencia[0] = ruta
                boton.estado(rotulo="Imagen: " + os.path.basename(ruta)[:34])

        def quitar():
            referencia[0] = None
            boton.estado(rotulo="Añadir una imagen (opcional)")

        boton = self.boton(p, "Añadir una imagen (opcional)", elegir, icono="\ue8b9")
        self.boton(p, "Quitar la imagen", quitar, icono="\ue711")
        self.parrafo(p, "La imagen se envía a Google para crear el personaje.")
        self.texto(p, "Estilo, solo para la opción de imagen", 13, negrita=True, anchor="w").pack(
            fill="x", pady=self.px(4))
        dibujo = tk.StringVar(value=list(creador.ESTILOS)[0])
        menu = tk.OptionMenu(p, dibujo, *creador.ESTILOS)
        menu.config(bg=TARJETA, fg=TEXTO, activebackground=ACENTO, activeforeground=TEXTO, relief="flat",
                    highlightthickness=0, font=fuente)
        menu.pack(fill="x")

        def crear(funcion, *extra):
            descripcion = texto.get("1.0", "end").strip()
            if referencia[0] and not descripcion:
                descripcion = "avatar from picture"
            if self.creando or not descripcion:
                return
            guardar()
            self.creando, self.resultado = True, None
            estado.config(text="Gemini está creando tu personaje... puede tardar un minuto.")

            def trabajo():
                try:
                    self.resultado = True, funcion(descripcion, *extra, referencia=referencia[0])
                except Exception as e:
                    self.resultado = False, str(e)

            threading.Thread(target=trabajo, daemon=True).start()
            revisar()

        def revisar():
            if self.resultado is None:
                self.root.after(200, revisar)
                return
            bien, valor = self.resultado
            self.creando = False
            estado.config(text="Creado: " + valor if bien else valor)
            if bien:
                usar(valor)

        self.boton(p, "Crear muñeco 3D", lambda: crear(creador.crear_3d), True, "\ue76e",
                   "Nivel gratuito. Mueve también las manos")
        self.boton(p, "Crear dibujo", lambda: crear(creador.crear_imagen, dibujo.get()), False, "\ue790",
                   "De pago: unos 7 céntimos en tu cuenta de Google")
        estado = self.parrafo(p, "", color=ACENTO2)
        self.titulo(p, "Mis personajes")
        mios = tk.Frame(p, bg=PANEL)
        mios.pack(fill="x")

        def usar(nombre):
            self.motor.elegido["personaje"], self.motor.modo_vt = nombre, True
            listar()

        def listar():
            for hijo in mios.winfo_children():
                hijo.destroy()
            if not creador.propios():
                self.parrafo(mios, "Aquí saldrán los que crees con IA.")
            for nombre in creador.propios():
                b = self.boton(mios, nombre, lambda n=nombre: usar(n))
                b.activo = self.motor.elegido["personaje"] == nombre

        listar()

    def pagina_gestos(self, p):
        self.parrafo(p, "Hazlos delante de la cámara, con la mano entera dentro del plano.")
        self.interruptor(p, "Gestos encendidos", "gestos_pantalla")
        for nombre, como, que in GESTOS:
            t = self.tarjeta(p)
            self.texto(t, nombre, 15, negrita=True, anchor="w").pack(fill="x")
            self.texto(t, como, 13, negrita=True, color=ACENTO2, anchor="w").pack(fill="x", pady=(0, self.px(3)))
            self.parrafo(t, que, 350)
        self.titulo(p, "Qué sale en la pantalla en el aire")
        self.boton(p, "Mi pantalla", lambda: setattr(self.motor, "imagen_gestos", None), icono="\ue7f4")
        pantallas = ventana.monitores()
        if len(pantallas) > 1:
            self.fichas(p, ["Pantalla %d" % (i + 1) for i in range(len(pantallas))],
                        lambda i: setattr(self.motor, "monitor_gestos", pantallas[i]),
                        max(range(len(pantallas)), key=lambda i: pantallas[i][2] * pantallas[i][3]))
        self.boton(p, "Una imagen", self.elegir_imagen_gestos, icono="\ue8b9")

    def pagina_ajustes(self, p):
        self.titulo(p, "Cámara", "Si no sales tú, prueba otro número.")
        self.fichas(p, ["1", "2", "3", "4", "5"],
                    lambda n: n != self.motor.num_camara and self.motor.reiniciar(n))
        self.titulo(p, "Rendimiento")
        self.interruptor(p, "Seguir mis manos en modo personaje", "gestos_activos")
        self.parrafo(p, "Apágalo si va a tirones con un personaje puesto.")
        self.titulo(p, "FondoCam " + rutas.VERSION)
        self.boton(p, "Ver el proyecto en GitHub", lambda: webbrowser.open(rutas.WEB), icono="\ue774")

    # ---------- acciones ----------
    def abrir_editor(self):
        if self.editor:
            self.editor.win.lift()
            return
        try:
            self.editor = editor.Editor(self, self.usar_modelo)
        except Exception as e:
            traceback.print_exc()
            self.motor.aviso = "No se puede abrir el editor: %s" % e

    def usar_modelo(self, nombre):
        self.motor.elegido["personaje"], self.motor.modo_vt = nombre, True
        self.listar_modelos()

    def listar_modelos(self):
        for hijo in self.mios_editor.winfo_children():
            hijo.destroy()
        for nombre in editor.NOMBRES:
            b = self.boton(self.mios_editor, nombre, lambda n=nombre: self.usar_modelo(n))
            b.activo = self.motor.elegido["personaje"] == nombre
        tk.Frame(self.mios_editor, bg=PANEL, height=1).pack()

    def puzle_con_imagen(self):
        ruta = filedialog.askopenfilename(filetypes=FOTOS)
        if ruta:
            try:
                self.motor.juego.empezar("puzle", pantalla_gestos.leer_imagen(ruta))
            except Exception as e:
                self.motor.aviso = str(e)

    def elegir_imagen_gestos(self):
        ruta = filedialog.askopenfilename(filetypes=FOTOS)
        if ruta:
            try:
                self.motor.imagen_gestos = pantalla_gestos.leer_imagen(ruta)
            except Exception as e:
                self.motor.aviso = str(e)

    def elegir_archivo(self):
        ruta = filedialog.askopenfilename(filetypes=[
            ("Fotos y vídeos", "*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.mov *.avi *.mkv *.webm *.wmv *.gif"),
            ("Todos", "*.*")])
        if ruta:
            try:
                self.motor.cambiar_fondo(Fondo(ruta))
            except Exception as e:
                self.motor.aviso = str(e)

    def atajo_clon(self):
        """Ctrl + Espacio + B muestra o quita tu clon, aunque estés en otra ventana."""
        abajo = all(ctypes.windll.user32.GetAsyncKeyState(tecla) & 0x8000 for tecla in (0x11, 0x20, 0x42))
        if abajo and not self.atajo_abajo:  # una vez por pulsación
            self.motor.clon.alternar()
        self.atajo_abajo = abajo
        self.root.after(30, self.atajo_clon)

    def pintar(self):
        m = self.motor
        for poner_al_dia in self.vivos:  # por si algo ha cambiado con un gesto
            poner_al_dia()
        oculta = m.esconder_ventana and isinstance(m.fondo, ventana.FondoPantalla)
        if oculta != self.oculta:  # solo si se pide en la página Fondo
            self.oculta = oculta
            ventana.ocultar_de_capturas(ctypes.windll.user32.GetParent(self.root.winfo_id()), oculta)
        if m.fps:
            color = VERDE if m.fps >= 20 else AMBAR if m.fps >= 12 else ROJO
            self.estado.config(text="●  En directo, %d FPS" % round(m.fps), fg=color)
        else:
            self.estado.config(text="●  Sin señal" if "no responde" in m.aviso or "Error" in m.aviso
                               else "●  Preparando", fg=AMBAR)
        self.aviso.config(text=m.aviso)
        if m.vista is None:
            self.pantalla.config(text=m.aviso)
        elif (m.cuadro, m.modo_movil) != self.visto and self.root.state() != "iconic":
            self.visto = m.cuadro, m.modo_movil
            chica = cv2.resize(m.vista, self.tam)
            if m.modo_movil:
                chica = vista_movil(chica)
            chica = (chica * self.forma).astype(np.uint8) + self.esquinas
            self.foto = a_foto(chica)
            self.pantalla.config(image=self.foto, text="")
        self.root.after(80, self.pintar)

    def cerrar(self):
        self.motor.parar()
        self.root.destroy()


def hay_camara_virtual():
    """¿Está instalada la cámara virtual de OBS?"""
    import winreg
    try:
        winreg.CloseKey(winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, r"CLSID\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"))
        return True
    except OSError:
        return False


def vista_movil(img):
    """Lo que se ve en un móvil en vertical (9:16, recortando por el centro); los lados, apagados."""
    alto, ancho = img.shape[:2]
    w = round(alto * 9 / 16)
    x = (ancho - w) // 2
    sale = (img * 0.18).astype(img.dtype)
    sale[:, x:x + w] = img[:, x:x + w]
    cv2.rectangle(sale, (x, 0), (x + w - 1, alto - 1), (255, 255, 255), 2)
    return sale


def oscurecer(win):
    """Barra de título oscura en Windows 10 y 11."""
    try:
        win.update_idletasks()
        h = ctypes.windll.user32.GetParent(win.winfo_id())
        si = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(h), 20, ctypes.byref(si), 4)
    except (AttributeError, OSError):
        pass


def ya_abierta():
    """Dos FondoCam a la vez se pelean por la cámara: si ya hay una, se trae al frente."""
    nucleo = ctypes.WinDLL("kernel32", use_last_error=True)
    ya_abierta.candado = nucleo.CreateMutexW(None, False, "FondoCam_una_sola")  # vive hasta cerrar la app
    if ctypes.get_last_error() != 183:  # 183 = ya existía
        return False
    u32 = ctypes.windll.user32
    h = u32.FindWindowW(None, "FondoCam")
    if h:
        u32.ShowWindow(h, 9)
        u32.SetForegroundWindow(h)
    return True


def quitar_espera():
    """Cierra la imagen de espera del .exe."""
    try:
        import pyi_splash
        pyi_splash.close()
    except ImportError:
        pass


def probar():
    """FondoCam.exe --probar: comprueba que carga todo, sin usar la webcam. Deja el resultado en prueba.txt"""
    import time
    import recorte
    inicio, lineas = time.time(), []
    try:
        negro = np.zeros((H, W, 3), np.uint8)
        rec = recorte.Recortador()
        rec.alfa(negro)
        lineas.append("recorte: " + rec.s.get_providers()[0])
        seguidor, dibujante = avatar.Seguidor(W, H), avatar.Dibujante(W, H)
        seguidor.leer(negro)
        dibujante.elegir("Zorro")
        color, a = dibujante.dibujar((640, 330), 125, (0, 0, 0), (0, 0, 0, 0, 0, 0, 0))
        lineas.append("personaje: %d puntos" % (a > 0).sum())
        pantalla_gestos.PantallaGestos(W, H).cerrar()
        lineas.append("gestos: bien")
        lineas.append("camara virtual: %s" % hay_camara_virtual())
        Motor.arrancar = lambda self: None
        raiz = tk.Tk()
        raiz.iconbitmap(default=ICONO)
        Interfaz(raiz)
        raiz.update()
        raiz.destroy()
        lineas.append("ventana: bien")
        lineas.append("OK")
    except Exception:
        lineas.append(traceback.format_exc())
    lineas.append("%.1f s" % (time.time() - inicio))
    with open(rutas.dato("prueba.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lineas))


if __name__ == "__main__":
    if "--probar" in sys.argv:
        quitar_espera()
        probar()
        os._exit(0)
    if ya_abierta():
        quitar_espera()
        sys.exit(0)
    sys.modules["fondocam"] = sys.modules[__name__]
    # sin esto, Windows la agrupa con Python y pone su icono en la barra de tareas
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("FondoCam.App")
    root = tk.Tk()
    if os.path.exists(ICONO):
        root.iconbitmap(default=ICONO)
    Interfaz(root)
    oscurecer(root)
    quitar_espera()
    root.mainloop()
