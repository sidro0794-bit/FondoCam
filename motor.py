"""Motor de FondoCam: cámara, recorte, personajes y envío a la cámara virtual."""
import os
import threading
import time
import traceback

import cv2
import numpy as np
import rutas
import pyvirtualcam

import avatar
import clon
import juegos
import creador
import efectos
import estilos
import gestos
import pantalla_gestos
import recorte
import ventana

W, H, FPS = 1280, 720, 30
VIDEOS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".wmv", ".gif")
FOTO_VACIA = rutas.dato("fondo_vacio.png")


def leer_vacio():
    """La foto de la habitación sin ti que se guardó la última vez, o None."""
    try:
        f = cv2.imdecode(np.fromfile(FOTO_VACIA, np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        return None
    return None if f is None or f.shape[:2] != (H, W) else f


def guardar_vacio(f):
    try:
        cv2.imencode(".png", f)[1].tofile(FOTO_VACIA)  # así funcionan las rutas con tildes
    except OSError:
        traceback.print_exc()


def ajustar(img):
    """Rellena 1280x720 sin deformar (recorta lo que sobre)."""
    h, w = img.shape[:2]
    e = max(W / w, H / h)
    img = cv2.resize(img, (max(W, round(w * e)), max(H, round(h * e))))
    y, x = (img.shape[0] - H) // 2, (img.shape[1] - W) // 2
    return img[y:y + H, x:x + W]


class Fondo:
    def __init__(self, ruta=None):
        self.video = self.img = None
        if not ruta:
            return
        if ruta.lower().endswith(VIDEOS):
            self.video = cv2.VideoCapture(ruta)
            self.fps = self.video.get(cv2.CAP_PROP_FPS) or 30
            ok, f = self.video.read()
            if not ok:
                raise ValueError("No se puede leer ese vídeo")
            self.img, self.leidos, self.inicio = ajustar(f), 1, time.time()
        else:
            # así funcionan las rutas con tildes o eñes
            f = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_COLOR)
            if f is None:
                raise ValueError("No se puede leer esa imagen")
            self.img = ajustar(f)

    def frame(self):
        if self.video is not None:
            toca = int((time.time() - self.inicio) * self.fps) + 1
            f = None
            for _ in range(min(toca - self.leidos, 5)):
                ok, n = self.video.read()
                if not ok:  # vuelve a empezar
                    self.video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.leidos, self.inicio = 0, time.time()
                    break
                f, self.leidos = n, self.leidos + 1
            if f is not None:
                self.img = ajustar(f)
        return self.img


NOMBRES = {"rascar": "rascarse", "calada": "calada", "saludar": "saludo",
           "pulgar": "pulgar arriba", "victoria": "victoria"}


class FondoReal:
    """Tu habitación sin ti, para poner el avatar encima cuando no hay foto vacía.
    Fuera de tu silueta se ve en directo; detrás de ti, lo último que se vio ahí
    (lo que nunca se ha visto se rellena con los colores de alrededor)."""

    def __init__(self):
        self.placa, self.persona, self.turno = None, None, 0
        self.sabido = np.zeros((180, 320), bool)

    def quitar_persona(self, f, recortar):
        reciente = self.turno % 3 == 0  # la placa solo aprende con la silueta recién calculada
        if reciente:  # recortar es lo lento: 1 de cada 3 imágenes (el margen cubre el movimiento)
            persona = (cv2.resize(recortar(), (320, 180), interpolation=cv2.INTER_AREA) > 0.08).astype(np.uint8)
            self.persona = cv2.dilate(persona, recorte.redondo(13))
        self.turno += 1
        persona = self.persona
        grande = cv2.resize(persona, (W, H), interpolation=cv2.INTER_NEAREST)
        if self.placa is None:
            self.placa = f.copy()
        if reciente:
            cv2.copyTo(f, 1 - grande, self.placa)
            self.sabido |= persona == 0
        salida = self.placa
        if not self.sabido.all():
            k = cv2.resize(self.sabido.astype(np.float32), (80, 45), interpolation=cv2.INTER_AREA)
            k = (k > 0.99).astype(np.float32)
            chico = cv2.resize(self.placa, (80, 45), interpolation=cv2.INTER_AREA).astype(np.float32)
            suma = cv2.GaussianBlur(chico * k[..., None], (0, 0), 7)
            peso = cv2.GaussianBlur(k, (0, 0), 7)[..., None]
            relleno = cv2.resize(np.clip(suma / (peso + 1e-6), 0, 255).astype(np.uint8), (W, H))
            falta = cv2.resize((~self.sabido).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            salida = self.placa.copy()
            cv2.copyTo(relleno, falta, salida)
        borde = cv2.GaussianBlur(cv2.resize(persona.astype(np.float32), (W, H)), (15, 15), 0)
        return recorte.componer(salida, f, borde)


class Camara:
    """Lee la webcam en otro hilo y guarda solo la imagen más reciente."""

    def __init__(self, n):
        self.cap = cv2.VideoCapture(n, cv2.CAP_DSHOW)
        # MJPG: sin esto muchas webcams dan muy pocos FPS a 720p
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        self.cap.set(cv2.CAP_PROP_FPS, FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.img, self.num, self.activo = None, 0, True
        self.hilo = threading.Thread(target=self._bucle, daemon=True)
        self.hilo.start()

    def _bucle(self):
        while self.activo:
            ok, f = self.cap.read()
            if ok:
                self.img, self.num = f, self.num + 1
            else:
                time.sleep(0.05)
        self.cap.release()

    def cerrar(self):
        self.activo = False
        self.hilo.join(timeout=2)


def explicar(e):
    """El error, dicho para que se sepa qué hacer."""
    texto = str(e)
    if isinstance(e, OSError) and ("urlopen" in texto or "HTTP" in texto):
        return "no hay conexión para descargar los modelos (solo hace falta la primera vez)."
    if "virtual" in texto.lower():
        return ("no se puede usar la cámara virtual. Puede que la esté usando otro programa, como OBS: ciérralo. "
                "Si sigue igual, vuelve a instalar FondoCam.")
    return texto.rstrip(".") + "."


class Motor:
    """La interfaz cambia estos atributos; el hilo de trabajo los lee en cada imagen."""

    def __init__(self):
        self.fondo = Fondo()
        self.elegido = {"personaje": "Chica coletas", "filtro": "Ninguno", "accesorio": "Ninguno", "fumas": "Nada", "estilo": "Anime"}
        self.modo_vt, self.ocultarme, self.modo_stream = False, True, False
        self.ver_humo, self.gestos_activos = False, True
        self.cuando, self.vacio = None, leer_vacio()  # la foto se conserva entre aperturas
        self.gestos_pantalla, self.monitor_gestos = True, None
        self.ultimo_personaje, self.imagen_gestos = "Chica coletas", None
        self.invertir = False
        self.modo_movil = False  # solo cambia la vista previa: enseña el recorte vertical
        self.clon = clon.Clon(W, H)
        self.juego = juegos.Juegos(W, H)
        self.num_camara, self.activo, self.hilo = 0, False, None
        self.vista, self.cuadro, self.fps, self.aviso, self.gesto = None, 0, 0, "Iniciando...", ""

    def cambiar_fondo(self, nuevo):
        viejo, self.fondo = self.fondo, nuevo
        if hasattr(viejo, "cerrar"):
            viejo.cerrar()

    def pedir_vacio(self):
        self.cuando, self.vacio = time.time() + 7, None

    def olvidar_vacio(self):
        self.cuando = self.vacio = None
        if os.path.exists(FOTO_VACIA):
            os.remove(FOTO_VACIA)

    def solo_fondo(self, f, bg, rec):
        """Lo que se ve sin ti: el fondo elegido o tu habitación."""
        if bg is not None:
            return bg.copy()
        if self.vacio is not None:
            return self.vacio.copy()
        if self.real is None:
            self.real = FondoReal()
        return self.real.quitar_persona(f, lambda: rec.alfa(f, usar_foto=False))

    def tomar_vacio(self, f):
        """f es la imagen ya invertida o no, tal como se ve."""
        self.vacio = f.copy()
        guardar_vacio(cv2.flip(f, 1) if self.invertir else f)

    def silueta(self, f, rec):
        """Dónde estás en la imagen que se envía, para que el clon quede detrás."""
        u = rec.ultima  # si ya se ha calculado en este fotograma, se aprovecha
        a = cv2.resize(u[1] if u and u[0] is f else rec.alfa(f, usar_foto=self.vacio is not None), (W, H))
        if self.modo_stream and self.fondo.frame() is not None:
            w, h = round(W * .42), round(H * .42)
            chica = np.zeros_like(a)
            chica[H - h:, :w] = cv2.resize(a, (w, h))
            return chica
        return a

    def alternar_vtuber(self):
        if self.modo_vt and self.elegido["personaje"] != "Nada":
            self.modo_vt = False
            return
        if self.elegido["personaje"] == "Nada":
            self.elegido["personaje"] = self.ultimo_personaje
        self.modo_vt = True

    def arrancar(self):
        self.activo = True
        self.hilo = threading.Thread(target=self.bucle, args=(self.num_camara,), daemon=True)
        self.hilo.start()

    def parar(self):
        self.activo = False
        if self.hilo:
            self.hilo.join(timeout=4)

    def reiniciar(self, n):
        self.parar()
        self.num_camara = n
        self.arrancar()

    def cargar_personaje(self):
        if self.personaje is None:
            self.aviso = "Cargando los modelos 3D (la primera vez descarga)..."
            self.personaje = avatar.Seguidor(W, H), avatar.Dibujante(W, H)
        return self.personaje

    def vtuber(self, f, bg, rec):
        seguidor, dibujante = self.cargar_personaje()
        nombre = self.elegido["personaje"]
        dibujado = nombre in creador.TITERES  # avatar hecho a partir de una imagen: sin manos
        if not dibujado:
            dibujante.elegir(nombre)
        estilo = self.elegido["estilo"]
        dibujante.estilo = estilos.SOMBREADO.get(estilo, 0)
        seguidor.manos_activas = self.gestos_activos and not dibujado
        pos, escala, angulos, cara = seguidor.leer(f)
        self.cabeza_vt = (pos[0], pos[1]), avatar.RX * escala * 1.12, avatar.RY * escala * 1.15
        ahora = time.time()
        acciones = self.gestos.actualizar(seguidor.manos_px, seguidor.boca, escala / .7, ahora)
        manos, tipo = seguidor.manos_modelo(), self.elegido["fumas"]
        humo = [tipo if tipo != "Nada" and ahora < self.gestos.fumo[i] else None for i in range(2)]
        if "rascar" in acciones:  # cierra los ojos de gusto
            cara = (1, 1, *cara[2:])
        calada = "calada" in acciones
        if dibujado:
            humo = [None, None]
            color, a = creador.titere(nombre, W, H).dibujar(pos, escala, angulos, cara)
        else:
            color, a = dibujante.dibujar(pos, escala, angulos, cara, seguidor.brazos(manos), manos, humo,
                                         self.elegido["accesorio"], calada)
        color, a = estilos.aplicar(estilo, color, a)
        self.gesto = ", ".join(NOMBRES[g] for g in acciones if g)
        base = bg
        if bg is None:  # sin fondo elegido: tu habitación de verdad
            if not self.ocultarme:
                base = f
            elif self.vacio is not None:  # la foto de la habitación sin ti: perfecto y sin coste
                base = self.vacio
            else:
                if self.real is None:
                    self.real = FondoReal()
                base = self.real.quitar_persona(f, lambda: rec.alfa(f, usar_foto=False))
        if not self.ocultarme:
            if bg is None:
                pass
            elif self.modo_stream:
                base = recorte.esquina(f, base, rec.alfa(f, usar_foto=False))
            else:
                base = recorte.componer(f, base, rec.alfa(f))
        # humo: al apartar la mano tras una calada, o poniendo los labios en «o»
        exhala = tipo != "Nada" and ahora < self.gestos.exhala_hasta
        soplando = exhala or (self.ver_humo and cara[5] > .35)
        boca = (pos[0] + angulos[1] * escala * .7, pos[1] + escala * .66)
        for i in range(2):
            if humo[i] in ("Cigarro", "Liado") and manos[i] is not None:
                p = avatar.punta_humo(humo[i], manos[i], (0, -.66, 1.0))
                self.humo_fx.hilo((pos[0] + p[0] * escala, pos[1] - p[1] * escala))
        brasa = None if dibujado else avatar.PERSONAJES[nombre].get("humo")
        if brasa:  # el personaje mismo echa humo por arriba
            pivote = np.array((0.0, -0.8, -0.1))
            q = avatar.giro(*angulos) @ (np.array(brasa) - pivote) + pivote
            self.humo_fx.hilo((pos[0] + q[0] * escala, pos[1] - q[1] * escala))
        con_humo = self.humo_fx.aplicar(color, boca, soplando, 7 if exhala and tipo == "Vaper" else 3)
        if con_humo is not color:  # el humo también se ve fuera del personaje
            a, color = np.maximum(a, self.humo_fx.ultima), con_humo
        for i, accion in enumerate(acciones):
            if accion in ("rascar", "pulgar", "victoria"):
                m = manos[i]
                punta = m[12] if accion != "pulgar" else m[4]
                xy = (int(pos[0] + punta[0] * escala), int(pos[1] - punta[1] * escala))
                efectos.marca(color, a, xy, accion, ahora)
        if self.modo_stream:
            return recorte.esquina(color, base, a)
        return recorte.componer(color, base, a)

    def accesorios(self, f, salida):
        nombre = self.elegido["accesorio"]
        seguidor, dibujante = self.cargar_personaje()
        seguidor.manos_activas = False
        dibujante.estilo = estilos.SOMBREADO.get(self.elegido["estilo"], 0)
        pos, escala, angulos, _ = seguidor.leer(f)
        if not seguidor.hay_cara:
            return salida
        color, a = dibujante.accesorio(nombre, pos, escala / .7, angulos)
        if self.modo_stream and self.fondo.frame() is not None:
            return recorte.esquina(color, salida, a)
        return recorte.componer(color, salida, a)

    def bucle(self, n):
        """Si algo falla (cámara ocupada, cámara virtual en uso...) se vuelve a intentar solo."""
        while self.activo:
            self.sesion(n)
            fin = time.time() + 3
            while self.activo and time.time() < fin:
                time.sleep(0.1)

    def sesion(self, n):
        cam, self.personaje, self.humo_fx = None, None, efectos.Humo()
        manos = None
        self.real, fallo = None, ""
        self.gestos, self.gesto = gestos.Gestos(), ""
        foto_usada, cuenta, invertida = None, 0, self.invertir
        try:
            self.aviso = "Cargando el recortador (la primera vez lo descarga)..."
            rec = recorte.Recortador()
            with pyvirtualcam.Camera(W, H, FPS, fmt=pyvirtualcam.PixelFormat.BGR) as virtual:
                cam = Camara(n)
                visto, hechos, desde = 0, 0, time.time()
                llegada = enviado = time.time()
                ultima = np.zeros((H, W, 3), np.uint8)
                self.aviso = "Abriendo la cámara..."
                while self.activo:
                    if cam.num == visto:  # todavía no hay imagen nueva
                        ahora = time.time()
                        if ahora - llegada > 3 and ahora - enviado > 0.1:  # que Discord no se quede en negro
                            virtual.send(ultima)
                            enviado, self.fps = ahora, 0
                            self.aviso = ("La cámara no responde: puede que otra app la esté usando. En Discord "
                                          "elige %s, no tu webcam. Reintentando..." % virtual.device)
                        if ahora - llegada > 8:  # se vuelve a abrir
                            cam.cerrar()
                            cam, visto, llegada = Camara(n), 0, ahora - 3.5
                        time.sleep(0.005)
                        continue
                    llegada = time.time()
                    visto, f = cam.num, cam.img
                    if f.shape[:2] != (H, W):
                        f = ajustar(f)
                    if invertida != self.invertir:  # la foto vacía y la habitación aprendida, también
                        invertida, self.real = self.invertir, None
                        if self.vacio is not None:
                            self.vacio = cv2.flip(self.vacio, 1)
                    if invertida:
                        f = cv2.flip(f, 1)
                    if self.cuando and time.time() >= self.cuando:
                        self.vacio, self.cuando = f.copy(), None
                        guardar_vacio(cv2.flip(f, 1) if invertida else f)  # se guarda sin invertir
                    if self.vacio is not foto_usada:
                        foto_usada = self.vacio
                        if foto_usada is None:
                            rec.vacio = None
                        else:
                            rec.guardar_vacio(foto_usada)
                    if self.clon.creando:  # la guía solo se ve aquí; la llamada se queda quieta
                        self.vista, self.cuadro = self.clon.guiar(f, rec, invertida, self.tomar_vacio), self.cuadro + 1
                        virtual.send(ultima)
                        self.aviso = "Creando tu clon: sigue la guía de la imagen"
                        continue
                    bg = self.fondo.frame()
                    vtuber = self.modo_vt and self.elegido["personaje"] != "Nada"
                    if self.elegido["personaje"] != "Nada":
                        self.ultimo_personaje = self.elegido["personaje"]
                    if vtuber:
                        salida = self.vtuber(f, bg, rec)
                    elif bg is None:
                        salida = f
                    elif self.modo_stream:  # sin la foto vacía, para que salga la silla
                        salida = recorte.esquina(f, bg, rec.alfa(f, usar_foto=False))
                    else:
                        salida = recorte.componer(f, bg, rec.alfa(f, self.ver_humo))
                    if not vtuber and self.elegido["accesorio"] != "Ninguno":
                        salida = self.accesorios(f, salida)
                    salida = self.clon.poner(salida, lambda: self.silueta(f, rec), invertida)
                    filtro = efectos.FILTROS[self.elegido["filtro"]]
                    if filtro:
                        salida = filtro(salida)
                    if (self.gestos_pantalla or self.juego.activo) and not fallo:
                        try:  # si esto falla, la cámara sigue funcionando
                            if manos is None:
                                manos = pantalla_gestos.PantallaGestos(W, H)
                            monitor = self.monitor_gestos or manos.monitor
                            if monitor is None:  # por defecto, el monitor más grande
                                monitor = manos.monitor = max(ventana.monitores(), key=lambda m: m[2] * m[3])
                            manos.hay_clon, manos.juego = self.clon.hay, self.juego
                            manos.aliento.encoger = bool(self.modo_stream and bg is not None)
                            manos.cabeza.avatar = self.cabeza_vt if vtuber else None
                            if manos.jutsu.estado != "visible":
                                manos.explosion.apagar()
                            elif not self.juego.activo:  # antes que los demás efectos, para que queden encima
                                salida = manos.explosion.componer(salida, lambda: self.silueta(f, rec), time.time())
                            salida = manos.aplicar(f, salida, monitor, self.imagen_gestos)
                            if manos.pide_clon:
                                manos.pide_clon = False
                                self.clon.alternar()
                            j = manos.jutsu
                            if j.estado != "visible":
                                def limpio():
                                    base = self.solo_fondo(f, bg, rec)
                                    return filtro(base) if filtro else base

                                def silueta():
                                    a = rec.alfa(f, usar_foto=False)
                                    return cv2.resize(a, (W, H))

                                salida = j.componer(salida, limpio, silueta, time.time())
                            elif bg is None and self.vacio is None and not (vtuber and self.ocultarme):
                                cuenta += 1  # va aprendiendo tu habitación, para el jutsu
                                if cuenta % 10 == 0:
                                    if self.real is None:
                                        self.real = FondoReal()
                                    self.real.turno = 0
                                    self.real.quitar_persona(f, lambda: rec.alfa(f, usar_foto=False))
                            if manos.control.pedir_vtuber:
                                manos.control.pedir_vtuber = False
                                self.alternar_vtuber()
                        except Exception as e:
                            traceback.print_exc()
                            fallo = "Los gestos han fallado: %s" % e
                    elif manos:
                        manos.cerrar()
                        manos = None
                    virtual.send(salida)
                    ultima = salida
                    self.vista, self.cuadro = salida, self.cuadro + 1

                    hechos += 1
                    if time.time() - desde >= 1:
                        self.fps, hechos, desde = hechos / (time.time() - desde), 0, time.time()
                    if self.cuando:
                        self.aviso = "¡Sal del encuadre! Foto en %d..." % (self.cuando - time.time() + 1)
                    else:
                        self.aviso = "En Discord u OmeTV elige: " + virtual.device
                        if vtuber and bg is None and self.ocultarme and self.vacio is None:
                            self.aviso += "   ·   ¿Fondo borroso? Pulsa «Foto de mi habitación sin mí» en Personajes"
                        if fallo:
                            self.aviso += "   ·   " + fallo
                        elif manos and manos.control.activo:
                            self.aviso += "   ·   Gestos activados: palma abierta 1 segundo y pellizca"
                        if manos and manos.jutsu.cargando and manos.jutsu.armado:
                            self.aviso += "   ·   Sello: aguanta 1,5 segundos"
                        if manos and manos.jutsu.estado == "oculto":
                            self.aviso += "   ·   Eres invisible: repite el sello para volver"
                        if manos and manos.pizarra.activa:
                            self.aviso += "   ·   Pizarra: índice pinta, palma borra, dos índices cierra"
                        if self.modo_vt and self.gesto:
                            self.aviso += "   ·   Gesto: " + self.gesto
        except Exception as e:
            traceback.print_exc()
            self.fps, self.aviso = 0, "Error: %s Reintentando..." % explicar(e)
        finally:
            if cam:
                cam.cerrar()
            if manos:
                manos.cerrar()
            if self.personaje:
                for parte in self.personaje:
                    parte.cerrar()
                self.personaje = None
